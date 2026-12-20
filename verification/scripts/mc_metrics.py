#!/usr/bin/env python3
"""Metrics, paired statistics and gate evaluation for Gate V verification.

All error definitions follow the frozen filter convention x = true - estimate:
  position/velocity errors in NED, attitude error as the NED rotation vector
  dpsi = Log(R_true R_hat^T).  The same coordinates as the error-state
  covariance P (so sqrt(diag(P)) and NEES are directly comparable).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import chi2

import protocol_constants as pc

ROOT = pc.ROOT
import sys

sys.path.insert(0, str(ROOT / "src"))
from dlkf.nav.frames import quat_to_dcm, so3_log  # noqa: E402


# ---------------------------------------------------------------------------
# Basic error computation
# ---------------------------------------------------------------------------
def pva_errors(
    p_hat: torch.Tensor,
    v_hat: torch.Tensor,
    q_hat: torch.Tensor,
    p_true: torch.Tensor,
    v_true: torch.Tensor,
    q_true: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Return dp, dv (NED) and dpsi (NED rotation vector) = true - estimate."""
    dp = p_true - p_hat
    dv = v_true - v_hat
    R_true = quat_to_dcm(q_true)
    R_hat = quat_to_dcm(q_hat)
    R_err = R_true @ R_hat.transpose(-1, -2)  # Exp([dpsi]x)
    dpsi = so3_log(R_err)
    return {"dp": dp, "dv": dv, "dpsi": dpsi}


def _augment_biases(
    err: Dict[str, torch.Tensor], b_a_true: torch.Tensor, b_a_hat: torch.Tensor,
    b_g_true: torch.Tensor, b_g_hat: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    err = dict(err)
    err["dba"] = b_a_true - b_a_hat
    err["dbg"] = b_g_true - b_g_hat
    return err


def full_error_state(
    err: Dict[str, torch.Tensor], b_a_true, b_a_hat, b_g_true, b_g_hat
) -> torch.Tensor:
    """Stack [dp, dv, dpsi, dba, dbg] -> (T,15) or (T,9)."""
    keys = ["dp", "dv", "dpsi", "dba", "dbg"] if "dba" in err else ["dp", "dv", "dpsi"]
    return torch.cat([err[k] for k in keys], dim=-1)


def _rms(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> float:
    if mask is not None:
        x = x[mask]
    if x.numel() == 0:
        return float("nan")
    if not bool(torch.isfinite(x).all()):
        return float("nan")
    return float(torch.sqrt(torch.mean(x ** 2)).item())


# ---------------------------------------------------------------------------
# Region metrics
# ---------------------------------------------------------------------------
def _region_metrics(err: Dict[str, torch.Tensor], mask: torch.Tensor) -> Dict[str, float]:
    dp = err["dp"][mask]
    dv = err["dv"][mask]
    dpsi = err["dpsi"][mask]
    if dp.numel() == 0:
        return {}
    mse2 = float(torch.mean(dp[:, 0] ** 2 + dp[:, 1] ** 2).item())
    mse3 = float(torch.mean(torch.sum(dp ** 2, dim=-1)).item())
    vel_mse3 = float(torch.mean(torch.sum(dv ** 2, dim=-1)).item())
    att_mse = float(torch.mean(torch.sum(dpsi ** 2, dim=-1)).item())
    e2 = torch.linalg.norm(dp[:, :2], dim=-1)
    return {
        "mse_2d": mse2,
        "rms_2d_m": math.sqrt(mse2),
        "mse_3d": mse3,
        "rms_3d_m": math.sqrt(mse3),
        "velocity_mse_3d": vel_mse3,
        "velocity_rms_m_s": math.sqrt(vel_mse3),
        "attitude_mse": att_mse,
        "attitude_rms_rad": math.sqrt(att_mse),
        "max_2d_error_m": float(torch.max(e2).item()),
        "peak_2d_error_m": float(torch.max(e2).item()),
    }


def outage_metrics(
    err: Dict[str, torch.Tensor],
    t_imu: torch.Tensor,
    outage_window: Tuple[float, float] = pc.OUTAGE_WINDOW_S,
    pre_window: Tuple[float, float] = (60.0, pc.OUTAGE_START_S),
) -> Dict[str, float]:
    """Primary/secondary metrics over the 60 s outage."""
    a, b = outage_window
    t = t_imu
    mask = (t >= a) & (t < b)
    out = _region_metrics(err, mask)
    e2 = torch.linalg.norm(err["dp"][:, :2], dim=-1)
    pre_mask = (t >= pre_window[0]) & (t < pre_window[1])
    pre = _region_metrics(err, pre_mask)
    out["pre_outage_aided_2d_rms_m"] = pre.get("rms_2d_m", float("nan"))
    # final error just before the first post-outage GNSS update (last t < b)
    idx_end = torch.nonzero(t < b, as_tuple=False).reshape(-1)
    if idx_end.numel():
        i = int(idx_end[-1])
        out["final_2d_error_m"] = float(e2[i].item())
        out["final_3d_error_m"] = float(torch.linalg.norm(err["dp"][i]).item())
    else:
        out["final_2d_error_m"] = float("nan")
        out["final_3d_error_m"] = float("nan")
    out["n_outage_samples"] = int(mask.sum().item())
    return out


def aided_metrics(
    err: Dict[str, torch.Tensor],
    t_imu: torch.Tensor,
    start_s: float = pc.AIDED_SCORING_START_S,
    end_s: float = pc.AIDED_SCORING_END_S,
) -> Dict[str, float]:
    """Fully-aided tracking/drift metrics over [start_s, end_s)."""
    t = t_imu
    mask = (t >= start_s) & (t < end_s)
    out = _region_metrics(err, mask)
    mid = 0.5 * (start_s + end_s)
    first = _region_metrics(err, (t >= start_s) & (t < mid))
    second = _region_metrics(err, (t >= mid) & (t < end_s))
    out["half1_2d_rms_m"] = first.get("rms_2d_m", float("nan"))
    out["half2_2d_rms_m"] = second.get("rms_2d_m", float("nan"))
    out["half1_mse_2d"] = first.get("mse_2d", float("nan"))
    out["half2_mse_2d"] = second.get("mse_2d", float("nan"))
    # OLS slopes of N and E error over the scored window
    idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
    if idx.numel() > 2:
        tt = (t[idx] - t[idx].mean()).double().numpy()
        denom = float(np.sum(tt ** 2))
        for k, name in enumerate(("slope_n_m_s", "slope_e_m_s")):
            y = err["dp"][idx, k].double().numpy()
            out[name] = float(np.sum(tt * (y - y.mean())) / denom) if denom > 0 else float("nan")
    else:
        out["slope_n_m_s"] = float("nan")
        out["slope_e_m_s"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Reacquisition (D017)
# ---------------------------------------------------------------------------
def reacquisition(
    err: Dict[str, torch.Tensor],
    t_imu: torch.Tensor,
    t_gnss: torch.Tensor,
    used: np.ndarray,
    gnss_to_imu: np.ndarray,
    start_imu_index: int,
    pre_or_aided_2d_rms: Optional[float] = None,
    outage_end: float = pc.OUTAGE_END_S,
    reacq_epochs: int = pc.REACQ_EPOCHS,
    censor_s: float = pc.REACQ_CENSOR_S,
) -> Dict[str, Any]:
    """Definition D017: 5 consecutive GNSS epochs below max(1 m, 2x pre-outage 2D RMS).

    GNSS epochs after the outage are the epochs with ``used`` true.  The error
    at a GNSS epoch is the error at its mapped IMU state (post-update).
    Reacquisition time is measured from the first used post-outage GNSS epoch
    to the first epoch of the qualifying 5-epoch run.  Censored at 60 s.
    """
    t = t_imu
    if pre_or_aided_2d_rms is None:
        pre_mask = (t >= 60.0) & (t < outage_end)
        pre = _region_metrics(err, pre_mask)
        pre_rms = pre.get("rms_2d_m", float("nan"))
    else:
        pre_rms = float(pre_or_aided_2d_rms)
    threshold = max(1.0, 2.0 * pre_rms) if math.isfinite(pre_rms) else float("nan")
    e2 = torch.linalg.norm(err["dp"][:, :2], dim=-1).numpy()
    t_gnss_np = t_gnss.detach().cpu().numpy() if torch.is_tensor(t_gnss) else np.asarray(t_gnss)
    used_np = np.asarray(used, dtype=bool)
    map_np = np.asarray(gnss_to_imu, dtype=np.int64)
    post = np.where(used_np & (t_gnss_np >= outage_end - 1e-9))[0]
    if len(post) == 0:
        return {
            "reacquisition_time_s": float("nan"),
            "reacquisition_confirmation_s": float("nan"),
            "reacquisition_censored": True,
            "reacquisition_threshold_m": threshold,
            "pre_outage_aided_2d_rms_m": pre_rms,
            "n_post_gnss_epochs": 0,
        }
    t_first = float(t_gnss_np[post[0]])
    # mapped output-relative IMU indices and errors at post-outage GNSS epochs
    obs = []
    for j in post:
        rel = int(map_np[j]) - int(start_imu_index)
        if rel < 0 or rel >= len(e2):
            continue
        obs.append((float(t_gnss_np[j]), float(e2[rel])))
    if len(obs) < reacq_epochs:
        return {
            "reacquisition_time_s": float("nan"),
            "reacquisition_confirmation_s": float("nan"),
            "reacquisition_censored": True,
            "reacquisition_threshold_m": threshold,
            "pre_outage_aided_2d_rms_m": pre_rms,
            "n_post_gnss_epochs": len(obs),
        }
    times = np.array([o[0] for o in obs])
    vals = np.array([o[1] for o in obs])
    kstar = None
    for k in range(len(obs) - reacq_epochs + 1):
        if np.all(vals[k : k + reacq_epochs] <= threshold):
            kstar = k
            break
    if kstar is None:
        return {
            "reacquisition_time_s": censor_s,
            "reacquisition_confirmation_s": float("nan"),
            "reacquisition_censored": True,
            "reacquisition_threshold_m": threshold,
            "pre_outage_aided_2d_rms_m": pre_rms,
            "n_post_gnss_epochs": len(obs),
            "first_post_gnss_time_s": t_first,
        }
    rt = float(times[kstar] - t_first)
    if rt > censor_s:
        return {
            "reacquisition_time_s": censor_s,
            "reacquisition_confirmation_s": float("nan"),
            "reacquisition_censored": True,
            "reacquisition_threshold_m": threshold,
            "pre_outage_aided_2d_rms_m": pre_rms,
            "n_post_gnss_epochs": len(obs),
            "first_post_gnss_time_s": t_first,
            "uncensored_reacquisition_time_s": rt,
        }
    return {
        "reacquisition_time_s": rt,
        "reacquisition_confirmation_s": float(times[kstar + reacq_epochs - 1] - t_first),
        "reacquisition_censored": False,
        "reacquisition_threshold_m": threshold,
        "pre_outage_aided_2d_rms_m": pre_rms,
        "n_post_gnss_epochs": len(obs),
        "first_post_gnss_time_s": t_first,
        "reacquisition_first_epoch_time_s": float(times[kstar]),
    }


# ---------------------------------------------------------------------------
# NIS / NEES (conventional MBKF only; never for the learned filter)
# ---------------------------------------------------------------------------
def nis_stats(
    nis: np.ndarray, t_gnss: np.ndarray, used: np.ndarray, start_s: float = 60.0
) -> Dict[str, Any]:
    mask = used & (t_gnss >= start_s) & np.isfinite(nis)
    vals = np.asarray(nis)[mask]
    out = {"n": int(vals.size), "dof": 6}
    if vals.size == 0:
        out.update({"mean": float("nan"), "fraction_above_0p95": float("nan"),
                    "fraction_above_0p999": float("nan")})
        return out
    out.update(
        {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "fraction_above_0p95": float((vals > chi2.ppf(0.95, 6)).mean()),
            "fraction_above_0p999": float((vals > chi2.ppf(0.999, 6)).mean()),
            "chi2_0p95": float(chi2.ppf(0.95, 6)),
            "chi2_0p999": float(chi2.ppf(0.999, 6)),
        }
    )
    return out


def nees_from_result(
    res,
    truth_q: torch.Tensor,
    truth_v: torch.Tensor,
    truth_p: torch.Tensor,
    bias_a_true: Optional[torch.Tensor] = None,
    bias_g_true: Optional[torch.Tensor] = None,
    start_imu_index: int = 0,
) -> Dict[str, torch.Tensor]:
    """Compute NEES (15-D if truth biases supplied, else 9-D PVA) from a result.

    ONLY for the conventional 15-state MBKF.  The learned filter has no
    covariance output and must not be evaluated with this function.
    """
    if res.mode != "conventional":
        raise ValueError("NEES/consistency is defined for the conventional MBKF only")
    if res.P_hist is None:
        raise ValueError("store_covariance=True is required for NEES")
    def _t(x):
        return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float64)

    start = int(start_imu_index)
    q_true = _t(truth_q)[start:]
    v_true = _t(truth_v)[start:]
    p_true = _t(truth_p)[start:]
    p_hat = res.p_ned[0]
    v_hat = res.v_ned[0]
    q_hat = res.q_nb[0]
    err = pva_errors(p_hat, v_hat, q_hat, p_true, v_true, q_true)
    dim = 15 if (bias_a_true is not None and bias_g_true is not None) else 9
    if dim == 15:
        if res.b_a is None or res.b_g is None:
            raise ValueError("conventional result lacks bias estimates")
        err = _augment_biases(
            err, _t(bias_a_true)[start:], res.b_a[0], _t(bias_g_true)[start:], res.b_g[0]
        )
    x = full_error_state(err, None, None, None, None)
    P = res.P_hist[0][:, :dim, :dim].double()
    # symmetrise for numerical safety
    P = 0.5 * (P + P.transpose(-1, -2))
    x = x.double()
    nees = torch.full((x.shape[0],), float("nan"), dtype=torch.float64)
    try:
        sol = torch.linalg.solve(P, x.unsqueeze(-1)).squeeze(-1)
        nees = torch.sum(x * sol, dim=-1)
    except RuntimeError:
        for i in range(x.shape[0]):
            try:
                nees[i] = torch.dot(x[i], torch.linalg.solve(P[i], x[i]))
            except RuntimeError:
                pass
    return {"nees": nees, "x": x, "P": P, "dim": dim}


def nees_stats(nees: np.ndarray, t_imu: np.ndarray, start_s: float = 60.0) -> Dict[str, Any]:
    vals = np.asarray(nees)[np.asarray(t_imu) >= start_s]
    vals = vals[np.isfinite(vals)]
    out = {"n": int(vals.size)}
    if vals.size == 0:
        out.update({"mean": float("nan"), "median": float("nan"),
                    "fraction_above_0p999": float("nan"),
                    "fraction_within_0p95": float("nan")})
        return out
    out.update(
        {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
        }
    )
    if vals.size:
        # dimension-specific thresholds are added by the caller if needed
        out["p95"] = float(np.percentile(vals, 95))
    return out


def nees_stats_dim(nees: np.ndarray, t_imu: np.ndarray, dim: int, start_s: float = 60.0) -> Dict[str, Any]:
    out = nees_stats(nees, t_imu, start_s=start_s)
    if out["n"]:
        vals = np.asarray(nees)[np.asarray(t_imu) >= start_s]
        vals = vals[np.isfinite(vals)]
        lo, hi = chi2.ppf(0.025, dim), chi2.ppf(0.975, dim)
        out.update(
            {
                "dim": int(dim),
                "fraction_above_0p999": float((vals > chi2.ppf(0.999, dim)).mean()),
                "fraction_within_0p95": float(((vals >= lo) & (vals <= hi)).mean()),
                "chi2_0p95_low": float(lo),
                "chi2_0p95_high": float(hi),
                "chi2_0p999": float(chi2.ppf(0.999, dim)),
            }
        )
    return out


def nees_9d_from_pva(
    res,
    truth_q: torch.Tensor,
    truth_v: torch.Tensor,
    truth_p: torch.Tensor,
    start_imu_index: int = 0,
) -> Dict[str, torch.Tensor]:
    """9-D PVA marginal NEES for the conventional MBKF on real data (no bias truth)."""
    if res.mode != "conventional":
        raise ValueError("NEES is defined for the conventional MBKF only")
    if res.P_hist is None:
        raise ValueError("store_covariance=True is required")
    def _t(x):
        return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), dtype=torch.float64)

    start = int(start_imu_index)
    p_t = _t(truth_p); v_t = _t(truth_v); q_t = _t(truth_q)
    err = pva_errors(
        res.p_ned[0], res.v_ned[0], res.q_nb[0],
        p_t[start:], v_t[start:], q_t[start:],
    )
    x = full_error_state(err, None, None, None, None).double()
    P = res.P_hist[0][:, :9, :9].double()
    P = 0.5 * (P + P.transpose(-1, -2))
    nees = torch.full((x.shape[0],), float("nan"), dtype=torch.float64)
    try:
        sol = torch.linalg.solve(P, x.unsqueeze(-1)).squeeze(-1)
        nees = torch.sum(x * sol, dim=-1)
    except RuntimeError:
        for i in range(x.shape[0]):
            try:
                nees[i] = torch.dot(x[i], torch.linalg.solve(P[i], x[i]))
            except RuntimeError:
                pass
    return {"nees": nees, "x": x, "P": P, "dim": 9}


# ---------------------------------------------------------------------------
# Paired statistics and bootstrap
# ---------------------------------------------------------------------------
def paired_bootstrap(
    differences: Sequence[float],
    wins: Sequence[bool],
    seed: int = pc.BOOTSTRAP_SEED,
    n_boot: int = pc.BOOTSTRAP_RESAMPLES,
) -> Dict[str, Any]:
    d = np.asarray(differences, dtype=float)
    w = np.asarray(wins, dtype=float)
    ok = np.isfinite(d) & np.isfinite(w)
    d = d[ok]
    w = w[ok]
    n = len(d)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmean = d[idx].mean(axis=1)
    bwin = w[idx].mean(axis=1)
    return {
        "n": int(n),
        "mean_difference": float(d.mean()),
        "median_difference": float(np.median(d)),
        "mean_ci95_low": float(np.percentile(bmean, 2.5)),
        "mean_ci95_high": float(np.percentile(bmean, 97.5)),
        "win_rate": float(w.mean()),
        "win_count": int(w.sum()),
        "win_ci95_low": float(np.percentile(bwin, 2.5)),
        "win_ci95_high": float(np.percentile(bwin, 97.5)),
        "bootstrap_seed": int(seed),
        "bootstrap_resamples": int(n_boot),
    }


def cluster_bootstrap(
    differences: Sequence[float],
    wins: Sequence[bool],
    clusters: Sequence[int],
    seed: int = pc.CLUSTER_BOOTSTRAP_SEED,
    n_boot: int = pc.BOOTSTRAP_RESAMPLES,
) -> Dict[str, Any]:
    d = np.asarray(differences, dtype=float)
    w = np.asarray(wins, dtype=float)
    c = np.asarray(clusters)
    ok = np.isfinite(d) & np.isfinite(w)
    d, w, c = d[ok], w[ok], c[ok]
    unique = np.unique(c)
    if len(unique) == 0:
        return {"n_clusters": 0}
    rng = np.random.default_rng(seed)
    groups = [np.where(c == u)[0] for u in unique]
    bmean = []
    bwin = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(unique), size=len(unique))
        rows = np.concatenate([groups[i] for i in pick])
        bmean.append(d[rows].mean())
        bwin.append(w[rows].mean())
    bmean = np.asarray(bmean)
    bwin = np.asarray(bwin)
    return {
        "n_clusters": int(len(unique)),
        "cluster_ids": [int(x) for x in unique],
        "mean_difference": float(d.mean()),
        "mean_ci95_low": float(np.percentile(bmean, 2.5)),
        "mean_ci95_high": float(np.percentile(bmean, 97.5)),
        "win_rate": float(w.mean()),
        "win_ci95_low": float(np.percentile(bwin, 2.5)),
        "win_ci95_high": float(np.percentile(bwin, 97.5)),
        "bootstrap_seed": int(seed),
        "bootstrap_resamples": int(n_boot),
    }


def bootstrap_mean_ci(values: Sequence[float], seed: int = pc.BOOTSTRAP_SEED, n_boot: int = pc.BOOTSTRAP_RESAMPLES) -> Dict[str, Any]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    b = v[idx].mean(axis=1)
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "ci95_low": float(np.percentile(b, 2.5)),
        "ci95_high": float(np.percentile(b, 97.5)),
    }


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------
def aggregate_from_per_run(rows: List[Dict[str, Any]], key_mse: str, key_rms: str) -> Dict[str, float]:
    ms = np.array([r.get(key_mse, np.nan) for r in rows], dtype=float)
    rs = np.array([r.get(key_rms, np.nan) for r in rows], dtype=float)
    valid = np.isfinite(ms)
    out = {"n": int(valid.sum()), "per_run_rms": [float(x) for x in rs]}
    if valid.any():
        out["aggregate_rms"] = float(np.sqrt(np.mean(ms[valid])))
        out["mean_per_run_rms"] = float(np.mean(rs[np.isfinite(rs)]))
        out["p95_per_run_rms"] = float(np.percentile(rs[np.isfinite(rs)], 95))
        out["max_per_run_rms"] = float(np.max(rs[np.isfinite(rs)]))
    else:
        out["aggregate_rms"] = float("nan")
    return out


def simulation_aided_gate(
    rows: List[Dict[str, Any]], slopes_n: Sequence[float], slopes_e: Sequence[float]
) -> Dict[str, Any]:
    """Evaluate Section 4.6 thresholds from per-run fully-aided metrics."""
    th = pc.SIM_AIDED_THRESHOLDS
    out: Dict[str, Any] = {"thresholds": th, "per_run": {}, "pass": True}
    for label, key_mse, key_rms in [
        ("position_2d", "mse_2d", "rms_2d_m"),
        ("position_3d", "mse_3d", "rms_3d_m"),
        ("velocity_3d", "velocity_mse_3d", "velocity_rms_m_s"),
        ("attitude", "attitude_mse", "attitude_rms_rad"),
    ]:
        agg = aggregate_from_per_run(rows, key_mse, key_rms)
        out[f"aggregate_{label}"] = agg
    # Half-split aggregate drift
    h1 = np.array([r.get("half1_mse_2d", np.nan) for r in rows], dtype=float)
    h2 = np.array([r.get("half2_mse_2d", np.nan) for r in rows], dtype=float)
    if np.isfinite(h1).any() and np.isfinite(h2).any():
        r1 = float(np.sqrt(np.nanmean(h1)))
        r2 = float(np.sqrt(np.nanmean(h2)))
    else:
        r1 = r2 = float("nan")
    out["drift_half_split"] = {
        "half1_aggregate_2d_rms_m": r1,
        "half2_aggregate_2d_rms_m": r2,
        "threshold": float(th["drift_half_split_factor"] * r1 + th["drift_half_split_margin_m"]) if math.isfinite(r1) else float("nan"),
        "pass": bool(math.isfinite(r1) and r2 <= th["drift_half_split_factor"] * r1 + th["drift_half_split_margin_m"]),
    }
    sn = np.asarray(slopes_n, dtype=float); se = np.asarray(slopes_e, dtype=float)
    sn = sn[np.isfinite(sn)]; se = se[np.isfinite(se)]
    ci_n = bootstrap_mean_ci(sn, seed=pc.BOOTSTRAP_SEED)
    ci_e = bootstrap_mean_ci(se, seed=pc.BOOTSTRAP_SEED)
    out["drift_slopes"] = {
        "mean_slope_n_m_s": float(ci_n.get("mean", float("nan"))),
        "mean_slope_e_m_s": float(ci_e.get("mean", float("nan"))),
        "ci_n": ci_n,
        "ci_e": ci_e,
        "threshold_abs": th["drift_mean_slope_abs_m_s"],
        "pass": bool(
            abs(ci_n.get("mean", float("nan"))) <= th["drift_mean_slope_abs_m_s"]
            and abs(ci_e.get("mean", float("nan"))) <= th["drift_mean_slope_abs_m_s"]
            and ci_n.get("ci95_low", -1) <= 0 <= ci_n.get("ci95_high", 1)
            and ci_e.get("ci95_low", -1) <= 0 <= ci_e.get("ci95_high", 1)
        ),
    }
    # Per-run sanity / no divergence
    rms2 = np.array([r.get("rms_2d_m", np.nan) for r in rows], dtype=float)
    max2 = np.array([r.get("max_2d_error_m", np.nan) for r in rows], dtype=float)
    finite = np.isfinite(rms2) & np.isfinite(max2)
    out["per_run_checks"] = {
        "all_finite": bool(finite.all()),
        "max_per_run_2d_rms_m": float(np.nanmax(rms2)) if len(rms2) else float("nan"),
        "max_2d_error_m": float(np.nanmax(max2)) if len(max2) else float("nan"),
        "pass_rms": bool(np.all(rms2 <= th["per_run_2d_rms_m"])) if len(rms2) else False,
        "pass_max_error": bool(np.all(max2 <= th["max_2d_error_m"])) if len(max2) else False,
    }
    # Aggregate thresholds
    checks = {
        "aggregate_2d_rms": out["aggregate_position_2d"]["aggregate_rms"] <= th["aggregate_2d_rms_m"],
        "aggregate_3d_rms": out["aggregate_position_3d"]["aggregate_rms"] <= th["aggregate_3d_rms_m"],
        "aggregate_velocity_rms": out["aggregate_velocity_3d"]["aggregate_rms"] <= th["aggregate_velocity_rms_m_s"],
        "aggregate_attitude_rms": out["aggregate_attitude"]["aggregate_rms"] <= th["aggregate_attitude_rms_rad"],
        "per_run_rms": out["per_run_checks"]["pass_rms"],
        "max_error": out["per_run_checks"]["pass_max_error"],
        "all_finite": out["per_run_checks"]["all_finite"],
        "drift_half_split": out["drift_half_split"]["pass"],
        "drift_slopes": out["drift_slopes"]["pass"],
    }
    out["checks"] = {k: bool(v) for k, v in checks.items()}
    out["pass"] = bool(all(checks.values()))
    return out


__all__ = [name for name in globals() if not name.startswith("_")]
