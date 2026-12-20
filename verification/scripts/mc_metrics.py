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
        for k, name in enumerate(("slope_n_m_s", "slope_e_m_s", "slope_d_m_s")):
            y = err["dp"][idx, k].double().numpy()
            out[name] = float(np.sum(tt * (y - y.mean())) / denom) if denom > 0 else float("nan")
    else:
        out["slope_n_m_s"] = float("nan")
        out["slope_e_m_s"] = float("nan")
        out["slope_d_m_s"] = float("nan")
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


def _ci_dict(dist: np.ndarray, point: float) -> Dict[str, Any]:
    return {
        "n": int(len(dist)),
        "mean": float(point),
        "ci95_low": float(np.percentile(dist, 2.5)),
        "ci95_high": float(np.percentile(dist, 97.5)),
    }


def no_drift_diagnostics(
    slopes_n: Sequence[float],
    slopes_e: Sequence[float],
    clusters: Sequence[Any],
    slopes_d: Optional[Sequence[float]] = None,
    *,
    bound_m_s: float = 0.002,
    seed_trial: int = pc.BOOTSTRAP_SEED,
    seed_cluster: int = pc.CLUSTER_BOOTSTRAP_SEED,
    n_boot: int = pc.BOOTSTRAP_RESAMPLES,
) -> Dict[str, Any]:
    """Original v0.5 slope-CI result and the active D039 equivalence result.

    Per-run OLS slopes (N/E axes) are aggregated with equal weight over the 50
    trials.  Trial-level bootstrap: 50 trial indices resampled with replacement
    (seed_trial).  Trajectory-clustered bootstrap: the 5 geometry clusters
    resampled with replacement (seed_cluster), each selected cluster keeping all
    of its trials.  The original v0.5 criterion is |mean| <= bound AND the
    trial-level 95% CI contains 0.  The proposed conservative equivalence
    criterion (D039 active: approved by critic+lead and activated with v0.6 on
    2026-12-21; Gate C accepted D049; original v0.5 criterion/result always reported) is
    |mean| <= bound AND BOTH the trial-level and cluster-level 95% CIs lie entirely within
    ±bound.  TOST one-sided bootstrap p-values are reported for both schemes.
    """
    n_in = len(slopes_n)
    if len(slopes_e) != n_in or len(clusters) != n_in:
        raise ValueError("slopes_n, slopes_e and clusters must have equal length")
    sn = np.asarray(slopes_n, dtype=float)
    se = np.asarray(slopes_e, dtype=float)
    cl = np.asarray(clusters)
    keep = np.isfinite(sn) & np.isfinite(se)
    sn, se, cl = sn[keep], se[keep], cl[keep]
    n = int(keep.sum())
    out: Dict[str, Any] = {
        "n": n,
        "input_n": int(n_in),
        "bound_m_s": float(bound_m_s),
        "trial_bootstrap": {"resamples": int(n_boot), "seed": int(seed_trial), "unit": "trial"},
        "cluster_bootstrap": {"resamples": int(n_boot), "seed": int(seed_cluster), "unit": "geometry cluster"},
        "note": (
            "D039 equivalence rule is active (approved by critic+lead and activated with v0.6 on "
            "2026-12-21; Gate C accepted D049); original v0.5 criterion/result is always reported. "
            "Result artifacts written before activation may contain earlier 'proposed/unless approved/not "
            "in force' note wording embedded in metadata; that wording is superseded by the D039 approval "
            "record (671960ef…), activation record and D049 final Gate C acceptance; no result values "
            "were changed."
        ),
    }
    if n < 1:
        out.update({"n_axis": {}, "e_axis": {}, "original_v05_pass": False, "proposed_equivalence_pass": False})
        return out
    # Shared trial-level and cluster-level resampling schemes (same for N/E and both filters).
    rng_t = np.random.default_rng(seed_trial)
    idx_t = rng_t.integers(0, n, size=(int(n_boot), n))
    unique = list(dict.fromkeys(cl.tolist()))
    groups = [np.where(cl == u)[0] for u in unique]
    rng_c = np.random.default_rng(seed_cluster)
    picks = rng_c.integers(0, len(unique), size=(int(n_boot), len(unique)))
    # Precompute the selected trial-index sets for each cluster-bootstrap replicate.
    cluster_rows = [np.concatenate([groups[i] for i in pick]) for pick in picks]

    def one_axis(v: np.ndarray) -> Dict[str, Any]:
        point = float(v.mean())
        dist_t = v[idx_t].mean(axis=1)
        dist_c = np.array([v[rows].mean() for rows in cluster_rows])
        ci_t = _ci_dict(dist_t, point)
        ci_c = _ci_dict(dist_c, point)
        original = {
            "mean": point,
            "ci_trial": ci_t,
            "ci_trial_contains_zero": bool(ci_t["ci95_low"] <= 0.0 <= ci_t["ci95_high"]),
            "magnitude_pass": bool(abs(point) <= bound_m_s),
        }
        original["pass"] = bool(original["magnitude_pass"] and original["ci_trial_contains_zero"])
        t_low = float((1.0 + np.sum(dist_t <= -bound_m_s)) / (int(n_boot) + 1))
        t_high = float((1.0 + np.sum(dist_t >= bound_m_s)) / (int(n_boot) + 1))
        c_low = float((1.0 + np.sum(dist_c <= -bound_m_s)) / (int(n_boot) + 1))
        c_high = float((1.0 + np.sum(dist_c >= bound_m_s)) / (int(n_boot) + 1))
        within_t = bool(ci_t["ci95_low"] > -bound_m_s and ci_t["ci95_high"] < bound_m_s)
        within_c = bool(ci_c["ci95_low"] > -bound_m_s and ci_c["ci95_high"] < bound_m_s)
        equiv = {
            "mean": point,
            "ci_trial": ci_t,
            "ci_cluster": ci_c,
            "trial_within_bounds": within_t,
            "cluster_within_bounds": within_c,
            "tost_p_low_trial": t_low,
            "tost_p_high_trial": t_high,
            "tost_p_low_cluster": c_low,
            "tost_p_high_cluster": c_high,
            "magnitude_pass": bool(abs(point) <= bound_m_s),
            # 95% CI containment = two one-sided tests at 0.025 each (stricter than TOST at 0.05).
            "tost_alpha_one_sided": 0.025,
        }
        equiv["pass"] = bool(equiv["magnitude_pass"] and within_t and within_c)
        return {"mean": point, "original_v05": original, "proposed_equivalence": equiv}

    out["n_axis"] = one_axis(sn)
    out["e_axis"] = one_axis(se)
    out["original_v05_pass"] = bool(
        out["n_axis"]["original_v05"]["pass"] and out["e_axis"]["original_v05"]["pass"]
    )
    out["proposed_equivalence_pass"] = bool(
        out["n_axis"]["proposed_equivalence"]["pass"] and out["e_axis"]["proposed_equivalence"]["pass"]
    )
    # D-axis is reported as a diagnostic only and is never part of the no-drift gate.
    if slopes_d is not None:
        if len(slopes_d) != n_in:
            raise ValueError("slopes_d must have the same length as slopes_n")
        sd = np.asarray(slopes_d, dtype=float)
        keep_d = keep & np.isfinite(sd)
        if not bool(np.all(keep_d == keep)):
            out["d_axis_diagnostic"] = {
                "note": "D-axis diagnostic only; not part of the no-drift gate; non-finite D slopes present",
                "n": int(keep_d.sum()),
            }
        else:
            vd = sd[keep]
            pt = float(vd.mean())
            dt = vd[idx_t].mean(axis=1)
            dc = np.array([vd[rows].mean() for rows in cluster_rows])
            cit = _ci_dict(dt, pt)
            cic = _ci_dict(dc, pt)
            out["d_axis_diagnostic"] = {
                "note": "D-axis diagnostic only; not part of the no-drift gate",
                "n": int(len(vd)),
                "mean": pt,
                "ci_trial": cit,
                "ci_cluster": cic,
                "original_ci_trial_contains_zero": bool(cit["ci95_low"] <= 0.0 <= cit["ci95_high"]),
                "magnitude_within_bound": bool(abs(pt) <= bound_m_s),
            }
    return out


def covariance_diagnostics(
    p_hist: np.ndarray,
    t_imu: Optional[np.ndarray] = None,
    start_s: float = pc.AIDED_SCORING_START_S,
    end_s: float = pc.AIDED_SCORING_END_S,
) -> Dict[str, Any]:
    """Positive-definiteness / minimum-eigenvalue report for a covariance history.

    ``p_hist`` is (T,N,N) for the scored run (conventional MBKF P_hist).  All
    finite epochs are checked; the scored-window minimum is also reported.  A
    covariance is positive definite iff it is finite and min eigenvalue > 0.
    """
    P = np.asarray(p_hist, dtype=float)
    if P.ndim != 3 or P.shape[1] != P.shape[2]:
        raise ValueError(f"p_hist must be (T,N,N); got {P.shape}")
    finite_epochs = np.isfinite(P).all(axis=(1, 2))
    Ps = 0.5 * (P + np.swapaxes(P, 1, 2))
    n = int(P.shape[0])

    def _min_eig(mask: np.ndarray) -> float:
        idx = np.where(mask & finite_epochs)[0]
        if idx.size == 0:
            return float("nan")
        return float(np.min(np.linalg.eigvalsh(Ps[idx])))

    min_all = _min_eig(np.ones(n, dtype=bool))
    min_scored = float("nan")
    scored_epochs = 0
    if t_imu is not None:
        t = np.asarray(t_imu, dtype=float)
        if len(t) == n:
            mask_scored = (t >= start_s) & (t < end_s)
            scored_epochs = int(mask_scored.sum())
            min_scored = _min_eig(mask_scored)
    positive = bool(bool(finite_epochs.all()) and math.isfinite(min_all) and min_all > 0.0)
    return {
        "n_epochs": n,
        "n_nonfinite_epochs": int((~finite_epochs).sum()),
        "all_finite": bool(finite_epochs.all()),
        "min_eigenvalue": min_all,
        "min_eigenvalue_scored": min_scored,
        "n_scored_epochs": scored_epochs,
        "positive_definite": positive,
        "scoring_window": [float(start_s), float(end_s)],
        "note": "conventional-MBKF covariance P_hist (15x15); positive definite iff finite and min eigenvalue > 0",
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
    rows: List[Dict[str, Any]], slopes_n: Sequence[float], slopes_e: Sequence[float],
    slopes_d: Optional[Sequence[float]] = None,
    *, no_drift_rule: str = "v0.5", require_covariance_pd: bool = True,
) -> Dict[str, Any]:
    """Evaluate Section 4.6 thresholds from per-run fully-aided metrics.

    ``no_drift_rule='v0.5'`` (default) applies the accepted pre-registered
    criterion.  ``'equivalence'`` applies the active D039 rule (approved/activated
    2026-12-21; Gate C accepted D049); the original v0.5 result is always reported alongside.
    """
    if no_drift_rule not in ("v0.5", "equivalence"):
        raise ValueError("no_drift_rule must be 'v0.5' or 'equivalence'")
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
    clusters = [r.get("geometry_seed", i) for i, r in enumerate(rows)]
    nd = no_drift_diagnostics(
        slopes_n, slopes_e, clusters, slopes_d=slopes_d, bound_m_s=float(th["drift_mean_slope_abs_m_s"]),
        seed_trial=pc.BOOTSTRAP_SEED, seed_cluster=pc.CLUSTER_BOOTSTRAP_SEED,
        n_boot=pc.BOOTSTRAP_RESAMPLES,
    )
    original_pass = bool(nd.get("original_v05_pass", False))
    equiv_pass = bool(nd.get("proposed_equivalence_pass", False))
    out["drift_slopes"] = {
        "rule": no_drift_rule,
        "mean_slope_n_m_s": float(nd.get("n_axis", {}).get("mean", float("nan"))),
        "mean_slope_e_m_s": float(nd.get("e_axis", {}).get("mean", float("nan"))),
        "ci_n": nd.get("n_axis", {}).get("original_v05", {}).get("ci_trial", {}),
        "ci_e": nd.get("e_axis", {}).get("original_v05", {}).get("ci_trial", {}),
        "threshold_abs": th["drift_mean_slope_abs_m_s"],
        "pass": bool(equiv_pass if no_drift_rule == "equivalence" else original_pass),
        "original_v05_pass": original_pass,
        "proposed_equivalence_pass": equiv_pass,
        "d_axis_diagnostic": nd.get("d_axis_diagnostic"),
        "no_drift_diagnostics": nd,
        "note": "the equivalence result is reported always; the gate uses it only if the D039 v0.6 amendment is approved and no_drift_rule='equivalence'",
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
    # Covariance positive-definiteness / min eigenvalue (protocol no-divergence criterion).
    if require_covariance_pd:
        cov_min = np.array([r.get("cov_min_eig", np.nan) for r in rows], dtype=float)
        cov_scored = np.array([r.get("cov_min_eig_scored", np.nan) for r in rows], dtype=float)
        cov_all = np.array([bool(r.get("cov_all_finite", False)) for r in rows], dtype=bool)
        cov_ok = bool(
            len(rows) > 0
            and np.isfinite(cov_min).all()
            and cov_all.all()
            and (cov_min > 0.0).all()
        )
        out["covariance_check"] = {
            "required": True,
            "filter": "conventional",
            "n_runs": int(len(rows)),
            "per_run_min_eigenvalue": [float(x) for x in cov_min],
            "min_eigenvalue": (
                float(np.nanmin(cov_min)) if np.isfinite(cov_min).any() else float("nan")
            ),
            "min_eigenvalue_scored": (
                float(np.nanmin(cov_scored)) if np.isfinite(cov_scored).any() else float("nan")
            ),
            "all_finite": bool(cov_all.all()) if len(cov_all) else False,
            "non_pd_runs": int((~np.isfinite(cov_min) | (cov_min <= 0.0)).sum()) if len(cov_min) else 0,
            "pass": cov_ok,
            "note": "conventional 15x15 covariance; PD iff finite and min eigenvalue > 0 over full run; scored min reported",
        }
    else:
        cov_ok = True
        out["covariance_check"] = {
            "required": False,
            "filter": "learned",
            "pass": True,
            "note": "learned filter has no covariance/NIS/NEES claim; conventional-only PD/min-eigenvalue check applies; learned diagnostic covariance not stored (track_covariance=False)",
        }
    # Aggregate thresholds
    checks = {
        "covariance_pd": cov_ok,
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

# ---------------------------------------------------------------------------
# Real-pilot gate helpers (Sections 5.3/5.4)
# ---------------------------------------------------------------------------
def real_aided_gate(row: Dict[str, Any]) -> Dict[str, Any]:
    """Per-sequence real-pilot fully-aided gate (D035/§5.3 thresholds)."""
    th = pc.REAL_AIDED_THRESHOLDS
    def f(key):
        v = row.get(key, float("nan"))
        try:
            return float(v)
        except Exception:
            return float("nan")
    half1, half2 = f("half1_2d_rms_m"), f("half2_2d_rms_m")
    checks = {
        "rms_2d_m": bool(f("rms_2d_m") <= th["per_sequence_2d_rms_m"]),
        "rms_3d_m": bool(f("rms_3d_m") <= th["per_sequence_3d_rms_m"]),
        "velocity_rms_m_s": bool(f("velocity_rms_m_s") <= th["per_sequence_velocity_rms_m_s"]),
        "attitude_rms_rad": bool(f("attitude_rms_rad") <= th["per_sequence_attitude_rms_rad"]),
        "max_2d_error_m": bool(f("max_2d_error_m") <= th["max_2d_error_m"]),
        "half_split": bool(math.isfinite(half1) and math.isfinite(half2) and
                           half2 <= th["drift_half_split_factor"] * half1 + th["drift_half_split_margin_m"]),
        "slope_n_m_s": bool(abs(f("slope_n_m_s")) <= th["drift_slope_abs_m_s"]),
        "slope_e_m_s": bool(abs(f("slope_e_m_s")) <= th["drift_slope_abs_m_s"]),
        "finite": bool(all(math.isfinite(f(k)) for k in (
            "rms_2d_m", "rms_3d_m", "velocity_rms_m_s", "attitude_rms_rad",
            "max_2d_error_m", "slope_n_m_s", "slope_e_m_s"))),
    }
    return {"checks": checks, "pass": bool(all(checks.values())), "thresholds": th}


def consistency_aggregate(rows: List[Dict[str, Any]], dim: int) -> Dict[str, Any]:
    """Aggregate per-run NIS/NEES summaries (conventional MBKF only)."""
    nis_n = sum(r.get("nis_stats", {}).get("n", 0) for r in rows)
    nees_n = sum(r.get("nees_stats", {}).get("n", 0) for r in rows)
    out: Dict[str, Any] = {"nis_n": int(nis_n), "nees_n": int(nees_n), "nees_dim": int(dim)}
    if nis_n:
        nis_sum = sum(r["nis_stats"].get("mean", float("nan")) * r["nis_stats"]["n"] for r in rows)
        above95 = sum(r["nis_stats"].get("fraction_above_0p95", 0.0) * r["nis_stats"]["n"] for r in rows)
        above999 = sum(r["nis_stats"].get("fraction_above_0p999", 0.0) * r["nis_stats"]["n"] for r in rows)
        out.update({
            "nis_mean": float(nis_sum / nis_n),
            "nis_fraction_above_0p95": float(above95 / nis_n),
            "nis_fraction_above_0p999": float(above999 / nis_n),
            "nis_mean_range": list(pc.NIS_MEAN_RANGE),
            "nis_pass_mean": bool(pc.NIS_MEAN_RANGE[0] <= nis_sum / nis_n <= pc.NIS_MEAN_RANGE[1]),
            "nis_pass_tail": bool(above999 / nis_n <= pc.TAIL_FRACTION_MAX),
        })
    if nees_n:
        nees_sum = sum(r["nees_stats"].get("mean", float("nan")) * r["nees_stats"]["n"] for r in rows)
        nees_above = sum(r["nees_stats"].get("fraction_above_0p999", 0.0) * r["nees_stats"]["n"] for r in rows)
        nees_within = sum(r["nees_stats"].get("fraction_within_0p95", 0.0) * r["nees_stats"]["n"] for r in rows)
        mean_nees = nees_sum / nees_n
        rng = pc.NEES_MEAN_RANGE_15 if dim == 15 else pc.NEES_MEAN_RANGE_9
        out.update({
            "nees_mean": float(mean_nees),
            "nees_fraction_above_0p999": float(nees_above / nees_n),
            "nees_fraction_within_0p95": float(nees_within / nees_n),
            "nees_mean_range": list(rng),
            "nees_pass_mean": bool(rng[0] <= mean_nees <= rng[1]),
            "nees_pass_tail": bool(nees_above / nees_n <= pc.TAIL_FRACTION_MAX),
        })
    return out

