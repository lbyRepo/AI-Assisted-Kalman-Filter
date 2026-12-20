#!/usr/bin/env python3
"""Gate M task-6 mechanism analysis (DIAGNOSTIC — NOT GATE V).

Reads only the diagnostic outputs created by scripts/nav_gate_m_run.py under
artifacts/logs/nav_gate_m/ and the frozen AI/Gate M reference records.  It
recomputes intervention metrics from the raw error arrays, then quantifies:
  * training adequacy / OOD;
  * learned vs true IMU bias (total + turn-on/GM/step components), residual
    norms/correlations and open-loop residual-drift predictions;
  * learned gain vs K_init and descriptive 15-state MBKF gain caveat;
  * outage decomposition (start state, held-correction effect, growth, posture);
  * attitude-growth mechanism and selection/objective evidence;
  * implementation/leakage/reproduction checks.

No simulation, retraining, tuning or primary rerun occurs here.  All output is
labelled DIAGNOSTIC — NOT GATE V.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dlkf.nav.frames import quat_to_dcm, so3_exp  # noqa: E402
import nav_gate_m_metrics as M  # noqa: E402
import nav_gate_m_policies as P  # noqa: E402

OUTDIR = ROOT / "artifacts" / "logs" / "nav_gate_m"
RAW = OUTDIR / "raw"
LABEL = "DIAGNOSTIC — NOT GATE V"
PRIMARY_PROTOCOLS = ("300_fully_aided", "300_outage", "120_outage")
PRIMARY_VARIANTS = ["learned_normal", "K_init", "freeze_gain", "zero_correction",
                    "zero_held_correction_at_outage", "zero_policy", "conventional"]
LEARNED_VARIANTS = ["learned_normal", "K_init", "freeze_gain", "zero_correction",
                    "zero_held_correction_at_outage", "zero_policy"]
VARIANT_ORDER = PRIMARY_VARIANTS
PROTOCOL_VARIANTS = {
    "300_fully_aided": ["learned_normal", "K_init", "freeze_gain", "zero_correction", "zero_policy", "conventional"],
    "300_outage": list(PRIMARY_VARIANTS),
    "120_outage": list(PRIMARY_VARIANTS),
}
PAIRS_PRIMARY = [(9601, 9701), (9602, 9702), (9603, 9703), (9604, 9704), (9605, 9705), (9606, 9706)]
PAIRS_SECONDARY = [(9004, 9304), (9005, 9305), (9006, 9306), (9007, 9307), (9008, 9308)]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def describe(values: Sequence[float]) -> Dict[str, Any]:
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None,
                "q25": None, "q75": None, "spread": None, "iqr": None}
    a = np.asarray(v, dtype=float)
    q25, q75 = np.percentile(a, [25, 75])
    return {
        "n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()), "max": float(a.max()),
        "q25": float(q25), "q75": float(q75),
        "spread": float(a.max() - a.min()), "iqr": float(q75 - q25),
    }


def paired_stats(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    return {"metric": "first_minus_second", "differences": diffs, **describe(diffs)}


def paired_diff_dict(by_variant: Dict[str, List[float]], first: str, second: str) -> Dict[str, Any]:
    if first not in by_variant or second not in by_variant:
        return {}
    return paired_stats(by_variant[first], by_variant[second])


# ---------------------------------------------------------------------------
# Loading and metric extraction
# ---------------------------------------------------------------------------
def flatten_metrics(protocol: str, ms: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if protocol == "300_outage":
        o = ms["outage_120_180"]; pre = ms["pre_60_120"]; post = ms["post_180_300"]
        st = ms["at_120s"]; en = ms["at_outage_end"]
        out.update({
            "outage_2d_rms_m": float(o["rms_2d_m"]),
            "outage_3d_rms_m": float(o["rms_3d_m"]),
            "outage_velocity_rms_m_s": float(o["velocity_rms_m_s"]),
            "outage_attitude_rms_rad": float(o["attitude_rms_rad"]),
            "pre_aided_2d_rms_m": float(pre["rms_2d_m"]),
            "pre_aided_attitude_rms_rad": float(pre["attitude_rms_rad"]),
            "post_aided_2d_rms_m": float(post["rms_2d_m"]),
            "post_aided_attitude_rms_rad": float(post["attitude_rms_rad"]),
            "start_2d_error_m": float(st["pos2d_error_m"]),
            "start_attitude_error_rad": float(st["attitude_error_rad"]),
            "start_velocity_error_m_s": float(st["velocity_error_m_s"]),
            "end_2d_error_m": float(en["pos2d_error_m"]),
            "end_attitude_error_rad": float(en["attitude_error_rad"]),
            "end_velocity_error_m_s": float(en["velocity_error_m_s"]),
            "max_2d_error_m": float(o["max_2d_error_m"]),
            "final_2d_error_m": float(o["final_2d_error_m"]),
        })
    elif protocol == "300_fully_aided":
        a = ms["aided_60_300"]; e = ms["early_0_60"]; h1 = ms["half1_60_180"]; h2 = ms["half2_180_300"]
        out.update({
            "aided_2d_rms_m": float(a["rms_2d_m"]),
            "aided_3d_rms_m": float(a["rms_3d_m"]),
            "aided_velocity_rms_m_s": float(a["velocity_rms_m_s"]),
            "aided_attitude_rms_rad": float(a["attitude_rms_rad"]),
            "early_2d_rms_m": float(e["rms_2d_m"]),
            "early_attitude_rms_rad": float(e["attitude_rms_rad"]),
            "half1_2d_rms_m": float(h1["rms_2d_m"]),
            "half1_attitude_rms_rad": float(h1["attitude_rms_rad"]),
            "half2_2d_rms_m": float(h2["rms_2d_m"]),
            "half2_attitude_rms_rad": float(h2["attitude_rms_rad"]),
        })
    elif protocol == "120_outage":
        o = ms["outage_60_90"]; pre = ms["pre_0_60"]; post = ms["post_90_120"]; allm = ms["all_0_120"]
        out.update({
            "outage_2d_rms_m": float(o["rms_2d_m"]),
            "outage_3d_rms_m": float(o["rms_3d_m"]),
            "outage_velocity_rms_m_s": float(o["velocity_rms_m_s"]),
            "outage_attitude_rms_rad": float(o["attitude_rms_rad"]),
            "pre_2d_rms_m": float(pre["rms_2d_m"]),
            "pre_attitude_rms_rad": float(pre["attitude_rms_rad"]),
            "post_2d_rms_m": float(post["rms_2d_m"]),
            "post_attitude_rms_rad": float(post["attitude_rms_rad"]),
            "all_2d_rms_m": float(allm["rms_2d_m"]),
            "all_attitude_rms_rad": float(allm["attitude_rms_rad"]),
        })
    else:
        raise ValueError(protocol)
    return out


def discover(seed_set: str = "primary") -> Dict[str, Dict[str, Any]]:
    """Load raw runs and recompute all per-seed/aggregate metrics from raw errors."""
    runs: Dict[str, Dict[str, Any]] = {}
    checks = []
    for protocol in PRIMARY_PROTOCOLS:
        for variant in PROTOCOL_VARIANTS[protocol]:
            stem = f"{seed_set}__{protocol}__{variant}"
            jp = RAW / f"{stem}.json"; zp = RAW / f"{stem}.npz"
            if not (jp.exists() and zp.exists()):
                continue
            meta = load_json(jp)
            z = np.load(zp, allow_pickle=False)
            t = torch.as_tensor(z["t_imu"], dtype=torch.float64)
            dp = torch.as_tensor(z["dp"], dtype=torch.float64)
            dv = torch.as_tensor(z["dv"], dtype=torch.float64)
            dpsi = torch.as_tensor(z["dpsi"], dtype=torch.float64)
            B = int(dp.shape[0])
            per_seed = [M.protocol_metrics(dp[b], dv[b], dpsi[b], t, protocol) for b in range(B)]
            aggregate = M.protocol_metrics(dp.reshape(-1, 3), dv.reshape(-1, 3), dpsi.reshape(-1, 3),
                                           t.repeat(B), protocol)
            # Cross-check against the metrics saved by the runner.
            max_diff = 0.0
            for b in range(B):
                flat_saved = flatten_metrics(protocol, meta["metrics"]["per_seed"][b])
                flat_new = flatten_metrics(protocol, per_seed[b])
                for k in flat_saved:
                    max_diff = max(max_diff, abs(flat_saved[k] - flat_new[k]))
            checks.append({"protocol": protocol, "variant": variant, "max_absolute_metric_diff": max_diff})
            runs.setdefault(protocol, {})[variant] = {
                "meta": meta, "raw": z, "t": t, "dp": dp, "dv": dv, "dpsi": dpsi,
                "per_seed": per_seed, "aggregate": aggregate,
                "flat_per_seed": [flatten_metrics(protocol, ps) for ps in per_seed],
                "flat_aggregate": flatten_metrics(protocol, aggregate),
            }
    return {"runs": runs, "recompute_checks": checks}


def intervention_summary(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for protocol in PRIMARY_PROTOCOLS:
        if protocol not in runs:
            continue
        variants = [v for v in PROTOCOL_VARIANTS[protocol] if v in runs[protocol]]
        metric_names = list(runs[protocol][variants[0]]["flat_per_seed"][0].keys())
        by_metric: Dict[str, Any] = {}
        for metric in metric_names:
            by_variant: Dict[str, Any] = {}
            for v in variants:
                vals = [d[metric] for d in runs[protocol][v]["flat_per_seed"]]
                by_variant[v] = {
                    "per_seed": vals,
                    "stats": describe(vals),
                    "aggregate": float(runs[protocol][v]["flat_aggregate"][metric]),
                }
            paired: Dict[str, Any] = {}
            for v in variants:
                if v == "learned_normal":
                    continue
                paired[f"{v}_minus_learned_normal"] = paired_diff_dict(
                    {k: [d[metric] for d in runs[protocol][k]["flat_per_seed"]] for k in variants}, v, "learned_normal"
                )
            if "conventional" in variants:
                for v in variants:
                    if v != "conventional":
                        paired[f"{v}_minus_conventional"] = paired_diff_dict(
                            {k: [d[metric] for d in runs[protocol][k]["flat_per_seed"]] for k in variants},
                            v, "conventional"
                        )
            if "zero_held_correction_at_outage" in variants:
                paired["learned_normal_minus_zero_held_correction_at_outage"] = paired_diff_dict(
                    {k: [d[metric] for d in runs[protocol][k]["flat_per_seed"]] for k in variants},
                    "learned_normal", "zero_held_correction_at_outage",
                )
                paired["zero_held_minus_zero_correction"] = paired_diff_dict(
                    {k: [d[metric] for d in runs[protocol][k]["flat_per_seed"]] for k in variants},
                    "zero_held_correction_at_outage", "zero_correction",
                )
            by_metric[metric] = {"by_variant": by_variant, "paired_differences": paired}
        out[protocol] = by_metric
    return out


# ---------------------------------------------------------------------------
# True IMU bias / residual analysis
# ---------------------------------------------------------------------------
def _outage_of(protocol: str):
    if protocol == "300_outage":
        return (120.0, 180.0)
    if protocol == "120_outage":
        return (60.0, 90.0)
    return None


def effective_correction(raw, t_np: np.ndarray, protocol: str, variant: str) -> np.ndarray:
    """Effective body-frame correction/estimate at every IMU state epoch.

    Learned: the policy correction output applies to intervals after the update
    (so state epoch i+1 onward); between calls it is held.  For the
    zero_held_correction_at_outage variant the known outage interval is zeroed
    for propagation endpoints in (lo, hi], matching the hook exactly.
    Conventional: the 15-state bias estimate time series is used.
    """
    t = np.asarray(t_np, dtype=float)
    B, T = int(raw["dp"].shape[0]), len(t)
    if variant == "conventional":
        a = np.asarray(raw["b_a"], dtype=float)  # (B,T,3)
        g = np.asarray(raw["b_g"], dtype=float)
        return np.concatenate([a, g], axis=-1)
    calls = np.asarray(raw["call_times"], dtype=float)
    c_used = np.asarray(raw["c_used"], dtype=float)  # (C,B,6)
    c_eff = np.zeros((B, T, 6), dtype=float)
    for k, ct in enumerate(calls):
        i = int(np.argmin(np.abs(t - ct)))
        if i + 1 < T:
            c_eff[:, i + 1:, :] = c_used[k][:, None, :]
    outage = _outage_of(protocol)
    if outage is not None and variant == "zero_held_correction_at_outage":
        lo, hi = outage
        m = (t > lo) & (t <= hi)
        c_eff[:, m, :] = 0.0
    return c_eff


def load_dataset(protocol: str) -> Dict[str, np.ndarray]:
    z = np.load(OUTDIR / f"datasets__{protocol}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def _bias_stats_one(b_true: np.ndarray, c_hat: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    """b_true, c_hat: (B,T,3); mask (T,).  Body-frame true/estimate residual e=b_true-c_hat."""
    res = np.asarray(b_true, dtype=float)[:, mask, :]
    cor = np.asarray(c_hat, dtype=float)[:, mask, :]
    err = res - cor
    per_seed = []
    corrs = []
    for b in range(res.shape[0]):
        true_norm = float(np.sqrt(np.mean(np.sum(res[b] ** 2, axis=-1))))
        cor_norm = float(np.sqrt(np.mean(np.sum(cor[b] ** 2, axis=-1))))
        err_norm = float(np.sqrt(np.mean(np.sum(err[b] ** 2, axis=-1))))
        per_axis_true = [float(np.sqrt(np.mean(res[b, :, ax] ** 2))) for ax in range(3)]
        per_axis_cor = [float(np.sqrt(np.mean(cor[b, :, ax] ** 2))) for ax in range(3)]
        per_axis_err = [float(np.sqrt(np.mean(err[b, :, ax] ** 2))) for ax in range(3)]
        seed_corrs = []
        for ax in range(3):
            x = cor[b, :, ax]; y = res[b, :, ax]
            if np.std(x) > 1e-18 and np.std(y) > 1e-18:
                seed_corrs.append(float(np.corrcoef(x, y)[0, 1]))
        corrs.extend(seed_corrs)
        per_seed.append({
            "true_norm_rms": true_norm, "correction_norm_rms": cor_norm,
            "residual_norm_rms": err_norm,
            "residual_to_true_ratio": err_norm / true_norm if true_norm > 0 else None,
            "per_axis_true_rms": per_axis_true, "per_axis_correction_rms": per_axis_cor,
            "per_axis_residual_rms": per_axis_err, "correlations": seed_corrs,
        })
    def mean_key(k):
        return float(np.mean([s[k] for s in per_seed]))
    def mean_axis(k):
        return [float(np.mean([s[k][ax] for s in per_seed])) for ax in range(3)]
    corr_note = None
    if not corrs:
        corr_note = "undefined: correction/estimate is constant over this window (std ~ 0); temporal correlation cannot be computed"
    return {
        "per_seed": per_seed,
        "correlation_note": corr_note,
        "true_norm_rms_mean": mean_key("true_norm_rms"),
        "correction_norm_rms_mean": mean_key("correction_norm_rms"),
        "residual_norm_rms_mean": mean_key("residual_norm_rms"),
        "residual_to_true_ratio_mean": mean_key("residual_to_true_ratio") if all(s["residual_to_true_ratio"] is not None for s in per_seed) else None,
        "per_axis_true_rms_mean": mean_axis("per_axis_true_rms"),
        "per_axis_correction_rms_mean": mean_axis("per_axis_correction_rms"),
        "per_axis_residual_rms_mean": mean_axis("per_axis_residual_rms"),
        "correlation_mean": float(np.mean(corrs)) if corrs else None,
        "correlation_min": float(np.min(corrs)) if corrs else None,
        "correlation_max": float(np.max(corrs)) if corrs else None,
        "correlation_pairs": int(len(corrs)),
    }


def true_bias_analysis(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"definition": "e = true total bias - applied correction/estimate, body FRD; true total bias = const + GM + on/off step (white noise excluded); learned correction is a control signal, not an explicit bias state; conventional estimate is the 15-state bias state.",
                          "protocols": {}}
    windows_by_protocol = {
        "300_outage": {"pre_60_120": (60.0, 120.0), "outage_120_180": (120.0, 180.0), "post_180_300": (180.0, 300.0)},
        "300_fully_aided": {"aided_60_300": (60.0, 300.0), "w1_60_120": (60.0, 120.0), "w2_120_240": (120.0, 240.0), "w3_240_300": (240.0, 300.0)},
    }
    for protocol in ("300_outage", "300_fully_aided"):
        ds = load_dataset(protocol)
        t = ds["t_imu"]
        out["protocols"][protocol] = {}
        for variant in PROTOCOL_VARIANTS[protocol]:
            if variant not in runs.get(protocol, {}):
                continue
            raw = runs[protocol][variant]["raw"]
            c_eff = effective_correction(raw, t, protocol, variant)
            c_a = c_eff[:, :, :3]; c_g = c_eff[:, :, 3:]
            vout = {"windows": {}}
            for wname, (a, b) in windows_by_protocol[protocol].items():
                mask = (t >= a) & (t < b)
                acc = _bias_stats_one(ds["bias_a_total"], c_a, mask)
                gyr = _bias_stats_one(ds["bias_g_total"], c_g, mask)
                comp = {}
                for cname, key in (("const", "const"), ("gm", "gm"), ("step", "step")):
                    comp[cname] = {
                        "accel_true_norm_rms_mean": float(np.mean([np.sqrt(np.mean(np.sum(ds[f"bias_a_{key}"][b, mask, :] ** 2, axis=-1))) for b in range(ds["bias_a_total"].shape[0])])),
                        "gyro_true_norm_rms_mean": float(np.mean([np.sqrt(np.mean(np.sum(ds[f"bias_g_{key}"][b, mask, :] ** 2, axis=-1))) for b in range(ds["bias_g_total"].shape[0])])),
                    }
                vout["windows"][wname] = {"accel": acc, "gyro": gyr, "true_components": comp}
            out["protocols"][protocol][variant] = vout
    return out


# ---------------------------------------------------------------------------
# Gain analysis
# ---------------------------------------------------------------------------
def _block_norms(K: np.ndarray) -> Dict[str, float]:
    """K: (...,9,6) learned or (...,15,6) conventional; descriptive block RMS norms."""
    K = np.asarray(K, dtype=float)
    if K.shape[-2] == 9:
        blocks = {"pos_pos": K[..., 0:3, 0:3], "pos_vel": K[..., 0:3, 3:6],
                  "vel_pos": K[..., 3:6, 0:3], "vel_vel": K[..., 3:6, 3:6],
                  "att_pos": K[..., 6:9, 0:3], "att_vel": K[..., 6:9, 3:6]}
    else:
        blocks = {"pos_pos": K[..., 0:3, 0:3], "pos_vel": K[..., 0:3, 3:6],
                  "vel_pos": K[..., 3:6, 0:3], "vel_vel": K[..., 3:6, 3:6],
                  "att_pos": K[..., 6:9, 0:3], "att_vel": K[..., 6:9, 3:6],
                  "bias_pos": K[..., 9:15, 0:3], "bias_vel": K[..., 9:15, 3:6]}
    out = {k: float(np.sqrt(np.mean(v ** 2))) for k, v in blocks.items()}
    out["all_entries_rms"] = float(np.sqrt(np.mean(K ** 2)))
    if K.shape[-2] == 9:
        out["pos_diag_mean"] = float(np.mean([K[..., i, i] for i in range(3)]))
        out["vel_diag_mean"] = float(np.mean([K[..., i + 3, i + 3] for i in range(3)]))
    elif K.shape[-2] == 15:
        out["pva_pos_diag_mean"] = float(np.mean([K[..., i, i] for i in range(3)]))
        out["pva_vel_diag_mean"] = float(np.mean([K[..., i + 3, i + 3] for i in range(3)]))
        out["bias_diag_mean"] = float(np.mean([K[..., i + 9, i] for i in range(6)]))
    return out


def gain_analysis(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "caveat": "Learned gain is 9x6; conventional MBKF gain is 15x6 with bias cross-couplings. No 15->9 mapping or 9x6 MBKF gain is fabricated; the conventional gain is reported descriptively only and is NOT injected into the 9-state shell.",
        "K_init": None, "protocols": {},
    }
    # K_init from any run's recorded matrix
    for protocol in ("300_outage", "300_fully_aided"):
        for variant, run in runs.get(protocol, {}).items():
            if "k_init_matrix" in run["meta"]:
                K_init = np.asarray(run["meta"]["k_init_matrix"], dtype=float)
                out["K_init"] = {"matrix": K_init.tolist(), **_block_norms(K_init)}
                break
        if out["K_init"] is not None:
            break
    for protocol in ("300_outage", "300_fully_aided"):
        if protocol not in runs:
            continue
        pout: Dict[str, Any] = {}
        for variant in PROTOCOL_VARIANTS[protocol]:
            if variant not in runs[protocol]:
                continue
            raw = runs[protocol][variant]["raw"]
            meta = runs[protocol][variant]["meta"]
            if variant == "conventional":
                gain = np.asarray(raw["gain_used"], dtype=float)  # (B,Tg,15,6)
                active = np.asarray(raw["active"], dtype=bool)  # (B,Tg)
                per_seed = []
                for b in range(gain.shape[0]):
                    gb = gain[b][active[b]]
                    if gb.size == 0:
                        continue
                    mean_blocks = _block_norms(gb.mean(axis=0))
                    per_seed.append(mean_blocks)
                # mean and spread of per-seed block means
                keys = list(per_seed[0].keys())
                pout[variant] = {
                    "gain_shape": "15x6 (conventional; descriptive only; no 9x6 mapping)",
                    "per_seed_block_norms": per_seed,
                    "block_means": {k: float(np.mean([s[k] for s in per_seed])) for k in keys},
                }
                continue
            K = np.asarray(raw["K_used"], dtype=float)  # (C,B,9,6)
            C, B = K.shape[0], K.shape[1]
            per_seed_mean = [_block_norms(K[:, b, :, :].mean(axis=0)) for b in range(B)]
            # time variation of block norms and key diagonals
            per_seed_var = []
            for b in range(B):
                diag_pos = np.array([K[:, b, i, i] for i in range(3)]).reshape(3, C)
                diag_vel = np.array([K[:, b, i + 3, i + 3] for i in range(3)]).reshape(3, C)
                block_series = {
                    "pos_pos_rms": np.sqrt(np.mean(K[:, b, 0:3, 0:3] ** 2, axis=(1, 2))),
                    "vel_vel_rms": np.sqrt(np.mean(K[:, b, 3:6, 3:6] ** 2, axis=(1, 2))),
                    "att_pos_rms": np.sqrt(np.mean(K[:, b, 6:9, 0:3] ** 2, axis=(1, 2))),
                    "att_vel_rms": np.sqrt(np.mean(K[:, b, 6:9, 3:6] ** 2, axis=(1, 2))),
                }
                per_seed_var.append({
                    "pos_diag_std_over_calls": float(np.mean(np.std(diag_pos, axis=1))),
                    "vel_diag_std_over_calls": float(np.mean(np.std(diag_vel, axis=1))),
                    **{f"{k}_std_over_calls": float(np.std(v)) for k, v in block_series.items()},
                    **{f"{k}_range_over_calls": float(np.max(v) - np.min(v)) for k, v in block_series.items()},
                })
            keys = list(per_seed_mean[0].keys())
            pout[variant] = {
                "gain_shape": "9x6",
                "per_seed_mean_block_norms": per_seed_mean,
                "block_means": {k: float(np.mean([s[k] for s in per_seed_mean])) for k in keys},
                "per_seed_time_variation": per_seed_var,
                "time_variation_mean": {k: float(np.mean([s[k] for s in per_seed_var])) for k in per_seed_var[0].keys()},
            }
            c_used = np.asarray(raw["c_used"], dtype=float)  # (C,B,6)
            pout[variant]["correction_output_stats"] = {
                "mean_abs_per_axis": np.mean(np.abs(c_used), axis=(0, 1)).tolist(),
                "mean_over_seeds_calls_std_per_axis": np.mean(np.std(c_used, axis=0), axis=0).tolist(),
                "overall_mean_abs": float(np.mean(np.abs(c_used))),
                "overall_std_over_calls": float(np.mean(np.std(c_used, axis=0))),
                "note": "Policy correction actually used (learned wrappers). A small std over calls relative to mean indicates an effectively static correction over aided updates.",
            }
            if out["K_init"] is not None and variant == "learned_normal":
                Kdev = K - np.asarray(out["K_init"]["matrix"], dtype=float)[None, None, :, :]
                pout[variant]["deviation_from_K_init"] = {
                    "rms_all_entries": float(np.sqrt(np.mean(Kdev ** 2))),
                    "max_abs_entry": float(np.max(np.abs(Kdev))),
                    "block_rms": {k: float(np.sqrt(np.mean(v ** 2))) for k, v in {
                        "pos_pos": Kdev[..., 0:3, 0:3], "pos_vel": Kdev[..., 0:3, 3:6],
                        "vel_pos": Kdev[..., 3:6, 0:3], "vel_vel": Kdev[..., 3:6, 3:6],
                        "att_pos": Kdev[..., 6:9, 0:3], "att_vel": Kdev[..., 6:9, 3:6],
                    }.items()},
                }
        out["protocols"][protocol] = pout
    return out


# ---------------------------------------------------------------------------
# Residual-drift integration (attitude / velocity / position)
# ---------------------------------------------------------------------------
def _cumtrapz_time(y: np.ndarray, tt: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal integral along time axis 1 for y shaped (B,T,...)."""
    y = np.asarray(y, dtype=float); tt = np.asarray(tt, dtype=float)
    out = np.zeros_like(y)
    if y.shape[1] <= 1:
        return out
    sh = [1] * y.ndim; sh[1] = len(tt) - 1
    out[:, 1:] = np.cumsum(0.5 * (y[:, 1:] + y[:, :-1]) * np.diff(tt).reshape(sh), axis=1)
    return out


def drift_prediction_analysis(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "method": "Open-loop integration of residual e=true bias-correction/estimate with observed initial errors at each window start: dpsi_pred=dpsi0+integral(-C_hat e_g), dv_pred=dv0+integral(cross(dpsi_pred,f_hat_n)-C_hat e_a), dp_pred=dp0+integral(dv_pred). C_hat reconstructed from truth_q and observed dpsi; f_hat_n=C_hat(imu_a-c_eff_a). Measurement updates are not modelled; outage windows are update-free, while fully-aided windows are explicitly open-loop approximations. Integrals use the observed initial errors so the comparison tests whether residual dynamics explain the subsequent drift.",
        "protocols": {},
    }
    windows_by_protocol = {
        "300_outage": {"outage_120_180": (120.0, 180.0)},
        "300_fully_aided": {"w1_60_120": (60.0, 120.0), "w2_120_240": (120.0, 240.0),
                            "w3_240_300": (240.0, 300.0), "aided_60_300": (60.0, 300.0)},
    }
    for protocol in ("300_outage", "300_fully_aided"):
        if protocol not in runs:
            continue
        ds = load_dataset(protocol)
        t = ds["t_imu"]; t_t = torch.as_tensor(t, dtype=torch.float64)
        imu_a = torch.as_tensor(ds["imu_raw"][:, :, :3], dtype=torch.float64)
        b_a_true = ds["bias_a_total"]; b_g_true = ds["bias_g_total"]
        q_true = torch.as_tensor(ds["truth_q_imu"], dtype=torch.float64)
        R_true = quat_to_dcm(q_true)
        pout: Dict[str, Any] = {}
        for variant in PROTOCOL_VARIANTS[protocol]:
            if variant not in runs[protocol]:
                continue
            run = runs[protocol][variant]
            raw = run["raw"]; dpsi = run["dpsi"].numpy(); dp = run["dp"].numpy(); dv = run["dv"].numpy()
            c_eff = effective_correction(raw, t, protocol, variant)
            c_a = c_eff[:, :, :3]; c_g = c_eff[:, :, 3:]
            with torch.no_grad():
                C_est = so3_exp(-run["dpsi"]) @ R_true
                e_a = torch.as_tensor(b_a_true - c_a, dtype=torch.float64)
                e_g = torch.as_tensor(b_g_true - c_g, dtype=torch.float64)
                e_g_n = torch.einsum("btij,btj->bti", C_est, e_g).numpy()
                e_a_n = torch.einsum("btij,btj->bti", C_est, e_a).numpy()
                f_n = torch.einsum("btij,btj->bti", C_est, imu_a - torch.as_tensor(c_a, dtype=torch.float64)).numpy()
            vout = {}
            for wname, (a, b) in windows_by_protocol[protocol].items():
                idx = np.where((t >= a) & (t < b))[0]
                if len(idx) < 2:
                    continue
                i0, i1 = int(idx[0]), int(idx[-1])
                tw = t[i0:i1 + 1]
                att_pred = np.zeros_like(dpsi[:, i0:i1 + 1, :])
                v_pred = np.zeros_like(dv[:, i0:i1 + 1, :])
                p_pred = np.zeros_like(dp[:, i0:i1 + 1, :])
                for bb in range(dpsi.shape[0]):
                    dpsi0 = dpsi[bb, i0]
                    pa = np.zeros((len(tw), 3)); pa[0] = dpsi0
                    pa += _cumtrapz_time(-e_g_n[bb, i0:i1 + 1][None, :, :], tw)[0]
                    datt = pa
                    acc = np.cross(datt, f_n[bb, i0:i1 + 1]) - e_a_n[bb, i0:i1 + 1]
                    pv = np.zeros((len(tw), 3)); pv[0] = dv[bb, i0]
                    pv += _cumtrapz_time(acc[None, :, :], tw)[0]
                    pp = np.zeros((len(tw), 3)); pp[0] = dp[bb, i0]
                    pp += _cumtrapz_time(pv[None, :, :], tw)[0]
                    att_pred[bb, :, :] = datt; v_pred[bb, :, :] = pv; p_pred[bb, :, :] = pp
                obs_att = dpsi[:, i0:i1 + 1, :]; obs_v = dv[:, i0:i1 + 1, :]; obs_p = dp[:, i0:i1 + 1, :]
                def metrics(obs, pred):
                    obs_c = obs - obs[:, :1, :]
                    pred_c = pred - pred[:, :1, :]
                    def rms(a):
                        return float(np.sqrt(np.mean(np.sum(a ** 2, axis=-1))))
                    def corr(a, p):
                        if np.std(a) < 1e-18 or np.std(p) < 1e-18:
                            return None
                        return float(np.corrcoef(a.ravel(), p.ravel())[0, 1])
                    per_seed = []
                    for bb in range(obs.shape[0]):
                        per_seed.append({
                            "observed_change_rms": rms(obs_c[bb]),
                            "predicted_change_rms": rms(pred_c[bb]),
                            "prediction_minus_observed_change_rms": rms(pred[bb] - obs[bb]),
                            "end_observed_change": obs_c[bb, -1].tolist(),
                            "end_predicted_change": pred_c[bb, -1].tolist(),
                            "correlation_all_components": corr(obs[bb], pred[bb]),
                        })
                    return {
                        "per_seed": per_seed,
                        "observed_change_rms_mean": float(np.mean([x["observed_change_rms"] for x in per_seed])),
                        "predicted_change_rms_mean": float(np.mean([x["predicted_change_rms"] for x in per_seed])),
                        "prediction_minus_observed_change_rms_mean": float(np.mean([x["prediction_minus_observed_change_rms"] for x in per_seed])),
                        "correlation_mean": float(np.mean([x["correlation_all_components"] for x in per_seed if x["correlation_all_components"] is not None])) if any(x["correlation_all_components"] is not None for x in per_seed) else None,
                    }
                vout[wname] = {
                    "window_s": [a, b],
                    "attitude": metrics(obs_att, att_pred),
                    "velocity": metrics(obs_v, v_pred),
                    "position": metrics(obs_p, p_pred),
                }
            pout[variant] = vout
        out["protocols"][protocol] = pout
    return out


# ---------------------------------------------------------------------------
# Training adequacy / OOD and attitude growth
# ---------------------------------------------------------------------------
def training_adequacy(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    cfg = json.loads((ROOT / "artifacts/logs/ai/pilot_30d/summary.json").read_text())
    import yaml
    ai_yaml = yaml.safe_load((ROOT / "configs/ai_pilot_30d.yaml").read_text())
    burnin = load_json(ROOT / "artifacts/logs/ai/pilot_30d/burnin_validation.json")
    best120 = load_json(ROOT / "artifacts/logs/ai/pilot_30d/best_validation_120s.json")
    init120 = load_json(ROOT / "artifacts/logs/ai/pilot_30d/initial_validation_120s.json")
    vhist = [json.loads(l) for l in (ROOT / "artifacts/logs/ai/pilot_30d/validation.jsonl").read_text().splitlines() if l.strip()]
    minima = {}
    for name, fn in {
        "total_unweighted": lambda r: r["loss_components"]["total_unweighted"],
        "position": lambda r: r["loss_components"]["position"],
        "velocity": lambda r: r["loss_components"]["velocity"],
        "attitude": lambda r: r["loss_components"]["attitude"],
        "aided_2d": lambda r: r["metrics"]["aided"]["pos2d_rms_m"],
        "aided_att": lambda r: r["metrics"]["aided"]["att_geodesic_rms_rad"],
        "outage_2d": lambda r: r["metrics"]["outage"]["pos2d_rms_m"],
        "outage_att": lambda r: r["metrics"]["outage"]["att_geodesic_rms_rad"],
    }.items():
        row = min(vhist, key=fn)
        minima[name] = {"epoch": int(row["epoch"]), "value": float(fn(row))}

    def vals(protocol, variant, metric):
        if protocol not in runs or variant not in runs[protocol]:
            return None
        return [d[metric] for d in runs[protocol][variant]["flat_per_seed"]]

    l300 = vals("300_outage", "learned_normal", "outage_2d_rms_m")
    l120 = vals("120_outage", "learned_normal", "outage_2d_rms_m")
    k300 = vals("300_outage", "K_init", "outage_2d_rms_m")
    k120 = vals("120_outage", "K_init", "outage_2d_rms_m")
    c300 = vals("300_outage", "conventional", "outage_2d_rms_m")
    c120 = vals("120_outage", "conventional", "outage_2d_rms_m")
    lfa = vals("300_fully_aided", "learned_normal", "aided_2d_rms_m")
    kfa = vals("300_fully_aided", "K_init", "aided_2d_rms_m")
    cfa = vals("300_fully_aided", "conventional", "aided_2d_rms_m")
    return {
        "training_facts": {
            "source": "artifacts/logs/ai/pilot_30d/summary.json + configs/ai_pilot_30d.yaml (frozen D040 pilot)",
            "training_windows": int(ai_yaml["data"]["training"]["num_samples"]),
            "window_length_s": float(ai_yaml["data"]["length_s"]),
            "start_mode": ai_yaml["data"]["training"]["start_mode"],
            "start0_fraction": float(ai_yaml["data"]["training"]["start0_fraction"]),
            "simulated_hours_per_epoch": float(ai_yaml["data"]["training"]["num_samples"]) * float(ai_yaml["data"]["length_s"]) / 3600.0,
            "epochs_completed": int(cfg["epochs_completed"]),
            "global_steps": int(cfg["global_steps"]),
            "batch_size": int(cfg["batch_size"]),
            "total_training_sim_hours": float(cfg["dataset_simulated_hours"]),
            "paper_reference_scale": cfg["paper_reference_scale"],
            "paper_scale": bool(cfg["paper_scale"]),
            "outage_augmentation_enabled_from_epoch": int(ai_yaml["training"]["outages"]["enabled_from_epoch"]),
            "outage_duration_range_s": ai_yaml["training"]["outages"]["duration_range_s"],
            "outage_update_stride_s_range": ai_yaml["training"]["updates"].get("update_stride_s_range") if isinstance(ai_yaml["training"].get("updates"), dict) else ai_yaml["training"].get("update_stride_s_range"),
            "validation_length_s": float(ai_yaml["data"]["validation"]["length_s"]),
            "validation_outage_intervals_s": ai_yaml["data"]["validation"]["outage_intervals_s"],
            "selection_metric": cfg.get("selection_metric"),
            "best_epoch": int(cfg["best_epoch"]),
            "best_metric": float(cfg["best_metric"]),
            "best_validation_loss_components": cfg["best_validation"]["loss_components"],
        },
        "frozen_ai_analogs": {
            "learned_300_outage_2d_m": float(burnin["policies"]["best"]["validation_300s_outage_120_180"]["outage"]["pos2d_rms_m"]),
            "K_init_300_outage_2d_m": float(burnin["policies"]["initial"]["validation_300s_outage_120_180"]["outage"]["pos2d_rms_m"]),
            "learned_300_fully_aided_2d_m": float(burnin["policies"]["best"]["validation_300s_fully_aided"]["aggregate_pos2d_rms_m"]),
            "K_init_300_fully_aided_2d_m": float(burnin["policies"]["initial"]["validation_300s_fully_aided"]["aggregate_pos2d_rms_m"]),
            "learned_120_outage_2d_m": float(best120["metrics"]["outage"]["pos2d_rms_m"]),
            "K_init_120_outage_2d_m": float(init120["metrics"]["outage"]["pos2d_rms_m"]),
        },
        "our_primary_six_seed_diagnostics": {
            "learned_normal_300_outage_2d_m_per_seed": l300,
            "learned_normal_300_outage_2d_m_mean": float(np.mean(l300)) if l300 else None,
            "learned_normal_120_outage_2d_m_per_seed": l120,
            "learned_normal_120_outage_2d_m_mean": float(np.mean(l120)) if l120 else None,
            "learned_normal_ood_vs_in_distribution_ratio_per_seed": [x / y for x, y in zip(l300, l120)] if l300 and l120 else None,
            "K_init_300_outage_2d_m_mean": float(np.mean(k300)) if k300 else None,
            "K_init_120_outage_2d_m_mean": float(np.mean(k120)) if k120 else None,
            "conventional_300_outage_2d_m_mean": float(np.mean(c300)) if c300 else None,
            "conventional_120_outage_2d_m_mean": float(np.mean(c120)) if c120 else None,
            "learned_300_fully_aided_2d_m_mean": float(np.mean(lfa)) if lfa else None,
            "K_init_300_fully_aided_2d_m_mean": float(np.mean(kfa)) if kfa else None,
            "conventional_300_fully_aided_2d_m_mean": float(np.mean(cfa)) if cfa else None,
        },
        "validation_history_metric_minima": minima,
        "training_objective_note": "Selection metric is unweighted total validation loss; best epoch 69 is the total-loss minimum but not the minimum of each attitude/outage metric. Training uses adaptive inverse-EMA component weights (history weights at epoch 69 recorded in checkpoint_learning_diagnostics). Critic report records attitude underweighting (~60x) from the adaptive clip. Attitude loss component at best epoch is 4.48e-5 vs position 0.791 and velocity 0.0376.",
        "gate_v_frozen_context": {
            "learned_50pair_outage_2d_m": 36.14474539330523,
            "conventional_50pair_outage_2d_m": 19.95542582570917,
            "note": "Frozen Gate V primary is preserved; these six-seed diagnostic values are not a replacement primary result.",
        },
    }


def attitude_growth_analysis(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"windows_s": [[60.0, 120.0], [120.0, 240.0], [240.0, 300.0]], "protocol": "300_fully_aided"}
    if "300_fully_aided" not in runs:
        return out
    t = runs["300_fully_aided"]["learned_normal"]["t"].numpy()
    pout = {}
    for variant in PROTOCOL_VARIANTS["300_fully_aided"]:
        if variant not in runs["300_fully_aided"]:
            continue
        run = runs["300_fully_aided"][variant]
        dpsi = run["dpsi"].numpy(); dp = run["dp"].numpy(); dv = run["dv"].numpy()
        rows = []
        for a, b in ((60.0, 120.0), (120.0, 240.0), (240.0, 300.0)):
            m = (t >= a) & (t < b)
            att_rms = float(np.sqrt(np.mean(np.sum(dpsi[:, m, :] ** 2, axis=-1))))
            pos_rms = float(np.sqrt(np.mean(np.sum(dp[:, m, :2] ** 2, axis=-1))))
            vel_rms = float(np.sqrt(np.mean(np.sum(dv[:, m, :] ** 2, axis=-1))))
            rows.append({"window_s": [a, b], "attitude_rms_rad": att_rms, "pos2d_rms_m": pos_rms, "velocity_rms_m_s": vel_rms})
        pout[variant] = {"windows": rows, "attitude_growth_w3_minus_w1_rad": rows[2]["attitude_rms_rad"] - rows[0]["attitude_rms_rad"]}
    out["by_variant"] = pout
    return out


# ---------------------------------------------------------------------------
# Implementation / leakage / reproduction checks
# ---------------------------------------------------------------------------
def implementation_checks(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    repro = load_json(OUTDIR / "reproduction_gate.json")
    norm = load_json(OUTDIR / "reproduction_gate_normalized.json") if (OUTDIR / "reproduction_gate_normalized.json").exists() else None
    selftest = load_json(OUTDIR / "selftest.json")
    pre_manifest = load_json(OUTDIR / "pre_execution_manifest.json")
    run_manifest = load_json(OUTDIR / "run_manifest.json") if (OUTDIR / "run_manifest.json").exists() else None
    nav_log = (ROOT / "artifacts/logs/nav_gate_m_tests.log").read_text()
    full_log_path = OUTDIR / "full_pytest.log"
    full_log = full_log_path.read_text() if full_log_path.exists() else None
    required = [(p, v) for p in PRIMARY_PROTOCOLS for v in PROTOCOL_VARIANTS[p]]
    present = [(p, v) for p in PRIMARY_PROTOCOLS for v in PROTOCOL_VARIANTS[p] if p in runs and v in runs[p]]
    missing = [f"{p}__{v}" for p, v in required if (p, v) not in present]
    integration_failures = []
    hook_summary = []
    code_sigs = set(); seed_sets = set(); run_pairs = []
    for p in PRIMARY_PROTOCOLS:
        for v in PROTOCOL_VARIANTS[p]:
            if v not in runs.get(p, {}):
                continue
            m = runs[p][v]["meta"]
            ic = m.get("integration_checks", {})
            code_sigs.add(m.get("code_signature"))
            pairs = [(x["geometry_seed"], x["trial_seed"]) for x in m.get("pairs", [])]
            run_pairs.extend(pairs)
            for key in ("all_seeds_same_active_mask", "call_times_match_mapped_gnss", "gain_correction_logs_match_runner", "hidden_chaining_all_calls"):
                if v != "conventional" and not bool(ic.get(key)):
                    integration_failures.append({"run": f"{p}__{v}", "check": key})
            if v != "conventional" and p != "300_fully_aided":
                if int(ic.get("policy_calls_inside_outage", -1)) != 0:
                    integration_failures.append({"run": f"{p}__{v}", "check": "policy_calls_inside_outage"})
                if not bool(ic.get("hidden_freeze_across_outage")):
                    integration_failures.append({"run": f"{p}__{v}", "check": "hidden_freeze_across_outage"})
            if v == "zero_held_correction_at_outage":
                h = m.get("hook", {})
                expected = 3000 if p == "300_outage" else 1500
                hook_ok = bool(
                    h.get("hook_enabled")
                    and int(h.get("zeroed_count", -1)) == expected
                    and int(h.get("expected_zeroed_count", -1)) == expected
                    and abs(float(h.get("zeroed_first_time_s", -999)) - (120.02 if expected == 3000 else 60.02)) < 1e-9
                    and abs(float(h.get("zeroed_last_time_s", -999)) - (180.0 if expected == 3000 else 90.0)) < 1e-9
                    and int(h.get("policy_calls_inside_outage", -1)) == 0
                    and bool(h.get("hidden_freeze_across_outage"))
                    and bool(h.get("correction_resumption", {}).get("passed"))
                )
                if not hook_ok:
                    integration_failures.append({"run": f"{p}__{v}", "check": "hook_summary"})
                hook_summary.append({"protocol": p, **h})
    # seed policy
    forbidden = set(range(10000, 10005)) | set(range(20000, 20050))
    forbidden_used = sorted(set(run_pairs) & forbidden)
    allowed = set(PAIRS_PRIMARY) | set(PAIRS_SECONDARY)
    unexpected_pairs = sorted(set(run_pairs) - allowed)
    primary_used = sorted(set(run_pairs) & set(PAIRS_PRIMARY))
    secondary_used = sorted(set(run_pairs) & set(PAIRS_SECONDARY))
    # Reproduction normalized per-seed max relative values
    rep_norm = []
    if norm:
        rep_norm = [{"variant": c["variant"], "protocol": c["protocol"],
                     "max_relative_difference_after_normalization": c["max_relative_difference_after_normalization"]}
                    for c in norm["comparisons"]]
    return {
        "required_runs_present": not missing,
        "missing_runs": missing,
        "integration_failures": integration_failures,
        "hook_runs_summary": hook_summary,
        "code_signatures_consistent": len(code_sigs) == 1,
        "code_signature": next(iter(code_sigs)) if len(code_sigs) == 1 else sorted(code_sigs),
        "reproduction_gate_all_pass": bool(repro["all_pass"]),
        "reproduction_comparisons": repro["comparisons"],
        "per_seed_reproduction_normalized": rep_norm,
        "selftest_all_pass": bool(selftest["all_checks_pass"]),
        "selftest_checks": selftest["checks"],
        "nav_test_log_summary": nav_log.strip().splitlines()[-1] if nav_log.strip() else None,
        "full_pytest_log_summary": (full_log.strip().splitlines()[-1] if full_log and full_log.strip() else None),
        "seed_set": {
            "primary_pairs_used": [{"geometry_seed": g, "trial_seed": t} for g, t in primary_used],
            "secondary_pairs_used": [{"geometry_seed": g, "trial_seed": t} for g, t in secondary_used],
            "forbidden_verification_seeds_used": forbidden_used,
            "unexpected_pairs": unexpected_pairs,
            "note": "No verification seeds (10000-10004/20000-20049) used; primary 9601-9606/9701-9706; optional secondary 9004-9008/9304-9308 pre-declared.",
        },
        "frozen_hashes": pre_manifest.get("hashes"),
        "pre_execution_manifest_sha256": sha256(OUTDIR / "pre_execution_manifest.json"),
        "run_manifest_present": run_manifest is not None,
        "run_manifest_sha256": sha256(OUTDIR / "run_manifest.json") if run_manifest is not None else None,
        "default_path_note": "learned_normal runs used the default no-hook path; reproduction gate matched the pre-hook AI analogs (aggregates exact for 300 s outage and 120 s outage; fully aided within 1.3e-5 relative).",
        "leakage_control_note": "The filters receive only IMU, GNSS PV/valid/mask, data-only initial state and the frozen checkpoint; truth arrays are used only for scoring/analysis. Existing D005/D007/critic audits and tests establish no reference/truth leakage; no source change here affects inference inputs.",
        "no_primary_rerun_note": "No 50-pair Gate V rerun, no verification seeds, no 31-D run, no training/tuning/architecture change.",
    }


# ---------------------------------------------------------------------------
# Main evidence builder
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-set", choices=["primary", "secondary"], default="primary")
    ap.add_argument("--out", default="mechanism_evidence.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    disc = discover(args.seed_set)
    runs = disc["runs"]
    out = {
        "diagnostic_not_gate_v": True,
        "label": LABEL,
        "artifact": "Gate M task-6 mechanism evidence",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "DIAGNOSTIC — NOT GATE V; dev/validation seeds only; no primary 50-pair rerun; no verification seeds; no retraining/tuning/architecture change.",
        "seed_set": args.seed_set,
        "recompute_checks": disc["recompute_checks"],
        "intervention_summary": intervention_summary(runs),
        "training_adequacy_ood": training_adequacy(runs),
        "true_imu_error_analysis": true_bias_analysis(runs),
        "drift_prediction_analysis": drift_prediction_analysis(runs),
        "gain_analysis": gain_analysis(runs),
        "attitude_growth_analysis": attitude_growth_analysis(runs),
        "outage_decomposition": _outage_decomposition(runs),
        "implementation_leakage_reproduction": implementation_checks(runs),
        "frozen_primary_context": {
            "conventional_mean_outage_2d_rms_m": 19.95542582570917,
            "learned_mean_outage_2d_rms_m": 36.14474539330523,
            "paired_mean_difference_m": 16.18931956759607,
            "paired_trial_ci95_m": [10.564335911617636, 21.873046089003914],
            "learned_wins": 13,
            "n_pairs": 50,
            "fully_aided_learned_2d_m": 0.6383790074366065,
            "fully_aided_conventional_2d_m": 0.22312492926903058,
            "fully_aided_learned_att_rad": 0.028004532915269893,
            "fully_aided_conventional_att_rad": 0.004557606843167417,
            "note": "Frozen Gate V primary; not altered or replaced by these six-seed diagnostics.",
        },
        "notes": [
            "All primary six-seed comparisons are descriptive/unpowered; no significance, CI or 'learning helps' claims are made from them.",
            "The frozen 50-pair Gate V result and real-pilot results are preserved exactly.",
            "The mechanism report docs/nav_gate_m_mechanism.md carries the D050 framing and final claim/limit wording.",
        ],
    }
    outpath = OUTDIR / args.out
    outpath.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", outpath, "sha", sha256(outpath))
    return 0


def _outage_decomposition(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Held-correction / aided-correction / start-state decomposition for 300_outage."""
    if "300_outage" not in runs:
        return {}
    variants = [v for v in PROTOCOL_VARIANTS["300_outage"] if v in runs["300_outage"]]
    metrics = ["outage_2d_rms_m", "outage_attitude_rms_rad", "outage_velocity_rms_m_s",
               "pre_aided_2d_rms_m", "pre_aided_attitude_rms_rad",
               "start_2d_error_m", "start_attitude_error_rad", "start_velocity_error_m_s",
               "end_2d_error_m", "end_attitude_error_rad", "end_velocity_error_m_s"]
    by = {v: {m: [d[m] for d in runs["300_outage"][v]["flat_per_seed"]] for m in metrics} for v in variants}
    out = {
        "protocol": "300_outage",
        "windows_s": {"outage": [120.0, 180.0]},
        "by_variant": {v: {m: {"per_seed": by[v][m], "stats": describe(by[v][m])} for m in metrics} for v in variants},
        "effects": {},
        "start_state_identity_normal_vs_zero_held": {"note": "normal and zero_held share the same trajectory/state at outage start (t=120 s); start errors are exactly identical; outage/end metrics necessarily differ after the hook acts."},
        "growth_end_minus_start": {},
    }
    def diff(a, b):
        return paired_stats(by[a][m], by[b][m]) if False else None
    if "zero_held_correction_at_outage" in by:
        for m in metrics:
            out["effects"][f"held_correction_normal_minus_zero_held__{m}"] = paired_stats(by["learned_normal"][m], by["zero_held_correction_at_outage"][m])
            out["effects"][f"aided_phase_correction_zero_held_minus_zero_correction__{m}"] = paired_stats(by["zero_held_correction_at_outage"][m], by["zero_correction"][m])
            out["effects"][f"total_correction_normal_minus_zero_correction__{m}"] = paired_stats(by["learned_normal"][m], by["zero_correction"][m])
            if m in ("start_2d_error_m", "start_attitude_error_rad", "start_velocity_error_m_s", "pre_aided_2d_rms_m"):
                out["start_state_identity_normal_vs_zero_held"][m] = float(max(abs(x - y) for x, y in zip(by["learned_normal"][m], by["zero_held_correction_at_outage"][m])))
    for v in variants:
        for m in ("outage_2d_rms_m", "outage_attitude_rms_rad", "outage_velocity_rms_m_s"):
            # paired per-seed growth relative to start metrics where applicable
            pass
    for m_end, m_start in (("end_2d_error_m", "start_2d_error_m"),
                           ("end_attitude_error_rad", "start_attitude_error_rad"),
                           ("end_velocity_error_m_s", "start_velocity_error_m_s")):
        for v in variants:
            growth = [e - s for e, s in zip(by[v][m_end], by[v][m_start])]
            out["growth_end_minus_start"].setdefault(v, {})[f"{m_end}_minus_{m_start}"] = {"per_seed": growth, **describe(growth)}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
