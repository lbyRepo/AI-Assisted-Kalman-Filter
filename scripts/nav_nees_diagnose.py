#!/usr/bin/env python3
"""Independent conventional-MBKF NEES/NIS diagnostic (nav-engineer).

No config changes and no tuning.  Runs the frozen conventional baseline on
fully-aided dev-seed simulations, computes NIS (6-D) and full-state 15-D NEES,
9-D PVA marginal NEES, group-marginal NEES and per-axis error/predicted-std
ratios, and optionally ablates simulator error components to separate an
implementation defect from unmodelled bias processes.

Protocol scoring window is t >= 60 s (to the run end).  The 300 s runs are the
D038 consistency scoring set; 120 s runs can reproduce the earlier diagnostics.
Evidence is written under artifacts/logs/ (nav-owned).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))

import numpy as np
import torch

from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, run_conventional, simulate
from dlkf.nav.frames import dcm_to_quat, quat_to_dcm, rotvec_from_quat

FROZEN_CONFIG = ROOT / "configs" / "nav_conventional.yaml"
FROZEN_CONFIG_SHA = "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb"
BASE_SIM_CONFIG = ROOT / "configs" / "sim_mixed.yaml"
NIS_0P999 = 22.458
NEES15_0P999 = 37.697
GROUPS = {
    "position": [0, 1, 2],
    "velocity": [3, 4, 5],
    "attitude": [6, 7, 8],
    "accel_bias": [9, 10, 11],
    "gyro_bias": [12, 13, 14],
    "pva": list(range(9)),
    "bias": list(range(9, 15)),
    "full": list(range(15)),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_components(cfg: SimConfig, mode: str) -> None:
    """Ablate simulator error components in-memory (diagnostic only)."""
    a, g = cfg.imu.accel, cfg.imu.gyro
    if mode == "full":
        return
    if mode == "white_only":
        for s in (a, g):
            s.bias_instability = 0.0
            s.step_bias.mode = "none"
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "no_constant":
        for s in (a, g):
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "no_step":
        for s in (a, g):
            s.step_bias.mode = "none"
        return
    if mode == "no_gm":
        for s in (a, g):
            s.bias_instability = 0.0
        return
    if mode == "gm_only":
        for s in (a, g):
            s.step_bias.mode = "none"
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "step_only":
        for s in (a, g):
            s.bias_instability = 0.0
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "constant_only":
        for s in (a, g):
            s.bias_instability = 0.0
            s.step_bias.mode = "none"
        return
    raise ValueError(f"unknown ablation mode {mode}")


def group_nees(x: torch.Tensor, P: torch.Tensor, idx: List[int]) -> torch.Tensor:
    xs = x[:, idx]
    Ps = P[:, idx][:, :, idx]
    Ps = 0.5 * (Ps + Ps.transpose(-1, -2))
    sol = torch.linalg.solve(Ps, xs.unsqueeze(-1)).squeeze(-1)
    return torch.sum(xs * sol, dim=-1)


def nees_window_stats(vals: torch.Tensor, t: torch.Tensor, start_s: float, threshold: float) -> Dict[str, Any]:
    arr = vals.double().cpu().numpy()
    v = arr[t.cpu().numpy() >= start_s]
    v = v[np.isfinite(v)]
    if not v.size:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "fraction_above_0p999": float((v > threshold).mean()),
    }


def nis_window_stats(res, ds, start_s: float) -> Dict[str, Any]:
    u = res.updates
    used = u["used"][0].cpu().numpy()
    nis = u["nis"][0].cpu().numpy()
    t_gnss = ds.t_gnss
    mask = used & (t_gnss >= start_s) & np.isfinite(nis)
    v = nis[mask]
    if not v.size:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "fraction_above_0p999": float((v > NIS_0P999).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["9601:9601"])
    ap.add_argument("--durations", nargs="+", type=float, default=[300.0, 120.0])
    ap.add_argument("--ablations", nargs="+", default=["full"])
    ap.add_argument("--out", default="artifacts/logs/nav_nees_diagnostic.json")
    ap.add_argument("--config", default=str(FROZEN_CONFIG))
    ap.add_argument("--allow-nonfrozen", action="store_true")
    ap.add_argument("--q-bias-mult", type=float, default=1.0)
    ap.add_argument("--q-accel-bias-mult", type=float, default=None)
    ap.add_argument("--q-gyro-bias-mult", type=float, default=None)
    ap.add_argument("--q-pva-mult", type=float, default=1.0)
    ap.add_argument("--p0-mult", type=float, default=1.0)
    ap.add_argument("--p0-bias-mult", type=float, default=1.0)
    ap.add_argument("--r-cov-mult", type=float, default=1.0)
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg_sha = sha256(cfg_path)
    if not args.allow_nonfrozen and cfg_sha != FROZEN_CONFIG_SHA:
        raise SystemExit(f"config hash {cfg_sha} != frozen {FROZEN_CONFIG_SHA}; refusing diagnostic")
    fc = FilterConfig.from_yaml(cfg_path)
    # Optional in-memory diagnostic overrides; never written to configs/.
    qa_mult = args.q_bias_mult if args.q_accel_bias_mult is None else args.q_accel_bias_mult
    qg_mult = args.q_bias_mult if args.q_gyro_bias_mult is None else args.q_gyro_bias_mult
    if qa_mult != 1.0:
        fc.q_accel_bias *= qa_mult
    if qg_mult != 1.0:
        fc.q_gyro_bias *= qg_mult
    if args.q_pva_mult != 1.0:
        fc.q_accel *= args.q_pva_mult
        fc.q_gyro *= args.q_pva_mult
    if args.p0_mult != 1.0:
        fc.p0_diag = [x * args.p0_mult for x in fc.p0_diag]
    if args.p0_bias_mult != 1.0:
        fc.p0_diag[9:] = [x * args.p0_bias_mult for x in fc.p0_diag[9:]]
    if args.r_cov_mult != 1.0:
        fc.gnss_pos_std_m *= math.sqrt(args.r_cov_mult)
        fc.gnss_vel_std_m_s *= math.sqrt(args.r_cov_mult)
    overrides = {
        "q_bias_mult": args.q_bias_mult,
        "q_accel_bias_mult": qa_mult,
        "q_gyro_bias_mult": qg_mult,
        "q_pva_mult": args.q_pva_mult,
        "p0_mult": args.p0_mult,
        "p0_bias_mult": args.p0_bias_mult,
        "r_cov_mult": args.r_cov_mult,
        "in_memory_only": True,
    }
    base_sim = SimConfig.from_yaml(BASE_SIM_CONFIG)
    out: Dict[str, Any] = {
        "description": "Independent conventional-MBKF fully-aided NEES/NIS diagnostic and simulator-error ablation (dev seeds only; no verification seeds; no tuning)",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join([sys.executable, *sys.argv]),
        "config": str(cfg_path.relative_to(ROOT)),
        "config_sha256": cfg_sha,
        "filter_overrides": overrides,
        "sim_config": str(BASE_SIM_CONFIG.relative_to(ROOT)),
        "sim_config_sha256": sha256(BASE_SIM_CONFIG),
        "seed_pairs": [],
        "results": [],
        "checks": {},
    }
    for seed_spec in args.seeds:
        geo, trial = (int(x) for x in seed_spec.split(":"))
        out["seed_pairs"].append({"geometry_seed": geo, "trial_seed": trial})
        for duration in args.durations:
            for mode in args.ablations:
                sim_cfg = copy.deepcopy(base_sim)
                sim_cfg.trajectory.duration_s = float(duration)
                sim_cfg.gnss.outages = []
                set_components(sim_cfg, mode)
                ds = simulate(sim_cfg, seed=trial, geometry_seed=geo)
                init = align_gnss_aided(
                    ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc,
                    t_imu=ds.t_imu,
                )
                res = run_conventional(
                    torch.as_tensor(ds.imu_raw, dtype=torch.float64)[None],
                    ds.dt_imu,
                    torch.as_tensor(ds.gnss_pv, dtype=torch.float64)[None],
                    torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None],
                    torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None],
                    init.state, fc, ds.reference,
                    t_imu=torch.as_tensor(ds.t_imu), t_gnss=torch.as_tensor(ds.t_gnss),
                    P_init=init.P[None], start_imu_index=init.imu_index,
                    store_features=False, store_covariance=True,
                )
                start = int(init.imu_index)
                # independent error-vector construction (same frozen convention)
                p = res.p_ned[0]
                v = res.v_ned[0]
                q = res.q_nb[0]
                truth_p = torch.as_tensor(ds.truth_p_ned_imu, dtype=torch.float64)[start:]
                truth_v = torch.as_tensor(ds.truth_v_ned_imu, dtype=torch.float64)[start:]
                truth_q = torch.as_tensor(ds.truth_q_imu, dtype=torch.float64)[start:]
                ba_true = torch.as_tensor(ds.bias_a_total, dtype=torch.float64)[start:]
                bg_true = torch.as_tensor(ds.bias_g_total, dtype=torch.float64)[start:]
                dp = truth_p - p
                dv = truth_v - v
                R_true = quat_to_dcm(truth_q)
                R_hat = quat_to_dcm(q)
                R_err = R_true @ R_hat.transpose(-1, -2)
                dpsi = rotvec_from_quat(dcm_to_quat(R_err))
                dba = ba_true - res.b_a[0]
                dbg = bg_true - res.b_g[0]
                x = torch.cat([dp, dv, dpsi, dba, dbg], dim=-1)
                P = res.P_hist[0]
                P = 0.5 * (P + P.transpose(-1, -2))
                t = res.t_imu.detach().cpu()
                rec: Dict[str, Any] = {
                    "geometry_seed": geo,
                    "trial_seed": trial,
                    "duration_s": float(duration),
                    "ablation": mode,
                    "start_imu_index": start,
                    "n_imu": int(res.p_ned.shape[1]),
                    "n_p_hist": int(res.P_hist.shape[1]) if res.P_hist is not None else 0,
                    "P_min_eigenvalue": float(torch.linalg.eigvalsh(P).min()),
                    "nees15": nees_window_stats(group_nees(x, P, GROUPS["full"]), t, 60.0, NEES15_0P999),
                    "nees9_pva_marginal": nees_window_stats(group_nees(x, P, GROUPS["pva"]), t, 60.0, 27.877),
                    "group_nees": {},
                    "group_error_rms": {},
                    "group_predicted_std_mean": {},
                    "axis_error_rms": {},
                    "axis_predicted_std_mean": {},
                    "nis": nis_window_stats(res, ds, 60.0),
                }
                # group-dimensional chi2_0.999 thresholds for tail diagnostics
                from scipy.stats import chi2 as _chi2
                for gname, idx in GROUPS.items():
                    thr = float(_chi2.ppf(0.999, len(idx)))
                    rec["group_nees"][gname] = nees_window_stats(group_nees(x, P, idx), t, 60.0, thr)
                # error RMS and mean predicted std per 3-axis group (window >=60)
                sel = (t.numpy() >= 60.0)
                for gname, sl in (("position", slice(0, 3)), ("velocity", slice(3, 6)), ("attitude", slice(6, 9)),
                                  ("accel_bias", slice(9, 12)), ("gyro_bias", slice(12, 15))):
                    xe = x[sel, sl]
                    std = torch.sqrt(torch.clamp(torch.diagonal(P[sel, sl, sl], dim1=-1, dim2=-2), min=0.0))
                    rec["group_error_rms"][gname] = float(torch.sqrt(torch.mean(xe ** 2, dim=0)).mean())
                    rec["group_predicted_std_mean"][gname] = float(std.mean())
                err_rms = torch.sqrt(torch.mean(x[sel] ** 2, dim=0))
                std_mean = torch.sqrt(torch.clamp(torch.diagonal(P[sel], dim1=-1, dim2=-2), min=0.0)).mean(dim=0)
                rec["axis_error_rms"] = [float(v) for v in err_rms]
                rec["axis_predicted_std_mean"] = [float(v) for v in std_mean]
                # 30-110 s 0.5 s subsampled NEES for reproducing the earlier evidence
                if float(duration) <= 120.0:
                    mask = (t.numpy() >= 30.0) & (t.numpy() < 110.0)
                    sub = np.where(mask)[0][::25]
                    vals = group_nees(x, P, GROUPS["full"])[sub].numpy()
                    rec["nees15_30_110_subsampled_0p5s_mean"] = float(vals.mean())
                out["results"].append(rec)
                print(
                    f"[{mode}] seed=({geo},{trial}) dur={duration:g} "
                    f"NEES15={rec['nees15']['mean']:.3f} NEES9={rec['nees9_pva_marginal']['mean']:.3f} "
                    f"NIS={rec['nis']['mean']:.3f} out_tail15={rec['nees15']['fraction_above_0p999']:.4f} "
                    f"nis_tail={rec['nis']['fraction_above_0p999']:.4f}",
                    flush=True,
                )
    # implementation checks
    recs = out["results"]
    out["checks"] = {
        "all_n_p_hist_matches_n_imu": all(r["n_p_hist"] == r["n_imu"] for r in recs),
        "all_P_positive_definite": all(r["P_min_eigenvalue"] > 0.0 for r in recs),
        "all_core_metrics_finite": all(
            math.isfinite(r["nees15"].get("mean", float("nan")))
            and math.isfinite(r["nees9_pva_marginal"].get("mean", float("nan")))
            and math.isfinite(r["nis"].get("mean", float("nan")))
            for r in recs
        ),
    }
    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", outp)



if __name__ == "__main__":
    main()
