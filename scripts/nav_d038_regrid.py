#!/usr/bin/env python3
"""D038 conventional-baseline consistency/outage-fairness regrid runner.

Reads the pre-registered candidate grid, seeds, bands and rules from
artifacts/logs/nav_d038_prereg.json and runs only the development seeds recorded
there.  It never changes configs/nav_conventional.yaml; after validation the
owner updates/freezes the config only if a candidate succeeds.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))

import numpy as np
import torch

from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, run_conventional, simulate
from dlkf.nav.frames import dcm_to_quat, quat_to_dcm, rotvec_from_quat

PREREG_PATH = ROOT / "artifacts" / "logs" / "nav_d038_prereg.json"
SIDECAR_PATH = ROOT / "artifacts" / "logs" / "nav_d038_prereg.sha256"
TUNING_OUT = ROOT / "artifacts" / "logs" / "nav_d038_tuning.json"
VALIDATION_OUT = ROOT / "artifacts" / "logs" / "nav_d038_validation.json"
BASE_CONFIG = ROOT / "configs" / "nav_conventional.yaml"
SIM_CONFIG = ROOT / "configs" / "sim_mixed.yaml"
IMU_PROFILE = ROOT / "configs" / "nav_imu_adis16465.yaml"
INCUMBENT = "d032_incumbent"

NIS_MEAN_RANGE = (4.5, 7.5)
NEES15_MEAN_RANGE = (11.25, 18.75)
NEES9_MEAN_RANGE = (6.75, 11.25)
TAIL_MAX = 0.005
NIS_TAIL_THRESHOLD = 22.458
NEES15_TAIL_THRESHOLD = 37.697
NEES9_TAIL_THRESHOLD = 27.877
SCORE_START = 60.0
OUTAGE_START = 120.0
OUTAGE_END = 180.0


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_prereg() -> Dict[str, Any]:
    if not PREREG_PATH.exists() or not SIDECAR_PATH.exists():
        raise FileNotFoundError("D038 pre-registration or sidecar missing")
    sidecar = SIDECAR_PATH.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(PREREG_PATH)
    if sidecar != actual:
        raise RuntimeError(f"D038 pre-registration hash mismatch: {actual} vs {sidecar}")
    d = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    if d.get("decision") != "D038":
        raise RuntimeError("not a D038 pre-registration")
    if sidecar != "0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9":
        raise RuntimeError("D038 pre-registration hash is not the reviewed pre-registration")
    if d["base_config"]["sha256"] != sha256_file(BASE_CONFIG):
        raise RuntimeError("base nav_conventional.yaml changed since D038 pre-registration")
    b = d["base_config"]
    base = FilterConfig.from_yaml(BASE_CONFIG)
    if (base.q_accel_bias, base.q_gyro_bias, base.q_accel, base.q_gyro,
            base.gnss_pos_std_m, base.gnss_vel_std_m_s, base.p0_diag) != (
            b["q_accel_bias"], b["q_gyro_bias"], b["q_accel"], b["q_gyro"],
            b["gnss_pos_std_m"], b["gnss_vel_std_m_s"], b["p0_diag"]):
        raise RuntimeError("base config numeric values differ from pre-registration")
    if d["simulation"]["sim_config_sha256"] != sha256_file(SIM_CONFIG):
        raise RuntimeError("sim_mixed.yaml changed since D038 pre-registration")
    if d["simulation"]["imu_profile_sha256"] != sha256_file(IMU_PROFILE):
        raise RuntimeError("ADIS profile changed since D038 pre-registration")
    if d["candidate_grid_sha256"] != hashlib.sha256(
            json.dumps(d["candidates"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest():
        raise RuntimeError("candidate grid hash mismatch")
    return d


def build_config(base: FilterConfig, candidate: Dict[str, Any]) -> FilterConfig:
    cfg = copy.deepcopy(base)
    cfg.q_accel_bias = float(candidate["q_accel_bias"])
    cfg.q_gyro_bias = float(candidate["q_gyro_bias"])
    cfg.q_accel = float(candidate["q_accel"])
    cfg.q_gyro = float(candidate["q_gyro"])
    cfg.gnss_pos_std_m = float(candidate["gnss_pos_std_m"])
    cfg.gnss_vel_std_m_s = float(candidate["gnss_vel_std_m_s"])
    cfg.p0_diag = [float(x) for x in candidate["p0_diag"]]
    cfg.gate_enabled = bool(candidate.get("gate_enabled", False))
    return cfg


def _marginal_nees(x: torch.Tensor, P: torch.Tensor, dim: int) -> torch.Tensor:
    xs = x[:, :dim]
    Ps = P[:, :dim, :dim]
    Ps = 0.5 * (Ps + Ps.transpose(-1, -2))
    sol = torch.linalg.solve(Ps, xs.unsqueeze(-1)).squeeze(-1)
    return torch.sum(xs * sol, dim=-1)


def consistency_metrics(res, ds, init) -> Dict[str, Any]:
    start = int(init.imu_index)
    p = res.p_ned[0]
    v = res.v_ned[0]
    q = res.q_nb[0]
    tp = torch.as_tensor(ds.truth_p_ned_imu, dtype=torch.float64)[start:]
    tv = torch.as_tensor(ds.truth_v_ned_imu, dtype=torch.float64)[start:]
    tq = torch.as_tensor(ds.truth_q_imu, dtype=torch.float64)[start:]
    ba = torch.as_tensor(ds.bias_a_total, dtype=torch.float64)[start:]
    bg = torch.as_tensor(ds.bias_g_total, dtype=torch.float64)[start:]
    dp = tp - p
    dv = tv - v
    dpsi = rotvec_from_quat(dcm_to_quat(quat_to_dcm(tq) @ quat_to_dcm(q).transpose(-1, -2)))
    x = torch.cat([dp, dv, dpsi, ba - res.b_a[0], bg - res.b_g[0]], dim=-1)
    P = res.P_hist[0]
    P = 0.5 * (P + P.transpose(-1, -2))
    t = res.t_imu.detach().cpu().numpy()
    mask = t >= SCORE_START
    vals15 = _marginal_nees(x, P, 15)[mask].numpy()
    vals9 = _marginal_nees(x, P, 9)[mask].numpy()
    u = res.updates
    used = u["used"][0].cpu().numpy()
    nis = u["nis"][0].cpu().numpy()
    t_gnss = ds.t_gnss
    nm = used & (t_gnss >= SCORE_START) & np.isfinite(nis)
    nisv = nis[nm]
    if not (len(vals15) and len(vals9) and len(nisv)):
        raise RuntimeError("empty consistency window")
    return {
        "nis_n": int(len(nisv)),
        "nis_mean": float(nisv.mean()),
        "nis_tail_fraction": float((nisv > NIS_TAIL_THRESHOLD).mean()),
        "nees15_n": int(len(vals15)),
        "nees15_mean": float(vals15.mean()),
        "nees15_tail_fraction": float((vals15 > NEES15_TAIL_THRESHOLD).mean()),
        "nees9_n": int(len(vals9)),
        "nees9_mean": float(vals9.mean()),
        "nees9_tail_fraction": float((vals9 > NEES9_TAIL_THRESHOLD).mean()),
        "n_p_hist": int(res.P_hist.shape[1]),
        "n_states": int(res.p_ned.shape[1]),
        "P_min_eigenvalue": float(torch.linalg.eigvalsh(P).min()),
        "P_finite": bool(torch.isfinite(P).all()),
    }


def _rms_norm(x: torch.Tensor, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    return float(torch.sqrt(torch.mean(torch.sum(x[mask] ** 2, dim=1))).item())


def outage_metrics(res, ds, init) -> Dict[str, Any]:
    start = int(init.imu_index)
    p = res.p_ned[0]
    v = res.v_ned[0]
    tp = torch.as_tensor(ds.truth_p_ned_imu, dtype=torch.float64)[start:]
    tv = torch.as_tensor(ds.truth_v_ned_imu, dtype=torch.float64)[start:]
    dp = tp - p
    dv = tv - v
    t = res.t_imu.detach().cpu().numpy()
    pre = (t >= 60.0) & (t < OUTAGE_START)
    out = (t >= OUTAGE_START) & (t < OUTAGE_END)
    post = (t >= OUTAGE_END) & (t < 240.0)
    u = res.updates
    used = u["used"][0].cpu().numpy()
    nis = u["nis"][0].cpu().numpy()
    nm = used & (ds.t_gnss >= 60.0) & np.isfinite(nis)
    out_nis = nis[nm] if np.any(nm) else np.array([])
    return {
        "outage_2d_rms_m": float(torch.sqrt(torch.mean(torch.sum(dp[out, :2] ** 2, dim=1))).item()),
        "outage_3d_rms_m": _rms_norm(dp, out),
        "aided_pre_3d_rms_m": _rms_norm(dp, pre),
        "post_2d_rms_m": _rms_norm(dp[:, :2], post),
        "outage_end_2d_error_m": float(torch.linalg.norm(dp[np.argmin(np.abs(t - OUTAGE_END)), :2]).item()),
        "nis_mean": float(out_nis.mean()) if len(out_nis) else float("nan"),
        "nis_tail_fraction": float((out_nis > NIS_TAIL_THRESHOLD).mean()) if len(out_nis) else float("nan"),
        "used_updates": int(used.sum()),
    }


def seed_worker(task):
    phase, geo, trial, candidate = task
    torch.set_num_threads(1)
    base = FilterConfig.from_yaml(BASE_CONFIG)
    sim_cfg = SimConfig.from_yaml(SIM_CONFIG)
    sim_cfg.gnss.outages = []  # simulate once; outage applied as a mask below
    sim_cfg.trajectory.duration_s = 300.0
    ds = simulate(sim_cfg, seed=int(trial), geometry_seed=int(geo))
    cfg = build_config(base, candidate)
    valid_full = ds.gnss_valid.copy()
    init_full = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, ds.gnss_pv, valid_full, ds.t_gnss, ds.reference, cfg,
        t_imu=ds.t_imu,
    )
    res_full = run_conventional(
        torch.as_tensor(ds.imu_raw, dtype=torch.float64)[None], ds.dt_imu,
        torch.as_tensor(ds.gnss_pv, dtype=torch.float64)[None],
        torch.as_tensor(valid_full, dtype=torch.bool)[None],
        torch.as_tensor(valid_full, dtype=torch.bool)[None],
        init_full.state, cfg, ds.reference,
        t_imu=torch.as_tensor(ds.t_imu), t_gnss=torch.as_tensor(ds.t_gnss),
        P_init=init_full.P[None], start_imu_index=init_full.imu_index,
        store_features=False, store_covariance=True,
    )
    cons = consistency_metrics(res_full, ds, init_full)

    valid_out = ds.gnss_valid.copy()
    valid_out &= ~((ds.t_gnss >= OUTAGE_START) & (ds.t_gnss < OUTAGE_END))
    gnss_out = ds.gnss_pv.copy()
    gnss_out[~valid_out] = np.nan
    init_out = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, gnss_out, valid_out, ds.t_gnss, ds.reference, cfg,
        t_imu=ds.t_imu,
    )
    res_out = run_conventional(
        torch.as_tensor(ds.imu_raw, dtype=torch.float64)[None], ds.dt_imu,
        torch.as_tensor(gnss_out, dtype=torch.float64)[None],
        torch.as_tensor(valid_out, dtype=torch.bool)[None],
        torch.as_tensor(valid_out, dtype=torch.bool)[None],
        init_out.state, cfg, ds.reference,
        t_imu=torch.as_tensor(ds.t_imu), t_gnss=torch.as_tensor(ds.t_gnss),
        P_init=init_out.P[None], start_imu_index=init_out.imu_index,
        store_features=False, store_covariance=False,
    )
    out = outage_metrics(res_out, ds, init_out)
    print(
        f"[{phase}] seed=({geo},{trial}) {candidate['label']} "
        f"NEES15={cons['nees15_mean']:.2f} tail={cons['nees15_tail_fraction']:.3f} "
        f"NIS={cons['nis_mean']:.2f} out2d={out['outage_2d_rms_m']:.2f}",
        flush=True,
    )
    return {
        "candidate": candidate["label"],
        "geometry_seed": int(geo),
        "trial_seed": int(trial),
        "consistency": cons,
        "outage": out,
    }


def pooled(values: List[Dict[str, Any]], mean_key: str, n_key: str, tail_key: str = None):
    n = sum(int(v[n_key]) for v in values)
    mean = sum(float(v[mean_key]) * int(v[n_key]) for v in values) / n
    out = {"n": int(n), "mean": float(mean)}
    if tail_key is not None:
        out["tail_fraction"] = float(sum(float(v[tail_key]) * int(v[n_key]) for v in values) / n)
    return out


def aggregate(rows: List[Dict[str, Any]], labels: List[str]):
    cons = {}
    out = {}
    for lab in labels:
        cr = [r for r in rows if r["candidate"] == lab]
        cs = [r["consistency"] for r in cr]
        os_ = [r["outage"] for r in cr]
        cons[lab] = {
            "pooled": {
                "nis": pooled(cs, "nis_mean", "nis_n", "nis_tail_fraction"),
                "nees15": pooled(cs, "nees15_mean", "nees15_n", "nees15_tail_fraction"),
                "nees9": pooled(cs, "nees9_mean", "nees9_n", "nees9_tail_fraction"),
            },
            "per_seed": [
                {"geometry_seed": r["geometry_seed"], "trial_seed": r["trial_seed"], **r["consistency"]}
                for r in sorted(cr, key=lambda q: (q["geometry_seed"], q["trial_seed"]))
            ],
        }
        out[lab] = {
            "mean_outage_2d_rms_m": float(np.mean([v["outage_2d_rms_m"] for v in os_])),
            "mean_outage_3d_rms_m": float(np.mean([v["outage_3d_rms_m"] for v in os_])),
            "mean_aided_pre_3d_rms_m": float(np.mean([v["aided_pre_3d_rms_m"] for v in os_])),
            "per_seed": [
                {"geometry_seed": r["geometry_seed"], "trial_seed": r["trial_seed"], **r["outage"]}
                for r in sorted(cr, key=lambda q: (q["geometry_seed"], q["trial_seed"]))
            ],
        }
    return cons, out


def consistency_checks(pooled_cons: Dict[str, Any]) -> Dict[str, Any]:
    nis = pooled_cons["nis"]
    n15 = pooled_cons["nees15"]
    n9 = pooled_cons["nees9"]
    return {
        "nis_mean_in_range": bool(NIS_MEAN_RANGE[0] <= nis["mean"] <= NIS_MEAN_RANGE[1]),
        "nis_tail_ok": bool(nis["tail_fraction"] <= TAIL_MAX),
        "nees15_mean_in_range": bool(NEES15_MEAN_RANGE[0] <= n15["mean"] <= NEES15_MEAN_RANGE[1]),
        "nees15_tail_ok": bool(n15["tail_fraction"] <= TAIL_MAX),
        "nees9_mean_in_range_reported": bool(NEES9_MEAN_RANGE[0] <= n9["mean"] <= NEES9_MEAN_RANGE[1]),
    }


def all_consistency_pass(checks: Dict[str, Any]) -> bool:
    return all([checks["nis_mean_in_range"], checks["nis_tail_ok"],
                checks["nees15_mean_in_range"], checks["nees15_tail_ok"]])


def select_finalist(prereg: Dict[str, Any], cons: Dict[str, Any], outage: Dict[str, Any]):
    candidates = {c["label"]: c for c in prereg["candidates"]}
    labels = [c["label"] for c in prereg["candidates"]]
    checks = {lab: consistency_checks(cons[lab]["pooled"]) for lab in labels}
    eligible = [lab for lab in labels if all_consistency_pass(checks[lab])]
    result: Dict[str, Any] = {
        "candidate_checks": checks,
        "eligible": eligible,
        "ineligible": [lab for lab in labels if lab not in eligible],
    }
    if not eligible:
        result.update({
            "tuning_finalist": None,
            "validation_candidates": [],
            "selection_reason": "No candidate passed the pooled tuning consistency bands; D038 stops at tuning and recommends the option (2) fallback.",
            "d038_tuning_status": "failed_consistency",
        })
        return result
    m_star = min(outage[lab]["mean_outage_2d_rms_m"] for lab in eligible)
    inc_ok = INCUMBENT in eligible
    inc_m = outage[INCUMBENT]["mean_outage_2d_rms_m"]
    if inc_ok and inc_m <= 1.02 * m_star:
        finalist = INCUMBENT
    else:
        pool = [lab for lab in eligible if lab != INCUMBENT and outage[lab]["mean_outage_2d_rms_m"] <= 1.02 * m_star]
        if not pool:
            # Only possible if the incumbent is the sole eligible candidate (protected above) or no eligible non-incumbent.
            finalist = INCUMBENT if INCUMBENT in eligible else None
        else:
            def key(lab):
                c = candidates[lab]
                return (
                    outage[lab]["mean_outage_3d_rms_m"],
                    outage[lab]["mean_aided_pre_3d_rms_m"],
                    abs(cons[lab]["pooled"]["nis"]["mean"] - 6.0),
                    abs(cons[lab]["pooled"]["nees15"]["mean"] - 15.0),
                    float(c["modifications"]["q_accel_bias_scale_vs_d032"]),
                    float(c["modifications"]["q_gyro_bias_scale_vs_d032"]),
                    lab,
                )
            finalist = min(pool, key=key)
    validation_candidates = [INCUMBENT] + ([finalist] if finalist != INCUMBENT else [])
    result.update({
        "m_star_mean_outage_2d_rms_m": float(m_star),
        "tuning_finalist": finalist,
        "validation_candidates": validation_candidates,
        "selection_reason": (
            "Tuning finalist selected by pre-registered rule: consistency-eligible, lowest mean tuning outage 2D; "
            "incumbent protection and tie-break rules applied."
        ),
        "d038_tuning_status": "consistency_eligible",
    })
    return result


def compare_fairness(cand: Dict[str, Any], inc: Dict[str, Any]) -> Dict[str, Any]:
    ratios = {
        "mean_outage_2d_ratio": cand["mean_outage_2d_rms_m"] / inc["mean_outage_2d_rms_m"],
        "mean_outage_3d_ratio": cand["mean_outage_3d_rms_m"] / inc["mean_outage_3d_rms_m"],
        "mean_aided_pre_3d_ratio": cand["mean_aided_pre_3d_rms_m"] / inc["mean_aided_pre_3d_rms_m"],
    }
    inc_rows = {r["geometry_seed"]: r for r in inc["per_seed"]}
    cand_rows = {r["geometry_seed"]: r for r in cand["per_seed"]}
    per_seed_ratios = {}
    all_seed_ok = True
    for seed, ir in inc_rows.items():
        cr = cand_rows[seed]
        ratio = cr["outage_2d_rms_m"] / ir["outage_2d_rms_m"]
        per_seed_ratios[str(seed)] = ratio
        if ratio > 1.50:
            all_seed_ok = False
    checks = {
        "mean_outage_2d_ok": ratios["mean_outage_2d_ratio"] <= 1.10,
        "mean_outage_3d_ok": ratios["mean_outage_3d_ratio"] <= 1.10,
        "mean_aided_pre_3d_ok": ratios["mean_aided_pre_3d_ratio"] <= 1.10,
        "per_seed_2d_guard_ok": all_seed_ok,
    }
    return {"ratios": ratios, "per_seed_2d_ratios": per_seed_ratios, "checks": checks,
            "pass": all(checks.values())}


def run_tasks(phase: str, seed_pairs: List[List[int]], candidates: List[Dict[str, Any]], workers: int):
    tasks = [(phase, int(geo), int(trial), c) for geo, trial in seed_pairs for c in candidates]
    if workers <= 1:
        return [seed_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(seed_worker, tasks))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tuning", "validation"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    prereg = load_prereg()
    labels = [c["label"] for c in prereg["candidates"]]
    command = " ".join([sys.executable, *sys.argv])
    base_info = {
        "path": str(BASE_CONFIG.relative_to(ROOT)),
        "sha256": sha256_file(BASE_CONFIG),
    }
    if args.phase == "tuning":
        rows = run_tasks("tuning", prereg["seeds"]["tuning"], prereg["candidates"], args.workers)
        cons, out = aggregate(rows, labels)
        selection = select_finalist(prereg, cons, out)
        out_obj = {
            "phase": "tuning",
            "decision": "D038",
            "created_utc": now_utc(),
            "command": command,
            "preregistration": {
                "path": str(PREREG_PATH.relative_to(ROOT)),
                "sha256": sha256_file(PREREG_PATH),
                "created_utc": prereg["created_utc"],
                "candidate_grid_sha256": prereg["candidate_grid_sha256"],
            },
            "base_config": base_info,
            "seeds": prereg["seeds"]["tuning"],
            "scoring": {"fully_aided_window_s": [60.0, 300.0], "outage_window_s": [120.0, 180.0],
                        "nis_band": list(NIS_MEAN_RANGE), "nis_tail_max": TAIL_MAX,
                        "nees15_band": list(NEES15_MEAN_RANGE), "nees15_tail_max": TAIL_MAX,
                        "nees9_band_reported": list(NEES9_MEAN_RANGE)},
            "per_seed_rows": rows,
            "aggregate": {"consistency": {k: v["pooled"] for k, v in cons.items()}, "outage": out},
            "selection": selection,
        }
        TUNING_OUT.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
        print("wrote", TUNING_OUT)
        print("eligible:", selection["eligible"])
        print("tuning finalist:", selection.get("tuning_finalist"))
        print("validation candidates:", selection.get("validation_candidates"))
        return

    # validation phase
    if not TUNING_OUT.exists():
        raise FileNotFoundError("run --phase tuning first")
    tuning = json.loads(TUNING_OUT.read_text(encoding="utf-8"))
    validation_labels = tuning["selection"].get("validation_candidates", [])
    if not validation_labels:
        raise SystemExit("D038 tuning failed consistency; no validation run (option 2 fallback)")
    by_label = {c["label"]: c for c in prereg["candidates"]}
    val_candidates = [by_label[l] for l in validation_labels]
    rows = run_tasks("validation", prereg["seeds"]["validation"], val_candidates, args.workers)
    cons, out = aggregate(rows, validation_labels)
    checks = {lab: consistency_checks(cons[lab]["pooled"]) for lab in validation_labels}
    finalist = tuning["selection"]["tuning_finalist"]
    fairness = compare_fairness(out[finalist], out[INCUMBENT]) if finalist != INCUMBENT else None
    final_consistency_ok = all_consistency_pass(checks[finalist])
    if finalist == INCUMBENT:
        success = final_consistency_ok
        fairness_pass = True
        final_label = INCUMBENT if success else None
    else:
        fairness_pass = bool(fairness and fairness["pass"])
        success = final_consistency_ok and fairness_pass
        final_label = finalist if success else None
    final_obj = {
        "phase": "validation",
        "decision": "D038",
        "created_utc": now_utc(),
        "command": command,
        "preregistration": {
            "path": str(PREREG_PATH.relative_to(ROOT)),
            "sha256": sha256_file(PREREG_PATH),
            "created_utc": prereg["created_utc"],
            "candidate_grid_sha256": prereg["candidate_grid_sha256"],
        },
        "base_config": base_info,
        "seeds": prereg["seeds"]["validation"],
        "tuning_selection": tuning["selection"],
        "validation_candidates": validation_labels,
        "per_seed_rows": rows,
        "aggregate": {"consistency": {lab: cons[lab]["pooled"] for lab in validation_labels}, "outage": out},
        "validation_consistency_checks": checks,
        "finalist_consistency_pass": bool(final_consistency_ok),
        "finalist_fairness": fairness,
        "finalist_fairness_pass": bool(fairness_pass),
        "d038_status": "success" if success else "failed",
        "final_candidate": final_label,
        "fallback_option_2": bool(not success),
        "final_candidate_parameters": by_label[final_label] if final_label else None,
        "config_update_required": bool(success and final_label != INCUMBENT),
    }
    VALIDATION_OUT.write_text(json.dumps(final_obj, indent=2) + "\n", encoding="utf-8")
    print("wrote", VALIDATION_OUT)
    print("D038 status:", final_obj["d038_status"], "final candidate:", final_label)
    if not success:
        print("fallback option (2): preserve D032 config; do not relabel D032 as superseded")


if __name__ == "__main__":
    main()
