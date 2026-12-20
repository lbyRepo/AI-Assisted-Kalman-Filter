#!/usr/bin/env python3
"""D032 conventional-baseline fairness regrid under D029 (nav-engineer).

Implements the pre-registered candidate grid, tuning-selection rule and
validation-confirmation rule in
``artifacts/logs/nav_baseline_regrid_prereg.json``.  The pre-registration is
immutable and its SHA-256 sidecar is checked before any run.

Usage:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 scripts/nav_baseline_regrid_d029.py --phase tuning --workers 2
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 scripts/nav_baseline_regrid_d029.py --phase validation --workers 2

Only development seeds <10,000 are used:
  tuning: (geometry, trial) = (9001,9301), (9002,9302)
  validation: (9004,9304) ... (9008,9308)
No verification seed (>=10,000) and no 50-run outage result is read.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from dlkf.nav import (
    FilterConfig,
    SimConfig,
    align_gnss_aided,
    run_conventional,
    simulate,
)

PREREG_PATH = ROOT / "artifacts" / "logs" / "nav_baseline_regrid_prereg.json"
PREREG_SIDECAR = ROOT / "artifacts" / "logs" / "nav_baseline_regrid_prereg.sha256"
TUNING_OUT = ROOT / "artifacts" / "logs" / "nav_baseline_regrid_tuning.json"
VALIDATION_OUT = ROOT / "artifacts" / "logs" / "nav_baseline_regrid_validation.json"
BASE_CONFIG_PATH = ROOT / "configs" / "nav_conventional.yaml"
SIM_CONFIG_PATH = ROOT / "configs" / "sim_mixed.yaml"
PROFILE_PATH = ROOT / "configs" / "nav_imu_adis16465.yaml"
INCUMBENT_LABEL = "q_incumbent_a1e4_g30"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_prereg() -> Dict[str, Any]:
    if not PREREG_PATH.exists() or not PREREG_SIDECAR.exists():
        raise FileNotFoundError("D032 pre-registration or its SHA-256 sidecar is missing")
    actual = sha256_file(PREREG_PATH)
    sidecar = PREREG_SIDECAR.read_text(encoding="utf-8").strip().split()[0]
    if actual != sidecar:
        raise RuntimeError(f"pre-registration hash mismatch: {actual} != sidecar {sidecar}")
    d = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    if d.get("decision") != "D032":
        raise RuntimeError("pre-registration is not for D032")
    if d["candidate_grid_sha256"] != hashlib.sha256(
        json.dumps(d["candidates"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest():
        raise RuntimeError("candidate grid hash does not match pre-registration")
    for label, path in (
        ("base config", BASE_CONFIG_PATH),
        ("sim config", SIM_CONFIG_PATH),
        ("imu profile", PROFILE_PATH),
    ):
        expected = d["frozen_base_config"]["sha256"] if label == "base config" else (
            d["simulation_distribution"]["sim_config_sha256"] if label == "sim config"
            else d["simulation_distribution"]["imu_profile_sha256"]
        )
        if sha256_file(path) != expected:
            raise RuntimeError(f"{label} changed since pre-registration: {path}")
    return d


def build_config(base: FilterConfig, candidate: Dict[str, Any]) -> FilterConfig:
    cfg = copy.deepcopy(base)
    cfg.q_accel_bias = float(candidate["q_accel_bias"])
    cfg.q_gyro_bias = float(candidate["q_gyro_bias"])
    cfg.gnss_pos_std_m = float(candidate["gnss_pos_std_m"])
    cfg.gnss_vel_std_m_s = float(candidate["gnss_vel_std_m_s"])
    cfg.p0_diag = [float(x) for x in candidate["p0_diag"]]
    cfg.gate_enabled = bool(candidate.get("gate_enabled", False))
    return cfg


def metric_row(res, ds, label: str) -> Dict[str, Any]:
    t = res.t_imu.numpy()
    p = res.p_ned[0].numpy()
    v = res.v_ned[0].numpy()
    tp = ds.truth_p_ned_imu
    tv = ds.truth_v_ned_imu
    pre = (t >= 30.0) & (t < 120.0)
    out = (t >= 120.0) & (t < 180.0)
    post = (t >= 180.0) & (t < 240.0)
    end_idx = int(np.argmin(np.abs(t - 180.0)))
    u = res.updates
    used = u["used"][0].numpy()
    nis = u["nis"][0].numpy()
    gated = u["gated"][0].numpy() if "gated" in u else np.zeros_like(used)
    return {
        "candidate": label,
        "aided_pre_3d_rms_m": float(np.sqrt(np.mean(np.sum((p[pre] - tp[pre]) ** 2, axis=1)))),
        "aided_pre_2d_rms_m": float(np.sqrt(np.mean(np.sum((p[pre, :2] - tp[pre, :2]) ** 2, axis=1)))),
        "aided_pre_vel_rms_m_s": float(np.sqrt(np.mean(np.sum((v[pre] - tv[pre]) ** 2, axis=1)))),
        "outage_2d_rms_m": float(np.sqrt(np.mean(np.sum((p[out, :2] - tp[out, :2]) ** 2, axis=1)))),
        "outage_3d_rms_m": float(np.sqrt(np.mean(np.sum((p[out] - tp[out]) ** 2, axis=1)))),
        "post_2d_rms_m": float(np.sqrt(np.mean(np.sum((p[post, :2] - tp[post, :2]) ** 2, axis=1)))),
        "outage_end_2d_error_m": float(np.linalg.norm(p[end_idx, :2] - tp[end_idx, :2])),
        "used_updates": int(used.sum()),
        "gated_updates": int(gated.sum()),
        "nis_mean_used": float(nis[used].mean()),
        "nis_median_used": float(np.median(nis[used])),
    }


def run_seed_worker(args: Tuple[str, int, int, List[Dict[str, Any]]]):
    phase, geo, trial, candidates = args
    torch.set_num_threads(1)
    base = FilterConfig.from_yaml(BASE_CONFIG_PATH)
    sim_cfg = SimConfig.from_yaml(SIM_CONFIG_PATH)
    ds = simulate(sim_cfg, seed=int(trial), geometry_seed=int(geo))
    rows = []
    for cand in candidates:
        cfg = build_config(base, cand)
        init = align_gnss_aided(
            ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, cfg
        )
        res = run_conventional(
            torch.as_tensor(ds.imu_raw)[None],
            ds.dt_imu,
            torch.as_tensor(ds.gnss_pv)[None],
            torch.as_tensor(ds.gnss_valid)[None],
            None,
            init.state,
            cfg,
            ds.reference,
            t_imu=torch.as_tensor(ds.t_imu),
            t_gnss=torch.as_tensor(ds.t_gnss),
            P_init=init.P[None],
            store_features=False,
        )
        row = metric_row(res, ds, cand["label"])
        row["geometry_seed"] = int(geo)
        row["trial_seed"] = int(trial)
        rows.append(row)
        print(
            f"[{phase}] seed=({geo},{trial}) {cand['label']}: "
            f"out2d={row['outage_2d_rms_m']:.3f} m, out3d={row['outage_3d_rms_m']:.3f} m, "
            f"nis={row['nis_mean_used']:.3f}",
            flush=True,
        )
    return {"geometry_seed": int(geo), "trial_seed": int(trial), "rows": rows}


def run_pairs(phase: str, pairs: List[List[int]], candidates: List[Dict[str, Any]], workers: int) -> List[Dict[str, Any]]:
    tasks = [(phase, int(geo), int(trial), candidates) for geo, trial in pairs]
    if workers <= 1 or len(tasks) == 1:
        return [run_seed_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        return list(ex.map(run_seed_worker, tasks))


def aggregate(per_seed: List[Dict[str, Any]], candidates: List[Dict[str, Any]]):
    out = {}
    for cand in candidates:
        label = cand["label"]
        rows = sorted(
            [r for seed in per_seed for r in seed["rows"] if r["candidate"] == label],
            key=lambda r: (r["geometry_seed"], r["trial_seed"]),
        )
        if not rows:
            continue
        agg = {}
        for key in (
            "aided_pre_3d_rms_m", "aided_pre_2d_rms_m", "aided_pre_vel_rms_m_s",
            "outage_2d_rms_m", "outage_3d_rms_m", "post_2d_rms_m",
            "outage_end_2d_error_m", "nis_mean_used", "nis_median_used",
        ):
            vals = [r[key] for r in rows]
            agg[key + "_mean"] = float(np.mean(vals))
            agg[key + "_std_across_seeds"] = float(np.std(vals, ddof=1))
        agg["used_updates_total"] = int(sum(r["used_updates"] for r in rows))
        agg["gated_updates_total"] = int(sum(r["gated_updates"] for r in rows))
        agg["per_seed_outage_2d_rms_m"] = [
            {"geometry_seed": r["geometry_seed"], "trial_seed": r["trial_seed"],
             "value": r["outage_2d_rms_m"]}
            for r in rows
        ]
        out[label] = {"candidate": cand, "rows": rows, "aggregate": agg}
    return out


def candidate_key(label: str, aggregates: Dict[str, Any], cand: Dict[str, Any]):
    a = aggregates[label]["aggregate"]
    return (
        abs(a["nis_mean_used_mean"] - 6.0),
        a["outage_3d_rms_m_mean"],
        float(cand.get("q_gyro_bias_scale_vs_incumbent", 1.0)),
        float(cand.get("q_accel_bias_scale_vs_incumbent", 1.0)),
        label,
    )


def select_tuning(prereg: Dict[str, Any], per_seed: List[Dict[str, Any]]):
    candidates = prereg["candidates"]
    labels = [c["label"] for c in candidates]
    by_label = {c["label"]: c for c in candidates}
    aggregates = aggregate(per_seed, candidates)
    lo, hi = (float(x) for x in (5.0, 7.0))
    eligible = [
        label for label in labels
        if lo <= aggregates[label]["aggregate"]["nis_mean_used_mean"] <= hi
    ]
    summary: Dict[str, Any] = {
        "eligibility_band": [lo, hi],
        "eligible": eligible,
        "ineligible": [l for l in labels if l not in eligible],
        "per_candidate_aggregate": {l: aggregates[l]["aggregate"] for l in labels},
    }
    if not eligible:
        finalist = INCUMBENT_LABEL
        best_challenger = None
        reason = "No candidate was NIS-eligible; incumbent remains frozen."
    else:
        m_star = min(aggregates[l]["aggregate"]["outage_2d_rms_m_mean"] for l in eligible)
        top = [l for l in eligible if aggregates[l]["aggregate"]["outage_2d_rms_m_mean"] <= 1.02 * m_star]
        incumbent_eligible = INCUMBENT_LABEL in eligible
        incumbent_protected = (
            incumbent_eligible
            and aggregates[INCUMBENT_LABEL]["aggregate"]["outage_2d_rms_m_mean"] <= 1.02 * m_star
        )
        if incumbent_protected:
            finalist = INCUMBENT_LABEL
        else:
            finalist = min(top, key=lambda l: candidate_key(l, aggregates, by_label[l]))
        noninc = [l for l in eligible if l != INCUMBENT_LABEL]
        if noninc:
            m_ch = min(aggregates[l]["aggregate"]["outage_2d_rms_m_mean"] for l in noninc)
            ch_top = [l for l in noninc if aggregates[l]["aggregate"]["outage_2d_rms_m_mean"] <= 1.02 * m_ch]
            best_challenger = min(ch_top, key=lambda l: candidate_key(l, aggregates, by_label[l]))
        else:
            best_challenger = None
        inc_value = aggregates[INCUMBENT_LABEL]["aggregate"]["outage_2d_rms_m_mean"]
        if incumbent_protected:
            reason = (
                f"Incumbent eligible and mean outage 2D {inc_value:.4f} m is within 2% of "
                f"the best eligible mean {m_star:.4f} m; incumbent remains the tuning finalist. "
                f"Best eligible non-incumbent challenger for validation: {best_challenger}."
            )
        else:
            reason = (
                f"Incumbent not protected (eligible={incumbent_eligible}, mean outage 2D {inc_value:.4f} m; "
                f"best eligible mean {m_star:.4f} m). Tuning finalist is {finalist}; "
                f"best eligible non-incumbent challenger: {best_challenger}."
            )
    validation_candidates = [INCUMBENT_LABEL]
    if best_challenger is not None and best_challenger not in validation_candidates:
        validation_candidates.append(best_challenger)
    summary.update({
        "m_star": None if not eligible else min(
            aggregates[l]["aggregate"]["outage_2d_rms_m_mean"] for l in eligible
        ),
        "tuning_finalist": finalist,
        "best_nonincumbent_challenger": best_challenger,
        "validation_candidates": validation_candidates,
        "selection_reason": reason,
        "per_seed": per_seed,
    })
    return summary, aggregates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["tuning", "validation"], required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    prereg = load_prereg()
    candidates = prereg["candidates"]
    by_label = {c["label"]: c for c in candidates}
    command = " ".join([sys.executable, *sys.argv])
    if args.phase == "tuning":
        per_seed = run_pairs("tuning", prereg["seeds"]["tuning"], candidates, args.workers)
        selection, aggregates = select_tuning(prereg, per_seed)
        out = {
            "phase": "tuning",
            "decision": "D032",
            "created_utc": utc_now(),
            "command": command,
            "preregistration": {
                "path": str(PREREG_PATH.relative_to(ROOT)),
                "sha256": sha256_file(PREREG_PATH),
                "created_utc": prereg["created_utc"],
                "candidate_grid_sha256": prereg["candidate_grid_sha256"],
            },
            "base_config": {
                "path": str(BASE_CONFIG_PATH.relative_to(ROOT)),
                "sha256": sha256_file(BASE_CONFIG_PATH),
            },
            "simulation_distribution": prereg["simulation_distribution"],
            "tuning_seeds": prereg["seeds"]["tuning"],
            "candidates": candidates,
            "per_seed": per_seed,
            "selection": selection,
        }
        TUNING_OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print("wrote", TUNING_OUT)
        print("eligible:", selection["eligible"])
        print("tuning finalist:", selection["tuning_finalist"])
        print("best challenger:", selection["best_nonincumbent_challenger"])
        print("validation candidates:", selection["validation_candidates"])
        return
    if not TUNING_OUT.exists():
        raise FileNotFoundError("Run --phase tuning first; tuning results are required")
    tuning = json.loads(TUNING_OUT.read_text(encoding="utf-8"))
    validation_labels = tuning["selection"]["validation_candidates"]
    if INCUMBENT_LABEL not in validation_labels:
        raise RuntimeError("validation set must include the incumbent")
    validation_candidates = [by_label[l] for l in validation_labels]
    per_seed = run_pairs("validation", prereg["seeds"]["validation"], validation_candidates, args.workers)
    aggregates = aggregate(per_seed, validation_candidates)
    finalist = tuning["selection"]["tuning_finalist"]
    best_challenger = tuning["selection"]["best_nonincumbent_challenger"]
    final_label = INCUMBENT_LABEL
    outcome = "incumbent retained: tuning finalist is the incumbent; validation of challenger is diagnostic"
    failed_checks: List[str] = []
    if finalist != INCUMBENT_LABEL:
        if finalist != best_challenger or finalist not in aggregates:
            raise RuntimeError("tuning finalist is not the pre-registered validation challenger")
        inc = aggregates[INCUMBENT_LABEL]["aggregate"]
        ch = aggregates[finalist]["aggregate"]
        inc_rows = {r["geometry_seed"]: r for r in aggregates[INCUMBENT_LABEL]["rows"]}
        ch_rows = {r["geometry_seed"]: r for r in aggregates[finalist]["rows"]}
        n_lower = sum(
            1 for seed in inc_rows
            if ch_rows[seed]["outage_2d_rms_m"] < inc_rows[seed]["outage_2d_rms_m"]
        )
        checks = {
            "validation_mean_2d_outage_lower": ch["outage_2d_rms_m_mean"] < inc["outage_2d_rms_m_mean"],
            "at_least_4_of_5_seeds_2d_outage_lower": n_lower >= 4,
            "validation_nis_mean_in_5_to_7": 5.0 <= ch["nis_mean_used_mean"] <= 7.0,
            "validation_mean_3d_outage_lower": ch["outage_3d_rms_m_mean"] < inc["outage_3d_rms_m_mean"],
        }
        failed_checks = [k for k, v in checks.items() if not v]
        if not failed_checks:
            final_label = finalist
            outcome = "challenger confirmed on validation: frozen config updates to the challenger parameters"
        else:
            final_label = INCUMBENT_LABEL
            outcome = "challenger failed validation confirmation; incumbent retained"
    else:
        checks = {}
        n_lower = None
    final_hash = sha256_file(BASE_CONFIG_PATH)
    out = {
        "phase": "validation",
        "decision": "D032",
        "created_utc": utc_now(),
        "command": command,
        "preregistration": {
            "path": str(PREREG_PATH.relative_to(ROOT)),
            "sha256": sha256_file(PREREG_PATH),
            "created_utc": prereg["created_utc"],
            "candidate_grid_sha256": prereg["candidate_grid_sha256"],
        },
        "base_config": {"path": str(BASE_CONFIG_PATH.relative_to(ROOT)), "sha256": final_hash},
        "tuning_selection": tuning["selection"],
        "validation_seeds": prereg["seeds"]["validation"],
        "validation_candidates": validation_labels,
        "per_seed": per_seed,
        "aggregate": {l: aggregates[l]["aggregate"] for l in validation_labels},
        "confirmation_checks": checks,
        "seeds_lower_count": n_lower,
        "failed_checks": failed_checks,
        "final_candidate": final_label,
        "outcome": outcome,
        "final_config": {
            "path": str(BASE_CONFIG_PATH.relative_to(ROOT)),
            "sha256_current_file": final_hash,
            "final_candidate_parameters": by_label[final_label],
            "config_update_required": bool(final_label != INCUMBENT_LABEL),
        },
    }
    VALIDATION_OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", VALIDATION_OUT)
    print("final candidate:", final_label)
    print("outcome:", outcome)
    if failed_checks:
        print("failed checks:", failed_checks)


if __name__ == "__main__":
    main()
