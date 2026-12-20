#!/usr/bin/env python3
"""Validation evidence for the frozen conventional baseline (D029 addendum).

Re-run after enabling the D029 per-seed constant turn-on bias on the ADIS
primary profile.  The frozen baseline config (accel bias PSD 1e4 x GM, gyro bias
PSD 30 x GM, gate disabled) and the correct-GM-derivation sensitivity are
evaluated on:

* the two tuning sequences (geometries 9001/9002, trial seeds 9301/9302), and
* five disjoint validation sequences (geometries 9004-9008, trial seeds
  9304-9308).

All seeds are <10 000; no verification seed (>=10 000) is used anywhere.  Each
run simulates the 300 s mixed ADIS scenario with the 60 s outage at 120-180 s,
initialises data-only with align_gnss_aided, runs run_conventional, and records
aided/outage and NIS metrics.  Results go to
artifacts/logs/nav_baseline_validation.json.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))

import numpy as np
import torch

from dlkf.nav import FilterConfig, ImuProfile, SimConfig, align_gnss_aided, run_conventional, simulate
from dlkf.nav.config import gm_driving_psd

TUNING_PAIRS = [(9001, 9301), (9002, 9302)]
VALIDATION_PAIRS = [(9004, 9304), (9005, 9305), (9006, 9306), (9007, 9307), (9008, 9308)]
PROFILE = ImuProfile.from_yaml(ROOT / "configs" / "nav_imu_adis16465.yaml")
GM_A = gm_driving_psd(PROFILE.accel.bias_instability, PROFILE.accel.gm_tau_s)
GM_G = gm_driving_psd(PROFILE.gyro.bias_instability, PROFILE.gyro.gm_tau_s)
# (label, q_accel_bias multiplier, q_gyro_bias multiplier, relative to GM driving PSD)
# The frozen primary baseline is unchanged by D029 (no retune was required);
# the GM-derivation sensitivity is retained as the reference contrast.
CANDIDATES = [
    ("frozen_primary_tuned_accel_1e4_gyro_30", 1.0e4, 30.0),
    ("gm_derivation_sensitivity", 1.0, 1.0),
]


def metrics(base_cfg: FilterConfig, qa_mult: float, qg_mult: float, pairs):
    cfg = copy.deepcopy(base_cfg)
    cfg.q_accel_bias = GM_A * qa_mult
    cfg.q_gyro_bias = GM_G * qg_mult
    rows = []
    for geo, trial in pairs:
        sim_cfg = SimConfig.from_yaml(ROOT / "configs" / "sim_mixed.yaml")
        ds = simulate(sim_cfg, seed=trial, geometry_seed=geo)
        init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid,
                                ds.t_gnss, ds.reference, cfg)
        res = run_conventional(
            torch.as_tensor(ds.imu_raw)[None], ds.dt_imu, torch.as_tensor(ds.gnss_pv)[None],
            torch.as_tensor(ds.gnss_valid)[None], None, init.state, cfg, ds.reference,
            t_imu=torch.as_tensor(ds.t_imu), t_gnss=torch.as_tensor(ds.t_gnss),
            P_init=init.P[None], store_features=False,
        )
        t = res.t_imu.numpy()
        p = res.p_ned[0].numpy()
        v = res.v_ned[0].numpy()
        tp = ds.truth_p_ned_imu
        tv = ds.truth_v_ned_imu
        pre = (t >= 30) & (t < 120)
        out = (t >= 120) & (t < 180)
        post = (t >= 180) & (t < 240)
        end_idx = int(np.argmin(np.abs(t - 180.0)))
        u = res.updates
        used = u["used"][0].numpy()
        nis = u["nis"][0].numpy()
        rows.append({
            "geometry_seed": geo,
            "trial_seed": trial,
            "aided_pre_3d_rms_m": float(np.sqrt(np.mean(np.sum((p[pre] - tp[pre]) ** 2, axis=1)))),
            "aided_pre_2d_rms_m": float(np.sqrt(np.mean(np.sum((p[pre, :2] - tp[pre, :2]) ** 2, axis=1)))),
            "aided_pre_vel_rms_m_s": float(np.sqrt(np.mean(np.sum((v[pre] - tv[pre]) ** 2, axis=1)))),
            "outage_2d_rms_m": float(np.sqrt(np.mean(np.sum((p[out, :2] - tp[out, :2]) ** 2, axis=1)))),
            "outage_3d_rms_m": float(np.sqrt(np.mean(np.sum((p[out] - tp[out]) ** 2, axis=1)))),
            "post_2d_rms_m": float(np.sqrt(np.mean(np.sum((p[post, :2] - tp[post, :2]) ** 2, axis=1)))),
            "outage_end_2d_error_m": float(np.linalg.norm(p[end_idx, :2] - tp[end_idx, :2])),
            "used_updates": int(used.sum()),
            "gated_updates": int(u["gated"][0].sum()),
            "nis_mean_used": float(nis[used].mean()),
            "nis_median_used": float(np.median(nis[used])),
        })
    return cfg, rows


def main() -> None:
    base_cfg = FilterConfig.from_yaml(ROOT / "configs" / "nav_conventional.yaml")
    out = {
        "description": __doc__,
        "d029_addendum": True,
        "distribution": "ADIS16465 primary with D029 per-seed constant turn-on bias (accel uniform +/-0.02 m/s^2, gyro uniform +/-0.0002 rad/s) plus GM, on/off step and white noise",
        "gm_driving_psd": {"accel": GM_A, "gyro": GM_G},
        "tuning_seeds": {"geometry": [p[0] for p in TUNING_PAIRS], "trials": [p[1] for p in TUNING_PAIRS]},
        "validation_seeds": {"geometry": [p[0] for p in VALIDATION_PAIRS], "trials": [p[1] for p in VALIDATION_PAIRS]},
        "verification_seeds_used": False,
        "frozen_config_changed_by_d029": False,
        "configs": {},
    }
    for label, ga, gb in CANDIDATES:
        cfg, rows_tuning = metrics(base_cfg, ga, gb, TUNING_PAIRS)
        _, rows_val = metrics(base_cfg, ga, gb, VALIDATION_PAIRS)
        aggs = {}
        for subset, rows in (("tuning", rows_tuning), ("validation", rows_val)):
            agg = {}
            for key in ("aided_pre_3d_rms_m", "aided_pre_2d_rms_m", "aided_pre_vel_rms_m_s",
                        "outage_2d_rms_m", "outage_3d_rms_m", "post_2d_rms_m", "nis_mean_used"):
                vals = [r[key] for r in rows]
                agg[key + "_mean"] = float(np.mean(vals))
                agg[key + "_std_across_seeds"] = float(np.std(vals, ddof=1))
            aggs[subset] = agg
        out["configs"][label] = {
            "q_accel_bias_multiplier_x_gm": ga,
            "q_gyro_bias_multiplier_x_gm": gb,
            "q_accel_bias": cfg.q_accel_bias,
            "q_gyro_bias": cfg.q_gyro_bias,
            "gate_enabled": cfg.gate_enabled,
            "tuning": {"rows": rows_tuning, "aggregate": aggs["tuning"]},
            "validation": {"rows": rows_val, "aggregate": aggs["validation"]},
        }
        print(label, "TUNING", json.dumps({k: round(v, 4) for k, v in aggs["tuning"].items()}, indent=2), flush=True)
        print(label, "VALIDATION", json.dumps({k: round(v, 4) for k, v in aggs["validation"].items()}, indent=2), flush=True)
    path = ROOT / "artifacts" / "logs" / "nav_baseline_validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
