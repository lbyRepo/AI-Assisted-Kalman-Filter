#!/usr/bin/env python3
"""Independent critic probes: D033 float32-vs-float64 non-equivalence and D039
equivalence-rule operating characteristics / practical-size assessment.

Dev seeds only (3001/1001; no verification seeds). Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_d033_d039_stats.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, run_learned, simulate  # noqa: E402
from dlkf.nn.train import initial_kalman_gain_bias  # noqa: E402

results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def probe_d033() -> None:
    cfg = SimConfig.from_yaml(ROOT / "configs/ai_sim_train.yaml")
    cfg.trajectory.duration_s = 20.0
    cfg.trajectory.start_time_s = 0.0
    cfg.gnss.outages = []
    ds = simulate(cfg, seed=3001, geometry_seed=1001)
    fc = FilterConfig.from_yaml(ROOT / "configs/nav_learned.yaml")
    fc.track_covariance = False
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss,
                            ds.reference, fc)
    K_init = initial_kalman_gain_bias(fc)

    class ConstPolicy(torch.nn.Module):
        def __init__(self, K):
            super().__init__()
            self.register_buffer("K", K)

        def forward(self, cnn, f30, hidden):
            b = cnn.shape[0]
            return self.K.to(cnn.dtype).expand(b, 9, 6), torch.zeros(b, 6, dtype=cnn.dtype), hidden

    def run(dtype, K):
        imu = torch.as_tensor(ds.imu_raw, dtype=dtype)[None]
        gnss = torch.as_tensor(ds.gnss_pv, dtype=dtype)[None]
        valid = torch.ones(1, ds.gnss_pv.shape[0], dtype=torch.bool)
        truth = torch.as_tensor(ds.truth_p_ned_imu, dtype=dtype)
        state = init.state.to(dtype=dtype)
        res = run_learned(imu, ds.dt_imu, gnss, valid, None, ConstPolicy(K), state, None, fc,
                          ds.reference, t_imu=torch.as_tensor(ds.t_imu),
                          t_gnss=torch.as_tensor(ds.t_gnss), P_init=None, store_features=False)
        err = (truth - res.p_ned[0]).detach()  # frozen convention e = true - estimate
        return {
            "mean_squared_position_error_m2": float((err ** 2).mean().item()),
            "final_position_error_ned_m": [float(x) for x in err[-1]],
            "initial_position_error_ned_m": [float(x) for x in err[0]],
            "finite": bool(torch.isfinite(res.p_ned).all()),
        }

    r64 = run(torch.float64, torch.zeros(9, 6, dtype=torch.float64))
    r32 = run(torch.float32, torch.zeros(9, 6, dtype=torch.float64))
    k64 = run(torch.float64, K_init)
    k32 = run(torch.float32, K_init)
    results["numbers"]["d033"] = {"zero_float64": r64, "zero_float32": r32,
                                  "kinit_float64": k64, "kinit_float32": k32}
    check("d033_float32_diverges_from_float64",
          r64["mean_squared_position_error_m2"] < 2.0 and r32["mean_squared_position_error_m2"] > 40.0
          and k64["mean_squared_position_error_m2"] < 0.5 and k32["mean_squared_position_error_m2"] > 1.5,
          f"zero MSE 64={r64['mean_squared_position_error_m2']:.3f} vs 32={r32['mean_squared_position_error_m2']:.3f}; "
          f"K_init MSE 64={k64['mean_squared_position_error_m2']:.3f} vs 32={k32['mean_squared_position_error_m2']:.3f}")
    check("d033_signed_errors_in_frozen_convention",
          abs(r64["final_position_error_ned_m"][0] + 2.25) < 0.02
          and abs(r32["final_position_error_ned_m"][0] + 29.72) < 0.05,
          f"float64 final={[round(x,3) for x in r64['final_position_error_ned_m']]} "
          f"float32 final={[round(x,3) for x in r32['final_position_error_ned_m']]} (true-estimate)")
    # config validation rejects float32/MPS
    from dlkf.nn.config import load_ai_config, validate_training_config
    bad = load_ai_config(ROOT / "configs/ai_pilot_30d.yaml")
    bad["training"]["dtype"] = "float32"
    rejected = False
    try:
        validate_training_config(bad)
    except ValueError:
        rejected = True
    bad2 = load_ai_config(ROOT / "configs/ai_pilot_30d.yaml")
    bad2["training"]["device"] = "mps"
    rejected2 = False
    try:
        validate_training_config(bad2)
    except ValueError:
        rejected2 = True
    check("training_rejects_float32_and_mps", rejected and rejected2)


def probe_d039_operating_characteristics() -> None:
    """Approximate operating characteristics of the v0.5 vs equivalence rules.

    Total per-run slope SD calibrated to the observed 6-seed analog (learned E SD
    ~4.9e-4 m/s), decomposed into trial-level vs trajectory-cluster components.
    Normal-approximation CIs (formal gate uses percentile bootstraps).  Assessment
    aid only; illustrates why the cluster CI requirement in D039 matters.
    """
    rng = np.random.default_rng(20261221)
    s_total = 4.9e-4
    n_rep = 20000
    decomp = {
        "trial_only": (s_total, 0.0),
        "balanced": (s_total / math.sqrt(2), s_total / math.sqrt(2)),
        "cluster_heavy": (0.35 * s_total, math.sqrt(s_total**2 - (0.35 * s_total) ** 2)),
    }
    mus = (0.0, 2.0e-4, 4.0e-4, 8.0e-4, 1.2e-3, 1.6e-3, 2.0e-3, 2.5e-3)
    all_rows = {}
    for dname, (sig_t, sig_c) in decomp.items():
        rows = []
        for mu in mus:
            cl = rng.normal(mu, sig_c, size=(n_rep, 5))
            y = cl[:, :, None] + rng.normal(0.0, sig_t, size=(n_rep, 5, 10))
            vals = y.reshape(n_rep, 50)
            mean = vals.mean(axis=1)
            se_t = vals.std(axis=1, ddof=1) / math.sqrt(50)
            ci_t_lo, ci_t_hi = mean - 1.96 * se_t, mean + 1.96 * se_t
            clm = y.mean(axis=2)
            se_c = clm.std(axis=1, ddof=1) / math.sqrt(5)
            ci_c_lo, ci_c_hi = mean - 1.96 * se_c, mean + 1.96 * se_c
            mag = np.abs(mean) <= 0.002
            p05 = mag & (ci_t_lo <= 0) & (ci_t_hi >= 0)
            peq = mag & (ci_t_lo > -0.002) & (ci_t_hi < 0.002) & (ci_c_lo > -0.002) & (ci_c_hi < 0.002)
            rows.append({"true_mean_m_s": mu, "v05_pass_prob": float(p05.mean()),
                         "equivalence_pass_prob": float(peq.mean())})
        all_rows[dname] = rows
    results["numbers"]["d039_operating_characteristics"] = {
        "assumptions": {"total_slope_sd_m_s": s_total, "decompositions": {
            k: {"sigma_trial_m_s": v[0], "sigma_cluster_m_s": v[1]} for k, v in decomp.items()},
            "n_trials": 50, "n_clusters": 5, "replicates": n_rep,
            "note": "normal-approximation CIs; formal gate uses percentile bootstrap. "
                    "Trial-only bootstrap ignores trajectory clustering and undercovers when "
                    "cluster effects are material; the D039 rule also requires the cluster CI."},
        "rows": all_rows,
    }
    rows = all_rows["balanced"]
    row4 = next(r for r in rows if abs(r["true_mean_m_s"] - 4e-4) < 1e-12)
    check("d039_equivalence_power_at_observed_slope",
          row4["equivalence_pass_prob"] > 0.95 and row4["v05_pass_prob"] < 0.3,
          f"true mean=4e-4: equv pass={row4['equivalence_pass_prob']:.3f}, v0.5 pass={row4['v05_pass_prob']:.3f}")
    row0 = rows[0]
    check("d039_equivalence_false_failure_at_zero_low",
          row0["equivalence_pass_prob"] > 0.95,
          f"true mean=0: equv pass={row0['equivalence_pass_prob']:.3f}")
    row25 = rows[-1]
    check("d039_both_fail_at_2p5e-3", row25["v05_pass_prob"] < 0.02 and row25["equivalence_pass_prob"] < 0.02)
    results["numbers"]["d039_practical"] = {
        "bound_m_s": 0.002,
        "drift_over_240s_m": 240.0 * 0.002,
        "drift_over_60s_m": 60.0 * 0.002,
        "aided_2d_floor_m_30d_6seed": 0.64,
        "aided_2d_threshold_m": 1.0,
    }


if __name__ == "__main__":
    probe_d033()
    probe_d039_operating_characteristics()
    out = ROOT / "artifacts/critic/probe_d033_d039_stats_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
