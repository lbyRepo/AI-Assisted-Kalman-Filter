"""Post-pilot diagnostics: burn-in metrics, 300 s fully-aided analog, K_init comparison.

Validation seeds 9601-9606 / 9701-9706 only (9000-9999); never verification seeds.
This script is analysis evidence, not training; it does not modify the model or data.
Errors/slopes use the frozen convention e = true - estimate (contracts §3, D003,
verification §4.4).  Original estimate-truth outputs are archived under
artifacts/logs/ai/errata_M1_estimate_minus_truth/ (M-1 erratum).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from dlkf.nn.checkpoints import load_checkpoint, load_policy
from dlkf.nn.config import load_ai_config, load_filter_config, load_sim_config_file, validation_seed_pairs
from dlkf.nn.data import TrajectoryPool, build_trajectory_pool, gather_batch, make_trajectory_sample
from dlkf.nn.evaluate import run_batch
from dlkf.nn.losses import geodesic_attitude_angle


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rms_norm(x: torch.Tensor, mask: torch.Tensor) -> float:
    """RMS of the norm of x (B,T,3) over runs and masked time."""
    sel = x[:, mask, :]
    return float(torch.sqrt(torch.mean(torch.sum(sel ** 2, dim=-1))).item())


def run_pool(policy, pool, length_s, outage_intervals, stride_s=1.0):
    batch = gather_batch(pool, list(range(len(pool))), length_s=length_s)
    policy.eval()
    with torch.no_grad():
        res = run_batch(policy, batch, tiny_filter_cfg, outage_intervals=outage_intervals,
                        stride_s=stride_s)
    return batch, res


def drift_stats(t: torch.Tensor, p_err: torch.Tensor, mask: torch.Tensor) -> dict:
    # split [60,180), [180,300)
    m1 = (t >= 60.0) & (t < 180.0)
    m_lo = (t >= 180.0) & (t < 300.0)
    r1 = rms_norm(p_err[..., :2], m1)
    r2 = rms_norm(p_err[..., :2], m_lo)
    slopes = []
    tt = t[(t >= 60.0) & (t < 300.0)]
    tc = tt - tt.mean()
    for b in range(p_err.shape[0]):
        for axis in (0, 1):
            y = p_err[b, (t >= 60.0) & (t < 300.0), axis]
            slopes.append(float((tc * y).sum().item() / (tc * tc).sum().item()))
    slopes = np.asarray(slopes).reshape(p_err.shape[0], 2)
    mean_slopes = slopes.mean(axis=0)
    rng = np.random.default_rng(20261220)
    boot = []
    for _ in range(10000):
        idx = rng.integers(0, p_err.shape[0], size=p_err.shape[0])
        boot.append(slopes[idx].mean(axis=0))
    boot = np.asarray(boot)
    return {
        "first_half_pos2d_rms_m": r1,
        "second_half_pos2d_rms_m": r2,
        "half_split_bound_m": 1.5 * r1 + 0.1,
        "mean_slopes_m_s": [float(x) for x in mean_slopes],
        "bootstrap_ci95_m_s": {
            "N": [float(x) for x in np.percentile(boot[:, 0], [2.5, 97.5])],
            "E": [float(x) for x in np.percentile(boot[:, 1], [2.5, 97.5])],
        },
    }


def summarize_gate_analog(policy, pool, geom, trial):
    # 300 s fully aided: score after 60 s burn-in per verification protocol §4.6
    t = gather_batch(pool, list(range(len(pool))), length_s=300.0)["t_imu"]
    mask = t >= 60.0
    base, res = run_pool(policy, pool, 300.0, None)
    p_err = base["truth_p"] - res.p_ned  # frozen e = true - estimate
    v_err = base["truth_v"] - res.v_ned
    ang = geodesic_attitude_angle(base["truth_q"], res.q_nb)
    m = mask
    out = {
        "aggregate_pos2d_rms_m": rms_norm(p_err[..., :2], m),
        "aggregate_pos3d_rms_m": rms_norm(p_err, m),
        "aggregate_vel3d_rms_m_s": rms_norm(v_err, m),
        "aggregate_att_geodesic_rms_rad": float(torch.sqrt(torch.mean(ang[:, m] ** 2)).item()),
        "per_run_pos2d_rms_m": [float(x) for x in torch.sqrt(torch.mean(p_err[:, m, :2] ** 2, dim=(1, 2)))],
        "per_run_max_pos2d_m": [float(x) for x in torch.linalg.vector_norm(p_err[:, m, :2], dim=-1).max(dim=1).values],
        "max_pos2d_m": float(torch.linalg.vector_norm(p_err[:, m, :2], dim=-1).max().item()),
        "all_finite": bool(torch.isfinite(res.p_ned).all().item()),
        "drift": drift_stats(base["t_imu"], p_err, torch.ones_like(m)),
        "geometry_seeds": list(map(int, geom)),
        "trial_seeds": list(map(int, trial)),
    }
    thresholds = {
        "aggregate_2d_rms_m": 1.0, "aggregate_3d_rms_m": 1.5,
        "aggregate_velocity_rms_m_s": 0.20, "aggregate_attitude_rms_rad": 0.03,
        "per_run_2d_rms_m": 2.0, "max_2d_error_m": 5.0,
        "drift_half_split_factor": 1.5, "drift_half_split_margin_m": 0.1,
        "drift_mean_slope_abs_m_s": 0.002,
    }
    checks = {
        "pos2d<=1.0": out["aggregate_pos2d_rms_m"] <= 1.0,
        "pos3d<=1.5": out["aggregate_pos3d_rms_m"] <= 1.5,
        "vel3d<=0.20": out["aggregate_vel3d_rms_m_s"] <= 0.20,
        "att<=0.03": out["aggregate_att_geodesic_rms_rad"] <= 0.03,
        "per_run_2d<=2.0": max(out["per_run_pos2d_rms_m"]) <= 2.0,
        "max_2d<=5.0": out["max_pos2d_m"] <= 5.0,
        "drift_half_split": out["drift"]["second_half_pos2d_rms_m"] <= out["drift"]["half_split_bound_m"],
        "mean_slope_N<=0.002": abs(out["drift"]["mean_slopes_m_s"][0]) <= 0.002,
        "mean_slope_E<=0.002": abs(out["drift"]["mean_slopes_m_s"][1]) <= 0.002,
        "slope_CI_N_contains_0": out["drift"]["bootstrap_ci95_m_s"]["N"][0] <= 0 <= out["drift"]["bootstrap_ci95_m_s"]["N"][1],
        "slope_CI_E_contains_0": out["drift"]["bootstrap_ci95_m_s"]["E"][0] <= 0 <= out["drift"]["bootstrap_ci95_m_s"]["E"][1],
    }
    out["indicative_threshold_checks"] = checks
    out["all_indicative_checks_pass"] = all(checks.values())
    out["thresholds"] = thresholds
    out["note"] = ("Validation-seed analog on 6 runs (9601-9606/9701-9706), not the 50-run "
                   "verification gate; 300 s fully-aided run scored on [60,300) s.")
    return out


def summarize_outage_300(policy, pool):
    batch, res = run_pool(policy, pool, 300.0, [[120.0, 180.0]])
    t = batch["t_imu"]
    p_err = batch["truth_p"] - res.p_ned  # frozen e = true - estimate
    v_err = batch["truth_v"] - res.v_ned
    ang = geodesic_attitude_angle(batch["truth_q"], res.q_nb)
    out_m = (t >= 120.0) & (t < 180.0)
    pre_m = (t >= 60.0) & (t < 120.0)
    post_m = (t >= 180.0) & (t < 300.0)
    out = {
        "outage": {
            "pos2d_rms_m": rms_norm(p_err[..., :2], out_m),
            "pos3d_rms_m": rms_norm(p_err, out_m),
            "vel3d_rms_m_s": rms_norm(v_err, out_m),
            "att_geodesic_rms_rad": float(torch.sqrt(torch.mean(ang[:, out_m] ** 2)).item()),
            "per_run_pos2d_rms_m": [float(x) for x in torch.sqrt(torch.mean(p_err[:, out_m, :2] ** 2, dim=(1, 2)))],
            "max_pos2d_m": float(torch.linalg.vector_norm(p_err[:, out_m, :2], dim=-1).max().item()),
            "final_pos2d_m": [float(x) for x in torch.linalg.vector_norm(p_err[:, out_m, :2], dim=-1)[:, -1]],
        },
        "pre_outage_aided_60_120": {
            "pos2d_rms_m": rms_norm(p_err[..., :2], pre_m),
            "pos3d_rms_m": rms_norm(p_err, pre_m),
            "vel3d_rms_m_s": rms_norm(v_err, pre_m),
            "att_geodesic_rms_rad": float(torch.sqrt(torch.mean(ang[:, pre_m] ** 2)).item()),
        },
        "post_outage_aided_180_300": {
            "pos2d_rms_m": rms_norm(p_err[..., :2], post_m),
            "pos3d_rms_m": rms_norm(p_err, post_m),
            "vel3d_rms_m_s": rms_norm(v_err, post_m),
            "att_geodesic_rms_rad": float(torch.sqrt(torch.mean(ang[:, post_m] ** 2)).item()),
        },
        "all_finite": bool(torch.isfinite(res.p_ned).all().item()),
        "note": "Validation-seed analog (6 runs) with fixed outage [120,180) s; not verification seeds.",
    }
    return out


def main():
    global tiny_filter_cfg
    cfg = load_ai_config(ROOT / "configs/ai_pilot_30d.yaml")
    tiny_filter_cfg = load_filter_config(cfg)
    sc = load_sim_config_file(cfg)
    geom, trial = validation_seed_pairs(cfg["data"])
    pools = {
        120.0: build_trajectory_pool(sc, tiny_filter_cfg, role="validation", geometry_seeds=geom,
                                     trial_seeds=trial, length_s=120.0, start_mode="zero"),
    }
    # 300 s validation windows: build samples directly because the pool helper's
    # zero-start path is only used with length < template duration.  t=0 alignment,
    # no history (start=0), same data-only protocol as verification.
    samples300 = [
        make_trajectory_sample(sc, tiny_filter_cfg, role="validation", geometry_seed=int(g),
                               trial_seed=int(t), start_time_s=0.0, length_s=300.0,
                               alignment_history_s=1.0)
        for g, t in zip(geom, trial)
    ]
    pools[300.0] = TrajectoryPool(
        role="validation", length_s=300.0, samples=samples300, start_mode="zero",
        start_rng_seed=None, alignment_history_s=1.0, imu_rate_hz=float(sc.imu_rate_hz),
        gnss_rate_hz=float(sc.gnss.rate_hz),
    )
    result = {
        "run": "pilot_30d",
        "sign_convention": "e = true - estimate (contracts §3, D003, verification §4.4; M-1 corrected)",
        "errata_M1_archive": "artifacts/logs/ai/errata_M1_estimate_minus_truth/ (original estimate-truth outputs)",
        "validation_seeds": {"geometry": list(map(int, geom)), "trial": list(map(int, trial))},
        "policies": {},
    }
    for name, path in (("initial", ROOT / "artifacts/checkpoints/ai/pilot_30d/initial.pt"),
                       ("best", ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt")):
        ckpt = load_checkpoint(path)
        policy = load_policy(path)
        entry = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha256(path),
            "best_epoch": ckpt.get("best_epoch"),
            "best_metric": ckpt.get("best_metric"),
            "ai_code_sha256": ckpt.get("environment", {}).get("ai_code_sha256"),
            "git_commit": ckpt.get("environment", {}).get("git_commit"),
        }
        # 120 s validation protocol with 30 s outage; burn-in variants
        batch120, res120 = run_pool(policy, pools[120.0], 120.0, [[60.0, 90.0]])
        t120 = batch120["t_imu"]
        p_err = batch120["truth_p"] - res120.p_ned  # frozen e = true - estimate
        v_err = batch120["truth_v"] - res120.v_ned
        ang = geodesic_attitude_angle(batch120["truth_q"], res120.q_nb)
        masks120 = {
            "all_0_120": torch.ones_like(t120, dtype=torch.bool),
            "post_burnin_60_120": t120 >= 60.0,
            "post_outage_aided_90_120": t120 >= 90.0,
            "pre_outage_0_60": t120 < 60.0,
        }
        vals = {}
        for k, m in masks120.items():
            vals[k] = {
                "pos2d_rms_m": rms_norm(p_err[..., :2], m),
                "pos3d_rms_m": rms_norm(p_err, m),
                "vel3d_rms_m_s": rms_norm(v_err, m),
                "att_geodesic_rms_rad": float(torch.sqrt(torch.mean(ang[:, m] ** 2)).item()),
            }
        entry["validation_120s_outage_60_90"] = vals
        entry["validation_300s_fully_aided"] = summarize_gate_analog(policy, pools[300.0], geom, trial)
        entry["validation_300s_outage_120_180"] = summarize_outage_300(policy, pools[300.0])
        result["policies"][name] = entry
    outpath = ROOT / "artifacts/logs/ai/pilot_30d/burnin_validation.json"
    outpath.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("wrote", outpath)
    for name in ("initial", "best"):
        p = result["policies"][name]
        gate = p["validation_300s_fully_aided"]
        print(name, "300s aided [60,300): 2D", round(gate["aggregate_pos2d_rms_m"], 4),
              "3D", round(gate["aggregate_pos3d_rms_m"], 4),
              "V", round(gate["aggregate_vel3d_rms_m_s"], 4),
              "att", round(gate["aggregate_att_geodesic_rms_rad"], 4),
              "all_checks", gate["all_indicative_checks_pass"])
        o = p["validation_300s_outage_120_180"]["outage"]
        print(name, "300s outage [120,180): 2D", round(o["pos2d_rms_m"], 3), "3D", round(o["pos3d_rms_m"], 3),
              "att", round(o["att_geodesic_rms_rad"], 4))


if __name__ == "__main__":
    main()
