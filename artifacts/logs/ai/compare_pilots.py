"""Paired pilot-scale comparison of the 31-D primary and 30-D ablation checkpoints.

Reads the two pilot runs (same data seeds/protocol) and computes:
* per-seed and aggregate pre-registered 120 s validation metrics for initial/best;
* paired 31-D-minus-30-D differences on the 6 shared validation seeds;
* 300 s fully-aided and 300 s/60 s-outage validation-seed analog summaries from
  each run's burnin_validation.json;
* checkpoint hashes, parameter counts, training wall time and learning diagnostics.

No verification seed is used.  The six validation seeds were also used for model
selection for both runs, so the paired comparison is pilot/exploratory, not an
independent architecture test.

Errors use the frozen convention e = true - estimate (contracts §3, D003,
verification §4.4); M-1 corrected.  No signed slope/error is computed here; the
comparison metrics are loss/RMS (sign-invariant).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from dlkf.nn.checkpoints import load_checkpoint, load_policy
from dlkf.nn.config import (
    load_ai_config,
    load_filter_config,
    load_sim_config_file,
    validation_seed_pairs,
)
from dlkf.nn.data import build_trajectory_pool, gather_batch
from dlkf.nn.evaluate import run_batch
from dlkf.nn.losses import geodesic_attitude_angle, outage_interval_mask, smooth_l1_mean
from dlkf.nn.model import count_parameters

torch.set_num_threads(4)
RUNS = {
    "pilot_31d": "configs/ai_pilot_31d.yaml",
    "pilot_30d": "configs/ai_pilot_30d.yaml",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rms_norm(x: torch.Tensor) -> float:
    """RMS of the L2 norm over the last dimension, averaged over all leading entries."""
    return float(torch.sqrt(torch.mean(torch.sum(x.double() ** 2, dim=-1))).item())


def rms_scalar(x: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(x.double() ** 2)).item())


def validation_per_seed(cfg, ckpt_path: Path):
    """Run the configured 120 s validation protocol and return per-seed + aggregate metrics."""
    fc = load_filter_config(cfg)
    sc = load_sim_config_file(cfg)
    vcfg = cfg["data"]["validation"]
    geom, trial = validation_seed_pairs(cfg["data"])
    length_s = float(vcfg["length_s"])
    outage = [[float(a), float(b)] for a, b in vcfg.get("outage_intervals_s", [])]
    stride = float(vcfg.get("stride_s", 1.0))
    pool = build_trajectory_pool(
        sc, fc, role="validation", geometry_seeds=geom, trial_seeds=trial,
        length_s=length_s, start_mode="zero",
    )
    batch = gather_batch(pool, list(range(len(pool))), length_s=length_s)
    policy = load_policy(ckpt_path)
    policy.eval()
    with torch.no_grad():
        res = run_batch(policy, batch, fc, outage_intervals=outage, stride_s=stride)
    p_err = batch["truth_p"] - res.p_ned  # frozen e = true - estimate
    v_err = batch["truth_v"] - res.v_ned
    ang = geodesic_attitude_angle(batch["truth_q"], res.q_nb)
    t = batch["t_imu"]
    outage_m = outage_interval_mask(t, outage)
    aid_m = ~outage_m
    B = int(p_err.shape[0])
    per = {
        "geometry_seeds": [int(x) for x in geom],
        "trial_seeds": [int(x) for x in trial],
        "loss_position": [], "loss_velocity": [], "loss_attitude": [],
        "loss_total_unweighted": [],
        "outage_pos2d_rms_m": [], "outage_pos3d_rms_m": [], "outage_vel3d_rms_m_s": [],
        "outage_att_rms_rad": [],
        "aided_pos2d_rms_m": [], "aided_vel3d_rms_m_s": [], "aided_att_rms_rad": [],
    }
    for i in range(B):
        lp = float(smooth_l1_mean(p_err[i], 1.0).item())
        lv = float(smooth_l1_mean(v_err[i], 1.0).item())
        lh = float(smooth_l1_mean(ang[i], 1.0).item())
        per["loss_position"].append(lp)
        per["loss_velocity"].append(lv)
        per["loss_attitude"].append(lh)
        per["loss_total_unweighted"].append(lp + lv + lh)
        for name, mask in (("outage", outage_m), ("aided", aid_m)):
            pe = p_err[i, mask, :]
            ve = v_err[i, mask, :]
            at = ang[i, mask]
            per[f"{name}_pos2d_rms_m"].append(rms_norm(pe[..., :2]))
            per[f"{name}_vel3d_rms_m_s"].append(rms_norm(ve))
            per[f"{name}_att_rms_rad"].append(rms_scalar(at))
            if name == "outage":
                per["outage_pos3d_rms_m"].append(rms_norm(pe))
    agg = {
        "loss_position": float(smooth_l1_mean(p_err, 1.0).item()),
        "loss_velocity": float(smooth_l1_mean(v_err, 1.0).item()),
        "loss_attitude": float(smooth_l1_mean(ang, 1.0).item()),
    }
    agg["loss_total_unweighted"] = (
        agg["loss_position"] + agg["loss_velocity"] + agg["loss_attitude"]
    )
    for name, mask in (("outage", outage_m), ("aided", aid_m)):
        agg[f"{name}_pos2d_rms_m"] = rms_norm(p_err[:, mask, :2])
        agg[f"{name}_pos3d_rms_m"] = rms_norm(p_err[:, mask, :])
        agg[f"{name}_vel3d_rms_m_s"] = rms_norm(v_err[:, mask, :])
        agg[f"{name}_att_rms_rad"] = rms_scalar(ang[:, mask])
    return {
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "per_seed": per,
        "aggregate": agg,
        "policy_call_count": int(res.policy_call_count),
        "active_updates": int(res.updates["active"].sum().item()),
        "note": "120 s validation, fixed outage [60,90) s, stride 1, seeds 9601-9606/9701-9706",
    }


def paired(a, b, *, lower_is_better=True):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b  # 31-D minus 30-D
    rng = np.random.default_rng(20261220)
    boot = np.asarray([diff[rng.integers(0, len(diff), size=len(diff))].mean() for _ in range(10000)])
    better = int(np.sum(diff < 0)) if lower_is_better else int(np.sum(diff > 0))
    return {
        "metric_31d": [float(x) for x in a],
        "metric_30d": [float(x) for x in b],
        "diff_31d_minus_30d": [float(x) for x in diff],
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "n_31d_better": better,
        "n_seeds": int(diff.size),
        "bootstrap_ci95_mean_diff": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "direction": "lower is better" if lower_is_better else "higher is better",
        "note": "paired over the 6 shared validation seeds; both models were selected on these "
                "seeds, so exploratory only (not an independent architecture test)",
    }


def main():
    out = {
        "description": "Pilot-scale 31-D primary vs 30-D ablation comparison (A/B on identical validation seeds).",
        "validation_seeds": {"geometry": list(range(9601, 9607)), "trial": list(range(9701, 9707))},
        "runs": {},
        "caveats": [
            "Pilot-scale only: 100 x 60 s training windows, 80 epochs, batch 50, CPU float64.",
            "Both models used the same training/validation seeds and protocol; the 31-D primary "
            "is the approved D006 extension, the 30-D ablation bypasses the CNN.",
            "The six validation seeds were used for model selection for both runs; the paired "
            "comparison is exploratory, not an independent test. Verification seeds are untouched.",
            "Training/validation windows start at t=0 and last 60 s (D035 deviations); verification "
            "uses 300 s trajectories, 60 s outages and later manoeuvres, so this comparison does "
            "not establish paper-scale or out-of-distribution performance.",
            "One training run per architecture: architecture differences are confounded with "
            "optimisation randomness and cannot be separated with statistical confidence.",
        ],
        "paired_best_31_vs_30": {},
    }
    for run_id, config_rel in RUNS.items():
        cfg = load_ai_config(ROOT / config_rel)
        ckdir = ROOT / "artifacts/checkpoints/ai" / run_id
        logdir = ROOT / "artifacts/logs/ai" / run_id
        summary = json.loads((logdir / "summary.json").read_text())
        burn = json.loads((logdir / "burnin_validation.json").read_text())
        diag_path = logdir / "checkpoint_learning_diagnostics.json"
        diag = json.loads(diag_path.read_text()) if diag_path.exists() else None
        per_initial = validation_per_seed(cfg, ckdir / "initial.pt")
        per_best = validation_per_seed(cfg, ckdir / "best.pt")
        (logdir / "validation_per_seed_120s.json").write_text(json.dumps({
            "initial": per_initial, "best": per_best,
        }, indent=2, sort_keys=True) + "\n")
        ck_best = load_checkpoint(ckdir / "best.pt")
        model_cfg = cfg["model"]
        count = count_parameters(load_policy(ckdir / "best.pt"))
        out["runs"][run_id] = {
            "config": config_rel,
            "input_mode": str(model_cfg["input_mode"]),
            "architecture": {
                "cnn_enabled": str(model_cfg["input_mode"]) == "31",
                "parameter_count": count,
                "lstm_input_dim": 31 if str(model_cfg["input_mode"]) == "31" else 30,
            },
            "training": {
                "epochs_completed": summary["epochs_completed"],
                "global_steps": summary["global_steps"],
                "batch_size": summary["batch_size"],
                "dataset_trajectories": summary["dataset_trajectories"],
                "trajectory_length_s": summary["trajectory_length_s"],
                "dataset_simulated_hours": summary["dataset_simulated_hours"],
                "wall_seconds_total": summary["wall_seconds_total"],
                "best_epoch": summary["best_epoch"],
                "best_metric": summary["best_metric"],
                "selection_metric": summary["selection_metric"],
                "paper_scale": summary["paper_scale"],
                "config_hash": summary["config_hash"],
                "ai_code_sha256": summary["environment"]["ai_code_sha256"],
            },
            "checkpoints": {
                "best": {"path": f"artifacts/checkpoints/ai/{run_id}/best.pt",
                         "sha256": sha256(ckdir / "best.pt")},
                "last": {"path": f"artifacts/checkpoints/ai/{run_id}/last.pt",
                         "sha256": sha256(ckdir / "last.pt")},
                "initial": {"path": f"artifacts/checkpoints/ai/{run_id}/initial.pt",
                            "sha256": sha256(ckdir / "initial.pt")},
            },
            "best_checkpoint_metadata": {
                "best_epoch": ck_best.get("best_epoch"),
                "best_metric": ck_best.get("best_metric"),
            },
            "validation_120s_per_seed": {"initial": per_initial, "best": per_best},
            "burnin_120s_and_300s": burn["policies"],
            "learning_diagnostics": diag,
        }

    a = out["runs"]["pilot_31d"]
    b = out["runs"]["pilot_30d"]
    a_best = a["validation_120s_per_seed"]["best"]["per_seed"]
    b_best = b["validation_120s_per_seed"]["best"]["per_seed"]
    for metric in ("loss_total_unweighted", "outage_pos2d_rms_m", "aided_pos2d_rms_m",
                   "loss_position", "loss_velocity", "loss_attitude"):
        out["paired_best_31_vs_30"][f"120s_{metric}"] = paired(a_best[metric], b_best[metric])
    # initial policies should be behaviourally identical (K_init and zero correction)
    a_init = a["validation_120s_per_seed"]["initial"]["per_seed"]
    b_init = b["validation_120s_per_seed"]["initial"]["per_seed"]
    out["initial_policy_parity"] = {
        "max_abs_diff_aggregate_120s_loss": float(abs(
            a["validation_120s_per_seed"]["initial"]["aggregate"]["loss_total_unweighted"]
            - b["validation_120s_per_seed"]["initial"]["aggregate"]["loss_total_unweighted"]
        )),
        "max_abs_diff_per_seed_loss": float(np.max(np.abs(
            np.asarray(a_init["loss_total_unweighted"]) - np.asarray(b_init["loss_total_unweighted"])
        ))),
        "note": "both initial policies output K_init and zero correction; expected identical",
    }
    # 300 s analog paired comparisons (per-run lists from burnin reports)
    for name in ("best", "initial"):
        a_300 = a["burnin_120s_and_300s"][name]["validation_300s_fully_aided"]
        b_300 = b["burnin_120s_and_300s"][name]["validation_300s_fully_aided"]
        out["paired_best_31_vs_30"][f"300s_{name}_aided_pos2d_rms_m"] = paired(
            a_300["per_run_pos2d_rms_m"], b_300["per_run_pos2d_rms_m"]
        )
        ao = a["burnin_120s_and_300s"][name]["validation_300s_outage_120_180"]["outage"]
        bo = b["burnin_120s_and_300s"][name]["validation_300s_outage_120_180"]["outage"]
        out["paired_best_31_vs_30"][f"300s_{name}_outage_pos2d_rms_m"] = paired(
            ao["per_run_pos2d_rms_m"], bo["per_run_pos2d_rms_m"]
        )

    # learning diagnostics summary is already attached; add architecture deltas
    out["architecture_delta"] = {
        "parameter_count_31d": a["architecture"]["parameter_count"],
        "parameter_count_30d": b["architecture"]["parameter_count"],
        "delta_parameters": a["architecture"]["parameter_count"] - b["architecture"]["parameter_count"],
        "delta_wall_seconds": a["training"]["wall_seconds_total"] - b["training"]["wall_seconds_total"],
        "delta_best_validation_loss": a["training"]["best_metric"] - b["training"]["best_metric"],
    }
    out_path = ROOT / "artifacts/logs/ai/pilot_comparison.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", out_path)
    for run_id in ("pilot_31d", "pilot_30d"):
        r = out["runs"][run_id]
        print(run_id, "mode", r["input_mode"], "params", r["architecture"]["parameter_count"],
              "wall", round(r["training"]["wall_seconds_total"], 1),
              "best epoch", r["training"]["best_epoch"],
              "best loss", round(r["training"]["best_metric"], 6))
        print("  120s back-check best loss", round(r["validation_120s_per_seed"]["best"]["aggregate"]["loss_total_unweighted"], 6),
              "initial", round(r["validation_120s_per_seed"]["initial"]["aggregate"]["loss_total_unweighted"], 6))
    for k, v in out["paired_best_31_vs_30"].items():
        print(k, "mean_diff", round(v["mean_diff"], 6), "31 better", v["n_31d_better"], "/", v["n_seeds"],
              "CI", [round(x, 6) for x in v["bootstrap_ci95_mean_diff"]])


if __name__ == "__main__":
    main()
