#!/usr/bin/env python3
"""Gate M preparation: read-only analysis of the frozen Gate V evidence.

No simulations, training, tuning, or verification/AI file writes.  All inputs are
frozen artifacts under artifacts/verification/mc and artifacts/logs/ai, plus the
frozen configs.  Produces a machine-readable evidence/summary used by the Gate M
preparation note and later mechanism work.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MC = ROOT / "artifacts" / "verification" / "mc"
OUT = ROOT / "artifacts" / "logs" / "nav_gate_m_frozen_analysis.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms2(arr):
    return float(np.sqrt(np.mean(arr[:, 0] ** 2 + arr[:, 1] ** 2)))


def rms3(arr):
    return float(np.sqrt(np.mean(np.sum(arr ** 2, axis=1))))


def fig_windows(base: Path):
    rows = []
    for f in sorted(glob.glob(str(base / "trial*.npz"))):
        name = os.path.basename(f)[:-4]
        parts = name.split("_")
        trial = int(parts[0][5:])
        filt = parts[2]
        z = np.load(f, allow_pickle=True)
        t = z["t_fig"]
        dp = z["dp_fig"]
        dv = z["dv_fig"]
        dpsi = z["dpsi_fig"]
        def m(a, b):
            return (t >= a) & (t < b)
        rows.append({
            "trial_index": trial, "filter": filt,
            "pos2d_pre_60_120": rms2(dp[m(60, 120)]),
            "pos2d_outage_120_180": rms2(dp[m(120, 180)]),
            "pos2d_post_180_240": rms2(dp[m(180, 240)]),
            "pos2d_early_120_121": rms2(dp[m(120, 121)]),
            "pos2d_late_179_180": rms2(dp[m(179, 180)]),
            "att_pre_60_120": rms3(dpsi[m(60, 120)]),
            "att_start_120_121": rms3(dpsi[m(120, 121)]),
            "att_outage_120_180": rms3(dpsi[m(120, 180)]),
            "att_end_179_180": rms3(dpsi[m(179, 180)]),
            "att_post_180_240": rms3(dpsi[m(180, 240)]),
            "vel_pre_60_120": rms3(dv[m(60, 120)]),
            "vel_end_179_180": rms3(dv[m(179, 180)]),
            "pos2d_early_0_60": rms2(dp[m(0, 60)]),
            "pos2d_mid_120_240": rms2(dp[m(120, 240)]),
            "pos2d_late_240_300": rms2(dp[m(240, 300)]),
            "att_60_120": rms3(dpsi[m(60, 120)]),
            "att_120_240": rms3(dpsi[m(120, 240)]),
            "att_240_300": rms3(dpsi[m(240, 300)]),
            "vel_60_120": rms3(dv[m(60, 120)]),
            "vel_240_300": rms3(dv[m(240, 300)]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    outage_summary = json.loads((MC / "mc_outage_summary.json").read_text())
    fa_summary = json.loads((MC / "fully_aided_sim_summary.json").read_text())
    paired = pd.read_csv(MC / "mc_paired_trials.csv")
    outage = pd.read_csv(MC / "outage_trials.csv")
    fa = pd.read_csv(MC / "fully_aided_trials.csv")
    run_out = json.loads((MC / "run_info_outage.json").read_text())
    run_fa = json.loads((MC / "run_info_fully_aided.json").read_text())

    oc = outage[outage["filter"] == "conventional"]
    ol = outage[outage["filter"] == "learned"]
    fc = fa[fa["filter"] == "conventional"]
    fl = fa[fa["filter"] == "learned"]

    # Independent recomputation checks against the frozen summaries.
    checks = {
        "outage_conv_mean_2d_matches_summary": abs(oc["rms_2d_m"].mean() - outage_summary["filters"]["conventional"]["mean_primary_2d_rms_m"]) < 1e-9,
        "outage_learned_mean_2d_matches_summary": abs(ol["rms_2d_m"].mean() - outage_summary["filters"]["learned"]["mean_primary_2d_rms_m"]) < 1e-9,
        "fully_aided_conv_mean_2d_matches_summary": abs(fc["rms_2d_m"].mean() - fa_summary["filters"]["conventional"]["mean_primary_2d_rms_m"]) < 1e-9,
        "fully_aided_learned_mean_2d_matches_summary": abs(fl["rms_2d_m"].mean() - fa_summary["filters"]["learned"]["mean_primary_2d_rms_m"]) < 1e-9,
        "paired_difference_mean_matches_summary": abs(paired["difference_learned_minus_conventional"].mean() - outage_summary["paired_primary"]["mean_difference"]) < 1e-9,
        "win_count_matches_summary": int(paired["win_learned"].sum()) == int(outage_summary["paired_primary"]["win_count"]),
        "outage_policy_calls_inside_zero": int(ol["policy_calls_inside_outage"].sum()) == 0,
        "checkpoint_sha_primary": run_out["policy"]["checkpoint_sha256"] == "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779",
    }

    # Figdata window summaries.
    outage_fig = fig_windows(MC / "figdata" / "outage")
    fa_fig = fig_windows(MC / "figdata" / "fully_aided")
    fig_summary = {}
    for name, df in (("outage", outage_fig), ("fully_aided", fa_fig)):
        fig_summary[name] = {
            f: {col: float(df[df["filter"] == f][col].mean()) for col in df.columns
                if col not in ("trial_index", "filter")}
            for f in ("conventional", "learned")
        }

    # Geometry cluster effects from the paired CSV.
    geo = {}
    for g, d in paired.groupby("geometry_seed"):
        geo[str(int(g))] = {
            "n": int(len(d)),
            "conventional_mean_outage_2d_rms_m": float(d["conventional_2d_rms_m"].mean()),
            "learned_mean_outage_2d_rms_m": float(d["learned_2d_rms_m"].mean()),
            "paired_mean_difference_m": float(d["difference_learned_minus_conventional"].mean()),
            "learned_wins": int(d["win_learned"].sum()),
        }

    # AI training/validation logs.
    ai_cfg = yaml.safe_load((ROOT / "configs" / "ai_pilot_30d.yaml").read_text())
    ai_summary = json.loads((ROOT / "artifacts/logs/ai/pilot_30d/summary.json").read_text())
    burnin = json.loads((ROOT / "artifacts/logs/ai/pilot_30d/burnin_validation.json").read_text())
    ckpt_diag = json.loads((ROOT / "artifacts/logs/ai/pilot_30d/checkpoint_learning_diagnostics.json").read_text())
    init_best = {
        pol: {
            "300s_fully_aided": {k: burnin["policies"][pol]["validation_300s_fully_aided"][k]
                                 for k in ("aggregate_pos2d_rms_m", "aggregate_pos3d_rms_m",
                                           "aggregate_vel3d_rms_m_s", "aggregate_att_geodesic_rms_rad")},
            "300s_outage_120_180": {k: burnin["policies"][pol]["validation_300s_outage_120_180"]["outage"][k]
                                    for k in ("pos2d_rms_m", "pos3d_rms_m", "att_geodesic_rms_rad", "vel3d_rms_m_s")},
            "300s_outage_pre_aided": {k: burnin["policies"][pol]["validation_300s_outage_120_180"]["pre_outage_aided_60_120"][k]
                                      for k in ("pos2d_rms_m", "att_geodesic_rms_rad", "vel3d_rms_m_s")},
        }
        for pol in ("initial", "best")
    }

    cfg_conv = yaml.safe_load((ROOT / "configs" / "nav_conventional.yaml").read_text())
    profile = yaml.safe_load((ROOT / "configs" / "nav_imu_adis16465.yaml").read_text())

    out = {
        "artifact": "Gate M preparation: frozen Gate V / AI-evidence analysis",
        "owner": "nav-engineer",
        "status": "PREPARATION ONLY — no new simulations, no training, no tuning, no writes to verification/AI files; task-6 not claimed",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_inputs": {
            "outage_summary": {"path": str((MC / "mc_outage_summary.json").relative_to(ROOT)),
                                "sha256": sha256(MC / "mc_outage_summary.json")},
            "fully_aided_summary": {"path": str((MC / "fully_aided_sim_summary.json").relative_to(ROOT)),
                                     "sha256": sha256(MC / "fully_aided_sim_summary.json")},
            "paired_trials": {"path": str((MC / "mc_paired_trials.csv").relative_to(ROOT)),
                              "sha256": sha256(MC / "mc_paired_trials.csv")},
            "outage_trials": {"path": str((MC / "outage_trials.csv").relative_to(ROOT)),
                              "sha256": sha256(MC / "outage_trials.csv")},
            "fully_aided_trials": {"path": str((MC / "fully_aided_trials.csv").relative_to(ROOT)),
                                    "sha256": sha256(MC / "fully_aided_trials.csv")},
            "checkpoint_primary_30d": {"path": "artifacts/checkpoints/ai/pilot_30d/best.pt",
                                       "sha256": sha256(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt")},
            "checkpoint_initial": {"path": "artifacts/checkpoints/ai/pilot_30d/initial.pt",
                                   "sha256": sha256(ROOT / "artifacts/checkpoints/ai/pilot_30d/initial.pt")},
            "d032_conventional_config": {"path": "configs/nav_conventional.yaml",
                                         "sha256": sha256(ROOT / "configs/nav_conventional.yaml")},
        },
        "recomputation_checks": checks,
        "primary_framing": "Honest negative for THIS pilot-scale 30-D model under the OOD 300 s / 60 s outage protocol (80 epochs; t=0-only 60 s training; D035). Not a refutation of the paper-scale claim. Primary result preserved; no rerun/retuning/architecture change/post-hoc modification.",
        "gate_v_primary": {
            "mode": "outage, 50 paired verification pairs, frozen v0.6+D039 evidence",
            "conventional_mean_2d_rms_m": float(oc["rms_2d_m"].mean()),
            "learned_mean_2d_rms_m": float(ol["rms_2d_m"].mean()),
            "paired_mean_diff_m": float(paired["difference_learned_minus_conventional"].mean()),
            "paired_trial_ci95_m": [
                outage_summary["paired_primary"]["mean_ci95_low"], outage_summary["paired_primary"]["mean_ci95_high"]],
            "paired_cluster_ci95_m": [outage_summary["paired_primary_clustered"]["mean_ci95_low"],
                                       outage_summary["paired_primary_clustered"]["mean_ci95_high"]],
            "learned_wins": int(paired["win_learned"].sum()),
            "n_trials": int(len(paired)),
            "paired_secondary": {
                "reacquisition_time_s": outage_summary["paired_secondary"]["reacquisition_time_s"],
                "pre_outage_aided_2d_rms_m": outage_summary["paired_secondary"]["pre_outage_aided_2d_rms_m"],
                "rms_3d_m": {k: outage_summary["paired_secondary"]["rms_3d_m"][k]
                              for k in ("mean_difference", "mean_ci95_low", "mean_ci95_high")},
                "attitude_rms_rad": {k: outage_summary["paired_secondary"]["attitude_rms_rad"][k]
                                      for k in ("mean_difference", "mean_ci95_low", "mean_ci95_high")},
                "velocity_rms_m_s": {k: outage_summary["paired_secondary"]["velocity_rms_m_s"][k]
                                      for k in ("mean_difference", "mean_ci95_low", "mean_ci95_high")},
            },
            "policy_calls_inside_outage_total": int(outage["policy_calls_inside_outage"].sum()),
            "per_filter_trial_metrics": {
                "conventional": {
                    "outage_2d_rms_mean": float(oc["rms_2d_m"].mean()),
                    "outage_3d_rms_mean": float(oc["rms_3d_m"].mean()),
                    "velocity_rms_mean": float(oc["velocity_rms_m_s"].mean()),
                    "attitude_rms_mean": float(oc["attitude_rms_rad"].mean()),
                    "pre_outage_aided_2d_mean": float(oc["pre_outage_aided_2d_rms_m"].mean()),
                    "max_2d_mean": float(oc["max_2d_error_m"].mean()),
                    "reacquisition_mean_s": float(oc["reacquisition_time_s"].mean()),
                    "reacquisition_median_s": float(oc["reacquisition_time_s"].median()),
                },
                "learned": {
                    "outage_2d_rms_mean": float(ol["rms_2d_m"].mean()),
                    "outage_3d_rms_mean": float(ol["rms_3d_m"].mean()),
                    "velocity_rms_mean": float(ol["velocity_rms_m_s"].mean()),
                    "attitude_rms_mean": float(ol["attitude_rms_rad"].mean()),
                    "pre_outage_aided_2d_mean": float(ol["pre_outage_aided_2d_rms_m"].mean()),
                    "max_2d_mean": float(ol["max_2d_error_m"].mean()),
                    "reacquisition_mean_s": float(ol["reacquisition_time_s"].mean()),
                    "reacquisition_median_s": float(ol["reacquisition_time_s"].median()),
                },
            },
            "geometry_clusters": geo,
        },
        "fully_aided_gate": {
            "description": "50 verification pairs, fully aided 300 s, scores 60-300 s; both filters pass v0.6 admissibility",
            "conventional": {
                "pos2d_aggregate_rms_m": fa_summary["filters"]["conventional"]["gate"]["aggregate_position_2d"]["aggregate_rms"],
                "pos3d_aggregate_rms_m": fa_summary["filters"]["conventional"]["gate"]["aggregate_position_3d"]["aggregate_rms"],
                "vel3d_aggregate_rms_m_s": fa_summary["filters"]["conventional"]["gate"]["aggregate_velocity_3d"]["aggregate_rms"],
                "attitude_aggregate_rms_rad": fa_summary["filters"]["conventional"]["gate"]["aggregate_attitude"]["aggregate_rms"],
                "gate_pass": fa_summary["filters"]["conventional"]["gate"]["pass"],
            },
            "learned": {
                "pos2d_aggregate_rms_m": fa_summary["filters"]["learned"]["gate"]["aggregate_position_2d"]["aggregate_rms"],
                "pos3d_aggregate_rms_m": fa_summary["filters"]["learned"]["gate"]["aggregate_position_3d"]["aggregate_rms"],
                "vel3d_aggregate_rms_m_s": fa_summary["filters"]["learned"]["gate"]["aggregate_velocity_3d"]["aggregate_rms"],
                "attitude_aggregate_rms_rad": fa_summary["filters"]["learned"]["gate"]["aggregate_attitude"]["aggregate_rms"],
                "gate_pass": fa_summary["filters"]["learned"]["gate"]["pass"],
            },
            "fully_aided_policy_calls_inside_outage_total": int(fa["policy_calls_inside_outage"].sum()),
            "all_policy_calls": int(fa["policy_calls"].sum()),
        },
        "figdata_time_windows": fig_summary,
        "training_adequacy": {
            "primary_30d": {
                "checkpoint_sha256": run_out["policy"]["checkpoint_sha256"],
                "input_mode": run_out["policy"]["model_config"]["input_mode"],
                "training_windows": int(ai_cfg["data"]["training"]["num_samples"]),
                "training_length_s": float(ai_cfg["data"]["length_s"]),
                "start_mode": ai_cfg["data"]["training"]["start_mode"],
                "epochs_completed": int(ai_summary["epochs_completed"]),
                "global_steps": int(ai_summary["global_steps"]),
                "batch_size": int(ai_summary["batch_size"]),
                "dataset_simulated_hours": float(ai_summary["dataset_simulated_hours"]),
                "train_sim_hours": float(ai_summary["dataset_simulated_hours"]),
                "paper_scale": bool(ai_summary["paper_scale"]),
                "outage_training_enabled_from_epoch": int(ai_cfg["training"]["outages"]["enabled_from_epoch"]),
                "outage_duration_range_s": ai_cfg["training"]["outages"]["duration_range_s"],
                "outage_start_margin_s": ai_cfg["training"]["outages"]["start_margin_s"],
                "outage_end_margin_s": ai_cfg["training"]["outages"]["end_margin_s"],
                "update_stride_range_s": ai_cfg["training"]["update_stride_s_range"],
                "validation_length_s": float(ai_cfg["data"]["validation"]["length_s"]),
                "validation_outage_intervals_s": ai_cfg["data"]["validation"]["outage_intervals_s"],
                "selection_metric": ai_cfg["training"]["selection_metric"],
                "best_epoch": int(ai_summary["best_epoch"]),
                "best_validation_metric": float(ai_summary["best_metric"]),
                "best_validation_loss_components": ai_summary["best_validation"]["loss_components"],
                "training_history_weights_epoch_69": next(
                    e["weights_mean"] for e in json.loads((ROOT / "artifacts/logs/ai/pilot_30d/history_summary.json").read_text())["epochs"] if e["epoch"] == 69),
                "validation_120s_30s_outage": {
                    "initial": json.loads((ROOT / "artifacts/logs/ai/pilot_30d/initial_validation_120s.json").read_text())["metrics"],
                    "best": json.loads((ROOT / "artifacts/logs/ai/pilot_30d/best_validation_120s.json").read_text())["metrics"],
                },
                "validation_history_metric_minima": {
                    "total_unweighted_loss": {"epoch": 69, "value": 0.82877302934576},
                    "aided_2d_rms_epoch54": 0.67511,
                    "aided_att_epoch64": 0.008706,
                    "outage_2d_epoch74": 9.408989,
                    "outage_att_epoch39": 0.009933,
                    "note": "Recorded validation.jsonl history: best overall loss epoch 69 does not minimize every attitude/outage metric; differences are small but selection is position-loss dominated.",
                },
            },
            "initial_vs_trained_300s_validation_analogs": init_best,
            "verification_gate_v_learned": {
                "fully_aided_pos2d_m": fa_summary["filters"]["learned"]["gate"]["aggregate_position_2d"]["aggregate_rms"],
                "fully_aided_att_rad": fa_summary["filters"]["learned"]["gate"]["aggregate_attitude"]["aggregate_rms"],
                "outage_pos2d_m": float(ol["rms_2d_m"].mean()),
                "note": "300 s verification horizon with 60 s outage [120,180) vs 60 s/t=0 training windows and 10-30 s training outages (D035).",
            },
        },
        "policy_initialization_and_checkpoint": {
            "K_init": ckpt_diag["K_init"],
            "trained_gain_bias_p_diag": ckpt_diag["best"]["gain_bias_p_diag"],
            "trained_gain_bias_v_diag": ckpt_diag["best"]["gain_bias_v_diag"],
            "trained_gain_bias_att_absmax": ckpt_diag["best"]["gain_bias_att_absmax"],
            "trained_gain_head_weight_fro": ckpt_diag["best"]["gain_head_weight_fro"],
            "trained_accel_head_bias": ckpt_diag["best"]["accel_head_bias"],
            "trained_gyro_head_bias": ckpt_diag["best"]["gyro_head_bias"],
            "trained_accel_head_weight_fro": ckpt_diag["best"]["accel_head_weight_fro"],
            "trained_gyro_head_weight_fro": ckpt_diag["best"]["gyro_head_weight_fro"],
            "notes": "Head weight Frobenius norms and head biases from checkpoint_learning_diagnostics.json; input-dependent head weights make these a baseline, not the full output range.",
        },
        "baseline_and_environment": {
            "d032_q_accel_bias": float(cfg_conv["q_accel_bias"]),
            "d032_q_gyro_bias": float(cfg_conv["q_gyro_bias"]),
            "d032_q_accel": float(cfg_conv["q_accel"]),
            "d032_q_gyro": float(cfg_conv["q_gyro"]),
            "d032_gate_enabled": bool(cfg_conv["gate_enabled"]),
            "conventional_fully_aided_consistency": fa_summary["conventional_consistency"],
            "d029_stress_bounds": {
                "accel_random_constant_max_m_s2": profile["accel"].get("random_turn_on_bias_max_m_s2"),
                "gyro_random_constant_max_rad_s": profile["gyro"].get("random_turn_on_bias_max_rad_s"),
                "on_off_step_accel_max_m_s2": profile["accel"]["step_bias"].get("amplitude_max"),
                "on_off_step_gyro_max_rad_s": profile["gyro"]["step_bias"].get("amplitude_max"),
            },
            "learned_state_dim": 9,
            "learned_bias_states": False,
            "note": "D032 final conventional baseline has high bias Q tuned for D029; its NEES 43.67/tail 0.412 is a known model-class deficiency (D038 closed as failed), and remains part of the frozen comparison.",
        },
        "implementation_leakage_evidence": {
            "training_geometry_seeds": [ai_cfg["data"]["training"]["geometry_seed_start"], ai_cfg["data"]["training"]["geometry_seed_start"] + ai_cfg["data"]["training"]["num_samples"] - 1],
            "training_trial_seeds": [ai_cfg["data"]["training"]["trial_seed_start"], ai_cfg["data"]["training"]["trial_seed_start"] + ai_cfg["data"]["training"]["num_samples"] - 1],
            "validation_geometry_seeds": ai_cfg["data"]["validation"]["geometry_seeds"],
            "validation_trial_seeds": ai_cfg["data"]["validation"]["trial_seeds"],
            "verification_seed_policy": "verification seeds 10000-10004 / 20000-20049 are not used in training, validation, normalization or model selection",
            "checkpoint_sha256": run_out["policy"]["checkpoint_sha256"],
            "run_info_seed_audit_note": "run_info and AI gate report/critic audit contain the seed/config trace; this preparation did not rerun simulations.",
            "primary_policy_calls_inside_outage": int(outage["policy_calls_inside_outage"].sum()),
            "fully_aided_policy_calls_inside_outage": int(fa["policy_calls_inside_outage"].sum()),
            "frozen_run_config_hashes": run_out["config_hashes"],
            "v06_protocol_sha256": outage_summary["v06_reviewed_draft_sha256"],
            "d039_reviewed_draft_sha256": outage_summary["d039_reviewed_draft_sha256"],
        },
        "hypotheses": [
            {
                "rank": 1,
                "name": "pilot-scale training and distribution shift (D035)",
                "evidence": "1.667 h training, 80 epochs/160 steps, 100x60 s t=0-only windows; outages only from epoch 40 and 10-30 s long; verification is 300 s with a 60 s outage at 120-180 s and late manoeuvres. Validation 30 s-outage 2D RMS 9.43 m vs 6-seed 300 s/60 s analog 40.85 m vs Gate V 36.14 m; K_init 300 s/60 s 186.21 m.",
                "confidence": "high",
            },
            {
                "rank": 2,
                "name": "learned 9-state model has no bias states; limited feedforward correction cannot absorb random/on-off biases",
                "evidence": "Learned filter carries [dp,dv,dpsi] only; policy correction is a 6-D body-axis signal held during outages. Available checkpoint diagnostics show small correction head biases/order ~1e-3 m/s^2 / ~1e-4 rad/s while D029 stress draws and step biases have bounds up to 0.02 m/s^2 / 0.0002 rad/s; critic dev rollout correction max ~1.1e-3-1.6e-3. Conventional has 15 states with high bias Q. Need to log per-update true bias vs learned correction and MBKF bias estimates.",
                "confidence": "medium-high (suggestive; intervention/trajectory logging pending)",
            },
            {
                "rank": 3,
                "name": "attitude/tracking deficiency inherited from training objective/selection and policy gains",
                "evidence": "Gate V fully aided learned vs conventional: pos2d 0.638 vs 0.223 m, att 0.0280 vs 0.00456 rad. In AI's 6-seed 300 s analog, initial K_init att 0.0340 rad vs trained 0.0204 rad, still worse than conventional. Learned attitude error grows over the 300 s horizon (figdata: 0.0126 rad at 60-120 s, 0.0221 at 120-240 s, 0.0317 at 240-300 s) while conventional shrinks. Training loss is adaptive-weighted; validation selection is unweighted total, dominated by position (0.791) vs attitude (4.5e-5). Critic reports ~60x attitude underweighting from the adaptive clip. Need freeze-gain/zero-correction interventions.",
                "confidence": "medium-high for the fully-aided deficit; outage contribution needs interventions",
            },
            {
                "rank": 4,
                "name": "held pre-outage state and correction plus OOD propagation",
                "evidence": "At outage start learned already has worse pre-outage 2D (0.635 vs 0.217 m mean) and attitude (0.0161 vs 0.0044 rad, figdata); during outage learned attitude grows to 0.0242 rad and velocity error to 3.65 m/s vs 2.16 m/s conventional; learned outage 2D RMS 36.14 vs 19.96 m. Since no policy calls occur in the outage, the held correction and state at outage start, plus the absence of adapting bias estimates, are the only learned-filter differences in that interval.",
                "confidence": "medium; causal decomposition pending freeze-gain/correction interventions",
            },
            {
                "rank": 5,
                "name": "known conventional-baseline deficiency does not explain the learned loss",
                "evidence": "D032 conventional baseline is NEES-inconsistent (43.67 mean, tail 0.412) and has high bias Q, yet its outage/aided position and attitude errors are much smaller. D038 failed to find a consistent fair Q/R/P0 baseline and was closed; D032 remains frozen. This is a model-class deficiency of the baseline, not evidence of implementation error or unfair tuning against the learned filter.",
                "confidence": "high (as context, not a cause of learned error)",
            },
            {
                "rank": 6,
                "name": "implementation or leakage defect",
                "evidence": "Independent recomputation of Gate V trial-level aggregates matches the frozen summaries exactly; policy calls inside outage = 0; checkpoint SHA matches the D040 primary; training/validation seeds are disjoint from verification seeds; critic audits D005/D007/outage/causality/checkpoint/leakage and report no such defect. A further dev/validation replay will be performed only after task-6 assignment (no verification seeds).",
                "confidence": "ruled out by existing audits and aggregate reproduction; final replay pending",
            },
        ],
        "planned_interventions_after_task6_assignment": {
            "constraints": "Read-only with respect to verification/AI files and the frozen verification evidence; no retraining, no tuning, no architecture change, no post-hoc alteration of the primary result; use dev/validation seeds only (proposal: 9601-9606/9701-9706, optionally 9004-9008/9304-9308); no verification seeds.",
            "policies": [
                "learned_normal: frozen 30-D checkpoint (gain + correction)",
                "K_init: frozen initial checkpoint (constant K_init gain, zero correction)",
                "freeze_gain: replace learned gain with constant K_init gain, retain learned correction (isolate gain adaptation from correction)",
                "zero_correction: retain learned gain, set 6-D IMU correction to zero (isolate correction help/harm during fully aided and outage)",
                "zero_policy: zero gain and zero correction (pure propagation from data-only init; negative control)",
                "conventional: D032 15-state MBKF",
                "optional: constant gain frozen at first learned update / MBKF-gain-in-9-state-shell, only if needed after initial results",
            ],
            "diagnostics": [
                "per-update policy gain/correction vs MBKF gain/bias and true simulator IMU bias; at outage start/end and during fully aided",
                "outage-start state error components: position, velocity, attitude, true bias, MBKF bias estimate, learned correction",
                "same-protocol fully-aided 300 s and outage 300 s/60 s runs; also 120 s/30 s in-distribution checks to separate D035 OOD from structural causes",
                "empirical decomposition of attitude/velocity/position error growth; CIs are descriptive, not a new primary claim",
            ],
            "reproduction": "Independent dev/validation replay with the frozen checkpoint and shared nav runner; compare to AI validation analog and Gate V trend; verify deterministic reload, policy-call counts, no-truth-in-inputs, and checkpoint/config hashes. Frozen Gate V primary numbers remain the only 50-pair primary evidence.",
            "deliverables": "task-6 evidence JSON/Markdown, updated frozen-evidence analysis, and a final mechanism explanation for critic/orchestrator; no training or new verification seeds.",
        },
    }
    # JSON-safe conversion for the few numpy boolean check results.
    out["recomputation_checks"] = {k: bool(v) for k, v in out["recomputation_checks"].items()}
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT)
    failed = [k for k, v in checks.items() if not v]
    print("checks passed:", all(checks.values()), "failed:", failed)
    print("primary 2D means:", out["gate_v_primary"]["conventional_mean_2d_rms_m"], out["gate_v_primary"]["learned_mean_2d_rms_m"])


if __name__ == "__main__":
    main()
