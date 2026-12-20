#!/usr/bin/env python3
"""Frozen constants for the Gate V verification protocol (v0.5).

Keep this module in sync with `verification/protocol.md`.  The seed mapping,
outage window, bootstrap seeds and thresholds are pre-registered before final
results; tests in `verification/tests/test_protocol.py` check them.
"""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "verification" / "protocol.md"

# ---- simulation design -----------------------------------------------------
N_TRIALS = 50
N_GEOMETRIES = 5
TRIALS_PER_GEOMETRY = 10
GEOMETRY_SEEDS = tuple(range(10000, 10005))
TRIAL_SEEDS = tuple(range(20000, 20050))
TRAJECTORY_DURATION_S = 300.0
OUTAGE_START_S = 120.0
OUTAGE_END_S = 180.0
OUTAGE_WINDOW_S = (OUTAGE_START_S, OUTAGE_END_S)
AIDED_SCORING_START_S = 60.0
AIDED_SCORING_END_S = 300.0
IMU_RATE_HZ = 50.0
GNSS_RATE_HZ = 1.0
CNN_WINDOW_SAMPLES = 50
REACQ_EPOCHS = 5
REACQ_CENSOR_S = 60.0

# ---- bootstrap -------------------------------------------------------------
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261220
CLUSTER_BOOTSTRAP_SEED = 20261221


def trial_trial_seed(i: int) -> int:
    """Trial seed for trial index i in [0, 49]."""
    if not (0 <= i < N_TRIALS):
        raise ValueError("trial index out of range")
    return TRIAL_SEEDS[i]


def trial_geometry_seed(i: int) -> int:
    """Geometry seed for trial index i: 10 consecutive trials per geometry."""
    if not (0 <= i < N_TRIALS):
        raise ValueError("trial index out of range")
    return GEOMETRY_SEEDS[i // TRIALS_PER_GEOMETRY]


def trial_pairs():
    return [
        {"trial_index": i, "trial_seed": trial_trial_seed(i), "geometry_seed": trial_geometry_seed(i)}
        for i in range(N_TRIALS)
    ]


# ---- fully-aided simulation gate (Section 4.6) ------------------------------
SIM_AIDED_THRESHOLDS = {
    "aggregate_2d_rms_m": 1.0,
    "aggregate_3d_rms_m": 1.5,
    "aggregate_velocity_rms_m_s": 0.20,
    "aggregate_attitude_rms_rad": 0.03,
    "per_run_2d_rms_m": 2.0,
    "max_2d_error_m": 5.0,
    "drift_half_split_factor": 1.5,
    "drift_half_split_margin_m": 0.1,
    "drift_mean_slope_abs_m_s": 0.002,
    "drift_mean_slope_ci_contains_zero": True,
}

# ---- real pilot fully-aided gate (Section 5.3) -------------------------------
REAL_AIDED_THRESHOLDS = {
    "per_sequence_2d_rms_m": 1.0,
    "per_sequence_3d_rms_m": 1.5,
    "per_sequence_velocity_rms_m_s": 0.25,
    "per_sequence_attitude_rms_rad": 0.04,
    "max_2d_error_m": 10.0,
    "drift_half_split_factor": 1.5,
    "drift_half_split_margin_m": 0.2,
    "drift_slope_abs_m_s": 0.01,
}

# ---- conventional MBKF consistency (Sections 4.9, 5.3) ----------------------
NIS_MEAN_RANGE = (4.5, 7.5)
NIS_6_0P999 = 22.458
NIS_6_0P95 = 12.592
NEES_MEAN_RANGE_15 = (11.25, 18.75)
NEES_MEAN_RANGE_9 = (6.75, 11.25)
NEES_15_0P999 = 37.697
NEES_9_0P999 = 27.877
NEES_15_0P95_LOW = 7.261
NEES_15_0P95_HIGH = 24.996
TAIL_FRACTION_MAX = 0.005

# ---- real pilot data rules (Sections 3.3, 5.1) -------------------------------
REAL_R_QUANTILE = 95.0
REAL_PILOT_DURATION_S = 300.0
REAL_BURNIN_S = 60.0
REAL_RULES = {
    "gnss_velocity_quantile": 95.0,
    "pilot_start_speed_threshold_m_s": 1.0,
    "qualified_p95_horizontal_std_m": 0.15,
    "qualified_p95_vertical_std_m": 0.25,
    "downsample_factor_200_to_50": 4,
    "imu_rate_hz": 50.0,
}
LEVER_ARM_BODY_FRD = (0.0, -0.07, -0.365)
CONVENTIONAL_BASELINE_SHA256 = "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb"
PROTOCOL_VERSION = "v0.6"
PROTOCOL_V04_SHA256 = "ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a"
PROTOCOL_V05_SHA256 = "66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8"
PROTOCOL_V06_SHA256 = "1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c"
PROTOCOL_DRAFT_VERSION = "v0.6"
PROTOCOL_DRAFT_PATH = ROOT / "verification" / "protocol_drafts" / "protocol_v0.6_draft.md"
# D031/M-3 real-pilot sensitivities (S3 omitted per lead-approved D044).
S2_VELOCITY_VARIANCE_INFLATION = 1.0e6
D031_SENSITIVITIES = ("s1_diag_r", "s2_pos_only")
S3_QUALITY_SCREENED_GNSS_STATUS = "omitted_per_D044"
S3_OMISSION_RATIONALE = (
    "S3 quality-screened real GNSS sensitivity omitted per lead-approved D044: raw GNSS remains "
    "the primary stream; S3 is optional and would introduce a new causal, reference-free quality-"
    "screening rule and scope. D031-required sensitivities are S1 diagonal R and S2 conventional-"
    "only position-only/velocity-inflated; S1/S2 are implemented/scheduled for Gate V."
)
CONVENTIONAL_BASELINE_STATUS = "D032 frozen final after D038 failed/closed; NIS/NEES mandatory conventional-only diagnostics under active v0.6 diagnostic-gate rule (Gate C accepted D049; D039 equivalence active); original v0.5 stronger-gate failure preserved; no baseline covariance-consistency claim"
D038_STATUS = "D038 failed/closed at pre-registered tuning (no validation); D032 remains final"
REAL_PILOT_PRIMARY_STATUS = "real_pilot_fully_aided_primary_Gate_C_accepted_D049"
GATE_C_FINAL_ACCEPTANCE = "accepted_D049"
D038_RESULT_SHA256 = "2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab"
# D039: must be set True only after critic/lead approval of the v0.6 equivalence amendment
# (before the formal 50-pair data); the runner guards --no-drift-rule equivalence on this.
D039_NO_DRIFT_EQUIVALENCE_APPROVED = True
# Exact v0.6 draft reviewed by lead/orchestrator for the D039 no-drift equivalence amendment.
# Archived separately so later D038 merges cannot lose the reviewed version.
D039_REVIEWED_DRAFT_SHA256 = "ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46"
D039_REVIEWED_DRAFT_PATH = ROOT / "verification" / "protocol_drafts" / "D039_v0.6draft_reviewed_ae26d1df.md"
D039_APPROVAL_PATH = ROOT / "verification" / "protocol_approvals" / "D039_no_drift_equivalence_approval.json"
D039_APPROVAL_TEMPLATE_PATH = ROOT / "verification" / "protocol_approvals" / "D039_no_drift_equivalence_approval.template.json"
# v0.6 acceptance guard (includes D038 fallback diagnostic-gate amendment).  Must remain False
# until critic review/Gate C and lead acceptance of v0.6; live protocol remains v0.5 until then.
V06_PROTOCOL_APPROVED = True
V06_REVIEWED_DRAFT_SHA256 = "1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c"
V06_REVIEWED_DRAFT_PATH = ROOT / "verification" / "protocol_drafts" / "V06_critic_review_1c4f8064.md"
V06_APPROVAL_PATH = ROOT / "verification" / "protocol_approvals" / "V06_protocol_acceptance.json"
V06_APPROVAL_TEMPLATE_PATH = ROOT / "verification" / "protocol_approvals" / "V06_protocol_acceptance.template.json"
# D040 primary verification model: 30-D; 31-D is reported as an ablation/sensitivity only.
PRIMARY_MODEL_FROZEN = True
PRIMARY_MODEL_LABEL = "30-D primary (D040)"
PRIMARY_MODEL_CHECKPOINT = "artifacts/checkpoints/ai/pilot_30d/best.pt"
PRIMARY_MODEL_CHECKPOINT_SHA256 = "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779"
PRIMARY_MODEL_CONFIG_SHA256 = "c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04"
ABLATION_MODEL_CHECKPOINT = "artifacts/checkpoints/ai/pilot_31d/best.pt"
ABLATION_MODEL_CHECKPOINT_SHA256 = "1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757"
ABLATION_MODEL_CONFIG_SHA256 = "7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f"
# D040: 31-D is reported as an ablation/sensitivity only; it must NOT get a separate 50-pair run.
NO_SEPARATE_31D_50PAIR_RUN = True

# m-2 config-comment traceability: frozen v0.6 target lists the run-recorded config hashes;
# current files changed only by comments (YAML values equal). Record both; checkpoint hash is
# authoritative and runs must NOT be refused on a current-file hash difference.
AI_PILOT_CONFIG_RUN_RECORDED = {
    "primary_30d": "c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04",
    "ablation_31d": "7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f",
}
AI_PILOT_CONFIG_PATHS = {
    "primary_30d": "configs/ai_pilot_30d.yaml",
    "ablation_31d": "configs/ai_pilot_31d.yaml",
}


def ai_config_hash_trace() -> dict:
    """Record run-recorded and current-file AI pilot config hashes (comment-only differences)."""
    import hashlib

    out = {}
    for role, rel in AI_PILOT_CONFIG_PATHS.items():
        path = ROOT / rel
        current = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        out[role] = {
            "path": rel,
            "run_recorded_sha256": AI_PILOT_CONFIG_RUN_RECORDED[role],
            "current_file_sha256": current,
            "current_file_equals_run_recorded": bool(current == AI_PILOT_CONFIG_RUN_RECORDED[role]),
            "checkpoint_sha256": (
                PRIMARY_MODEL_CHECKPOINT_SHA256 if role == "primary_30d"
                else ABLATION_MODEL_CHECKPOINT_SHA256
            ),
            "checkpoint_sha256_authoritative": True,
            "note": (
                "current file hash may differ from the run-recorded config hash because of "
                "comment-only edits; YAML values are equal. Do not refuse a run on this "
                "difference; the checkpoint SHA-256 is authoritative. Frozen v0.6 target lists "
                "the run-recorded hashes."
            ),
        }
    return out



def model_checkpoint_role(sha256: str | None) -> str:
    """Return 'primary_30d', 'ablation_sensitivity_31d', or 'other' for a checkpoint hash."""
    if sha256 == PRIMARY_MODEL_CHECKPOINT_SHA256:
        return "primary_30d"
    if sha256 == ABLATION_MODEL_CHECKPOINT_SHA256:
        return "ablation_sensitivity_31d"
    return "other"
QUALIFIED_REAL_SEQUENCES = ("building02", "playground00", "street00", "street01", "street02")
STRESS_REAL_SEQUENCE = "building00"
ALL_REAL_SEQUENCES = ("building00", "building02", "playground00", "street00", "street01", "street02")

# ---- plotting contract ------------------------------------------------------
PLOT_LEARNED_LABEL = (
    "No covariance P: DLKF outputs only a learned 9x6 gain and 6-D IMU corrections; "
    "no claimed 1-sigma, NEES or consistency claim is made."
)
PLOT_CONVENTIONAL_CLAIM_LABEL = "MBKF claimed 1-sigma (sqrt diag P; mean over runs)"
PLOT_REFERENCE_URL = "https://lbyrepo.github.io/SensorFusionDemo/#lesson-4"
PLOT_REFERENCE_SOURCE = (
    "https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md"
)
PLOT_REFERENCE_LICENSE = "MIT"


__all__ = [name for name in globals() if not name.startswith("_")]
