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
PROTOCOL_VERSION = "v0.5"
PROTOCOL_V04_SHA256 = "ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a"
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
