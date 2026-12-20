"""Navigation core, simulator and features for the DLKF reproduction.

Public API (frozen; see docs/nav_api.md for full signatures):
  frames, state, config, filter core, simulator, alignment, features, drivers,
  scheduling, Allan helpers.
"""

from .frames import *  # noqa: F401,F403
from .state import NavState, ReferenceFrame
from .config import (
    StepBiasSpec,
    AxisNoiseSpec,
    ImuProfile,
    FilterConfig,
    TrajectoryConfig,
    GnssSimConfig,
    SimConfig,
    gm_driving_psd,
)
from .core import (
    NavFilterCore,
    ConventionalFilter,
    LearnedFilter,
    gnss_measurement_model,
)
from .mechanization import (
    correct_imu,
    propagate_state,
    error_jacobian,
    error_transition,
    process_noise,
    propagate_covariance,
    inject_errors,
    state_error,
)
from .alignment import (
    InitialState,
    align_gnss_aided,
    align_oracle_truth,
    initial_state_p,
)
from .features import (
    CNN_CHANNELS,
    FEATURE_NAMES_15,
    FEATURE30_GROUPS,
    FEATURE30_NAMES,
    state_feature_row,
    CnnWindowBuffer,
    build_features30,
    LstmFeatureHistory,
    tree_index,
    tree_scatter,
    tree_zeros_full,
    tree_batch_size,
)
from .runners import FilterRunResult, run_conventional, run_learned
from .schedule import (
    map_gnss_to_imu,
    build_outage_mask,
    build_update_schedule,
    sample_training_outages,
    slice_subtrajectories,
)
from .simulator import simulate, NOISE_STREAM_NAMES, sample_turn_on_bias
from .trajectory import AnalyticTrajectory
from .imu import (
    white_noise_series,
    gauss_markov_series,
    step_bias_series,
    draw_random_turn_on_bias,
    generate_axis_error_components,
    generate_static_error_series,
)
from .data import SimDataset, save_dataset, load_dataset, file_sha256
from .allan import (
    allan_deviation,
    estimate_arw,
    estimate_bi,
    analyze_profile_noise,
    GM_PEAK_FACTOR,
    GM_PEAK_TAU_FACTOR,
)

__all__ = [
    "NavState",
    "ReferenceFrame",
    "StepBiasSpec",
    "AxisNoiseSpec",
    "ImuProfile",
    "FilterConfig",
    "TrajectoryConfig",
    "GnssSimConfig",
    "SimConfig",
    "NavFilterCore",
    "ConventionalFilter",
    "LearnedFilter",
    "InitialState",
    "align_gnss_aided",
    "align_oracle_truth",
    "initial_state_p",
    "FilterRunResult",
    "run_conventional",
    "run_learned",
    "map_gnss_to_imu",
    "build_outage_mask",
    "build_update_schedule",
    "sample_training_outages",
    "slice_subtrajectories",
    "simulate",
    "sample_turn_on_bias",
    "SimDataset",
    "save_dataset",
    "load_dataset",
    "file_sha256",
    "AnalyticTrajectory",
    "allan_deviation",
    "estimate_arw",
    "estimate_bi",
    "analyze_profile_noise",
]
