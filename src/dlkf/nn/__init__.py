"""AI package for the DLKF reproduction: CNN-LSTM policy, training, inference.

Public API (see ``docs/ai_api.md`` and ``docs/ai_api.md`` for the full
description and assumptions):

* :class:`dlkf.nn.model.CNNLSTMPolicy` / :class:`dlkf.nn.model.PolicyConfig` —
  the CNN-LSTM policy implementing the nav policy protocol
  ``policy(cnn_window, features30, hidden) -> (gain, imu_correction, hidden_new)``
  for the primary 31-D and 30-D ablation inputs;
* :func:`dlkf.nn.checkpoints.load_policy` — deterministic CPU float64
  inference loader for verification;
* :func:`dlkf.nn.train.train_from_config` — end-to-end training through
  ``dlkf.nav.runners.run_learned``;
* :func:`dlkf.nn.evaluate.evaluate_policy_on_dataset` /
  :func:`dlkf.nn.evaluate.evaluate_policy_on_pool` — scoring helpers.

No navigation mechanisation or filtering is implemented in this package; the
navigation core and simulator are used through ``dlkf.nav``.
"""

from .model import (
    CNNEncoder,
    CNNLSTMPolicy,
    PolicyConfig,
    count_parameters,
    require_paper_architecture,
)
from .losses import (
    adaptive_weights_from_ema,
    geodesic_attitude_angle,
    pva_component_losses,
    smooth_l1_mean,
    trajectory_metrics,
    weighted_total_loss,
)
from .data import (
    TrajectoryPool,
    TrajectorySample,
    build_trajectory_pool,
    gather_batch,
)
from .checkpoints import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    build_policy_from_checkpoint,
    load_checkpoint,
    load_policy,
    save_checkpoint,
)
from .evaluate import (
    evaluate_policy_on_dataset,
    evaluate_policy_on_pool,
    run_batch,
)
from .train import (
    build_policy,
    compute_normalization_statistics,
    epoch_length_s,
    initial_kalman_gain_bias,
    train_from_config,
)
from .config import (
    VERIFICATION_GEOMETRY_SEEDS,
    VERIFICATION_TRIAL_SEEDS,
    expand_seed_manifest,
    load_ai_config,
    validate_seed_policy,
)

__all__ = [
    "PolicyConfig",
    "CNNEncoder",
    "CNNLSTMPolicy",
    "count_parameters",
    "require_paper_architecture",
    "smooth_l1_mean",
    "geodesic_attitude_angle",
    "pva_component_losses",
    "adaptive_weights_from_ema",
    "weighted_total_loss",
    "trajectory_metrics",
    "TrajectorySample",
    "TrajectoryPool",
    "build_trajectory_pool",
    "gather_batch",
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "save_checkpoint",
    "load_checkpoint",
    "build_policy_from_checkpoint",
    "load_policy",
    "run_batch",
    "evaluate_policy_on_pool",
    "evaluate_policy_on_dataset",
    "build_policy",
    "initial_kalman_gain_bias",
    "compute_normalization_statistics",
    "epoch_length_s",
    "train_from_config",
    "load_ai_config",
    "expand_seed_manifest",
    "validate_seed_policy",
    "VERIFICATION_GEOMETRY_SEEDS",
    "VERIFICATION_TRIAL_SEEDS",
]
