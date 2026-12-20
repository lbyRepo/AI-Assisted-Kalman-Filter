"""CNN-LSTM policy for the Deep-Learning-assisted Kalman Filter (DLKF).

The policy maps the current navigation/IMU window and the 30-D causal feature
vector to the 9x6 filter gain and the 6-D body-axis IMU correction, and updates
the recurrent hidden state.  It is used unchanged by the shared navigation
runner (``dlkf.nav.runners.run_learned``) for training and inference.

Architecture (contracts Section 4.4 / D006; paper Section 2)
------------------------------------------------------------
* CNN encoder (primary 31-D input only): input window ``(B, M=50, 15)``,
  ``Conv1d(15 -> 32) -> LeakyReLU -> Conv1d(32 -> 1) -> LeakyReLU``, then a
  global average over time to one scalar per sample.  Kernel size, padding and
  pooling are not specified by the paper; the defaults here are documented in
  ``docs/ai_api.md``.
* LSTM: 4 stacked layers, hidden size 256, input ``31 = [CNN scalar, 30
  features]`` for the primary model and ``30 = features`` (CNN bypassed, no CNN
  parameters exist) for the ablation.  Zero initial hidden.
* FC: ``256 -> 512 -> 256`` with LeakyReLU.  Dropout 0.5 is applied after each
  FC activation (between the FC layers and between FC2 and the heads), and is
  active only in ``train()`` mode.
* Heads: separate linear outputs ``256 -> 54`` (gain, row-major 9x6),
  ``256 -> 3`` (accelerometer correction, FRD m/s^2) and ``256 -> 3`` (gyroscope
  correction, FRD rad/s).  The IMU correction output is ``[c_a, c_g]``.

Hidden state layout
-------------------
The navigation runner treats hidden tensors as batch-leading trees
(``features.tree_index`` / ``tree_scatter`` index dimension 0).  PyTorch's LSTM
uses ``(num_layers, batch, hidden)``; this policy therefore exposes the hidden
state as ``(h, c)`` with shape ``(B, num_layers, hidden)`` and transposes
internally.  This avoids a shape mismatch when the runner gathers/scatters
active samples.

Normalisation
-------------
The navigation core passes raw physical units (D009).  The policy owns
per-channel CNN-window and per-feature normalisation buffers.  Buffers are
computed from training data only and stored in the checkpoint.  They are not
parameters and carry no batch statistics (no BatchNorm).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn

STATE_DIM = 9
MEAS_DIM = 6
GAIN_DIM = STATE_DIM * MEAS_DIM  # 54
CNN_IN_CHANNELS = 15
FEATURE_DIM = 30
WINDOW_SAMPLES = 50

INPUT_MODES = ("31", "30")


@dataclass
class PolicyConfig:
    """Architecture/readout assumptions for the CNN-LSTM policy.

    Every value not fixed by the paper is an explicit assumption recorded in
    ``docs/ai_api.md`` and in the checkpoint.
    """

    input_mode: str = "31"  # "31" primary (CNN scalar + 30) | "30" ablation
    window_samples: int = WINDOW_SAMPLES
    cnn_in_channels: int = CNN_IN_CHANNELS
    cnn_channels: Tuple[int, int] = (32, 1)
    cnn_kernel_sizes: Tuple[int, int] = (3, 3)
    cnn_pool: str = "global_avg"
    feature_dim: int = FEATURE_DIM
    lstm_hidden: int = 256
    lstm_layers: int = 4
    lstm_dropout: float = 0.0  # paper specifies dropout only between FC layers
    fc_sizes: Tuple[int, int] = (512, 256)
    dropout: float = 0.5
    leaky_relu_slope: float = 0.01
    normalize_cnn: bool = True
    normalize_features: bool = True
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        self.input_mode = str(self.input_mode)
        self.cnn_channels = tuple(int(x) for x in self.cnn_channels)
        self.cnn_kernel_sizes = tuple(int(x) for x in self.cnn_kernel_sizes)
        self.fc_sizes = tuple(int(x) for x in self.fc_sizes)
        self.validate()

    def validate(self) -> None:
        if self.input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {self.input_mode!r}")
        if self.window_samples <= 0:
            raise ValueError("window_samples must be positive")
        if self.cnn_in_channels != CNN_IN_CHANNELS:
            raise ValueError(f"CNN input channels must be {CNN_IN_CHANNELS}")
        if len(self.cnn_channels) != 2 or self.cnn_channels[-1] != 1:
            raise ValueError("cnn_channels must be a 2-tuple ending in 1 (15->32->1)")
        if len(self.cnn_kernel_sizes) != 2:
            raise ValueError("cnn_kernel_sizes must have two entries")
        if any(k <= 0 or k % 2 == 0 for k in self.cnn_kernel_sizes):
            raise ValueError("CNN kernels must be positive odd integers for 'same' padding")
        if self.cnn_pool != "global_avg":
            raise ValueError("only cnn_pool='global_avg' is implemented")
        if self.feature_dim != FEATURE_DIM:
            raise ValueError(f"feature_dim must be {FEATURE_DIM}")
        if self.lstm_layers <= 0 or self.lstm_hidden <= 0:
            raise ValueError("LSTM layers/hidden must be positive")
        if len(self.fc_sizes) != 2:
            raise ValueError("fc_sizes must contain two layers (512, 256)")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0,1)")
        if not (0.0 <= self.lstm_dropout < 1.0):
            raise ValueError("lstm_dropout must be in [0,1)")
        if self.leaky_relu_slope < 0:
            raise ValueError("leaky_relu_slope must be non-negative")

    @property
    def cnn_enabled(self) -> bool:
        return self.input_mode == "31"

    @property
    def lstm_input_dim(self) -> int:
        return FEATURE_DIM + (1 if self.cnn_enabled else 0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_mode": self.input_mode,
            "window_samples": self.window_samples,
            "cnn_in_channels": self.cnn_in_channels,
            "cnn_channels": list(self.cnn_channels),
            "cnn_kernel_sizes": list(self.cnn_kernel_sizes),
            "cnn_pool": self.cnn_pool,
            "feature_dim": self.feature_dim,
            "lstm_hidden": self.lstm_hidden,
            "lstm_layers": self.lstm_layers,
            "lstm_dropout": self.lstm_dropout,
            "fc_sizes": list(self.fc_sizes),
            "dropout": self.dropout,
            "leaky_relu_slope": self.leaky_relu_slope,
            "normalize_cnn": self.normalize_cnn,
            "normalize_features": self.normalize_features,
            "norm_eps": self.norm_eps,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PolicyConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown PolicyConfig key(s): {unknown}")
        return cls(**d)


class CNNEncoder(nn.Module):
    """Two 1-D convolutions (15->32->1) followed by global average pooling."""

    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int],
        kernel_sizes: Sequence[int],
        slope: float,
    ) -> None:
        super().__init__()
        self.act = nn.LeakyReLU(float(slope))
        convs: List[nn.Conv1d] = []
        c_in = int(in_channels)
        for c_out, k in zip(channels, kernel_sizes):
            # 'same' padding with stride 1 for odd kernels -> pooled length is M
            convs.append(nn.Conv1d(c_in, int(c_out), int(k), padding=int(k) // 2))
            c_in = int(c_out)
        self.convs = nn.ModuleList(convs)
        self.out_channels = int(channels[-1])

    def forward(self, window: torch.Tensor) -> torch.Tensor:
        # window: (B, M, 15) -> (B, 15, M)
        x = window.transpose(1, 2)
        for conv in self.convs:
            x = self.act(conv(x))
        # global average over time -> (B, 1)
        return x.mean(dim=-1)


class CNNLSTMPolicy(nn.Module):
    """Policy used as ``policy(cnn_window, features30, hidden)`` by the nav runner.

    ``forward`` returns ``(gain[B,9,6], imu_correction[B,6], hidden_new)`` where
    ``hidden_new = (h, c)`` with both tensors shaped ``(B, L, H)``.
    """

    def __init__(self, config: Optional[PolicyConfig] = None) -> None:
        super().__init__()
        self.config = config or PolicyConfig()
        cfg = self.config

        if cfg.cnn_enabled:
            self.cnn: Optional[CNNEncoder] = CNNEncoder(
                cfg.cnn_in_channels, cfg.cnn_channels, cfg.cnn_kernel_sizes, cfg.leaky_relu_slope
            )
        else:
            # 30-D ablation: CNN bypassed; no CNN parameters are instantiated.
            self.cnn = None

        self.lstm = nn.LSTM(
            input_size=cfg.lstm_input_dim,
            hidden_size=cfg.lstm_hidden,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            dropout=cfg.lstm_dropout,
        )
        self.fc1 = nn.Linear(cfg.lstm_hidden, cfg.fc_sizes[0])
        self.fc2 = nn.Linear(cfg.fc_sizes[0], cfg.fc_sizes[1])
        self.act = nn.LeakyReLU(float(cfg.leaky_relu_slope))
        self.dropout1 = nn.Dropout(float(cfg.dropout))
        self.dropout2 = nn.Dropout(float(cfg.dropout))
        self.gain_head = nn.Linear(cfg.fc_sizes[1], GAIN_DIM)
        self.accel_head = nn.Linear(cfg.fc_sizes[1], 3)
        self.gyro_head = nn.Linear(cfg.fc_sizes[1], 3)

        # normalisation buffers (training-derived, stored in the checkpoint)
        self.register_buffer("cnn_mean", torch.zeros(CNN_IN_CHANNELS, dtype=torch.float64))
        self.register_buffer("cnn_std", torch.ones(CNN_IN_CHANNELS, dtype=torch.float64))
        self.register_buffer("features_mean", torch.zeros(FEATURE_DIM, dtype=torch.float64))
        self.register_buffer("features_std", torch.ones(FEATURE_DIM, dtype=torch.float64))

    # ------------------------------------------------------------------ helpers
    def zero_hidden(
        self, batch_size: int, dtype: Optional[torch.dtype] = None, device=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero hidden state in the batch-leading layout ``(B, L, H)``."""
        dtype = dtype or torch.get_default_dtype()
        h = torch.zeros(
            int(batch_size), self.config.lstm_layers, self.config.lstm_hidden,
            dtype=dtype, device=device,
        )
        return h, torch.zeros_like(h)

    def initialize_heads(
        self, gain_bias: Optional[torch.Tensor] = None, zero_weights: bool = True
    ) -> None:
        """Documented head initialisation.

        The paper is silent on head initialisation.  Default: zero weights and
        zero biases for all three heads, except the gain-head bias which may be
        set to a supplied 9x6 matrix (row-major) such as the diagonal
        MBKF-like gain from the configured P0/R.  This is an initialisation
        only; no clipping or output nonlinearity is added.
        """
        with torch.no_grad():
            if zero_weights:
                for head in (self.gain_head, self.accel_head, self.gyro_head):
                    head.weight.zero_()
                    head.bias.zero_()
            if gain_bias is not None:
                gb = torch.as_tensor(gain_bias, dtype=self.gain_head.bias.dtype,
                                     device=self.gain_head.bias.device)
                gb = gb.reshape(GAIN_DIM)
                self.gain_head.bias.copy_(gb)

    def set_normalization(
        self,
        cnn_mean: Optional[torch.Tensor] = None,
        cnn_std: Optional[torch.Tensor] = None,
        features_mean: Optional[torch.Tensor] = None,
        features_std: Optional[torch.Tensor] = None,
    ) -> None:
        """Install training-derived normalisation buffers (clamping std)."""
        eps = float(self.config.norm_eps)
        ref = self.features_mean
        with torch.no_grad():
            if cnn_mean is not None:
                self.cnn_mean = torch.as_tensor(cnn_mean, dtype=ref.dtype, device=ref.device).reshape(CNN_IN_CHANNELS)
            if cnn_std is not None:
                std = torch.as_tensor(cnn_std, dtype=ref.dtype, device=ref.device).reshape(CNN_IN_CHANNELS)
                self.cnn_std = torch.clamp(std, min=eps)
            if features_mean is not None:
                self.features_mean = torch.as_tensor(features_mean, dtype=ref.dtype, device=ref.device).reshape(FEATURE_DIM)
            if features_std is not None:
                std = torch.as_tensor(features_std, dtype=ref.dtype, device=ref.device).reshape(FEATURE_DIM)
                self.features_std = torch.clamp(std, min=eps)

    def normalization_dict(self) -> Dict[str, List[float]]:
        return {
            "cnn_mean": self.cnn_mean.detach().cpu().tolist(),
            "cnn_std": self.cnn_std.detach().cpu().tolist(),
            "features_mean": self.features_mean.detach().cpu().tolist(),
            "features_std": self.features_std.detach().cpu().tolist(),
        }

    def load_normalization_dict(self, d: Dict[str, Sequence[float]]) -> None:
        self.set_normalization(
            cnn_mean=d.get("cnn_mean"),
            cnn_std=d.get("cnn_std"),
            features_mean=d.get("features_mean"),
            features_std=d.get("features_std"),
        )

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def architecture_dict(self) -> Dict[str, Any]:
        return {
            "policy_config": self.config.to_dict(),
            "num_parameters": self.num_parameters(),
            "hidden_layout": "(h, c) each (B, num_layers, hidden)",
            "gain_output": "9x6 row-major [dp, dv, dpsi] x [p, v]",
            "imu_correction_output": "[c_ax,c_ay,c_az,c_gx,c_gy,c_gz] FRD",
            "normalization_buffers": ["cnn_mean", "cnn_std", "features_mean", "features_std"],
        }

    # ------------------------------------------------------------------ forward
    def _normalize_cnn(self, window: torch.Tensor) -> torch.Tensor:
        if not self.config.normalize_cnn:
            return window
        return (window - self.cnn_mean.view(1, 1, -1)) / self.cnn_std.view(1, 1, -1)

    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        if not self.config.normalize_features:
            return features
        return (features - self.features_mean.view(1, -1)) / self.features_std.view(1, -1)

    def forward(
        self,
        cnn_window: Optional[torch.Tensor],
        features30: torch.Tensor,
        hidden: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run one (batched) policy step.

        Parameters
        ----------
        cnn_window : (B, M, 15) raw physical-unit window (ignored in the 30-D
                     ablation, but still shape-validated when supplied).
        features30 : (B, 30) raw causal features.
        hidden : ``None`` or ``(h, c)`` tensors shaped ``(B, L, H)``.
        """
        if features30.dim() != 2 or features30.shape[-1] != FEATURE_DIM:
            raise ValueError(
                f"features30 must be (B,{FEATURE_DIM}); got {tuple(features30.shape)}"
            )
        B = int(features30.shape[0])
        if cnn_window is not None:
            if cnn_window.dim() != 3 or cnn_window.shape[0] != B or cnn_window.shape[2] != CNN_IN_CHANNELS:
                raise ValueError(
                    "cnn_window must be (B,M,15) with the same batch as features30; "
                    f"got {tuple(cnn_window.shape)} for B={B}"
                )
        elif self.config.cnn_enabled:
            raise ValueError("cnn_window is required for the 31-D primary model")

        f_norm = self._normalize_features(features30)
        if self.config.cnn_enabled:
            win_norm = self._normalize_cnn(cnn_window)  # type: ignore[arg-type]
            cnn_scalar = self.cnn(win_norm)  # (B, 1)
            x = torch.cat([cnn_scalar, f_norm], dim=-1)
        else:
            x = f_norm  # 30-D ablation: CNN output absent

        dtype, device = f_norm.dtype, f_norm.device
        if hidden is None:
            h0, c0 = self.zero_hidden(B, dtype=dtype, device=device)
        else:
            if not isinstance(hidden, (tuple, list)) or len(hidden) != 2:
                raise ValueError(
                    "hidden must be None or a (h, c) pair of (B, num_layers, hidden) tensors"
                )
            h0, c0 = hidden
            expected = (B, self.config.lstm_layers, self.config.lstm_hidden)
            if tuple(h0.shape) != expected or tuple(c0.shape) != expected:
                raise ValueError(
                    f"hidden shapes {tuple(h0.shape)}/{tuple(c0.shape)} != expected {expected}"
                )
            h0 = h0.to(dtype=dtype, device=device)
            c0 = c0.to(dtype=dtype, device=device)

        out, (h_n, c_n) = self.lstm(
            x.unsqueeze(1), (h0.transpose(0, 1), c0.transpose(0, 1))
        )
        z = out[:, -1, :]  # last (only) time step
        z = self.act(self.fc1(z))
        z = self.dropout1(z)
        z = self.act(self.fc2(z))
        z = self.dropout2(z)
        gain = self.gain_head(z).reshape(B, STATE_DIM, MEAS_DIM)
        correction = torch.cat([self.accel_head(z), self.gyro_head(z)], dim=-1)
        hidden_new = (h_n.transpose(0, 1), c_n.transpose(0, 1))
        return gain, correction, hidden_new

    def __call__(self, *args, **kwargs):  # keep nn.Module.__call__ semantics
        return super().__call__(*args, **kwargs)


def require_paper_architecture(config: PolicyConfig, allow_ablation: bool = True) -> None:
    """Raise if *config* deviates from the frozen paper architecture.

    Contract-fixed structure (contracts Section 4.4): window M=50 with 15
    channels; CNN 15->32->1 with global-average readout; LSTM 4 layers x 256;
    input 31 primary / 30 ablation; FC 256->512->256; dropout 0.5 between FC
    layers; LeakyReLU; separate 54/3/3 heads.  The 30-D ablation is allowed only
    when ``allow_ablation`` is true.  Kernel sizes are an explicit assumption
    (default 3) and are recorded in the config/checkpoint rather than enforced
    here.
    """
    problems: List[str] = []
    if config.input_mode not in INPUT_MODES:
        problems.append(f"input_mode={config.input_mode!r}")
    if config.input_mode == "30" and not allow_ablation:
        problems.append("input_mode='30' (ablation) not allowed for this run")
    if config.window_samples != WINDOW_SAMPLES:
        problems.append(f"window_samples={config.window_samples} (must be {WINDOW_SAMPLES})")
    if config.cnn_in_channels != CNN_IN_CHANNELS:
        problems.append(f"cnn_in_channels={config.cnn_in_channels} (must be {CNN_IN_CHANNELS})")
    if tuple(config.cnn_channels) != (32, 1):
        problems.append(f"cnn_channels={config.cnn_channels} (must be (32,1))")
    if config.cnn_pool != "global_avg":
        problems.append(f"cnn_pool={config.cnn_pool!r}")
    if config.feature_dim != FEATURE_DIM:
        problems.append(f"feature_dim={config.feature_dim} (must be {FEATURE_DIM})")
    if config.lstm_hidden != 256 or config.lstm_layers != 4:
        problems.append(
            f"LSTM={config.lstm_layers}x{config.lstm_hidden} (must be 4x256)"
        )
    if tuple(config.fc_sizes) != (512, 256):
        problems.append(f"fc_sizes={config.fc_sizes} (must be (512,256))")
    if abs(float(config.dropout) - 0.5) > 1e-12:
        problems.append(f"dropout={config.dropout} (must be 0.5)")
    if abs(float(config.lstm_dropout)) > 1e-12:
        problems.append(f"lstm_dropout={config.lstm_dropout} (paper specifies dropout between FC layers only)")
    if problems:
        raise ValueError("non-paper policy architecture: " + "; ".join(problems))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


__all__ = [
    "PolicyConfig",
    "CNNEncoder",
    "CNNLSTMPolicy",
    "require_paper_architecture",
    "count_parameters",
    "STATE_DIM",
    "MEAS_DIM",
    "GAIN_DIM",
    "CNN_IN_CHANNELS",
    "FEATURE_DIM",
    "WINDOW_SAMPLES",
    "INPUT_MODES",
]
