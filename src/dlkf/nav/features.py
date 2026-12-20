"""Causal features for the learned filter.

CNN window (M, 15)
------------------
For every IMU/state epoch the row is
``[p_N,p_E,p_D (NED, relative to the per-sequence origin),
   v_N,v_E,v_D (NED),
   roll,pitch,yaw (rad, ZYX),
   f_x,f_y,f_z (raw accel, FRD), omega_x,omega_y,omega_z (raw gyro, FRD)]``.
The window at a GNSS update consists of the last ``M`` rows ending at the
mapped update epoch (inclusive); missing history at the start of a sequence is
zero-padded.  Raw physical units; the AI policy owns normalisation (D009).

30-D causal LSTM features at update k (D007)
--------------------------------------------
``[xpost_{k-1}-xpost_{k-2}, xpost_{k-1}-xpred_{k-1},
   y_k-y_{k-1}, innovation_k]``

where xpost is the pre-reset 9-D error-state correction, xpred the predicted
error state before the update (zero in closed loop), y_k the GNSS PV converted
to the IMU point, and innovation_k = y_k - H xpred_k.  Missing history terms are
zero-filled (the first update uses xpost_prev=0, xpost_prev2=0, xpred_prev=0,
y_prev=0).  The current xpost_k is never used, preserving causality.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from .state import NavState, ReferenceFrame

CNN_CHANNELS = 15
FEATURE_NAMES_15 = (
    "p_N",
    "p_E",
    "p_D",
    "v_N",
    "v_E",
    "v_D",
    "roll",
    "pitch",
    "yaw",
    "f_x",
    "f_y",
    "f_z",
    "omega_x",
    "omega_y",
    "omega_z",
)
FEATURE30_GROUPS = {
    "xpost_diff": slice(0, 9),
    "xpost_minus_xpred": slice(9, 18),
    "gnss_diff": slice(18, 24),
    "innovation": slice(24, 30),
}
FEATURE30_NAMES = (
    tuple(f"xpost_diff_{i}" for i in range(9))
    + tuple(f"xpost_minus_xpred_{i}" for i in range(9))
    + tuple(f"gnss_diff_{i}" for i in range(6))
    + tuple(f"innovation_{i}" for i in range(6))
)


def state_feature_row(
    state: NavState, raw_imu: torch.Tensor, ref: ReferenceFrame
) -> torch.Tensor:
    """15-D raw CNN row ``[INS PVA (9), raw IMU (6)]`` at one epoch."""
    pva = state.pva_vector(ref)  # (...,9)
    raw_imu = torch.as_tensor(raw_imu, dtype=pva.dtype, device=pva.device)
    return torch.cat([pva, raw_imu], dim=-1)


class CnnWindowBuffer:
    """Rolling buffer of CNN rows (last ``M`` rows, zero-padded at the start)."""

    def __init__(
        self,
        batch_shape: Tuple[int, ...],
        window_samples: int,
        channels: int = CNN_CHANNELS,
        dtype=torch.float64,
        device=None,
    ) -> None:
        self.batch_shape = tuple(batch_shape)
        self.window_samples = int(window_samples)
        self.channels = int(channels)
        self.dtype = dtype
        self.device = device
        self._rows: List[torch.Tensor] = []

    def append(self, row: torch.Tensor) -> None:
        expected = self.batch_shape + (self.channels,)
        if tuple(row.shape) != expected:
            raise ValueError(f"CNN row shape {tuple(row.shape)} != expected {expected}")
        self._rows.append(row)
        if len(self._rows) > self.window_samples:
            self._rows.pop(0)

    def window(self) -> torch.Tensor:
        """(batch..., M, 15) tensor; older-than-available rows are zero."""
        if not self._rows:
            raise RuntimeError("window requested before any row was appended")
        n = len(self._rows)
        stack = torch.stack(self._rows, dim=-2)  # (batch..., n, 15)
        if n == self.window_samples:
            return stack
        pad_shape = self.batch_shape + (self.window_samples - n, self.channels)
        pad = torch.zeros(pad_shape, dtype=self.dtype, device=self.device)
        return torch.cat([pad, stack], dim=-2)


def build_features30(
    xpost_prev: torch.Tensor,
    xpost_prev2: torch.Tensor,
    xpred_prev: torch.Tensor,
    y_prev: torch.Tensor,
    y: torch.Tensor,
    innovation: torch.Tensor,
) -> torch.Tensor:
    """30-D causal LSTM feature vector from history and current quantities."""
    return torch.cat(
        [
            xpost_prev - xpost_prev2,
            xpost_prev - xpred_prev,
            y - y_prev,
            innovation,
        ],
        dim=-1,
    )


class LstmFeatureHistory:
    """Per-sample history for the causal 30-D features (term-wise zero-fill)."""

    def __init__(
        self,
        batch_shape: Tuple[int, ...],
        state_dim: int = 9,
        dtype=torch.float64,
        device=None,
    ) -> None:
        self.batch_shape = tuple(batch_shape)
        self.state_dim = int(state_dim)
        self.dtype = dtype
        self.device = device

        def zeros(n):
            return torch.zeros(self.batch_shape + (n,), dtype=dtype, device=device)

        self.xpost_prev = zeros(state_dim)
        self.xpost_prev2 = zeros(state_dim)
        self.xpred_prev = zeros(state_dim)
        self.y_prev = zeros(6)

    def features(
        self, y: torch.Tensor, innovation: torch.Tensor, state_dim: int = 9
    ) -> torch.Tensor:
        """Build the 30-D features *before* updating the history."""
        sd = int(state_dim)
        return build_features30(
            self.xpost_prev[..., :sd],
            self.xpost_prev2[..., :sd],
            self.xpred_prev[..., :sd],
            self.y_prev,
            y,
            innovation,
        )

    def update(
        self,
        active_mask: torch.Tensor,
        xpost: torch.Tensor,
        xpred: torch.Tensor,
        y: torch.Tensor,
        state_dim: int = 9,
    ) -> None:
        """Update history for active samples only (no-op for inactive samples)."""
        sd = int(state_dim)
        m = active_mask
        while m.dim() < xpost.dim():
            m = m.unsqueeze(-1)

        def w(new, old):
            return torch.where(m, new, old)

        self.xpost_prev2 = w(self.xpost_prev, self.xpost_prev2)
        self.xpost_prev = w(xpost[..., :sd], self.xpost_prev)
        self.xpred_prev = w(xpred[..., :sd], self.xpred_prev)
        self.y_prev = w(y, self.y_prev)


# ---------------------------------------------------------------------------
# Hidden-state tree utilities (nested tuples/lists/dicts of batch-leading tensors)
# ---------------------------------------------------------------------------
def tree_index(tree: Any, index: torch.Tensor) -> Any:
    """Gather active batch entries from a nested hidden-state structure."""
    if tree is None:
        return None
    if isinstance(tree, torch.Tensor):
        if tree.dim() == 0:
            raise ValueError("hidden tensors must have a leading batch dimension")
        return torch.index_select(tree, 0, index)
    if isinstance(tree, tuple):
        return tuple(tree_index(x, index) for x in tree)
    if isinstance(tree, list):
        return [tree_index(x, index) for x in tree]
    if isinstance(tree, dict):
        return {k: tree_index(v, index) for k, v in tree.items()}
    return tree


def tree_scatter(
    old: Any, index: torch.Tensor, new: Any, full_batch_size: Optional[int] = None
) -> Any:
    """Replace ``old[index]`` by ``new`` in a nested hidden-state structure.

    If ``old`` is None but the policy returned a hidden state for the active
    subset, a zero-initialised full-batch tree is created (requires
    ``full_batch_size``) and the active entries are inserted.
    """
    if new is None:
        return old
    if old is None:
        if full_batch_size is None:
            raise ValueError("full_batch_size is required when initial hidden is None")
        old = tree_zeros_full(new, full_batch_size)
    if isinstance(old, torch.Tensor):
        if not isinstance(new, torch.Tensor):
            raise TypeError("hidden structure changed (tensor expected)")
        out = old.clone()
        out[index] = new
        return out
    if isinstance(old, tuple):
        return tuple(
            tree_scatter(o, index, n, full_batch_size) for o, n in zip(old, new)
        )
    if isinstance(old, list):
        return [
            tree_scatter(o, index, n, full_batch_size) for o, n in zip(old, new)
        ]
    if isinstance(old, dict):
        return {
            k: tree_scatter(old[k], index, new[k], full_batch_size) for k in old
        }
    return old


def tree_zeros_full(tree: Any, batch_size: Optional[int]) -> Any:
    """Create a zero-initialised full-batch hidden tree (needs batch_size if None)."""
    if tree is None:
        return None
    if isinstance(tree, torch.Tensor):
        if batch_size is None:
            raise ValueError("batch_size is required when initial hidden is None")
        return torch.zeros(
            (batch_size,) + tuple(tree.shape[1:]), dtype=tree.dtype, device=tree.device
        )
    if isinstance(tree, tuple):
        return tuple(tree_zeros_full(x, batch_size) for x in tree)
    if isinstance(tree, list):
        return [tree_zeros_full(x, batch_size) for x in tree]
    if isinstance(tree, dict):
        return {k: tree_zeros_full(v, batch_size) for k, v in tree.items()}
    return tree


def tree_batch_size(tree: Any) -> Optional[int]:
    """Leading batch size of a hidden tree (None if stateless/empty)."""
    if tree is None:
        return None
    if isinstance(tree, torch.Tensor):
        return int(tree.shape[0])
    if isinstance(tree, (tuple, list)):
        for x in tree:
            b = tree_batch_size(x)
            if b is not None:
                return b
    if isinstance(tree, dict):
        for v in tree.values():
            b = tree_batch_size(v)
            if b is not None:
                return b
    return None


__all__ = [
    "CNN_CHANNELS",
    "FEATURE_NAMES_15",
    "FEATURE30_GROUPS",
    "FEATURE30_NAMES",
    "state_feature_row",
    "CnnWindowBuffer",
    "build_features30",
    "LstmFeatureHistory",
    "tree_index",
    "tree_scatter",
    "tree_zeros_full",
    "tree_batch_size",
]
