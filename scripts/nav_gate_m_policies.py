#!/usr/bin/env python3
"""Gate M diagnostic policy wrappers (task-6; DIAGNOSTIC only, not Gate V).

Defines the confirmed intervention variants on top of the frozen 30-D checkpoint
and the initial/K_init checkpoint.  All wrappers implement the production policy
interface ``policy(cnn_window, features30, hidden) -> (gain, correction, hidden)``
and record the gain/correction actually used plus hidden-state fingerprints for
audit.  No production filter code is modified here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_PAIRS = [
    (9601, 9701), (9602, 9702), (9603, 9703),
    (9604, 9704), (9605, 9705), (9606, 9706),
]
SECONDARY_PAIRS = [
    (9004, 9304), (9005, 9305), (9006, 9306),
    (9007, 9307), (9008, 9308),
]
PRIMARY_TRIAL_SEEDS = [t for _, t in PRIMARY_PAIRS]
PRIMARY_GEOMETRY_SEEDS = [g for g, _ in PRIMARY_PAIRS]

CHECKPOINT_BEST = ROOT / "artifacts" / "checkpoints" / "ai" / "pilot_30d" / "best.pt"
CHECKPOINT_INITIAL = ROOT / "artifacts" / "checkpoints" / "ai" / "pilot_30d" / "initial.pt"

LEARNED_VARIANTS = (
    "learned_normal",
    "K_init",
    "freeze_gain",
    "zero_correction",
    "zero_held_correction_at_outage",
    "zero_policy",
)
ALL_VARIANTS = LEARNED_VARIANTS + ("conventional",)


def _hidden_tensor_list(hidden: Any) -> list[np.ndarray]:
    """Flatten hidden (None, tuple/list, dict) to CPU float64 arrays."""
    out: list[np.ndarray] = []

    def rec(x: Any) -> None:
        if x is None:
            return
        if torch.is_tensor(x):
            out.append(x.detach().cpu().numpy().astype(np.float64, copy=False))
        elif isinstance(x, (tuple, list)):
            for y in x:
                rec(y)
        elif isinstance(x, dict):
            for k in sorted(x):
                rec(x[k])
        else:
            raise TypeError(f"unsupported hidden type {type(x)!r}")

    rec(hidden)
    return out


def fingerprint_hidden(hidden: Any) -> str:
    """Deterministic fingerprint of a hidden state (None -> 'none')."""
    if hidden is None:
        return "none"
    h = hashlib.sha256()
    for arr in _hidden_tensor_list(hidden):
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def copy_hidden(hidden: Any) -> Any:
    """Deep-copy a hidden state (None, tuple/list, or dict of tensors)."""
    if hidden is None:
        return None
    if torch.is_tensor(hidden):
        return hidden.clone()
    if isinstance(hidden, (tuple, list)):
        return type(hidden)(copy_hidden(x) for x in hidden)
    if isinstance(hidden, dict):
        return {k: copy_hidden(v) for k, v in hidden.items()}
    raise TypeError(f"unsupported hidden type {type(hidden)!r}")


class VariantPolicy:
    """Gate M variant wrapper with per-call gain/correction/hidden logging.

    Variants (exact confirmations from D051/D052/D054 and addendum v2):
      learned_normal                  learned K + learned c; hidden normal
      K_init                          initial checkpoint exactly (K_init, c=0)
      freeze_gain                     constant K_init gain + learned c/hidden
      zero_correction                 learned K + c=0 at every active update
      zero_held_correction_at_outage  same policy as learned_normal; runner hook
                                      zeros the held c only for the known outage
      zero_policy                     K=0, c=0 (control)
    """

    def __init__(
        self,
        variant: str,
        *,
        trained_policy: Optional[torch.nn.Module] = None,
        initial_policy: Optional[torch.nn.Module] = None,
        k_init: Optional[torch.Tensor] = None,
    ) -> None:
        if variant not in LEARNED_VARIANTS:
            raise ValueError(f"not a learned policy variant: {variant!r}")
        self.variant = variant
        self.trained_policy = trained_policy
        self.initial_policy = initial_policy
        self.k_init = None if k_init is None else torch.as_tensor(k_init, dtype=torch.float64)

        self.calls = 0
        self.batch_sizes: list[int] = []
        self.call_times: list[float] = []  # filled by runner script (not known here)
        self.hidden_in_fp: list[str] = []
        self.hidden_out_fp: list[str] = []
        self.K_policy: list[np.ndarray] = []
        self.c_policy: list[np.ndarray] = []
        self.K_used: list[np.ndarray] = []
        self.c_used: list[np.ndarray] = []
        # definition checks (set during calls)
        self.k_init_all_constant = True
        self.initial_corr_zero = True
        self.initial_gain_matches_k_init = True

    # ------------------------------------------------------------------ helpers
    def _call_trained(self, cnn, f30, hidden):
        if self.trained_policy is None:
            raise RuntimeError("trained policy required for this variant")
        return self.trained_policy(cnn, f30, hidden)

    def _call_initial(self, cnn, f30, hidden):
        if self.initial_policy is None:
            raise RuntimeError("initial policy required for this variant")
        return self.initial_policy(cnn, f30, hidden)

    def _record(self, *, K_pol, c_pol, K_use, c_use, h_in_fp, h_out_fp) -> None:
        self.batch_sizes.append(int(K_use.shape[0]))
        self.K_policy.append(K_pol.detach().cpu().numpy().astype(np.float64, copy=True))
        self.c_policy.append(c_pol.detach().cpu().numpy().astype(np.float64, copy=True))
        self.K_used.append(K_use.detach().cpu().numpy().astype(np.float64, copy=True))
        self.c_used.append(c_use.detach().cpu().numpy().astype(np.float64, copy=True))
        self.hidden_in_fp.append(h_in_fp)
        self.hidden_out_fp.append(h_out_fp)

    # --------------------------------------------------------------- __call__
    def __call__(self, cnn, f30, hidden):
        self.calls += 1
        dtype, device = cnn.dtype, cnn.device
        h_in_fp = fingerprint_hidden(hidden)
        b = int(cnn.shape[0])

        if self.variant in ("learned_normal", "zero_held_correction_at_outage"):
            K_pol, c_pol, h_new = self._call_trained(cnn, f30, hidden)
            K_use, c_use = K_pol, c_pol
        elif self.variant == "K_init":
            K_pol, c_pol, h_new = self._call_initial(cnn, f30, hidden)
            if not bool(torch.all(c_pol == 0)):
                self.initial_corr_zero = False
            if self.k_init is not None and not bool(torch.allclose(K_pol, self.k_init.to(device=device, dtype=dtype).expand_as(K_pol), atol=0, rtol=0)):
                self.initial_gain_matches_k_init = False
            K_use, c_use = K_pol, c_pol
        elif self.variant == "freeze_gain":
            K_pol, c_pol, h_new = self._call_trained(cnn, f30, hidden)
            if self.k_init is None:
                raise RuntimeError("freeze_gain requires k_init")
            K_use = self.k_init.to(dtype=dtype, device=device).expand(b, 9, 6).clone()
            c_use = c_pol
        elif self.variant == "zero_correction":
            K_pol, c_pol, h_new = self._call_trained(cnn, f30, hidden)
            K_use = K_pol
            c_use = torch.zeros_like(c_pol)
        elif self.variant == "zero_policy":
            K_pol = torch.zeros((b, 9, 6), dtype=dtype, device=device)
            c_pol = torch.zeros((b, 6), dtype=dtype, device=device)
            K_use = K_pol
            c_use = c_pol
            h_new = hidden
        else:  # pragma: no cover
            raise RuntimeError(self.variant)

        # Ensure outputs are tensors with expected shapes/dtype.
        if K_use.shape != (b, 9, 6) or c_use.shape != (b, 6):
            raise RuntimeError(f"variant {self.variant}: bad output shapes {K_use.shape}/{c_use.shape}")
        h_out_fp = fingerprint_hidden(h_new)
        self._record(K_pol=K_pol, c_pol=c_pol, K_use=K_use, c_use=c_use,
                     h_in_fp=h_in_fp, h_out_fp=h_out_fp)
        return K_use, c_use, h_new

    # ----------------------------------------------------------------- logging
    def logs_npz(self) -> Dict[str, np.ndarray]:
        def stack(xs, shape=None):
            if not xs:
                if shape is None:
                    return np.zeros((0,), dtype=np.float64)
                return np.zeros((0,) + shape, dtype=np.float64)
            return np.stack(xs, axis=0)

        out = {
            "calls": np.asarray([self.calls], dtype=np.int64),
            "batch_sizes": np.asarray(self.batch_sizes, dtype=np.int64),
            "K_policy": stack(self.K_policy, (6, 9, 6)) if False else stack(self.K_policy),
            "c_policy": stack(self.c_policy),
            "K_used": stack(self.K_used),
            "c_used": stack(self.c_used),
        }
        # hidden fingerprints as unicode arrays
        out["hidden_in_fp"] = np.asarray(self.hidden_in_fp, dtype="U64")
        out["hidden_out_fp"] = np.asarray(self.hidden_out_fp, dtype="U64")
        return out

    def logs_json(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "calls": int(self.calls),
            "batch_sizes": self.batch_sizes,
            "hidden_in_fp": self.hidden_in_fp,
            "hidden_out_fp": self.hidden_out_fp,
            "k_init_all_constant": bool(self.k_init_all_constant),
            "initial_corr_zero": bool(self.initial_corr_zero),
            "initial_gain_matches_k_init": bool(self.initial_gain_matches_k_init),
        }
