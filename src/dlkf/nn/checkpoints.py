"""Checkpoint save/load for the CNN-LSTM policy.

A checkpoint is a plain ``torch.save`` dict (not a pickled module) containing
the architecture config, state dict (which includes the normalisation buffers),
the run configuration/hash, seed manifest and validation metadata.  The same
checkpoint loads into the CPU float64 inference path and integrates with
``dlkf.nav.runners.run_learned``.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .config import REPO_ROOT, resolve_repo_path
from .model import CNNLSTMPolicy, PolicyConfig

CHECKPOINT_FORMAT = "dlkf_ai_policy_checkpoint"
CHECKPOINT_VERSION = 1


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_GIT_INFO_CACHE: Optional[Dict[str, Any]] = None
_CODE_HASH_CACHE: Optional[Dict[str, Any]] = None


def git_info() -> Dict[str, Any]:
    """Git commit of HEAD and whether the working tree is dirty (cached)."""
    global _GIT_INFO_CACHE
    if _GIT_INFO_CACHE is not None:
        return dict(_GIT_INFO_CACHE)
    out: Dict[str, Any] = {"git_commit": None, "git_dirty": None}
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True,
            text=True, timeout=10, check=False,
        )
        if res.returncode == 0:
            out["git_commit"] = res.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(REPO_ROOT), capture_output=True,
            text=True, timeout=10, check=False,
        )
        if st.returncode == 0:
            out["git_dirty"] = bool(st.stdout.strip())
    except Exception:
        pass
    _GIT_INFO_CACHE = dict(out)
    return out


def git_commit() -> Optional[str]:
    return git_info().get("git_commit")


def ai_code_info() -> Dict[str, Any]:
    """SHA-256 over the AI source files (``src/dlkf/nn/*.py``), cached per process."""
    global _CODE_HASH_CACHE
    if _CODE_HASH_CACHE is not None:
        return dict(_CODE_HASH_CACHE)
    files = sorted((REPO_ROOT / "src" / "dlkf" / "nn").glob("*.py"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(b"\0")
        h.update(f.read_bytes())
    info = {
        "ai_code_sha256": h.hexdigest(),
        "ai_code_files": [str(f.relative_to(REPO_ROOT)) for f in files],
    }
    _CODE_HASH_CACHE = dict(info)
    return info


def environment_info(device: str = "cpu", dtype: str = "float64") -> Dict[str, Any]:
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device_requested": device,
        "dtype_requested": dtype,
        "torch_num_threads": int(torch.get_num_threads()),
        "cwd": os.getcwd(),
        "argv": list(sys.argv),
    }
    info.update(git_info())
    info.update(ai_code_info())
    return info


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_checkpoint(
    path: str | Path,
    model: CNNLSTMPolicy,
    run_config: Dict[str, Any],
    *,
    epoch: int,
    global_step: int,
    validation: Optional[Dict[str, Any]] = None,
    selection_metric: str = "validation_total_unweighted_loss",
    best_epoch: Optional[int] = None,
    best_metric: Optional[float] = None,
    best_validation: Optional[Dict[str, Any]] = None,
    resume_state: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically write a checkpoint and return its path.

    ``resume_state`` is written only for ``last`` checkpoints (optimizer,
    scheduler, EMA and RNG state).  ``best`` checkpoints stay smaller and are
    intended for verification.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "created_utc": _utc_now(),
        "model_config": model.config.to_dict(),
        "architecture": model.architecture_dict(),
        "state_dict": model.state_dict(),
        "normalization": model.normalization_dict(),
        "run_config": run_config,
        "seeds": (extra or {}).get("seeds"),
        "selection_metric": selection_metric,
        "training": {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "device": "cpu",
            "dtype": "float64",
        },
        "validation": validation,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "best_validation": best_validation,
        "environment": environment_info(),
    }
    if extra:
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v
    if resume_state is not None:
        payload["resume"] = resume_state
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | Path, map_location: Any = "cpu") -> Dict[str, Any]:
    p = resolve_repo_path(path)
    ckpt = torch.load(p, map_location=map_location, weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{p}: not a DLKF AI policy checkpoint")
    if int(ckpt.get("format_version", 0)) != CHECKPOINT_VERSION:
        raise ValueError(
            f"{p}: unsupported checkpoint version {ckpt.get('format_version')!r}"
        )
    return ckpt


def build_policy_from_checkpoint(
    ckpt: Dict[str, Any], *, dtype: torch.dtype = torch.float64, device: str = "cpu"
) -> CNNLSTMPolicy:
    cfg = PolicyConfig.from_dict(ckpt["model_config"])
    model = CNNLSTMPolicy(cfg)
    state = ckpt["state_dict"]
    # strict=True raises on missing/unexpected keys; keep the result for clarity
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:  # pragma: no cover - strict raises
        raise ValueError(f"checkpoint state_dict mismatch: {incompatible}")
    norm = ckpt.get("normalization")
    if norm is not None:
        current = model.normalization_dict()
        for key in ("cnn_mean", "cnn_std", "features_mean", "features_std"):
            a = torch.tensor(current[key], dtype=torch.float64)
            b = torch.tensor(norm[key], dtype=torch.float64)
            if a.shape != b.shape or not torch.allclose(a, b, atol=1e-12, rtol=0.0):
                raise ValueError(
                    f"checkpoint normalisation buffers disagree with state_dict for {key}"
                )
    model = model.to(dtype=dtype, device=device)
    model.eval()
    return model


def load_policy(
    path: str | Path, *, dtype: torch.dtype = torch.float64, device: str = "cpu",
    return_checkpoint: bool = False,
):
    """Load a policy in deterministic eval mode (CPU float64 by default)."""
    ckpt = load_checkpoint(path, map_location="cpu")
    model = build_policy_from_checkpoint(ckpt, dtype=dtype, device=device)
    if return_checkpoint:
        return model, ckpt
    return model


__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "save_checkpoint",
    "load_checkpoint",
    "build_policy_from_checkpoint",
    "load_policy",
    "environment_info",
    "file_sha256",
    "git_commit",
    "git_info",
    "ai_code_info",
]
