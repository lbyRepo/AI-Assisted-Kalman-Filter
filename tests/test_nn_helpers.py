"""Shared helpers for the AI (Gate A) tests.

Filename starts with ``test_nn_`` so it stays within the ai-engineer's test
ownership; it contains no test functions, only cached tiny simulators/pools and
a recording wrapper.  All seeds are training/validation-range (<9000 for unit
pools, 9000-9999 for validation pools); verification seeds 10000-10004 and
20000-20049 are never used.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import torch

from dlkf.nn.config import load_ai_config, load_filter_config, load_sim_config_file
from dlkf.nn.data import build_trajectory_pool, gather_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = REPO_ROOT / "configs"


@lru_cache(maxsize=None)
def smoke_config() -> Dict[str, Any]:
    return load_ai_config(CFG / "ai_smoke.yaml")


@lru_cache(maxsize=None)
def tiny_filter_cfg():
    return load_filter_config(smoke_config())


@lru_cache(maxsize=None)
def tiny_sim_cfg():
    return load_sim_config_file(smoke_config())


@lru_cache(maxsize=None)
def unit_pool(length_s: float = 6.0, n: int = 2):
    """Tiny unit-test pool (seeds <9000, never verification seeds)."""
    geom = [341, 342][:n]
    trial = [441, 442][:n]
    return build_trajectory_pool(
        tiny_sim_cfg(), tiny_filter_cfg(), role="unit_test",
        geometry_seeds=geom, trial_seeds=trial, length_s=length_s, start_mode="zero",
    )


@lru_cache(maxsize=None)
def validation_pool_small(length_s: float = 6.0):
    """Tiny validation pool (seeds 9000-9999)."""
    return build_trajectory_pool(
        tiny_sim_cfg(), tiny_filter_cfg(), role="validation",
        geometry_seeds=[9511, 9512], trial_seeds=[9521, 9522],
        length_s=length_s, start_mode="zero",
    )


class RecordingPolicy(torch.nn.Module):
    """Wrap a policy and record every call's inputs/outputs (detached copies)."""

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model
        self.calls: List[Dict[str, Any]] = []
        self.outputs: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.calls = []
        self.outputs = []

    def forward(self, cnn, features30, hidden):
        h_in = None
        if hidden is not None:
            h_in = tuple(x.detach().clone() for x in hidden)
        self.calls.append({
            "cnn": cnn.detach().clone(),
            "features30": features30.detach().clone(),
            "hidden": h_in,
            "batch": int(cnn.shape[0]),
        })
        gain, correction, hidden_new = self.model(cnn, features30, hidden)
        self.outputs.append({
            "gain": gain.detach().clone(),
            "correction": correction.detach().clone(),
            "hidden": tuple(x.detach().clone() for x in hidden_new),
        })
        return gain, correction, hidden_new


def tiny_batch(length_s: float = 3.0, indices=None):
    if indices is None:
        indices = [0, 1]
    return gather_batch(unit_pool(6.0), indices, length_s=length_s)
