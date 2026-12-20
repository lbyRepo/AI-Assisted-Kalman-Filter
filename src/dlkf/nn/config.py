"""AI configuration loading, seed policy and architecture guards.

Ownership: this module is part of ``src/dlkf/nn`` and is written by the
ai-engineer.  It never changes navigation code or verification data.

Seed policy (contracts Section 8 / D016, D029)
-----------------------------------------------
* training trial/geometry seeds: below 10 000 and outside the validation range
  9000-9999 (this implementation requires < 9000 so training cannot overlap
  validation);
* validation seeds: 9000-9999 only;
* verification geometry seeds 10 000-10 004 and trial seeds 20 000-20 049 are
  forbidden for every AI role (training, validation, normalisation, selection);
* unit-test seeds: below 9000, also never in the verification ranges.

All seed lists are validated before any simulator call; the full seed manifest
is written next to the run logs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

TRAINING_SEED_UPPER = 9000  # exclusive; validation occupies 9000-9999
VALIDATION_SEED_RANGE = (9000, 9999)
VERIFICATION_GEOMETRY_SEEDS = tuple(range(10000, 10005))
VERIFICATION_TRIAL_SEEDS = tuple(range(20000, 20050))


def resolve_repo_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = resolve_repo_path(path)
    with open(p, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{p}: expected a mapping at top level")
    return data


def load_ai_config(path: str | Path) -> Dict[str, Any]:
    cfg = load_yaml(path)
    validate_training_config(cfg)
    return cfg


def config_hash(cfg: Dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _is_verification_seed(seed: int) -> bool:
    return seed in VERIFICATION_GEOMETRY_SEEDS or seed in VERIFICATION_TRIAL_SEEDS


def validate_seed_policy(
    role: str,
    geometry_seeds: Sequence[int],
    trial_seeds: Sequence[int],
) -> None:
    """Validate generator seeds for a role.

    Parameters
    ----------
    role : "train", "validation" or "unit_test"
    geometry_seeds, trial_seeds : sequences of ints
    """
    if len(geometry_seeds) != len(trial_seeds):
        raise ValueError(
            f"geometry/trial seed lists differ in length: {len(geometry_seeds)} vs {len(trial_seeds)}"
        )
    if not geometry_seeds:
        raise ValueError("seed lists must not be empty")
    for kind, seeds in (("geometry", geometry_seeds), ("trial", trial_seeds)):
        for raw in seeds:
            if isinstance(raw, bool) or not isinstance(raw, (int,)):
                raise ValueError(f"{role} {kind} seed {raw!r} is not an integer")
            s = int(raw)
            if s < 0:
                raise ValueError(f"{role} {kind} seed {s} is negative")
            if _is_verification_seed(s) or s >= 10000:
                raise ValueError(
                    f"{role} {kind} seed {s} is in a forbidden/verification range "
                    f"(allowed ranges: training/unit-test <9000, validation 9000-9999; "
                    f"verification uses geometry {VERIFICATION_GEOMETRY_SEEDS[0]}-"
                    f"{VERIFICATION_GEOMETRY_SEEDS[-1]} and trial "
                    f"{VERIFICATION_TRIAL_SEEDS[0]}-{VERIFICATION_TRIAL_SEEDS[-1]})"
                )
            if role == "train" and s >= TRAINING_SEED_UPPER:
                raise ValueError(
                    f"training seed {s} must be < {TRAINING_SEED_UPPER} (validation range is 9000-9999)"
                )
            if role == "validation" and not (VALIDATION_SEED_RANGE[0] <= s <= VALIDATION_SEED_RANGE[1]):
                raise ValueError(
                    f"validation seed {s} must be in {VALIDATION_SEED_RANGE[0]}-{VALIDATION_SEED_RANGE[1]}"
                )
            if role == "unit_test" and s >= TRAINING_SEED_UPPER:
                raise ValueError(f"unit-test seed {s} must be < {TRAINING_SEED_UPPER}")
    if role not in ("train", "validation", "unit_test"):
        raise ValueError(f"unknown seed role {role!r}")


def training_seed_pairs(data_cfg: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    """Expand the training seed ranges into explicit geometry/trial seed lists."""
    tcfg = data_cfg["training"]
    n = int(tcfg["num_samples"])
    if n <= 0:
        raise ValueError("data.training.num_samples must be positive")
    g0 = int(tcfg["geometry_seed_start"])
    t0 = int(tcfg["trial_seed_start"])
    geometry = [g0 + i for i in range(n)]
    trial = [t0 + i for i in range(n)]
    validate_seed_policy("train", geometry, trial)
    return geometry, trial


def validation_seed_pairs(data_cfg: Dict[str, Any]) -> Tuple[List[int], List[int]]:
    vcfg = data_cfg["validation"]
    geometry = [int(x) for x in vcfg["geometry_seeds"]]
    trial = [int(x) for x in vcfg["trial_seeds"]]
    validate_seed_policy("validation", geometry, trial)
    return geometry, trial


def load_sim_config_file(cfg: Dict[str, Any]):
    """Load the simulator config referenced by an AI training config."""
    from dlkf.nav.config import SimConfig

    return SimConfig.from_yaml(resolve_repo_path(cfg["sim_config"]))


def load_filter_config(cfg: Dict[str, Any]):
    """Load the learned-filter config with AI overrides applied."""
    from dlkf.nav.config import FilterConfig

    fc = FilterConfig.from_yaml(resolve_repo_path(cfg["filter_config"]))
    for k, v in (cfg.get("filter_overrides") or {}).items():
        if not hasattr(fc, k):
            raise KeyError(f"unknown FilterConfig override {k!r}")
        setattr(fc, k, v)
    fc.validate()
    return fc


def model_config_from_dict(d: Dict[str, Any]):
    from dlkf.nn.model import PolicyConfig

    return PolicyConfig.from_dict(d)


def validate_training_config(cfg: Dict[str, Any]) -> None:
    """Structural validation of an AI training/inference config dict."""
    required = ["sim_config", "filter_config", "model", "data", "training"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"AI config missing section(s): {missing}")
    if "seed" not in cfg["training"]:
        raise ValueError("training.seed is required")
    model_cfg = model_config_from_dict(cfg["model"])
    from dlkf.nn.model import require_paper_architecture

    require_paper_architecture(model_cfg, allow_ablation=True)

    data_cfg = cfg["data"]
    for section in ("training", "validation"):
        if section not in data_cfg:
            raise ValueError(f"data.{section} is required")
    training_seed_pairs(data_cfg)
    validation_seed_pairs(data_cfg)
    tcfg = data_cfg["training"]
    for key in ("slice_rng_seed", "start_mode", "num_samples", "geometry_seed_start", "trial_seed_start"):
        if key not in tcfg:
            raise ValueError(f"data.training.{key} is required")
    if float(data_cfg.get("length_s", 0.0)) <= 0:
        raise ValueError("data.length_s must be positive")
    if tcfg["start_mode"] not in ("zero", "random", "mixed"):
        raise ValueError("data.training.start_mode must be zero|random|mixed")
    if "length_s" not in data_cfg["validation"]:
        raise ValueError("data.validation.length_s is required")
    if "outage_intervals_s" not in data_cfg["validation"]:
        raise ValueError("data.validation.outage_intervals_s is required")
    if "stride_s" not in data_cfg["validation"]:
        raise ValueError("data.validation.stride_s is required")
    vlen = float(data_cfg["validation"]["length_s"])
    for a, b in data_cfg["validation"]["outage_intervals_s"]:
        if not (0 <= float(a) < float(b) <= vlen):
            raise ValueError("validation outage interval outside validation length")
    # contiguous training seed ranges must not cross into the validation range
    geometry, trial = training_seed_pairs(data_cfg)
    if max(geometry) >= TRAINING_SEED_UPPER or max(trial) >= TRAINING_SEED_UPPER:
        raise ValueError("training seed range crosses into the validation range")
    vgeom, vtrial = validation_seed_pairs(data_cfg)
    for a, b, label in ((geometry, vgeom, "geometry"), (geometry, vtrial, "geometry/trial"),
                        (trial, vgeom, "trial/geometry"), (trial, vtrial, "trial")):
        if set(a) & set(b):
            raise ValueError(f"training and validation {label} seed lists overlap")
    tr = cfg["training"]
    if int(tr.get("batch_size", 0)) <= 0:
        raise ValueError("training.batch_size must be positive")
    if int(tr.get("epochs", 0)) <= 0:
        raise ValueError("training.epochs must be positive")
    if int(tr.get("scheduler_epochs", tr.get("epochs", 1))) <= 0:
        raise ValueError("training.scheduler_epochs must be positive")
    if tr.get("selection_metric", "validation_total_unweighted_loss") != "validation_total_unweighted_loss":
        raise ValueError(
            "only the pre-registered selection_metric='validation_total_unweighted_loss' is supported"
        )
    for key in ("warmup", "outages", "update_stride_s_range", "loss", "optimizer", "scheduler", "evaluation"):
        if key not in tr:
            raise ValueError(f"training.{key} is required")
    warm = tr["warmup"]
    for key in ("short_epochs", "ramp_end_epoch"):
        if key not in warm:
            raise ValueError(f"training.warmup.{key} is required")
    if int(warm["ramp_end_epoch"]) < int(warm["short_epochs"]):
        raise ValueError("training.warmup.ramp_end_epoch must be >= short_epochs")
    if int(tr["outages"].get("enabled_from_epoch", 0)) < int(warm["short_epochs"]):
        raise ValueError("outages.enabled_from_epoch must be >= warmup.short_epochs")
    if tr.get("dtype", "float64") != "float64":
        raise ValueError(
            "training.dtype must be float64: float32/MPS were checked and diverge from the "
            "CPU float64 navigation reference (see docs/ai_api.md); training uses float64"
        )
    if tr.get("device", "cpu") != "cpu":
        raise ValueError("training.device must be cpu (float64 reference; MPS has no float64)")


def expand_seed_manifest(data_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Full seed manifest for logging/reproducibility (geometry and trial seeds)."""
    tg, tt = training_seed_pairs(data_cfg)
    vg, vt = validation_seed_pairs(data_cfg)
    return {
        "training": {
            "num_samples": len(tg),
            "geometry_seeds": tg,
            "trial_seeds": tt,
            "slice_rng_seed": int(data_cfg["training"]["slice_rng_seed"]),
            "start_mode": data_cfg["training"].get("start_mode", "mixed"),
            "start0_fraction": float(data_cfg["training"].get("start0_fraction", 0.2)),
        },
        "validation": {
            "num_samples": len(vg),
            "geometry_seeds": vg,
            "trial_seeds": vt,
            "length_s": float(data_cfg["validation"].get("length_s", data_cfg.get("length_s", 120.0))),
            "outage_intervals_s": data_cfg["validation"].get("outage_intervals_s", []),
        },
        "forbidden_verification_seeds": {
            "geometry": list(VERIFICATION_GEOMETRY_SEEDS),
            "trial": list(VERIFICATION_TRIAL_SEEDS),
        },
    }


__all__ = [
    "REPO_ROOT",
    "TRAINING_SEED_UPPER",
    "VALIDATION_SEED_RANGE",
    "VERIFICATION_GEOMETRY_SEEDS",
    "VERIFICATION_TRIAL_SEEDS",
    "resolve_repo_path",
    "load_yaml",
    "load_ai_config",
    "config_hash",
    "validate_seed_policy",
    "training_seed_pairs",
    "validation_seed_pairs",
    "load_sim_config_file",
    "load_filter_config",
    "model_config_from_dict",
    "validate_training_config",
    "expand_seed_manifest",
]
