"""End-to-end training of the CNN-LSTM DLKF policy through the nav filter.

The training loop calls the shared navigation runner ``run_learned`` with the
policy, so gradients reach the learned gain and IMU-correction heads through
the shared mechanisation/filter core.  Reference PVA appears only in the
smooth-L1 loss and validation metrics.

Paper-faithful protocol (contracts Section 8, paper Section 3)
---------------------------------------------------------------
* training pool: simulated 1-2 min windows from the shared simulator with the
  ADIS16465-class profile (D029 constant turn-on bias draw included by the
  simulator);
* warm-up: epochs 1-20 use 20 s windows (no outage); window length ramps
  linearly to the full sub-trajectory by epoch 40; no outages during the
  warm-up (interpreted here as epochs 0-39, since an outage cannot fit in very
  short windows);
* from epoch 40: one random 10-30 s GNSS outage per sub-trajectory per epoch
  and update stride drawn in {2,3,4,5} s per sub-trajectory per epoch;
* Adam lr 1e-3, weight decay 1e-5, batch 50, cosine annealing over the
  configured 500-epoch schedule, dropout 0.5, smooth-L1 adaptive weighting;
* validation uses only separate seeds 9000-9999, never verification seeds.

The wrapper ``run`` can be called from tests with a small config; the CLI is
``python -m dlkf.nn.train``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.utils as nn_utils
from torch.optim.lr_scheduler import CosineAnnealingLR

from dlkf.nav import build_update_schedule, sample_training_outages
from dlkf.nav.config import FilterConfig, SimConfig

from .config import (
    config_hash,
    expand_seed_manifest,
    load_ai_config,
    load_filter_config,
    load_sim_config_file,
    model_config_from_dict,
    resolve_repo_path,
    training_seed_pairs,
    validate_seed_policy,
    validate_training_config,
    validation_seed_pairs,
)
from .data import TrajectoryPool, build_trajectory_pool, gather_batch
from .evaluate import evaluate_policy_on_pool, run_batch
from .losses import (
    COMPONENTS,
    adaptive_weights_from_ema,
    pva_component_losses,
    update_ema,
    weighted_total_loss,
)
from .model import CNNLSTMPolicy, PolicyConfig, require_paper_architecture
from .checkpoints import environment_info, save_checkpoint, file_sha256


# ---------------------------------------------------------------------------
# Seeds / initialisation
# ---------------------------------------------------------------------------
def set_global_seed(seed: int) -> None:
    import random

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def initial_kalman_gain_bias(filter_cfg: FilterConfig) -> torch.Tensor:
    """One-step MBKF-like diagonal gain at P0/R, used only to initialise the gain head.

    H = [I6 0] (the configured lever arm is zero for this filter) and
    K0 = P0 H^T (H P0 H^T + R)^{-1}.  The attitude-gain rows are zero.  This is
    a documented head-initialisation choice (the paper does not specify head
    initialisation), not an inference-time constraint.
    """
    P0 = filter_cfg.P0_matrix(9, dtype=torch.float64)
    R = filter_cfg.R_matrix(dtype=torch.float64)
    H = torch.zeros(6, 9, dtype=torch.float64)
    H[:, :6] = torch.eye(6, dtype=torch.float64)
    S = H @ P0 @ H.T + R
    K0 = torch.linalg.solve(S, (P0 @ H.T).T).T  # 9x6
    return K0


def build_policy(cfg: Dict[str, Any], filter_cfg: FilterConfig) -> CNNLSTMPolicy:
    model_cfg = model_config_from_dict(cfg["model"])
    require_paper_architecture(model_cfg, allow_ablation=True)
    set_global_seed(int(cfg["training"]["seed"]))
    policy = CNNLSTMPolicy(model_cfg).double()
    K0 = initial_kalman_gain_bias(filter_cfg)
    policy.initialize_heads(gain_bias=K0, zero_weights=True)
    return policy


# ---------------------------------------------------------------------------
# Schedule and condition sampling
# ---------------------------------------------------------------------------
def epoch_length_s(epoch: int, cfg: Dict[str, Any], gnss_rate_hz: float) -> float:
    """Trajectory length for 0-based epoch per the warm-up/ramp schedule."""
    full = float(cfg["data"]["length_s"])
    warm = cfg["training"]["warmup"]
    short_epochs = int(warm.get("short_epochs", 20))
    ramp_end = int(warm.get("ramp_end_epoch", 40))
    short_len = float(warm.get("short_length_s", 20.0))
    short_len = min(short_len, full)
    if epoch < short_epochs:
        raw = short_len
    elif epoch < ramp_end:
        # linearly from short_len at the last short epoch to full at ramp_end-1
        denom = max(1, (ramp_end - 1) - (short_epochs - 1))
        frac = (epoch - (short_epochs - 1)) / float(denom)
        raw = short_len + frac * (full - short_len)
    else:
        raw = full
    # lengths are whole GNSS intervals (1 s grid) so that the GNSS timeline is unambiguous
    gnss_rate = float(gnss_rate_hz)
    length = round(raw * gnss_rate) / gnss_rate
    return float(min(max(length, min(short_len, full)), full))


def _validate_condition_config(cfg: Dict[str, Any]) -> None:
    tr = cfg["training"]
    lo, hi = tr["update_stride_s_range"]
    if not (int(lo) >= 1 and int(hi) >= int(lo)):
        raise ValueError("training.update_stride_s_range must be [lo,hi] with 1 <= lo <= hi")
    oc = tr["outages"]
    d = oc["duration_range_s"]
    if not (float(d[0]) > 0 and float(d[1]) >= float(d[0])):
        raise ValueError("training.outages.duration_range_s invalid")
    if not (float(oc["start_margin_s"]) >= 0 and float(oc["end_margin_s"]) >= 0):
        raise ValueError("outage margins must be non-negative")


def sample_training_conditions(
    rng: np.random.Generator,
    n: int,
    duration_s: float,
    cfg: Dict[str, Any],
    *,
    enable_outage: bool,
) -> Tuple[List[List[List[float]]], List[float]]:
    """Draw per-sample outage intervals and update strides for one epoch."""
    tr = cfg["training"]
    lo, hi = (int(x) for x in tr["update_stride_s_range"])
    oc = tr["outages"]
    durations = tuple(float(x) for x in oc["duration_range_s"])
    if enable_outage and duration_s < durations[1] + float(oc["start_margin_s"]) + float(oc["end_margin_s"]):
        raise ValueError(
            f"outage duration range {durations} with margins "
            f"({oc['start_margin_s']},{oc['end_margin_s']}) does not fit a {duration_s} s trajectory"
        )
    outages: List[List[List[float]]] = []
    strides: List[float] = []
    for _ in range(int(n)):
        stride = float(int(rng.integers(lo, hi + 1)))
        if enable_outage:
            sampled = sample_training_outages(
                rng, float(duration_s), duration_range=durations, count=1,
                start_margin_s=float(oc["start_margin_s"]),
                end_margin_s=float(oc["end_margin_s"]),
            )
            outages.append([list(map(float, x)) for x in sampled])
        else:
            outages.append([])
        strides.append(stride)
    return outages, strides


def _epoch_rng(seed: int, epoch: int, tag: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), int(tag)]))


# ---------------------------------------------------------------------------
# Normalisation statistics (training data only; no reference values)
# ---------------------------------------------------------------------------
def compute_normalization_statistics(
    policy: CNNLSTMPolicy,
    pool: TrajectoryPool,
    filter_cfg: FilterConfig,
    cfg: Dict[str, Any],
    *,
    batch_size: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compute CNN-window and feature statistics from training data only.

    A single deterministic pass over the training pool in ``eval()`` mode with
    the initial policy (zero head weights -> gain = initial MBKF-like gain,
    correction = 0) is run through the nav runner; the runner's raw windows and
    30-D features at active updates are accumulated.  Outages/update strides
    follow the training distribution (one draw with the configured normalisation
    RNG seed).  Zero-padded CNN rows are included in the statistics.
    """
    tr = cfg["training"]
    data_cfg = cfg["data"]
    norm_cfg = data_cfg.get("normalization", {}) or {}
    seed = int(norm_cfg.get("rng_seed", int(data_cfg["training"]["slice_rng_seed"]) + 101))
    apply_outages = bool(norm_cfg.get("apply_outages", True))
    n = len(pool)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 77]))
    outages, strides = sample_training_conditions(
        rng, n, pool.length_s, cfg, enable_outage=apply_outages
    )
    if batch_size is None:
        batch_size = int(tr["batch_size"])
    batch_size = max(1, int(batch_size))
    win_sum = torch.zeros(15, dtype=torch.float64)
    win_sumsq = torch.zeros(15, dtype=torch.float64)
    win_count = 0
    feat_sum = torch.zeros(30, dtype=torch.float64)
    feat_sumsq = torch.zeros(30, dtype=torch.float64)
    feat_count = 0
    active_updates = 0
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            for start in range(0, n, batch_size):
                idx = list(range(start, min(start + batch_size, n)))
                batch = gather_batch(pool, idx, length_s=pool.length_s)
                res = run_batch(
                    policy, batch, filter_cfg,
                    per_sample_outages=[outages[i] for i in idx],
                    per_sample_strides=[strides[i] for i in idx],
                    store_features=True,
                )
                active = res.updates["active"].bool()
                n_act = int(active.sum().item())
                active_updates += n_act
                if n_act == 0:
                    continue
                windows = res.features["cnn_windows"][active].reshape(-1, 15).detach()
                feats = res.features["features30"][active].reshape(-1, 30).detach()
                win_sum += windows.sum(dim=0)
                win_sumsq += (windows * windows).sum(dim=0)
                win_count += int(windows.shape[0])
                feat_sum += feats.sum(dim=0)
                feat_sumsq += (feats * feats).sum(dim=0)
                feat_count += int(feats.shape[0])
                if verbose:
                    print(
                        f"[norm] batch {start//batch_size + 1}/"
                        f"{math.ceil(n/batch_size)} active={n_act}",
                        flush=True,
                    )
    finally:
        policy.train(was_training)
    if win_count == 0 or feat_count == 0:
        raise RuntimeError("normalisation pass produced no active updates")
    win_mean = win_sum / win_count
    win_var = (win_sumsq / win_count - win_mean * win_mean).clamp_min(0.0)
    feat_mean = feat_sum / feat_count
    feat_var = (feat_sumsq / feat_count - feat_mean * feat_mean).clamp_min(0.0)
    win_std_emp = torch.sqrt(win_var)
    feat_std_emp = torch.sqrt(feat_var)
    # Floor near-zero/zero variances: with the initial MBKF-like gain the attitude
    # rows of the gain are zero, so the attitude xpost feature channels have exactly
    # zero variance in this pass; without a floor, later nonzero attitude
    # corrections would be divided by 1e-6.  The floor is a documented engineering
    # stabiliser, not a data statistic.
    min_std = float(norm_cfg.get("min_std", 0.01))
    if not (min_std > 0):
        raise ValueError("data.normalization.min_std must be positive")
    stats = {
        "cnn_mean": win_mean.tolist(),
        "cnn_std": torch.clamp(win_std_emp, min=min_std).tolist(),
        "features_mean": feat_mean.tolist(),
        "features_std": torch.clamp(feat_std_emp, min=min_std).tolist(),
        "cnn_std_empirical": win_std_emp.tolist(),
        "features_std_empirical": feat_std_emp.tolist(),
        "std_floor": min_std,
        "cnn_rows_counted": int(win_count),
        "feature_rows_counted": int(feat_count),
        "active_updates_counted": int(active_updates),
        "rng_seed": int(seed),
        "apply_outages": bool(apply_outages),
        "policy_state_during_pass": "eval, initial head weights (gain=K_init, correction=0)",
        "zero_padded_cnn_rows_included": True,
    }
    return stats


def _apply_normalization_stats(policy: CNNLSTMPolicy, stats: Dict[str, Any]) -> None:
    policy.set_normalization(
        cnn_mean=torch.tensor(stats["cnn_mean"], dtype=torch.float64),
        cnn_std=torch.tensor(stats["cnn_std"], dtype=torch.float64),
        features_mean=torch.tensor(stats["features_mean"], dtype=torch.float64),
        features_std=torch.tensor(stats["features_std"], dtype=torch.float64),
    )


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
class _Jsonl:
    def __init__(self, path: Path, append: bool = False) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a" if append else "w", encoding="utf-8")

    def write(self, obj: Dict[str, Any]) -> None:
        self._fh.write(json.dumps(obj, sort_keys=True, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def _relpath_or_str(p: Path) -> str:
    try:
        return str(p.relative_to(resolve_repo_path(".")))
    except Exception:
        return str(p)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_from_config(
    cfg: Dict[str, Any],
    *,
    run_id: Optional[str] = None,
    epochs_override: Optional[int] = None,
    max_wall_seconds: Optional[float] = None,
    resume: Optional[str] = None,
    overwrite: bool = False,
    checkpoint_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    do_plots: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run training and return the final summary dict (also written to disk)."""
    validate_training_config(cfg)
    tr = cfg["training"]
    data_cfg = cfg["data"]
    run_id = str(run_id or cfg.get("run_id") or "")
    if not run_id:
        raise ValueError("run_id is required (config top-level 'run_id' or CLI --run-id)")
    ckpt_template = checkpoint_dir or tr["checkpoint_dir"]
    log_template = log_dir or tr["log_dir"]
    ckpt_dir = resolve_repo_path(str(ckpt_template).format(run_id=run_id))
    log_dir_p = resolve_repo_path(str(log_template).format(run_id=run_id))
    if resume is None and not overwrite and (ckpt_dir.exists() or log_dir_p.exists()):
        existing = list(ckpt_dir.glob("*")) if ckpt_dir.exists() else []
        existing += list(log_dir_p.glob("*")) if log_dir_p.exists() else []
        if existing:
            raise FileExistsError(
                f"run output already exists for {run_id!r} in {ckpt_dir} / {log_dir_p}; "
                "use --overwrite or a new run_id"
            )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir_p.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(int(tr.get("torch_num_threads", 4)))
    device = "cpu"
    dtype = torch.float64
    plan_epochs = int(epochs_override or tr["epochs"])
    if plan_epochs <= 0:
        raise ValueError("epochs must be positive")
    scheduler_epochs = int(tr.get("scheduler_epochs", tr["epochs"]))
    if scheduler_epochs <= 0:
        raise ValueError("scheduler_epochs must be positive")
    batch_size = int(tr["batch_size"])
    seed = int(tr["seed"])
    loss_cfg = tr["loss"]
    beta = float(loss_cfg.get("smooth_l1_beta", 1.0))
    ema_decay = float(loss_cfg.get("ema_decay", 0.99))
    clip = tuple(float(x) for x in loss_cfg.get("weight_clip", [0.05, 50.0]))
    adaptive = bool(loss_cfg.get("adaptive", True))
    grad_clip = float(tr.get("gradient_clip_norm", 0.0) or 0.0)
    val_every = int(tr.get("evaluation", {}).get("val_every_epochs", 5))
    evaluate_initial = bool(tr.get("evaluation", {}).get("evaluate_initial", True))
    save_last_every = int(tr.get("save_last_every_epochs", 1))
    selection_metric_name = str(tr.get("selection_metric", "validation_total_unweighted_loss"))

    # ------------------------------------------------------------ config copy
    if verbose:
        print(f"[train] run_id={run_id} plan_epochs={plan_epochs} scheduler_epochs={scheduler_epochs}")
    _write_run_config(log_dir_p, cfg, run_id, plan_epochs, max_wall_seconds, resume)
    seed_manifest = expand_seed_manifest(data_cfg)
    _write_json(log_dir_p / "seeds.json", seed_manifest)
    _write_json(log_dir_p / "environment.json", environment_info(device, "float64"))

    # ------------------------------------------------------------ data
    sim_cfg_orig = load_sim_config_file(cfg)
    filter_cfg = load_filter_config(cfg)
    cfg = copy.deepcopy(cfg)
    gnss_rate_hz = float(sim_cfg_orig.gnss.rate_hz)
    _validate_condition_config(cfg)
    eval_cfg = cfg["training"]
    geom_tr, trial_tr = training_seed_pairs(data_cfg)
    geom_va, trial_va = validation_seed_pairs(data_cfg)

    t_data0 = time.time()
    if verbose:
        print(f"[data] building training pool: {len(geom_tr)} windows x {data_cfg['length_s']} s", flush=True)
    train_pool = build_trajectory_pool(
        sim_cfg_orig, filter_cfg, role="train",
        geometry_seeds=geom_tr, trial_seeds=trial_tr,
        length_s=float(data_cfg["length_s"]),
        start_mode=str(data_cfg["training"].get("start_mode", "mixed")),
        start0_fraction=float(data_cfg["training"].get("start0_fraction", 0.2)),
        start_rng_seed=int(data_cfg["training"]["slice_rng_seed"]),
        progress=(lambda i, n, s: print(f"[data] train {i}/{n} seeds=({s.geometry_seed},{s.trial_seed}) start={s.start_time_s}", flush=True)) if verbose and len(geom_tr) <= 20 else None,
    )
    vcfg = data_cfg["validation"]
    if verbose:
        print(f"[data] building validation pool: {len(geom_va)} windows x {vcfg['length_s']} s", flush=True)
    val_pool = build_trajectory_pool(
        sim_cfg_orig, filter_cfg, role="validation",
        geometry_seeds=geom_va, trial_seeds=trial_va,
        length_s=float(vcfg["length_s"]),
        start_mode="zero",
    )
    data_gen_seconds = time.time() - t_data0
    _write_json(log_dir_p / "data_manifest.json", {
        "training": train_pool.seeds(),
        "validation": val_pool.seeds(),
        "training_length_s": train_pool.length_s,
        "validation_length_s": val_pool.length_s,
        "alignment_history_s": train_pool.alignment_history_s,
        "train_pool_size": len(train_pool),
        "val_pool_size": len(val_pool),
        "data_generation_seconds": data_gen_seconds,
        "sim_config": cfg["sim_config"],
        "filter_config": cfg["filter_config"],
        "filter_overrides": cfg.get("filter_overrides", {}),
        "sim_config_sha256": _file_sha(cfg["sim_config"]),
        "imu_profile": sim_cfg_orig.imu.name,
        "imu_profile_dict": sim_cfg_orig.imu.to_dict(),
        "simulator_seed_semantics": "dlkf.nav.simulate; geometry and trial seeds logged; D029 constant bias draw by simulator",
    })

    # ------------------------------------------------------------ model / optimiser
    policy = build_policy(cfg, filter_cfg)
    norm_seconds = 0.0
    norm_stats: Optional[Dict[str, Any]] = None
    resume_ckpt: Optional[Dict[str, Any]] = None
    if resume is not None:
        from .checkpoints import load_checkpoint

        resume_ckpt = load_checkpoint(resume)
        expected = policy.config.to_dict()
        if resume_ckpt["model_config"] != expected:
            raise ValueError("resume checkpoint model config differs from the current config")
        policy.load_state_dict(resume_ckpt["state_dict"], strict=True)
        norm_stats = resume_ckpt.get("normalization")
        if verbose:
            print(f"[resume] loaded {resume} epoch={resume_ckpt['training']['epoch']} step={resume_ckpt['training']['global_step']}", flush=True)
    else:
        if verbose:
            print("[norm] computing training-only normalisation buffers", flush=True)
        norm_stats = compute_normalization_statistics(policy, train_pool, filter_cfg, cfg, verbose=verbose)
        norm_seconds = time.time() - t_data0 - data_gen_seconds
        _apply_normalization_stats(policy, norm_stats)
    _write_json(log_dir_p / "normalization.json", norm_stats)
    policy.train()

    opt_cfg = tr["optimizer"]
    if str(opt_cfg.get("name", "adam")).lower() != "adam":
        raise ValueError("only Adam is implemented (paper: Adam)")
    optimizer = torch.optim.Adam(
        policy.parameters(), lr=float(opt_cfg["lr"]), weight_decay=float(opt_cfg.get("weight_decay", 0.0))
    )
    sched_cfg = tr["scheduler"]
    if str(sched_cfg.get("name", "cosine_annealing")).lower() not in ("cosine_annealing", "cosineannealing", "cosine"):
        raise ValueError("only cosine annealing is implemented (paper: cosine annealing)")
    scheduler = CosineAnnealingLR(
        optimizer, T_max=int(scheduler_epochs), eta_min=float(sched_cfg.get("eta_min", 0.0))
    )
    ema: Optional[Dict[str, torch.Tensor]] = None
    start_epoch = 0
    global_step = 0
    best_metric: Optional[float] = None
    best_epoch: Optional[int] = None
    best_validation: Optional[Dict[str, Any]] = None
    resumed = False
    if resume_ckpt is not None:
        rs = resume_ckpt.get("resume")
        if not rs:
            raise ValueError("resume checkpoint has no resume state (pass a 'last' checkpoint)")
        optimizer.load_state_dict(rs["optimizer_state"])
        scheduler.load_state_dict(rs["scheduler_state"])
        ema = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in rs["ema_losses"].items()}
        torch.set_rng_state(rs["torch_rng_state"])
        start_epoch = int(resume_ckpt["training"]["epoch"]) + 1
        global_step = int(resume_ckpt["training"]["global_step"])
        best_metric = resume_ckpt.get("best_metric")
        best_epoch = resume_ckpt.get("best_epoch")
        best_validation = resume_ckpt.get("best_validation")
        resumed = True
        if verbose:
            print(f"[resume] start_epoch={start_epoch} global_step={global_step} best_metric={best_metric}", flush=True)

    # ------------------------------------------------------------ logs
    append_logs = resumed
    epochs_log = _Jsonl(log_dir_p / "epochs.jsonl", append=append_logs)
    steps_log = _Jsonl(log_dir_p / "steps.jsonl", append=append_logs)
    vals_log = _Jsonl(log_dir_p / "validation.jsonl", append=append_logs)
    run_log = _Jsonl(log_dir_p / "events.jsonl", append=append_logs)
    run_log.write({"event": "start_or_resume", "run_id": run_id, "resumed": resumed,
                   "plan_epochs": plan_epochs, "start_epoch": start_epoch,
                   "global_step": global_step, "config_hash": config_hash(cfg)})

    outage_cfg = tr["outages"]
    outage_from_epoch = int(outage_cfg.get("enabled_from_epoch", 40))
    outageless_epochs = int(tr["warmup"].get("short_epochs", 20))
    if outage_from_epoch < outageless_epochs:
        raise ValueError("outages.enabled_from_epoch must be >= warmup.short_epochs")

    def condition_for_epoch(epoch: int, length_s: float) -> Tuple[List[List[List[float]]], List[float], np.random.Generator]:
        rng = _epoch_rng(seed, epoch, 1009)
        enable_outage = bool(epoch >= outage_from_epoch)
        outages, strides = sample_training_conditions(
            rng, len(train_pool), length_s, cfg, enable_outage=enable_outage
        )
        return outages, strides, rng

    def validation_now(epoch: int, policy_obj, *, save_best: bool) -> Dict[str, Any]:
        nonlocal best_metric, best_epoch, best_validation
        val_cfg = data_cfg["validation"]
        val_outage = [list(map(float, x)) for x in val_cfg.get("outage_intervals_s", [])]
        val_stride = float(val_cfg.get("stride_s", 1.0))
        val = evaluate_policy_on_pool(
            policy_obj, val_pool, None, filter_cfg=filter_cfg,
            outage_intervals=val_outage, stride_s=val_stride, beta=beta,
        )
        metric = float(val["loss_total_unweighted"])
        rec = {
            "event": "validation",
            "epoch": int(epoch),
            "metric_name": selection_metric_name,
            "metric_value": metric,
            "loss_components": val["loss_components"],
            "metrics": val["metrics"],
            "policy_call_count": val["policy_call_count"],
            "active_updates": val["active_updates"],
            "num_samples": val["num_samples"],
            "validation_geometry_seeds": geom_va,
            "validation_trial_seeds": trial_va,
            "outage_intervals_s": val_outage,
            "stride_s": val_stride,
        }
        vals_log.write(rec)
        if save_best and (best_metric is None or metric < best_metric):
            best_metric = metric
            best_epoch = int(epoch)
            best_validation = rec
            save_checkpoint(
                ckpt_dir / "best.pt", policy_obj, cfg, epoch=epoch, global_step=global_step,
                validation=rec, selection_metric=selection_metric_name,
                best_epoch=best_epoch, best_metric=best_metric, best_validation=best_validation,
                extra={"seeds": seed_manifest, "achieved": {"epoch": epoch, "global_step": global_step,
                                                            "dataset_hours": dataset_hours}},
            )
            run_log.write({"event": "new_best", "epoch": int(epoch), "metric": metric})
            if verbose:
                print(f"[val] epoch {epoch}: NEW BEST {selection_metric_name}={metric:.6f}", flush=True)
        elif verbose:
            print(f"[val] epoch {epoch}: {selection_metric_name}={metric:.6f}", flush=True)
        return rec

    dataset_hours = len(train_pool) * train_pool.length_s / 3600.0

    wall_start = time.time()
    status = "running"
    last_val_epoch: Optional[int] = None

    # ------------------------------------------------------------ initial validation
    if not resumed and evaluate_initial:
        rec = validation_now(0, policy, save_best=True)
        init_last = save_checkpoint(
            ckpt_dir / "initial.pt", policy, cfg, epoch=0, global_step=global_step,
            validation=rec, selection_metric=selection_metric_name,
            best_epoch=best_epoch, best_metric=best_metric, best_validation=best_validation,
            extra={"seeds": seed_manifest},
        )
        if verbose:
            print(f"[init] saved {init_last}", flush=True)
        last_val_epoch = 0

    epochs_completed_now = start_epoch
    for epoch in range(start_epoch, plan_epochs):
        t_epoch0 = time.time()
        length_s = epoch_length_s(epoch, cfg, gnss_rate_hz)
        outages, strides, rng = condition_for_epoch(epoch, length_s)
        order = rng.permutation(len(train_pool))
        order_list = [int(x) for x in order]
        enable_outage = epoch >= outage_from_epoch
        step_losses: List[float] = []
        step_comp: List[Dict[str, float]] = []
        step_weights: List[Dict[str, float]] = []
        step_grad: List[float] = []
        n_steps = 0
        for bstart in range(0, len(order_list), batch_size):
            batch_idx = order_list[bstart : bstart + batch_size]
            batch = gather_batch(train_pool, batch_idx, length_s=length_s)
            res = run_batch(
                policy, batch, filter_cfg,
                per_sample_outages=[outages[i] for i in batch_idx],
                per_sample_strides=[strides[i] for i in batch_idx],
                store_features=False,
            )
            losses = pva_component_losses(
                res.p_ned, res.v_ned, res.q_nb,
                batch["truth_p"], batch["truth_v"], batch["truth_q"], beta=beta,
            )
            if ema is None:
                ema = update_ema(None, losses, ema_decay)
            if adaptive:
                weights = adaptive_weights_from_ema(ema, clip=clip)
            else:
                weights = {k: torch.tensor(1.0, dtype=torch.float64) for k in COMPONENTS}
            total = weighted_total_loss(losses, weights)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            if grad_clip > 0:
                grad_norm = float(nn_utils.clip_grad_norm_(policy.parameters(), max_norm=grad_clip))
            else:
                grad_norm = float(
                    torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in policy.parameters() if p.grad is not None))
                )
            optimizer.step()
            ema = update_ema(ema, losses, ema_decay)
            n_steps += 1
            global_step += 1
            step_losses.append(float(total.detach().item()))
            comp_f = {k: float(losses[k].detach().item()) for k in COMPONENTS}
            step_comp.append(comp_f)
            step_weights.append({k: float(torch.as_tensor(weights[k]).detach().item()) for k in COMPONENTS})
            step_grad.append(grad_norm)
            steps_log.write({
                "event": "step", "epoch": int(epoch), "step_in_epoch": n_steps - 1,
                "global_step": global_step, "length_s": length_s, "batch_size": len(batch_idx),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "loss_weighted": step_losses[-1], "loss_components": comp_f,
                "weights": step_weights[-1], "grad_norm_preclip": grad_norm,
                "enable_outage": enable_outage,
                "mean_outage_duration_s": float(np.mean([(o[0][1] - o[0][0]) if o else 0.0 for o in [outages[i] for i in batch_idx]])),
                "wall_since_epoch_start_s": float(time.time() - t_epoch0),
            })
        scheduler.step()
        epochs_completed_now = epoch + 1
        epoch_rec = {
            "event": "epoch", "epoch": int(epoch), "length_s": length_s,
            "num_batches": n_steps, "samples_seen": len(order_list),
            "outages_enabled": enable_outage,
            "lr_after_step": float(optimizer.param_groups[0]["lr"]),
            "loss_weighted_mean": float(np.mean(step_losses)) if step_losses else float("nan"),
            "loss_components_mean": {k: float(np.mean([c[k] for c in step_comp])) for k in COMPONENTS},
            "weights_mean": {k: float(np.mean([w[k] for w in step_weights])) for k in COMPONENTS},
            "grad_norm_mean": float(np.mean(step_grad)) if step_grad else float("nan"),
            "grad_norm_max": float(np.max(step_grad)) if step_grad else float("nan"),
            "epoch_wall_s": float(time.time() - t_epoch0),
            "global_step": global_step,
            "wall_elapsed_s": float(time.time() - wall_start),
        }
        epochs_log.write(epoch_rec)
        if verbose:
            print(
                f"[epoch {epoch}] len={length_s:.1f}s loss={epoch_rec['loss_weighted_mean']:.5f} "
                f"P={epoch_rec['loss_components_mean']['position']:.5f} "
                f"V={epoch_rec['loss_components_mean']['velocity']:.5f} "
                f"H={epoch_rec['loss_components_mean']['attitude']:.5f} "
                f"lr={epoch_rec['lr_after_step']:.3e} steps={n_steps} wall={epoch_rec['epoch_wall_s']:.1f}s",
                flush=True,
            )
        do_val = ((epoch + 1) % max(1, val_every) == 0) or (epoch == plan_epochs - 1)
        if do_val:
            validation_now(epoch, policy, save_best=True)
            last_val_epoch = epoch
        if save_last_every > 0 and ((epoch + 1) % save_last_every == 0 or do_val or epoch == plan_epochs - 1):
            save_checkpoint(
                ckpt_dir / "last.pt", policy, cfg, epoch=epoch, global_step=global_step,
                validation=None, selection_metric=selection_metric_name,
                best_epoch=best_epoch, best_metric=best_metric, best_validation=best_validation,
                resume_state={
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "ema_losses": {k: float(v.item()) for k, v in (ema or {}).items()},
                    "torch_rng_state": torch.get_rng_state(),
                    "epoch_completed": int(epoch),
                },
                extra={"seeds": seed_manifest, "achieved": {
                    "epoch": epoch, "global_step": global_step, "dataset_hours": dataset_hours}},
            )
            write_summary(log_dir_p, ckpt_dir, run_id, cfg, plan_epochs, scheduler_epochs,
                          epochs_completed_now, global_step, len(train_pool), train_pool.length_s,
                          batch_size, status, best_metric, best_epoch, best_validation,
                          wall_start, data_gen_seconds, norm_seconds, last_val_epoch)
        if max_wall_seconds is not None and (time.time() - wall_start) >= float(max_wall_seconds):
            status = "stopped_by_walltime"
            run_log.write({"event": "stop_walltime", "epoch": int(epoch),
                           "wall_elapsed_s": float(time.time() - wall_start)})
            break
    else:
        status = "complete"

    # final checkpoint even if loop did not enter (resumed at end) and final validation
    if last_val_epoch is None or last_val_epoch != epochs_completed_now - 1:
        if epochs_completed_now > 0:
            validation_now(epochs_completed_now - 1, policy, save_best=True)
            last_val_epoch = epochs_completed_now - 1
    if status == "running":
        status = "complete"
    # save final last checkpoint with resume state
    final_epoch = epochs_completed_now - 1
    save_checkpoint(
        ckpt_dir / "last.pt", policy, cfg, epoch=final_epoch, global_step=global_step,
        validation=best_validation, selection_metric=selection_metric_name,
        best_epoch=best_epoch, best_metric=best_metric, best_validation=best_validation,
        resume_state={
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "ema_losses": {k: float(v.item()) for k, v in (ema or {}).items()},
            "torch_rng_state": torch.get_rng_state(),
            "epoch_completed": int(final_epoch),
        },
        extra={"seeds": seed_manifest, "achieved": {
            "epoch": final_epoch, "global_step": global_step, "dataset_hours": dataset_hours}},
    )
    if best_epoch is None and (ckpt_dir / "best.pt").exists() is False:
        # no validation ran (e.g. zero epochs); save a best copy of the final policy
        save_checkpoint(
            ckpt_dir / "best.pt", policy, cfg, epoch=final_epoch, global_step=global_step,
            validation=None, selection_metric=selection_metric_name,
            best_epoch=best_epoch, best_metric=best_metric, best_validation=best_validation,
            extra={"seeds": seed_manifest},
        )
    epochs_log.close(); steps_log.close(); vals_log.close(); run_log.close()
    wall_end = time.time()
    summary = write_summary(log_dir_p, ckpt_dir, run_id, cfg, plan_epochs, scheduler_epochs,
                           epochs_completed_now, global_step, len(train_pool), train_pool.length_s,
                           batch_size, status, best_metric, best_epoch, best_validation,
                           wall_start, data_gen_seconds, norm_seconds, last_val_epoch,
                           finalize=True, wall_end=wall_end)
    if do_plots:
        try:
            _make_plots(log_dir_p)
        except Exception as exc:  # pragma: no cover - plotting is evidence only
            if verbose:
                print(f"[plot] skipped: {exc}", flush=True)
    if verbose:
        print(f"[done] status={status} epochs={epochs_completed_now}/{plan_epochs} "
              f"steps={global_step} best_epoch={best_epoch} best_metric={best_metric}", flush=True)
        print(f"[done] best={ckpt_dir/'best.pt'} last={ckpt_dir/'last.pt'} logs={log_dir_p}", flush=True)
    return summary


def _file_sha(path: str | Path) -> Optional[str]:
    try:
        return file_sha256(resolve_repo_path(path))
    except Exception:
        return None


def _write_run_config(log_dir: Path, cfg: Dict[str, Any], run_id: str, plan_epochs: int,
                      max_wall_seconds: Optional[float], resume: Optional[str]) -> None:
    import yaml

    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "config_used.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=True)
    _write_json(log_dir / "run_request.json", {
        "run_id": run_id, "plan_epochs": plan_epochs,
        "max_wall_seconds": max_wall_seconds, "resume": resume,
        "config_hash": config_hash(cfg), "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })


def write_summary(
    log_dir: Path, ckpt_dir: Path, run_id: str, cfg: Dict[str, Any], plan_epochs: int,
    scheduler_epochs: int, epochs_completed: int, global_step: int, pool_size: int,
    train_length_s: float, batch_size: int, status: str, best_metric: Optional[float],
    best_epoch: Optional[int], best_validation: Optional[Dict[str, Any]],
    wall_start: float, data_gen_seconds: float, norm_seconds: float,
    last_val_epoch: Optional[int], *, finalize: bool = False, wall_end: Optional[float] = None,
) -> Dict[str, Any]:
    now = time.time()
    wall_end = now if wall_end is None else wall_end
    ds_hours = float(pool_size) * float(train_length_s) / 3600.0
    tr = cfg["training"]
    summary = {
        "run_id": run_id,
        "status": status,
        "finalized": bool(finalize),
        "paper_scale": bool(
            epochs_completed >= 500 and ds_hours >= 8.0 - 1e-9 and int(batch_size) == 50
        ),
        "planned_epochs": int(plan_epochs),
        "scheduler_epochs": int(scheduler_epochs),
        "epochs_completed": int(epochs_completed),
        "global_steps": int(global_step),
        "batch_size": int(batch_size),
        "dataset_trajectories": int(pool_size),
        "trajectory_length_s": float(train_length_s),
        "dataset_simulated_hours": ds_hours,
        "samples_seen_approx": int(global_step * batch_size),
        "device": "cpu",
        "dtype": "float64",
        "torch_num_threads": int(torch.get_num_threads()),
        "wall_seconds_total": float(wall_end - wall_start),
        "data_generation_seconds": float(data_gen_seconds),
        "normalization_pass_seconds": float(norm_seconds),
        "last_val_epoch": last_val_epoch,
        "selection_metric": str(tr.get("selection_metric", "validation_total_unweighted_loss")),
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "best_validation": best_validation,
        "checkpoint_best": _relpath_or_str(ckpt_dir / "best.pt"),
        "checkpoint_last": _relpath_or_str(ckpt_dir / "last.pt"),
        "log_dir": _relpath_or_str(log_dir),
        "config_hash": config_hash(cfg),
        "environment": environment_info("cpu", "float64"),
        "paper_reference_scale": "8 h simulated training data, 500 epochs, batch 50, RTX 2080 Ti (~2.5 h)",
        "notes": [
            "Reduced pilot/main runs are not the paper-scale result unless paper_scale is true.",
            "Training used CPU float64; float32/MPS were checked and diverge from the float64 navigation reference.",
            "Reference PVA appears only in the loss/validation metrics; policy inputs are raw nav windows/features.",
            "Validation seeds 9000-9999 only; verification seeds 10000-10004/20000-20049 never used.",
        ],
    }
    _write_json(log_dir / "summary.json", summary)
    if finalize:
        _write_json(log_dir / "history_summary.json", {
            "epochs": _read_jsonl(log_dir / "epochs.jsonl"),
            "validation": _read_jsonl(log_dir / "validation.jsonl"),
            "summary": summary,
        })
    return summary


def _make_plots(log_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = _read_jsonl(log_dir / "epochs.jsonl")
    vals = [v for v in _read_jsonl(log_dir / "validation.jsonl") if v.get("event") == "validation"]
    if not epochs:
        return
    ep = [e["epoch"] for e in epochs]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [e["loss_components_mean"]["position"] for e in epochs], label="train P")
    ax[0].plot(ep, [e["loss_components_mean"]["velocity"] for e in epochs], label="train V")
    ax[0].plot(ep, [e["loss_components_mean"]["attitude"] for e in epochs], label="train H")
    if vals:
        ax[0].plot([v["epoch"] for v in vals], [v["metric_value"] for v in vals], "k.-", label="validation total")
    ax[0].set_yscale("log"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("smooth-L1 (unweighted / validation)")
    ax[0].set_title("Training and validation loss"); ax[0].legend(); ax[0].grid(True, alpha=0.3)
    for k in ("position", "velocity", "attitude"):
        ax[1].plot(ep, [e["weights_mean"][k] for e in epochs], label=f"w_{k[0]}")
    ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("adaptive weight (mean=1)")
    ax[1].set_title("Adaptive loss weights"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(log_dir / "loss_curves.png", dpi=130); plt.close(fig)

    if vals:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ev = [v["epoch"] for v in vals]
        ax[0].plot(ev, [v["metrics"]["outage"].get("pos2d_rms_m", float("nan")) for v in vals], "o-", label="outage 2D RMS [m]")
        ax[0].plot(ev, [v["metrics"]["aided"].get("pos2d_rms_m", float("nan")) for v in vals], "s-", label="aided 2D RMS [m]")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("m"); ax[0].set_title("Validation position RMS (30 s outage window)")
        ax[0].legend(); ax[0].grid(True, alpha=0.3)
        ax[1].plot(ev, [v["metrics"]["outage"].get("pos3d_rms_m", float("nan")) for v in vals], "o-", label="outage 3D")
        ax[1].plot(ev, [v["metrics"]["aided"].get("vel3d_rms_m_s", float("nan")) for v in vals], "s-", label="aided V 3D")
        ax[1].set_xlabel("epoch"); ax[1].set_title("Validation secondary metrics"); ax[1].legend(); ax[1].grid(True, alpha=0.3)
        fig.tight_layout(); fig.savefig(log_dir / "validation_metrics.png", dpi=130); plt.close(fig)
    if any("grad_norm_preclip" in e for e in _read_jsonl(log_dir / "steps.jsonl")):
        steps = _read_jsonl(log_dir / "steps.jsonl")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot([s["global_step"] for s in steps], [s["grad_norm_preclip"] for s in steps], lw=0.7)
        ax.set_xlabel("global step"); ax.set_ylabel("pre-clip gradient norm"); ax.set_title("Gradient norm")
        ax.grid(True, alpha=0.3); fig.tight_layout(); fig.savefig(log_dir / "grad_norm.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train the CNN-LSTM DLKF policy")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-wall-seconds", type=float, default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_ai_config(args.config)
    summary = train_from_config(
        cfg,
        run_id=args.run_id,
        epochs_override=args.epochs,
        max_wall_seconds=args.max_wall_seconds,
        resume=args.resume,
        overwrite=args.overwrite,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        do_plots=not args.no_plots,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
