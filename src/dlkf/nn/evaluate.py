"""Evaluation helpers and CLIs for the DLKF policy.

All inference goes through the shared navigation runner
(``dlkf.nav.runners.run_learned``); this module only prepares masks, calls the
runner, and scores the returned trajectory against reference PVA.  Reference
PVA is used here for scoring/loss only and never enters the policy inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from dlkf.nav import (
    FilterConfig,
    SimConfig,
    align_gnss_aided,
    build_outage_mask,
    build_update_schedule,
    run_learned,
    simulate,
)
from dlkf.nav.state import NavState, ReferenceFrame

from .config import (
    load_ai_config,
    load_filter_config,
    resolve_repo_path,
    validation_seed_pairs,
)
from .data import TrajectoryPool, build_trajectory_pool, gather_batch
from .losses import pva_component_losses, trajectory_metrics


# ---------------------------------------------------------------------------
# Mask/runner preparation
# ---------------------------------------------------------------------------
def apply_masks(
    batch: Dict[str, Any],
    *,
    outage_intervals: Optional[Sequence[Sequence[float]]] = None,
    per_sample_outages: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    stride_s: float = 1.0,
    per_sample_strides: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply GNSS outages and the update schedule to a batch.

    Returns ``(gnss_pv_masked, gnss_valid, update_mask)``.  Values at invalid
    epochs are set to NaN (as in production outages) and are never read by the
    runner because validity is checked first.  ``update_mask`` is the stride
    schedule ANDed with validity; the runner also ANDs validity itself.
    """
    t_gnss_np = batch["t_gnss"].numpy()
    B, Tg = batch["gnss_valid"].shape
    valid = batch["gnss_valid"].clone()
    for b in range(B):
        if per_sample_outages is not None:
            intervals = per_sample_outages[b]
        elif outage_intervals is not None:
            intervals = outage_intervals
        else:
            intervals = []
        if intervals:
            keep = torch.as_tensor(
                build_outage_mask(t_gnss_np, [list(map(float, x)) for x in intervals]),
                dtype=torch.bool,
            )
            valid[b] = valid[b] & keep
    gnss = batch["gnss_pv"].clone()
    gnss[~valid] = float("nan")

    update_mask = torch.zeros_like(valid)
    for b in range(B):
        if per_sample_strides is not None:
            stride = float(per_sample_strides[b])
        else:
            stride = float(stride_s)
        valid_b = valid[b].numpy()
        if stride is None or stride <= 0:
            sched = valid_b.copy()
        else:
            sched = build_update_schedule(t_gnss_np, valid_b, stride)
        update_mask[b] = torch.as_tensor(sched & valid_b, dtype=torch.bool)
    return gnss, valid, update_mask


def run_batch(
    policy,
    batch: Dict[str, Any],
    filter_cfg: FilterConfig,
    *,
    outage_intervals: Optional[Sequence[Sequence[float]]] = None,
    per_sample_outages: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    stride_s: float = 1.0,
    per_sample_strides: Optional[Sequence[float]] = None,
    store_features: bool = False,
    store_covariance: bool = False,
):
    """Call ``run_learned`` on a gathered batch (differentiable unless caller wraps no_grad)."""
    gnss, valid, update_mask = apply_masks(
        batch,
        outage_intervals=outage_intervals,
        per_sample_outages=per_sample_outages,
        stride_s=stride_s,
        per_sample_strides=per_sample_strides,
    )
    return run_learned(
        batch["imu"],
        batch["dt_imu"],
        gnss,
        valid,
        update_mask,
        policy,
        batch["init_state"],
        None,
        filter_cfg,
        batch["reference"],
        t_imu=batch["t_imu"],
        t_gnss=batch["t_gnss"],
        P_init=None,
        start_imu_index=0,
        store_features=store_features,
        store_covariance=store_covariance,
    )


def _loss_and_metrics(
    result,
    truth_p: torch.Tensor,
    truth_v: torch.Tensor,
    truth_q: torch.Tensor,
    t_imu: torch.Tensor,
    outage_intervals: Optional[Sequence[Sequence[float]]],
    beta: float,
) -> Dict[str, Any]:
    losses = pva_component_losses(
        result.p_ned.detach(), result.v_ned.detach(), result.q_nb.detach(),
        truth_p, truth_v, truth_q, beta=beta,
    )
    metrics = trajectory_metrics(
        result.p_ned, result.v_ned, result.q_nb, truth_p, truth_v, truth_q,
        t_imu, outage_intervals or [],
    )
    comp = {k: float(losses[k].item()) for k in ("position", "velocity", "attitude", "total_unweighted")}
    return {
        "loss_components": comp,
        "loss_total_unweighted": float(comp["total_unweighted"]),
        "metrics": metrics,
    }


def evaluate_policy_on_pool(
    policy,
    pool: TrajectoryPool,
    indices: Optional[Sequence[int]] = None,
    *,
    filter_cfg: FilterConfig,
    length_s: Optional[float] = None,
    outage_intervals: Optional[Sequence[Sequence[float]]] = None,
    stride_s: float = 1.0,
    beta: float = 1.0,
    batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a policy on part/all of a trajectory pool (eval mode, no grad)."""
    if indices is None:
        indices = list(range(len(pool)))
    indices = list(indices)
    if batch_size is None or batch_size >= len(indices):
        batches = [indices]
    else:
        batches = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
    was_training = policy.training
    policy.eval()
    out: Dict[str, Any] = {"batches": [], "policy_call_count": 0, "active_updates": 0}
    try:
        with torch.no_grad():
            for idx in batches:
                batch = gather_batch(pool, idx, length_s=length_s)
                res = run_batch(
                    policy, batch, filter_cfg, outage_intervals=outage_intervals,
                    stride_s=stride_s,
                )
                m = _loss_and_metrics(
                    res, batch["truth_p"], batch["truth_v"], batch["truth_q"],
                    batch["t_imu"], outage_intervals, beta,
                )
                m["policy_call_count"] = int(res.policy_call_count)
                m["active_updates"] = int(res.updates["active"].sum().item())
                m["num_samples"] = len(idx)
                out["batches"].append(m)
                out["policy_call_count"] += m["policy_call_count"]
                out["active_updates"] += m["active_updates"]
    finally:
        policy.train(was_training)
    # aggregate: mean of batch metrics; metrics themselves are RMS over batch/time per call
    keys = ["position", "velocity", "attitude", "total_unweighted"]
    out["loss_components"] = {
        k: float(np.mean([b["loss_components"][k] for b in out["batches"]])) for k in keys
    }
    out["loss_total_unweighted"] = out["loss_components"]["total_unweighted"]
    out["metrics"] = {}
    for region in ("all", "outage", "aided"):
        out["metrics"][region] = {}
        if all(region in b["metrics"] for b in out["batches"]):
            for mk in out["batches"][0]["metrics"][region]:
                vals = [b["metrics"][region][mk] for b in out["batches"]]
                out["metrics"][region][mk] = float(np.nanmean(vals))
    out["num_samples"] = sum(b["num_samples"] for b in out["batches"])
    return out


def evaluate_policy_on_dataset(
    policy,
    ds,
    filter_cfg: FilterConfig,
    *,
    outage_intervals: Optional[Sequence[Sequence[float]]] = None,
    stride_s: float = 1.0,
    beta: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate a policy on one ``SimDataset`` (production alignment path).

    Extra outage intervals (if any) are applied on top of the dataset's own
    validity mask, and the data-only initial alignment uses the same masked
    valid stream.
    """
    import copy

    t_imu = torch.as_tensor(ds.t_imu, dtype=torch.float64)
    t_gnss = torch.as_tensor(ds.t_gnss, dtype=torch.float64)
    valid_np = np.asarray(ds.gnss_valid, dtype=bool).copy()
    if outage_intervals:
        valid_np = valid_np & build_outage_mask(ds.t_gnss, [list(map(float, x)) for x in outage_intervals])
    init = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, ds.gnss_pv, valid_np, ds.t_gnss, ds.reference,
        filter_cfg, t_imu=ds.t_imu,
    )
    start = int(init.imu_index)
    T = ds.imu_raw.shape[0]
    Tg = ds.gnss_pv.shape[0]
    valid = torch.as_tensor(valid_np, dtype=torch.bool).unsqueeze(0)
    gnss = torch.as_tensor(ds.gnss_pv, dtype=torch.float64).unsqueeze(0).clone()
    gnss[~valid] = float("nan")
    update_mask = torch.zeros_like(valid)
    valid_np_b = valid_np
    update_mask[0] = torch.as_tensor(
        build_update_schedule(ds.t_gnss, valid_np_b, float(stride_s))
        if stride_s is not None and stride_s > 0
        else valid_np_b,
        dtype=torch.bool,
    ) & valid[0]
    imu = torch.as_tensor(ds.imu_raw, dtype=torch.float64).unsqueeze(0)
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            res = run_learned(
                imu, ds.dt_imu, gnss, valid, update_mask, policy, init.state, None,
                filter_cfg, ds.reference, t_imu=t_imu, t_gnss=t_gnss,
                P_init=None, start_imu_index=start, store_features=False,
                store_covariance=False,
            )
    finally:
        policy.train(was_training)
    truth_p = torch.as_tensor(ds.truth_p_ned_imu[start:], dtype=torch.float64).unsqueeze(0)
    truth_v = torch.as_tensor(ds.truth_v_ned_imu[start:], dtype=torch.float64).unsqueeze(0)
    truth_q = torch.as_tensor(ds.truth_q_imu[start:], dtype=torch.float64).unsqueeze(0)
    effective_outage = [list(map(float, x)) for x in (ds.outage_intervals or [])]
    if outage_intervals:
        effective_outage += [list(map(float, x)) for x in outage_intervals]
    out = _loss_and_metrics(
        res, truth_p, truth_v, truth_q, res.t_imu,
        effective_outage if effective_outage else None, beta,
    )
    out["outage_intervals_s"] = effective_outage
    out["policy_call_count"] = int(res.policy_call_count)
    out["active_updates"] = int(res.updates["active"].sum().item())
    out["start_imu_index"] = start
    out["time_basis"] = res.time_basis
    out["gnss_valid_updates"] = int(valid.sum().item())
    out["num_imu_samples"] = int(res.p_ned.shape[1])
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_seed_list(text: str) -> List[int]:
    return [int(x) for x in text.replace(" ", "").split(",") if x]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a DLKF policy checkpoint")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True, help="AI config YAML (for seeds/filter/sim)")
    ap.add_argument("--out", default=None, help="JSON output path (default: print only)")
    ap.add_argument("--mode", choices=["validation_pool", "sim_dataset"], default="validation_pool")
    ap.add_argument("--length-s", type=float, default=None)
    ap.add_argument("--outage", type=float, nargs=2, action="append", default=None,
                    metavar=("START", "END"), help="outage interval [start,end) (repeatable)")
    ap.add_argument("--fully-aided", action="store_true", help="clear all outages")
    ap.add_argument("--stride-s", type=float, default=None)
    ap.add_argument("--geometry-seeds", type=str, default=None)
    ap.add_argument("--trial-seeds", type=str, default=None)
    ap.add_argument("--duration-s", type=float, default=None, help="sim_dataset mode duration")
    ap.add_argument("--geometry-seed", type=int, default=None, help="sim_dataset mode seed")
    ap.add_argument("--trial-seed", type=int, default=None, help="sim_dataset mode seed")
    args = ap.parse_args(argv)

    from .checkpoints import load_policy

    cfg = load_ai_config(args.config)
    filter_cfg = load_filter_config(cfg)
    policy = load_policy(args.checkpoint, dtype=torch.float64, device="cpu")
    beta = float(cfg["training"].get("loss", {}).get("smooth_l1_beta", 1.0))

    if args.mode == "validation_pool":
        data_cfg = cfg["data"]
        geometry, trial = validation_seed_pairs(data_cfg)
        if args.geometry_seeds:
            geometry = _parse_seed_list(args.geometry_seeds)
        if args.trial_seeds:
            trial = _parse_seed_list(args.trial_seeds)
        vcfg = data_cfg["validation"]
        length_s = float(args.length_s if args.length_s is not None else vcfg.get("length_s", data_cfg.get("length_s", 120.0)))
        if args.fully_aided:
            outage = None
        elif args.outage:
            outage = [list(x) for x in args.outage]
        else:
            outage = [list(x) for x in vcfg.get("outage_intervals_s", [])]
        stride = float(args.stride_s if args.stride_s is not None else vcfg.get("stride_s", 1.0))
        sim_cfg = SimConfig.from_yaml(resolve_repo_path(cfg["sim_config"]))
        pool = build_trajectory_pool(
            sim_cfg, filter_cfg, role="validation", geometry_seeds=geometry,
            trial_seeds=trial, length_s=length_s, start_mode="zero",
        )
        out = evaluate_policy_on_pool(
            policy, pool, None, filter_cfg=filter_cfg, outage_intervals=outage,
            stride_s=stride, beta=beta,
        )
        out.update({
            "checkpoint": str(resolve_repo_path(args.checkpoint)),
            "mode": "validation_pool",
            "geometry_seeds": geometry,
            "trial_seeds": trial,
            "length_s": length_s,
            "outage_intervals_s": outage,
            "stride_s": stride,
            "validation_seed_check": "validate_seed_policy applied by pool builder",
        })
    else:
        from .config import validate_seed_policy

        g = int(args.geometry_seed) if args.geometry_seed is not None else 9601
        t = int(args.trial_seed) if args.trial_seed is not None else 9701
        validate_seed_policy("validation", [g], [t])
        sim_cfg = SimConfig.from_yaml(resolve_repo_path(cfg["sim_config"]))
        if args.duration_s is not None:
            sim_cfg.trajectory.duration_s = float(args.duration_s)
        if args.fully_aided:
            sim_cfg.gnss.outages = []
        elif args.outage:
            sim_cfg.gnss.outages = [list(x) for x in args.outage]
        ds = simulate(sim_cfg, seed=t, geometry_seed=g)
        stride = float(args.stride_s if args.stride_s is not None else 1.0)
        out = evaluate_policy_on_dataset(
            policy, ds, filter_cfg, outage_intervals=None, stride_s=stride, beta=beta,
        )
        out.update({
            "checkpoint": str(resolve_repo_path(args.checkpoint)),
            "mode": "sim_dataset",
            "geometry_seed": g,
            "trial_seed": t,
            "duration_s": float(sim_cfg.trajectory.duration_s),
            "outage_intervals_s": sim_cfg.gnss.outages,
            "stride_s": stride,
        })
    text = json.dumps(out, indent=2, sort_keys=True)
    if args.out:
        p = resolve_repo_path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {p}")
    print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
