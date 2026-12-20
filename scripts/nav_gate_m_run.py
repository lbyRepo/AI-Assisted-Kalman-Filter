#!/usr/bin/env python3
"""Gate M task-6 diagnostic runner (DIAGNOSTIC — NOT GATE V).

Runs the confirmed D051/D052/D054 intervention matrix on the pre-declared
development/validation seeds only (never verification seeds), after first
running the reproduction gate against the frozen AI 30-D validation analogs.

Subcommands
-----------
  --stage reproduce   reproduction gate only (learned_normal + K_init on the
                      six primary pairs for 300 s outage, 300 s fully aided and
                      120 s/30 s; stops if >2%% relative mismatch).
  --stage matrix      full confirmed matrix for the selected pre-declared seed
                      set (primary 9601-9606/9701-9706; optional secondary
                      9004-9008/9304-9308), reusing cached runs from reproduce
                      when the code signature matches and --force is not set.
  --stage all         reproduce then matrix (primary).

Outputs are restricted to artifacts/logs/nav_gate_m/ and labelled DIAGNOSTIC.
No training, tuning, verification-seed or primary 50-pair run is performed.
No production code/config/checkpoint is modified by this script.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dlkf.nav import (  # noqa: E402
    FilterConfig,
    SimConfig,
    align_gnss_aided,
    build_outage_mask,
    run_conventional,
    run_learned,
    simulate,
)
from dlkf.nav.state import NavState, ReferenceFrame  # noqa: E402
from dlkf.nn.checkpoints import load_policy  # noqa: E402

import nav_gate_m_metrics as M  # noqa: E402
import nav_gate_m_policies as P  # noqa: E402

D = torch.float64
OUTDIR = ROOT / "artifacts" / "logs" / "nav_gate_m"
RAW = OUTDIR / "raw"
LABEL = "DIAGNOSTIC — NOT GATE V"

PROTOCOLS = {
    "300_fully_aided": {"length_s": 300.0, "outage": None},
    "300_outage": {"length_s": 300.0, "outage": (120.0, 180.0)},
    "120_outage": {"length_s": 120.0, "outage": (60.0, 90.0)},
}
PROTOCOL_VARIANTS = {
    "300_fully_aided": ["learned_normal", "K_init", "freeze_gain", "zero_correction", "zero_policy", "conventional"],
    "300_outage": list(P.ALL_VARIANTS),
    "120_outage": list(P.ALL_VARIANTS),
}
SEED_SETS = {"primary": P.PRIMARY_PAIRS, "secondary": P.SECONDARY_PAIRS}

FROZEN = {
    "best_checkpoint": P.CHECKPOINT_BEST,
    "initial_checkpoint": P.CHECKPOINT_INITIAL,
    "conv_config": ROOT / "configs" / "nav_conventional.yaml",
    "learned_config": ROOT / "configs" / "nav_learned.yaml",
    "sim_config": ROOT / "configs" / "sim_mixed.yaml",
    "plan": ROOT / "docs" / "nav_gate_m_plan.md",
    "frozen_analysis": ROOT / "artifacts" / "logs" / "nav_gate_m_frozen_analysis.json",
    "addendum": ROOT / "docs" / "nav_gate_m_task6_protocol_addendum.md",
    "ai_burnin": ROOT / "artifacts" / "logs" / "ai" / "pilot_30d" / "burnin_validation.json",
    "ai_best_120": ROOT / "artifacts" / "logs" / "ai" / "pilot_30d" / "best_validation_120s.json",
    "ai_initial_120": ROOT / "artifacts" / "logs" / "ai" / "pilot_30d" / "initial_validation_120s.json",
    "ai_summary": ROOT / "artifacts" / "logs" / "ai" / "pilot_30d" / "summary.json",
}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_signature() -> str:
    """Signature of code/config/checkpoint inputs used to validate run caches."""
    files = [
        ROOT / "src" / "dlkf" / "nav" / "runners.py",
        ROOT / "scripts" / "nav_gate_m_run.py",
        ROOT / "scripts" / "nav_gate_m_policies.py",
        ROOT / "scripts" / "nav_gate_m_metrics.py",
        FROZEN["conv_config"], FROZEN["learned_config"], FROZEN["sim_config"],
        FROZEN["best_checkpoint"], FROZEN["initial_checkpoint"],
    ]
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(bytes.fromhex(file_sha(p)))
    return h.hexdigest()


def solve_ref_checks() -> Dict[str, str]:
    return {str(p.relative_to(ROOT)): file_sha(p) for p in FROZEN.values() if Path(p).exists()}


def git_info() -> Dict[str, Any]:
    def run(args):
        try:
            o = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=10)
            return o.stdout.strip() if o.returncode == 0 else None
        except Exception:
            return None
    return {"commit": run(["git", "rev-parse", "HEAD"]), "dirty": bool(run(["git", "status", "--porcelain"]))}


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def _stack_init(inits) -> Tuple[NavState, torch.Tensor]:
    state = NavState(
        lat=torch.stack([i.state.lat for i in inits]),
        lon=torch.stack([i.state.lon for i in inits]),
        h=torch.stack([i.state.h for i in inits]),
        v=torch.stack([i.state.v for i in inits]),
        q=torch.stack([i.state.q for i in inits]),
        b_a=torch.stack([i.state.b_a for i in inits]),
        b_g=torch.stack([i.state.b_g for i in inits]),
    )
    P = torch.stack([i.P for i in inits])
    return state, P


def _data_spec_signature(protocol: str, pairs: List[Tuple[int, int]]) -> str:
    h = hashlib.sha256()
    h.update(b"gate_m_data_v1")
    h.update(protocol.encode())
    h.update(json.dumps(pairs).encode())
    for p in (FROZEN["sim_config"], FROZEN["conv_config"], FROZEN["learned_config"],
              ROOT / "src" / "dlkf" / "nav" / "simulator.py",
              ROOT / "src" / "dlkf" / "nav" / "alignment.py"):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(bytes.fromhex(file_sha(p)))
    return h.hexdigest()


@dataclass
class ProtocolData:
    protocol: str
    pairs: List[Tuple[int, int]]
    t_imu: torch.Tensor
    t_gnss: torch.Tensor
    imu: torch.Tensor
    gnss: torch.Tensor
    valid: torch.Tensor
    truth_p: torch.Tensor
    truth_v: torch.Tensor
    truth_q: torch.Tensor
    truth_arrays: Dict[str, np.ndarray]
    init_state: NavState
    init_P: torch.Tensor
    reference: Any
    dataset_file: Path
    init_file: Path
    dataset_sha256: str
    init_sha256: str


def build_protocol_data(protocol: str, pairs: List[Tuple[int, int]]) -> ProtocolData:
    if protocol not in PROTOCOLS:
        raise ValueError(protocol)
    outdir = OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    spec = PROTOCOLS[protocol]
    length_s = float(spec["length_s"])
    outage = spec["outage"]
    dataset_file = outdir / f"datasets__{protocol}.npz"
    init_file = outdir / f"inits__{protocol}.npz"
    meta_file = outdir / f"datasets__{protocol}.meta.json"
    data_sig = _data_spec_signature(protocol, pairs)
    if dataset_file.exists() and init_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta.get("spec_signature") == data_sig:
            z = np.load(dataset_file, allow_pickle=False)
            zi = np.load(init_file, allow_pickle=False)
            truth_arrays = {k: z[k] for k in z.files}
            init_state = NavState(
                lat=torch.as_tensor(zi["lat"], dtype=D), lon=torch.as_tensor(zi["lon"], dtype=D),
                h=torch.as_tensor(zi["h"], dtype=D), v=torch.as_tensor(zi["v"], dtype=D),
                q=torch.as_tensor(zi["q"], dtype=D), b_a=torch.as_tensor(zi["b_a"], dtype=D),
                b_g=torch.as_tensor(zi["b_g"], dtype=D),
            )
            ref = ReferenceFrame.from_geodetic(
                meta["reference_origins_deg"][0], meta["reference_origins_deg"][1],
                meta["reference_origins_deg"][2],
            )
            return ProtocolData(
                protocol=protocol, pairs=list(pairs),
                t_imu=torch.as_tensor(z["t_imu"], dtype=D),
                t_gnss=torch.as_tensor(z["t_gnss"], dtype=D),
                imu=torch.as_tensor(z["imu_raw"], dtype=D),
                gnss=torch.as_tensor(z["gnss_pv"], dtype=D),
                valid=torch.as_tensor(z["gnss_valid"], dtype=torch.bool),
                truth_p=torch.as_tensor(z["truth_p_ned_imu"], dtype=D),
                truth_v=torch.as_tensor(z["truth_v_ned_imu"], dtype=D),
                truth_q=torch.as_tensor(z["truth_q_imu"], dtype=D),
                truth_arrays=truth_arrays, init_state=init_state,
                init_P=torch.as_tensor(zi["P"], dtype=D), reference=ref,
                dataset_file=dataset_file, init_file=init_file,
                dataset_sha256=file_sha(dataset_file), init_sha256=file_sha(init_file),
            )

    sim_cfg = SimConfig.from_yaml(FROZEN["sim_config"])
    sim_cfg.trajectory.duration_s = length_s
    sim_cfg.trajectory.start_time_s = 0.0
    sim_cfg.gnss.outages = []
    conv_cfg = FilterConfig.from_yaml(FROZEN["conv_config"])
    if bool(conv_cfg.gate_enabled):
        raise RuntimeError("D032 gate should be disabled")

    dss = []
    inits = []
    gnss_list = []
    valid_list = []
    for gseed, tseed in pairs:
        ds = simulate(sim_cfg, seed=int(tseed), geometry_seed=int(gseed))
        if bool(ds.gnss_valid.all()) is False:
            raise RuntimeError("no-outage base dataset unexpectedly has invalid GNSS")
        valid = np.asarray(ds.gnss_valid, dtype=bool).copy()
        gnss = np.asarray(ds.gnss_pv, dtype=float).copy()
        if outage is not None:
            om = build_outage_mask(ds.t_gnss, [list(outage)])
            valid = valid & np.asarray(om, dtype=bool)
            gnss[~valid] = np.nan
        init = align_gnss_aided(
            ds.imu_raw, ds.dt_imu, gnss, valid, ds.t_gnss, ds.reference,
            conv_cfg, t_imu=ds.t_imu,
        )
        if int(init.imu_index) != 0:
            raise RuntimeError(f"expected t=0 data-only init on dev seed {gseed}/{tseed}, got {init.imu_index}")
        dss.append(ds)
        inits.append(init)
        gnss_list.append(gnss)
        valid_list.append(valid)

    # Grids / reference must agree for the paired batch.
    ref0 = dss[0].reference
    for ds in dss[1:]:
        if not np.array_equal(ds.t_imu, dss[0].t_imu) or not np.array_equal(ds.t_gnss, dss[0].t_gnss):
            raise RuntimeError("paired dev seeds have different time grids")
        if ds.reference.to_dict() != ref0.to_dict():
            raise RuntimeError("paired dev seeds have different reference frames")

    t_imu = torch.as_tensor(dss[0].t_imu, dtype=D)
    t_gnss = torch.as_tensor(dss[0].t_gnss, dtype=D)
    imu = torch.stack([torch.as_tensor(ds.imu_raw, dtype=D) for ds in dss])
    gnss_t = torch.stack([torch.as_tensor(g, dtype=D) for g in gnss_list])
    valid_t = torch.stack([torch.as_tensor(v, dtype=torch.bool) for v in valid_list])
    truth_p = torch.stack([torch.as_tensor(ds.truth_p_ned_imu, dtype=D) for ds in dss])
    truth_v = torch.stack([torch.as_tensor(ds.truth_v_ned_imu, dtype=D) for ds in dss])
    truth_q = torch.stack([torch.as_tensor(ds.truth_q_imu, dtype=D) for ds in dss])
    init_state, init_P = _stack_init(inits)

    # Persist datasets and inits (labels included).
    ds_arrays: Dict[str, np.ndarray] = {
        "diagnostic_not_gate_v": np.asarray([True]),
        "diagnostic_label": np.asarray([LABEL]),
        "t_imu": t_imu.numpy(),
        "t_gnss": t_gnss.numpy(),
        "geometry_seeds": np.asarray([g for g, _ in pairs], dtype=np.int64),
        "trial_seeds": np.asarray([t for _, t in pairs], dtype=np.int64),
        "imu_raw": imu.numpy(),
        "gnss_pv": gnss_t.numpy(),
        "gnss_valid": valid_t.numpy(),
        "truth_p_ned_imu": truth_p.numpy(),
        "truth_v_ned_imu": truth_v.numpy(),
        "truth_q_imu": truth_q.numpy(),
    }
    for k in ("bias_a_total", "bias_g_total", "bias_a_const", "bias_a_gm", "bias_a_step",
              "bias_g_const", "bias_g_gm", "bias_g_step"):
        ds_arrays[k] = np.stack([np.asarray(getattr(ds, k), dtype=float) for ds in dss])
    np.savez_compressed(dataset_file, **ds_arrays)
    init_arrays = {
        "diagnostic_not_gate_v": np.asarray([True]),
        "diagnostic_label": np.asarray([LABEL]),
        "lat": init_state.lat.numpy(), "lon": init_state.lon.numpy(), "h": init_state.h.numpy(),
        "v": init_state.v.numpy(), "q": init_state.q.numpy(),
        "b_a": init_state.b_a.numpy(), "b_g": init_state.b_g.numpy(),
        "P": init_P.numpy(),
    }
    np.savez_compressed(init_file, **init_arrays)
    meta_file.write_text(json.dumps({
        "diagnostic_not_gate_v": True,
        "label": LABEL,
        "spec_signature": data_sig,
        "protocol": protocol,
        "pairs": [{"geometry_seed": int(g), "trial_seed": int(t)} for g, t in pairs],
        "reference_origins_deg": [float(ref0.lat0_deg), float(ref0.lon0_deg), float(ref0.h0)],
        "dataset_sha256": file_sha(dataset_file),
        "init_sha256": file_sha(init_file),
    }, indent=2, sort_keys=True) + "\n")
    return ProtocolData(
        protocol=protocol, pairs=list(pairs), t_imu=t_imu, t_gnss=t_gnss,
        imu=imu, gnss=gnss_t, valid=valid_t, truth_p=truth_p, truth_v=truth_v,
        truth_q=truth_q, truth_arrays=ds_arrays, init_state=init_state, init_P=init_P,
        reference=ref0, dataset_file=dataset_file, init_file=init_file,
        dataset_sha256=file_sha(dataset_file), init_sha256=file_sha(init_file),
    )


# ---------------------------------------------------------------------------
# Models / K_init
# ---------------------------------------------------------------------------
def load_models() -> Tuple[torch.nn.Module, torch.nn.Module, torch.Tensor]:
    check_best = file_sha(FROZEN["best_checkpoint"])
    check_init = file_sha(FROZEN["initial_checkpoint"])
    if check_best != "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779":
        raise RuntimeError(f"primary checkpoint hash mismatch: {check_best}")
    if check_init != "39938e6ea54b0058b12b85a8f6e7193fd88d0bc1002022a80a50a3290a5701a5":
        raise RuntimeError(f"initial checkpoint hash mismatch: {check_init}")
    trained = load_policy(FROZEN["best_checkpoint"], dtype=D, device="cpu")
    initial = load_policy(FROZEN["initial_checkpoint"], dtype=D, device="cpu")
    trained.eval()
    initial.eval()
    g = torch.Generator().manual_seed(20261221)
    c1 = torch.randn((2, 50, 15), generator=g, dtype=D)
    f1 = torch.randn((2, 30), generator=g, dtype=D)
    c2 = torch.randn((2, 50, 15), generator=g, dtype=D)
    f2 = torch.randn((2, 30), generator=g, dtype=D)
    with torch.no_grad():
        k1, c0, _ = initial(c1, f1, None)
        k2, c02, _ = initial(c2, f2, None)
    if not torch.equal(k1, k2) or not bool(torch.all(c0 == 0)) or not bool(torch.all(c02 == 0)):
        raise RuntimeError("initial checkpoint K_init is not constant/zero-correction as required")
    if not bool(torch.allclose(k1, k1[0:1].expand_as(k1), atol=0, rtol=0)):
        raise RuntimeError("initial checkpoint K_init varies across batch")
    return trained, initial, k1[0].detach().clone()


# ---------------------------------------------------------------------------
# Per-run execution and validation
# ---------------------------------------------------------------------------
def _active_and_calls(res, wrapper: P.VariantPolicy, data: ProtocolData, outage) -> Dict[str, Any]:
    """Validate policy-call schedule and hidden/correction integration invariants."""
    B = data.imu.shape[0]
    active = res.updates["active"]
    if not bool(torch.equal(active, active[0:1].expand_as(active))):
        raise RuntimeError("active mask differs across seeded batch members")
    active_gnss = torch.nonzero(active[0], as_tuple=False).reshape(-1).cpu().numpy()
    calls = int(res.policy_call_count)
    if calls != wrapper.calls or calls != len(active_gnss) or calls != len(res.policy_call_times):
        raise RuntimeError(
            f"policy call count mismatch: runner={calls}, wrapper={wrapper.calls}, "
            f"active_gnss={len(active_gnss)}, call_times={len(res.policy_call_times)}"
        )
    if any(b != B for b in wrapper.batch_sizes):
        raise RuntimeError(f"expected every policy call batch size {B}, got {set(wrapper.batch_sizes)}")
    mapped_idx = res.gnss_to_imu.cpu().numpy()[active_gnss]
    mapped_times = data.t_imu.cpu().numpy()[mapped_idx]
    if len(mapped_times) and not np.allclose(mapped_times, np.asarray(res.policy_call_times), atol=1e-9, rtol=0):
        raise RuntimeError("policy_call_times do not match mapped active GNSS times")
    K_used = np.stack(wrapper.K_used) if wrapper.K_used else np.zeros((0, B, 9, 6))
    c_used = np.stack(wrapper.c_used) if wrapper.c_used else np.zeros((0, B, 6))
    gain_used = res.updates["gain_used"].cpu().numpy()
    correction = res.updates["correction"].cpu().numpy()
    for k, j in enumerate(active_gnss):
        if not np.allclose(K_used[k], gain_used[:, j], atol=0, rtol=0):
            raise RuntimeError(f"wrapper K_used differs from runner gain at active event {k}")
        if not np.allclose(c_used[k], correction[:, j], atol=0, rtol=0):
            raise RuntimeError(f"wrapper c_used differs from runner correction at active event {k}")

    h_chain = all(
        wrapper.hidden_in_fp[k] == wrapper.hidden_out_fp[k - 1]
        for k in range(1, wrapper.calls)
    )
    if not h_chain:
        raise RuntimeError("hidden state was not passed causally between consecutive policy calls")
    checks: Dict[str, Any] = {
        "policy_call_count": calls,
        "active_gnss_count": int(len(active_gnss)),
        "all_seeds_same_active_mask": True,
        "call_times_match_mapped_gnss": True,
        "gain_correction_logs_match_runner": True,
        "hidden_chaining_all_calls": bool(h_chain),
    }
    if outage is not None:
        lo, hi = float(outage[0]), float(outage[1])
        times = np.asarray(res.policy_call_times, dtype=float)
        calls_in_outage = int(np.sum((times >= lo) & (times < hi)))
        pre = [k for k, t in enumerate(times) if t < lo]
        post = [k for k, t in enumerate(times) if t >= hi]
        hidden_freeze = bool(pre and post and wrapper.hidden_in_fp[post[0]] == wrapper.hidden_out_fp[pre[-1]])
        checks.update({
            "outage_interval_s": [lo, hi],
            "policy_calls_inside_outage": calls_in_outage,
            "pre_outage_policy_calls": len(pre),
            "post_outage_policy_calls": len(post),
            "hidden_freeze_across_outage": hidden_freeze,
            "last_pre_outage_hidden_out_fp": wrapper.hidden_out_fp[pre[-1]] if pre else None,
            "first_post_outage_hidden_in_fp": wrapper.hidden_in_fp[post[0]] if post else None,
        })
        if calls_in_outage:
            raise RuntimeError("policy was called inside the outage")
        if not hidden_freeze:
            raise RuntimeError("hidden state changed across the outage")
    else:
        checks["outage_interval_s"] = None
        checks["policy_calls_inside_outage"] = 0
    return checks


def _correction_resumption_check(res, wrapper: P.VariantPolicy, data: ProtocolData,
                                 outage: Tuple[float, float], fl: FilterConfig) -> Dict[str, Any]:
    """Verify the normal held correction is used again after the outage."""
    lo, hi = float(outage[0]), float(outage[1])
    times = np.asarray(res.policy_call_times, dtype=float)
    post = [k for k, t in enumerate(times) if t >= hi]
    if not post:
        return {"checked": False, "reason": "no post-outage policy call"}
    k = post[0]
    active_gnss = torch.nonzero(res.updates["active"][0], as_tuple=False).reshape(-1).cpu().numpy()
    i_post = None
    for jj in active_gnss:
        i = int(res.gnss_to_imu[int(jj)].item())
        if abs(float(data.t_imu[i].item()) - float(times[k])) < 1e-9:
            i_post = i
            break
    if i_post is None:
        return {"checked": False, "reason": "could not map first post-outage call"}
    c_post = torch.as_tensor(np.stack(wrapper.c_used)[k], dtype=D)  # (B,6)
    if not bool(torch.isfinite(c_post).all()):
        raise RuntimeError("post-outage correction contains non-finite values")
    st = NavState(
        lat=res.lat[:, i_post], lon=res.lon[:, i_post], h=res.h[:, i_post],
        v=res.v_ned[:, i_post], q=res.q_nb[:, i_post], b_a=None, b_g=None,
    )
    from dlkf.nav.core import LearnedFilter
    dt_imu = float(data.t_imu[1] - data.t_imu[0])
    manual = LearnedFilter(fl, data.reference, st, imu_correction=c_post, track_covariance=False)
    manual.propagate(data.imu[:, i_post + 1], dt_imu)
    p_err = float(torch.max(torch.abs(manual.state.position_ned(data.reference) - res.p_ned[:, i_post + 1])).item())
    q_err = float(torch.max(torch.abs(manual.state.q - res.q_nb[:, i_post + 1])).item())
    ok = bool(p_err < 1e-10 and q_err < 1e-12)
    if not ok:
        raise RuntimeError(f"post-outage correction resumption check failed: p_err={p_err}, q_err={q_err}")
    return {
        "checked": True,
        "first_post_outage_call_time_s": float(times[k]),
        "mapped_imu_index": int(i_post),
        "propagation_error_m": p_err,
        "attitude_quaternion_error": q_err,
        "passed": ok,
    }


def _metrics_batch(dp: torch.Tensor, dv: torch.Tensor, dpsi: torch.Tensor,
                   t_imu: torch.Tensor, protocol: str) -> Dict[str, Any]:
    B = int(dp.shape[0])
    per_seed = []
    for b in range(B):
        per_seed.append(M.protocol_metrics(dp[b], dv[b], dpsi[b], t_imu, protocol))
    t_flat = t_imu.repeat(B)
    aggregate = M.protocol_metrics(
        dp.reshape(-1, 3), dv.reshape(-1, 3), dpsi.reshape(-1, 3), t_flat, protocol
    )
    return {"per_seed": per_seed, "aggregate": aggregate}


def _raw_paths(seed_set: str, protocol: str, variant: str) -> Tuple[Path, Path]:
    stem = f"{seed_set}__{protocol}__{variant}"
    return RAW / f"{stem}.npz", RAW / f"{stem}.json"


def _run_and_save(
    *, seed_set: str, protocol: str, variant: str, data: ProtocolData,
    trained, initial, k_init: torch.Tensor, fl: FilterConfig,
    code_sig: str, force: bool = False,
) -> Dict[str, Any]:
    npz_path, json_path = _raw_paths(seed_set, protocol, variant)
    if not force and json_path.exists() and npz_path.exists():
        try:
            cached = json.loads(json_path.read_text())
            if cached.get("code_signature") == code_sig and cached.get("status") == "complete":
                if cached.get("raw_npz_sha256") == file_sha(npz_path):
                    return cached
        except Exception:
            pass

    t0 = time.time()
    spec = PROTOCOLS[protocol]
    outage = spec["outage"]
    B = int(data.imu.shape[0])
    lo = float(outage[0]) if outage is not None else None
    hi = float(outage[1]) if outage is not None else None
    dt_imu = float(data.t_imu[1] - data.t_imu[0])

    common_checks: Dict[str, Any] = {"variant": variant, "protocol": protocol}
    policy_logs = None
    hook_summary: Dict[str, Any] = {
        "hook_enabled": False,
        "outage_interval_s": [lo, hi] if outage is not None else None,
    }
    resumption: Dict[str, Any] = {}
    raw_extra: Dict[str, np.ndarray] = {}

    if variant == "conventional":
        with torch.no_grad():
            res = run_conventional(
                data.imu, dt_imu, data.gnss, data.valid, data.valid,
                data.init_state, FilterConfig.from_yaml(FROZEN["conv_config"]), data.reference,
                t_imu=data.t_imu, t_gnss=data.t_gnss, P_init=data.init_P,
                start_imu_index=0, store_features=False, store_covariance=False,
            )
        if res.policy_call_count != 0:
            raise RuntimeError("conventional run unexpectedly called a policy")
        raw_extra["b_a"] = res.b_a.detach().cpu().numpy()
        raw_extra["b_g"] = res.b_g.detach().cpu().numpy()
        raw_extra["gain_used"] = res.updates["gain_used"].detach().cpu().numpy()
        raw_extra["active"] = res.updates["active"].detach().cpu().numpy()
        raw_extra["used"] = res.updates["used"].detach().cpu().numpy()
        common_checks["no_policy_calls"] = True
    else:
        hook_interval = None
        if variant == "zero_held_correction_at_outage":
            if outage is None:
                raise RuntimeError("zero_held_correction_at_outage requires an outage protocol")
            hook_interval = (float(outage[0]), float(outage[1]))
        wrapper = P.VariantPolicy(
            variant, trained_policy=trained, initial_policy=initial, k_init=k_init,
        )
        with torch.no_grad():
            res = run_learned(
                data.imu, dt_imu, data.gnss, data.valid, data.valid,
                wrapper, data.init_state, None, fl, data.reference,
                t_imu=data.t_imu, t_gnss=data.t_gnss, P_init=None,
                start_imu_index=0, store_features=False, store_covariance=False,
                diagnostic_zero_correction_interval_s=hook_interval,
            )
        common_checks = _active_and_calls(res, wrapper, data, outage)
        K_used = np.stack(wrapper.K_used)
        c_used = np.stack(wrapper.c_used)
        K_policy = np.stack(wrapper.K_policy)
        c_policy = np.stack(wrapper.c_policy)
        policy_logs = {
            "calls": int(wrapper.calls),
            "K_used": K_used,
            "c_used": c_used,
            "K_policy": K_policy,
            "c_policy": c_policy,
            "hidden_in_fp": np.asarray(wrapper.hidden_in_fp, dtype="U64"),
            "hidden_out_fp": np.asarray(wrapper.hidden_out_fp, dtype="U64"),
            "call_times": np.asarray(res.policy_call_times, dtype=float),
            "active_gnss_indices": np.nonzero(res.updates["active"][0].cpu().numpy())[0].astype(np.int64),
        }
        raw_extra.update({
            "K_used": K_used, "c_used": c_used, "K_policy": K_policy, "c_policy": c_policy,
            "hidden_in_fp": np.asarray(wrapper.hidden_in_fp, dtype="U64"),
            "hidden_out_fp": np.asarray(wrapper.hidden_out_fp, dtype="U64"),
            "call_times": np.asarray(res.policy_call_times, dtype=float),
            "active_gnss_indices": policy_logs["active_gnss_indices"],
            "active": res.updates["active"].detach().cpu().numpy(),
            "used": res.updates["used"].detach().cpu().numpy(),
            "policy_called_event": res.updates["policy_called_event"].detach().cpu().numpy(),
        })
        # Definition checks.
        K_ref = np.asarray(k_init.detach().cpu(), dtype=float)
        defs: Dict[str, bool] = {}
        if variant == "learned_normal":
            defs["K_used_equals_K_policy"] = bool(np.array_equal(K_used, K_policy))
            defs["c_used_equals_c_policy"] = bool(np.array_equal(c_used, c_policy))
            defs["hook_keys_absent"] = "diagnostic_zero_correction_interval_s" not in res.updates
        elif variant == "zero_held_correction_at_outage":
            defs["K_used_equals_K_policy"] = bool(np.array_equal(K_used, K_policy))
            defs["c_used_equals_c_policy"] = bool(np.array_equal(c_used, c_policy))
            defs["hook_keys_present"] = "diagnostic_zero_correction_interval_s" in res.updates
            defs["wrapper_normal_correction_logged"] = bool(np.array_equal(c_used, c_policy))
            expected_n = int(round((hi - lo) / dt_imu))
            zi = res.updates["diagnostic_zeroed_imu_indices"].cpu().numpy()
            z_times = data.t_imu.cpu().numpy()[zi] if len(zi) else np.array([])
            hook_summary.update({
                "hook_enabled": True,
                "hook_interval_s": [lo, hi],
                "zeroed_count": int(len(zi)),
                "expected_zeroed_count": expected_n,
                "zeroed_first_time_s": float(z_times[0]) if len(z_times) else None,
                "zeroed_last_time_s": float(z_times[-1]) if len(z_times) else None,
                "interval_echoed": res.updates["diagnostic_zero_correction_interval_s"].tolist(),
                "policy_calls_inside_outage": common_checks.get("policy_calls_inside_outage"),
                "hidden_freeze_across_outage": common_checks.get("hidden_freeze_across_outage"),
            })
            defs["zeroed_count_matches"] = len(zi) == expected_n
            defs["zeroed_bounds_correct"] = bool(
                len(zi) > 0
                and abs(float(z_times[0]) - (lo + dt_imu)) < 1e-9
                and abs(float(z_times[-1]) - hi) < 1e-9
            )
            if not (defs["zeroed_count_matches"] and defs["zeroed_bounds_correct"]):
                raise RuntimeError(f"hook zeroing check failed: {hook_summary}")
            resumption = _correction_resumption_check(res, wrapper, data, (lo, hi), fl)
            hook_summary["correction_resumption"] = resumption
            raw_extra["zeroed_imu_indices"] = res.updates["diagnostic_zeroed_imu_indices"].cpu().numpy()
        elif variant == "K_init":
            defs["K_used_constant_K_init"] = bool(np.allclose(K_used, K_ref[None, None, :, :], atol=0, rtol=0))
            defs["c_used_zero"] = bool(np.all(c_used == 0))
            defs["initial_policy_zero_correction"] = bool(wrapper.initial_corr_zero)
            defs["initial_gain_matches_K_init"] = bool(wrapper.initial_gain_matches_k_init)
            defs["hook_keys_absent"] = "diagnostic_zero_correction_interval_s" not in res.updates
        elif variant == "freeze_gain":
            defs["K_used_constant_K_init"] = bool(np.allclose(K_used, K_ref[None, None, :, :], atol=0, rtol=0))
            defs["c_used_equals_c_policy"] = bool(np.array_equal(c_used, c_policy))
            defs["hook_keys_absent"] = "diagnostic_zero_correction_interval_s" not in res.updates
        elif variant == "zero_correction":
            defs["K_used_equals_K_policy"] = bool(np.array_equal(K_used, K_policy))
            defs["c_used_zero"] = bool(np.all(c_used == 0))
            defs["hook_keys_absent"] = "diagnostic_zero_correction_interval_s" not in res.updates
        elif variant == "zero_policy":
            defs["K_used_zero"] = bool(np.all(K_used == 0))
            defs["c_used_zero"] = bool(np.all(c_used == 0))
            defs["hook_keys_absent"] = "diagnostic_zero_correction_interval_s" not in res.updates
        else:
            raise RuntimeError(variant)
        if not all(bool(v) for v in defs.values()):
            raise RuntimeError(f"variant definition checks failed for {variant}: {defs}")
        common_checks["variant_definition_checks"] = defs

    if outage is not None and variant != "conventional":
        if common_checks.get("policy_calls_inside_outage") != 0:
            raise RuntimeError("expected zero policy calls inside outage")
    if outage is not None and variant != "conventional":
        if not common_checks.get("hidden_freeze_across_outage"):
            raise RuntimeError("expected hidden freeze across outage")

    dp = data.truth_p - res.p_ned
    dv = data.truth_v - res.v_ned
    err = M.pva_errors(res.p_ned, res.v_ned, res.q_nb, data.truth_p, data.truth_v, data.truth_q)
    if not (torch.isfinite(err["dp"]).all() and torch.isfinite(err["dv"]).all() and torch.isfinite(err["dpsi"]).all()):
        raise RuntimeError("non-finite error in diagnostic run")
    metrics = _metrics_batch(err["dp"], err["dv"], err["dpsi"], data.t_imu, protocol)

    raw = {
        "diagnostic_not_gate_v": np.asarray([True]),
        "diagnostic_label": np.asarray([LABEL]),
        "protocol": np.asarray([protocol]),
        "variant": np.asarray([variant]),
        "seed_set": np.asarray([seed_set]),
        "t_imu": data.t_imu.cpu().numpy(),
        "t_gnss": data.t_gnss.cpu().numpy(),
        "dp": err["dp"].detach().cpu().numpy(),
        "dv": err["dv"].detach().cpu().numpy(),
        "dpsi": err["dpsi"].detach().cpu().numpy(),
    }
    raw.update(raw_extra)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **raw)
    npz_sha = file_sha(npz_path)

    summary = {
        "diagnostic_not_gate_v": True,
        "label": LABEL,
        "status": "complete",
        "seed_set": seed_set,
        "protocol": protocol,
        "variant": variant,
        "pairs": [{"geometry_seed": int(g), "trial_seed": int(t)} for g, t in data.pairs],
        "outage_intervals_s": [list(outage)] if outage is not None else [],
        "code_signature": code_sig,
        "dataset_sha256": data.dataset_sha256,
        "init_sha256": data.init_sha256,
        "raw_npz": str(npz_path.relative_to(ROOT)) if str(npz_path).startswith(str(ROOT)) else str(npz_path),
        "raw_npz_sha256": npz_sha,
        "metrics": {
            "aggregate": metrics["aggregate"],
            "per_seed": metrics["per_seed"],
        },
        "integration_checks": common_checks,
        "hook": hook_summary,
        "policy_calls": int(res.policy_call_count),
        "runtime_s": float(time.time() - t0),
        "k_init_matrix": np.asarray(k_init.detach().cpu(), dtype=float).tolist(),
        "notes": "DIAGNOSTIC GATE M run; not Gate V evidence; not a primary verification result.",
    }
    if resumption:
        summary["hook"]["correction_resumption"] = resumption
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[run] {seed_set} {protocol} {variant}: calls={res.policy_call_count} "
          f"time={summary['runtime_s']:.2f}s raw={npz_path.name}")
    return summary


# ---------------------------------------------------------------------------
# Reproduction gate
# ---------------------------------------------------------------------------
def _get_metric(protocol: str, metrics: Dict[str, Any]) -> float:
    if protocol == "300_outage":
        return float(metrics["aggregate"]["outage_120_180"]["rms_2d_m"])
    if protocol == "300_fully_aided":
        return float(metrics["aggregate"]["aided_60_300"]["aggregate_pos2d_rms_m"])
    if protocol == "120_outage":
        return float(metrics["aggregate"]["outage_60_90"]["rms_2d_m"])
    raise ValueError(protocol)


def _baseline_values() -> Dict[Tuple[str, str], Dict[str, Any]]:
    burnin = json.loads(FROZEN["ai_burnin"].read_text())
    best120 = json.loads(FROZEN["ai_best_120"].read_text())
    init120 = json.loads(FROZEN["ai_initial_120"].read_text())
    summary = json.loads(FROZEN["ai_summary"].read_text())
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for variant, pname in (("learned_normal", "best"), ("K_init", "initial")):
        entry = burnin["policies"][pname]
        out[(variant, "300_outage")] = {
            "value": float(entry["validation_300s_outage_120_180"]["outage"]["pos2d_rms_m"]),
            "source": "artifacts/logs/ai/pilot_30d/burnin_validation.json:"
                      f"policies.{pname}.validation_300s_outage_120_180.outage.pos2d_rms_m",
            "per_seed_2d_rms_m": [float(x) for x in entry["validation_300s_outage_120_180"]["outage"]["per_run_pos2d_rms_m"]],
        }
        out[(variant, "300_fully_aided")] = {
            "value": float(entry["validation_300s_fully_aided"]["aggregate_pos2d_rms_m"]),
            "source": "artifacts/logs/ai/pilot_30d/burnin_validation.json:"
                      f"policies.{pname}.validation_300s_fully_aided.aggregate_pos2d_rms_m",
            "per_seed_2d_rms_m": [float(x) for x in entry["validation_300s_fully_aided"]["per_run_pos2d_rms_m"]],
        }
        d120 = best120 if pname == "best" else init120
        out[(variant, "120_outage")] = {
            "value": float(d120["metrics"]["outage"]["pos2d_rms_m"]),
            "source": ("artifacts/logs/ai/pilot_30d/best_validation_120s.json" if pname == "best"
                       else "artifacts/logs/ai/pilot_30d/initial_validation_120s.json")
                      + ":metrics.outage.pos2d_rms_m",
            "per_seed_2d_rms_m": None,
        }
    out[("learned_normal", "120_outage")]["summary_value_alt"] = float(
        summary["best_validation"]["metrics"]["outage"]["pos2d_rms_m"]
    )
    return out


def run_reproduction(seed_set: str = "primary", force: bool = False) -> Dict[str, Any]:
    pairs = SEED_SETS[seed_set]
    trained, initial, k_init = load_models()
    fl = FilterConfig.from_yaml(FROZEN["learned_config"])
    fl.track_covariance = False
    fl.gate_enabled = False
    code_sig = code_signature()
    runs: Dict[str, Dict[str, Any]] = {}
    for protocol in ("300_outage", "300_fully_aided", "120_outage"):
        data = build_protocol_data(protocol, pairs)
        for variant in ("learned_normal", "K_init"):
            runs[f"{protocol}__{variant}"] = _run_and_save(
                seed_set=seed_set, protocol=protocol, variant=variant, data=data,
                trained=trained, initial=initial, k_init=k_init, fl=fl,
                code_sig=code_sig, force=True,  # reproduction gate always fresh
            )

    baselines = _baseline_values()
    comparisons = []
    tolerance = 0.02
    all_ok = True
    for (variant, protocol), b in baselines.items():
        run = runs[f"{protocol}__{variant}"]
        got = _get_metric(protocol, run["metrics"])
        exp = float(b["value"])
        rel = abs(got - exp) / abs(exp) if exp != 0 else float("inf")
        per_seed = None
        if b.get("per_seed_2d_rms_m") is not None:
            got_per_seed = None
            key = "outage_120_180" if protocol == "300_outage" else "aided_60_300"
            got_per_seed = [
                float(ps[key]["rms_2d_m"] if key == "outage_120_180" else ps[key]["aggregate_pos2d_rms_m"])
                for ps in run["metrics"]["per_seed"]
            ]
            exp_ps = [float(x) for x in b["per_seed_2d_rms_m"]]
            per_seed = {
                "expected": exp_ps,
                "observed": got_per_seed,
                "max_abs_diff": float(max(abs(x - y) for x, y in zip(got_per_seed, exp_ps))),
                "max_rel_diff": float(max(abs(x - y) / abs(y) for x, y in zip(got_per_seed, exp_ps))),
            }
        ok = bool(rel <= tolerance)
        all_ok = all_ok and ok
        comparisons.append({
            "variant": variant, "protocol": protocol,
            "expected_2d_rms_m": exp, "observed_2d_rms_m": got,
            "relative_difference": float(rel), "tolerance_relative": tolerance,
            "pass": ok, "baseline_source": b["source"],
            "per_seed_comparison": per_seed,
        })
    # Ordering contradictions (pre-declared expected directions).
    obs = {(c["variant"], c["protocol"]): c["observed_2d_rms_m"] for c in comparisons}
    ordering = {
        "K_init_300_outage_gt_learned_300_outage": obs[("K_init", "300_outage")] > obs[("learned_normal", "300_outage")],
        "K_init_120_outage_gt_learned_120_outage": obs[("K_init", "120_outage")] > obs[("learned_normal", "120_outage")],
        "K_init_300_fa_gt_learned_300_fa": obs[("K_init", "300_fully_aided")] > obs[("learned_normal", "300_fully_aided")],
    }
    all_ok = all_ok and all(bool(v) for v in ordering.values())
    out = {
        "diagnostic_not_gate_v": True,
        "label": LABEL,
        "artifact": "Gate M reproduction gate (same primary six validation pairs; no-hook learned_normal path)",
        "seed_set": seed_set,
        "pairs": [{"geometry_seed": int(g), "trial_seed": int(t)} for g, t in pairs],
        "tolerance_relative": tolerance,
        "all_pass": bool(all_ok),
        "ordering_checks": ordering,
        "comparisons": comparisons,
        "default_no_hook_note": "learned_normal runs use the default run_learned path (hook argument omitted/None); they are compared against pre-hook frozen AI analog records, closing the default-path reproduction check.",
        "baseline_files": {k: {"path": str(Path(v).relative_to(ROOT)), "sha256": file_sha(Path(v))}
                           for k, v in FROZEN.items() if k.startswith("ai_")},
        "code_signature": code_sig,
        "git": git_info(),
        "note": "DIAGNOSTIC — NOT GATE V. Gate V primary 50-pair evidence is frozen and untouched.",
    }
    outpath = OUTDIR / "reproduction_gate.json"
    outpath.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"[reproduce] all_pass={all_ok} -> {outpath}")
    for c in comparisons:
        print(f"  {c['variant']:14s} {c['protocol']:16s} got={c['observed_2d_rms_m']:.6f} "
              f"exp={c['expected_2d_rms_m']:.6f} rel={c['relative_difference']*100:.4f}% pass={c['pass']}")
    return out


# ---------------------------------------------------------------------------
# Full matrix and manifest
# ---------------------------------------------------------------------------
def run_matrix(seed_set: str = "primary", force: bool = False) -> List[Dict[str, Any]]:
    pairs = SEED_SETS[seed_set]
    trained, initial, k_init = load_models()
    fl = FilterConfig.from_yaml(FROZEN["learned_config"])
    fl.track_covariance = False
    fl.gate_enabled = False
    code_sig = code_signature()
    runs = []
    for protocol in ("300_fully_aided", "300_outage", "120_outage"):
        data = build_protocol_data(protocol, pairs)
        for variant in PROTOCOL_VARIANTS[protocol]:
            runs.append(_run_and_save(
                seed_set=seed_set, protocol=protocol, variant=variant, data=data,
                trained=trained, initial=initial, k_init=k_init, fl=fl,
                code_sig=code_sig, force=force,
            ))
    print(f"[matrix] completed {len(runs)} runs for seed_set={seed_set}")
    return runs


def write_manifest(extra: Optional[Dict[str, Any]] = None) -> Path:
    manifest = {
        "diagnostic_not_gate_v": True,
        "label": LABEL,
        "artifact": "Gate M task-6 execution manifest",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": git_info(),
        "command_argv": sys.argv,
        "code_signature": code_signature(),
        "frozen_hashes": solve_ref_checks(),
        "code_hashes": {
            "src/dlkf/nav/runners.py": file_sha(ROOT / "src/dlkf/nav/runners.py"),
            "tests/test_nav_learned.py": file_sha(ROOT / "tests/test_nav_learned.py"),
            "scripts/nav_gate_m_policies.py": file_sha(ROOT / "scripts/nav_gate_m_policies.py"),
            "scripts/nav_gate_m_metrics.py": file_sha(ROOT / "scripts/nav_gate_m_metrics.py"),
            "scripts/nav_gate_m_run.py": file_sha(ROOT / "scripts/nav_gate_m_run.py"),
            "scripts/nav_gate_m_selftest.py": file_sha(ROOT / "scripts/nav_gate_m_selftest.py"),
            "artifacts/logs/nav_gate_m_tests.log": file_sha(ROOT / "artifacts/logs/nav_gate_m_tests.log"),
        },
        "seed_sets": {
            "primary": [{"geometry_seed": g, "trial_seed": t} for g, t in P.PRIMARY_PAIRS],
            "secondary": [{"geometry_seed": g, "trial_seed": t} for g, t in P.SECONDARY_PAIRS],
        },
        "protocols": PROTOCOLS,
        "files": {},
    }
    if OUTDIR.exists():
        for f in sorted(OUTDIR.rglob("*")):
            if f.is_file() and f.name != "run_manifest.json":
                manifest["files"][str(f.relative_to(ROOT))] = {
                    "sha256": file_sha(f), "bytes": int(f.stat().st_size)
                }
    if extra:
        manifest.update(extra)
    path = OUTDIR / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("wrote", path)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["reproduce", "matrix", "all"], default="all")
    ap.add_argument("--seed-set", choices=["primary", "secondary"], default="primary")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    if args.stage in ("reproduce", "all"):
        rep = run_reproduction(seed_set="primary", force=True)
        if not rep["all_pass"]:
            print("REPRODUCTION GATE FAILED — stop and diagnose before matrix.")
            write_manifest({"stage": "reproduce_failed", "reproduction_gate": rep})
            return 2
        if args.stage == "reproduce":
            write_manifest({"stage": "reproduce", "reproduction_gate": "artifacts/logs/nav_gate_m/reproduction_gate.json"})
            return 0
    run_matrix(seed_set=args.seed_set, force=args.force)
    write_manifest({"stage": "matrix", "seed_set": args.seed_set})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
