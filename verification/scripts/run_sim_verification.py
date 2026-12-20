#!/usr/bin/env python3
"""Simulation-side Gate V verification runner (single-trial and batched paths).

Runs the frozen conventional MBKF and the frozen AI pilot-scale policy on the
50 paired (geometry, trial) seeds, either without outages (fully-aided gate) or
with the pre-registered 60 s outage at 120-180 s.  Produces per-trial metrics,
per-trial figure data, paired bootstrap statistics and gate summaries.

Batching: trials that share the same t_imu/t_gnss grids, reference frame and
data-only init epoch are stacked and filtered together (the nav drivers support
leading batch dimensions); this is a runtime optimisation only.  The batched
path is cross-checked against the single-trial path on dev seeds (<10 000) by
``verification/scripts/check_batch_equivalence.py``; final runs record both
the code path and the batch size.  Verification evidence for the 50-trial
experiment still uses each trial separately extracted from the batch.

This script does NOT train or tune anything.  Use ``--dev-pair(s)`` for
labelled smoke/cross-check tests on dev seeds (<10 000).  Final runs on the
frozen verification seeds require Gate C, the AI pilot-scale checkpoint/API and
the frozen D032 baseline (recorded operationally, not enforced here).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))

from dlkf.nav import (  # noqa: E402
    FilterConfig,
    SimConfig,
    align_gnss_aided,
    run_conventional,
    run_learned,
    simulate,
)
from dlkf.nav.state import NavState  # noqa: E402
import approval_guard as AG  # noqa: E402
import mc_metrics as M  # noqa: E402
import protocol_constants as pc  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> Dict[str, Any]:
    def run(args):
        try:
            out = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=10)
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    commit = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--porcelain"])
    return {"commit": commit, "dirty": bool(status), "status_lines": (status or "").splitlines()[:100]}


def hash_dataset(ds) -> str:
    h = hashlib.sha256()
    arrays = ds.numeric_arrays()
    for k in sorted(arrays):
        arr = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def hash_init(init) -> str:
    h = hashlib.sha256()
    for name in ("lat", "lon", "h", "v", "q", "b_a", "b_g"):
        x = getattr(init.state, name)
        if x is not None:
            h.update(name.encode())
            h.update(x.detach().cpu().numpy().astype(np.float64).tobytes())
    h.update(init.P.detach().cpu().numpy().astype(np.float64).tobytes())
    return h.hexdigest()


class ZeroPolicy:
    """Smoke-test-only zero gain/correction policy. Never a verification result."""

    training = False

    def eval(self):
        return self

    def __call__(self, cnn_window, features30, hidden):
        b = cnn_window.shape[0]
        return (
            torch.zeros(b, 9, 6, dtype=cnn_window.dtype, device=cnn_window.device),
            torch.zeros(b, 6, dtype=cnn_window.dtype, device=cnn_window.device),
            hidden,
        )


def load_policy(args):
    if args.policy == "zero":
        return ZeroPolicy(), {"policy_mode": "zero_dummy_smoke", "checkpoint": None}
    from dlkf.nn import load_policy as ai_load_policy, load_checkpoint

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    policy = ai_load_policy(args.checkpoint, dtype=torch.float64, device="cpu")
    meta = {
        "policy_mode": "checkpoint",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(pathlib.Path(args.checkpoint)),
        "checkpoint_created_utc": ckpt.get("created_utc"),
        "training": ckpt.get("training"),
        "selection_metric": ckpt.get("selection_metric"),
        "best_epoch": ckpt.get("best_epoch"),
        "best_metric": ckpt.get("best_metric"),
        "run_config_name": (ckpt.get("run_config") or {}).get("name"),
        "model_config": ckpt.get("model_config"),
    }
    return policy, meta


def config_hashes(paths: Sequence[pathlib.Path]) -> Dict[str, str]:
    out = {}
    for p in paths:
        if not p.exists():
            continue
        key = str(p.resolve().relative_to(ROOT)) if str(p.resolve()).startswith(str(ROOT)) else str(p)
        out[key] = file_sha256(p)
    return out


# ---------------------------------------------------------------------------
# Trial result extraction
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class _TrialResult:
    """Per-trial view of a (possibly batched) FilterRunResult."""

    mode: str
    t_imu: torch.Tensor
    p_ned: torch.Tensor
    v_ned: torch.Tensor
    q_nb: torch.Tensor
    b_a: Optional[torch.Tensor]
    b_g: Optional[torch.Tensor]
    P_hist: Optional[torch.Tensor]
    updates: Dict[str, torch.Tensor]
    gnss_to_imu: torch.Tensor
    start_imu_index: int
    policy_call_times: List[float]
    policy_call_count: int


def _wrap_batch_result(res, b: int, mode: str) -> _TrialResult:
    updates = {
        "used": res.updates["used"][b : b + 1],
        "active": res.updates["active"][b : b + 1],
    }
    if "nis" in res.updates:
        updates["nis"] = res.updates["nis"][b : b + 1]
    return _TrialResult(
        mode=mode,
        t_imu=res.t_imu,
        p_ned=res.p_ned[b : b + 1],
        v_ned=res.v_ned[b : b + 1],
        q_nb=res.q_nb[b : b + 1],
        b_a=(res.b_a[b : b + 1] if res.b_a is not None else None),
        b_g=(res.b_g[b : b + 1] if res.b_g is not None else None),
        P_hist=(res.P_hist[b : b + 1] if res.P_hist is not None else None),
        updates=updates,
        gnss_to_imu=res.gnss_to_imu,
        start_imu_index=int(res.start_imu_index),
        policy_call_times=list(res.policy_call_times),
        policy_call_count=int(res.policy_call_count),
    )


def verify_trial_policy_and_masks(ds, init, results) -> None:
    """Internal assertions for pairing/interface invariants."""
    for name, res in results.items():
        if name == "learned":
            for a, b in ds.outage_intervals:
                for x in res.policy_call_times:
                    if a <= x < b:
                        raise AssertionError("policy call inside outage")
    if int(init.imu_index) != int(results["conventional"].start_imu_index):
        raise AssertionError("conventional start index differs from init")
    if int(init.imu_index) != int(results["learned"].start_imu_index):
        raise AssertionError("learned start index differs from init")


def _score_outcome(
    *,
    ds,
    init,
    rc,
    rl,
    trial_index: int,
    trial_seed: int,
    geometry_seed: int,
    outage_mode: bool,
    fig_stride: int = 5,
) -> Dict[str, Any]:
    verify_trial_policy_and_masks(ds, init, {"conventional": rc, "learned": rl})
    outage_calls = 0
    for a, b in ds.outage_intervals:
        outage_calls += sum(1 for x in rl.policy_call_times if a <= x < b)
    if outage_calls:
        raise RuntimeError(
            f"learned policy was called {outage_calls} times inside the outage; interface violation"
        )
    start = int(init.imu_index)
    truth_p = torch.as_tensor(ds.truth_p_ned_imu, dtype=torch.float64)[start:]
    truth_v = torch.as_tensor(ds.truth_v_ned_imu, dtype=torch.float64)[start:]
    truth_q = torch.as_tensor(ds.truth_q_imu, dtype=torch.float64)[start:]

    out: Dict[str, Any] = {
        "trial_index": int(trial_index),
        "trial_seed": int(trial_seed),
        "geometry_seed": int(geometry_seed),
        "dataset_sha256": hash_dataset(ds),
        "init_sha256": hash_init(init),
        "init_diagnostics": init.diagnostics,
        "outage_intervals": ds.outage_intervals,
        "policy_calls": int(rl.policy_call_count),
        "policy_calls_inside_outage": int(outage_calls),
        "active_updates_conventional": int(rc.updates["active"].sum().item()),
        "active_updates_learned": int(rl.updates["active"].sum().item()),
        "filters": {},
    }

    for name, res in (("conventional", rc), ("learned", rl)):
        err = M.pva_errors(res.p_ned[0], res.v_ned[0], res.q_nb[0], truth_p, truth_v, truth_q)
        if outage_mode:
            m = M.outage_metrics(err, res.t_imu)
            reacq = M.reacquisition(
                err, res.t_imu, ds.t_gnss, res.updates["used"][0].cpu().numpy(),
                res.gnss_to_imu.cpu().numpy(), res.start_imu_index,
                pre_or_aided_2d_rms=m["pre_outage_aided_2d_rms_m"],
            )
            m.update(reacq)
        else:
            m = M.aided_metrics(err, res.t_imu)
        m["filter"] = name
        m["trial_index"] = int(trial_index)
        m["trial_seed"] = int(trial_seed)
        m["geometry_seed"] = int(geometry_seed)
        out["filters"][name] = m

        fig_idx = np.arange(0, err["dp"].shape[0], fig_stride)
        npz = {
            "t_fig": res.t_imu.cpu().numpy()[fig_idx],
            "dp_fig": err["dp"].cpu().numpy()[fig_idx],
            "dv_fig": err["dv"].cpu().numpy()[fig_idx],
            "dpsi_fig": err["dpsi"].cpu().numpy()[fig_idx],
            "reacquisition_time_s": np.array([m.get("reacquisition_time_s", np.nan)]),
            "reacquisition_censored": np.array([bool(m.get("reacquisition_censored", False))]),
        }
        if name == "conventional":
            P = res.P_hist[0].cpu().numpy()  # (T,15,15)
            cov = M.covariance_diagnostics(P, res.t_imu.cpu().numpy())
            m["cov_available"] = True
            m["cov_all_finite"] = cov["all_finite"]
            m["cov_min_eig"] = cov["min_eigenvalue"]
            m["cov_min_eig_scored"] = cov["min_eigenvalue_scored"]
            m["cov_positive_definite"] = cov["positive_definite"]
            m["covariance_diagnostics"] = cov
            sd = np.sqrt(np.maximum(np.diagonal(P, axis1=1, axis2=2)[:, :9], 0.0))
            npz["claimed_sigma_fig"] = sd[fig_idx]
            npz["t_imu_full"] = res.t_imu.cpu().numpy()
            npz["t_gnss"] = ds.t_gnss.copy()
            nis = res.updates["nis"][0].cpu().numpy()
            npz["nis"] = nis
            npz["nis_used"] = res.updates["used"][0].cpu().numpy()
            nees = M.nees_from_result(
                res, ds.truth_q_imu, ds.truth_v_ned_imu, ds.truth_p_ned_imu,
                ds.bias_a_total, ds.bias_g_total, start_imu_index=start,
            )
            nees_np = nees["nees"].cpu().numpy()
            npz["nees_fig"] = nees_np[fig_idx]
            npz["nees"] = nees_np
            nis_stats = M.nis_stats(
                nis, ds.t_gnss, res.updates["used"][0].cpu().numpy(), start_s=60.0
            )
            nees_stats = M.nees_stats_dim(nees_np, res.t_imu.cpu().numpy(), 15, start_s=60.0)
            m["nis_stats"] = nis_stats
            m["nees_stats"] = nees_stats
        out.setdefault("npz", {})[name] = npz
        if name == "learned":
            m["cov_available"] = False
            m["covariance_diagnostics"] = {
                "required": False,
                "note": "learned diagnostic covariance not stored (track_covariance=False); no learned covariance/NIS/NEES claim",
            }
    return out


def run_trial(
    *,
    sim_cfg: SimConfig,
    conv_cfg: FilterConfig,
    learned_cfg: FilterConfig,
    policy,
    trial_seed: int,
    geometry_seed: int,
    trial_index: int,
    outage_mode: bool,
    fig_stride: int = 5,
) -> Dict[str, Any]:
    ds = simulate(sim_cfg, seed=trial_seed, geometry_seed=geometry_seed)
    init = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference,
        conv_cfg, t_imu=ds.t_imu,
    )
    imu = torch.as_tensor(ds.imu_raw, dtype=torch.float64).unsqueeze(0)
    gnss = torch.as_tensor(ds.gnss_pv, dtype=torch.float64).unsqueeze(0)
    valid = torch.as_tensor(ds.gnss_valid, dtype=torch.bool).unsqueeze(0)
    t_imu = torch.as_tensor(ds.t_imu, dtype=torch.float64)
    t_gnss = torch.as_tensor(ds.t_gnss, dtype=torch.float64)
    rc = run_conventional(
        imu, ds.dt_imu, gnss, valid, valid, init.state, conv_cfg, ds.reference,
        t_imu=t_imu, t_gnss=t_gnss, P_init=init.P[None], start_imu_index=init.imu_index,
        store_features=False, store_covariance=True,
    )
    with torch.no_grad():
        rl = run_learned(
            imu, ds.dt_imu, gnss, valid, valid, policy, init.state, None, learned_cfg,
            ds.reference, t_imu=t_imu, t_gnss=t_gnss, P_init=None,
            start_imu_index=init.imu_index, store_features=False, store_covariance=False,
        )
    return _score_outcome(
        ds=ds, init=init, rc=rc, rl=rl, trial_index=trial_index, trial_seed=trial_seed,
        geometry_seed=geometry_seed, outage_mode=outage_mode, fig_stride=fig_stride,
    )


def _stack_states(inits) -> NavState:
    return NavState(
        lat=torch.stack([i.state.lat for i in inits]),
        lon=torch.stack([i.state.lon for i in inits]),
        h=torch.stack([i.state.h for i in inits]),
        v=torch.stack([i.state.v for i in inits]),
        q=torch.stack([i.state.q for i in inits]),
        b_a=torch.stack([i.state.b_a for i in inits]),
        b_g=torch.stack([i.state.b_g for i in inits]),
    )


def _same_ref(a, b) -> bool:
    da, db = a.to_dict(), b.to_dict()
    return all(np.isclose(da[k], db[k], atol=0.0, rtol=0.0) for k in da)


def run_group(
    *,
    sim_cfg: SimConfig,
    conv_cfg: FilterConfig,
    learned_cfg: FilterConfig,
    policy,
    specs: List[Dict[str, Any]],
    outage_mode: bool,
    batch_size: int,
    fig_stride: int = 5,
) -> List[Dict[str, Any]]:
    """Run a group of trials, batching when their time grids/init epoch agree."""
    if len(specs) <= 1 or batch_size <= 1:
        return [
            run_trial(
                sim_cfg=sim_cfg, conv_cfg=conv_cfg, learned_cfg=learned_cfg, policy=policy,
                trial_seed=s["trial_seed"], geometry_seed=s["geometry_seed"],
                trial_index=s["trial_index"], outage_mode=outage_mode, fig_stride=fig_stride,
            )
            for s in specs
        ]
    dss, inits = [], []
    for s in specs:
        ds = simulate(sim_cfg, seed=s["trial_seed"], geometry_seed=s["geometry_seed"])
        init = align_gnss_aided(
            ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference,
            conv_cfg, t_imu=ds.t_imu,
        )
        dss.append(ds)
        inits.append(init)
    # Batching requires identical IMU/GNSS grids, reference frame and init epoch.
    compatible = True
    for ds, init in zip(dss[1:], inits[1:]):
        compatible &= bool(np.array_equal(ds.t_imu, dss[0].t_imu))
        compatible &= bool(np.array_equal(ds.t_gnss, dss[0].t_gnss))
        compatible &= bool(float(ds.dt_imu) == float(dss[0].dt_imu))
        compatible &= bool(_same_ref(ds.reference, dss[0].reference))
        compatible &= bool(int(init.imu_index) == int(inits[0].imu_index))
    if not compatible:
        print("WARNING: batch incompatible; falling back to single-trial path for this group")
        return [
            run_trial(
                sim_cfg=sim_cfg, conv_cfg=conv_cfg, learned_cfg=learned_cfg, policy=policy,
                trial_seed=s["trial_seed"], geometry_seed=s["geometry_seed"],
                trial_index=s["trial_index"], outage_mode=outage_mode, fig_stride=fig_stride,
            )
            for s in specs
        ]
    B = len(specs)
    start = int(inits[0].imu_index)
    imu = torch.stack([torch.as_tensor(ds.imu_raw, dtype=torch.float64) for ds in dss])
    gnss = torch.stack([torch.as_tensor(ds.gnss_pv, dtype=torch.float64) for ds in dss])
    valid = torch.stack([torch.as_tensor(ds.gnss_valid, dtype=torch.bool) for ds in dss])
    t_imu = torch.as_tensor(dss[0].t_imu, dtype=torch.float64)
    t_gnss = torch.as_tensor(dss[0].t_gnss, dtype=torch.float64)
    state = _stack_states(inits)
    P = torch.stack([i.P for i in inits])
    rc = run_conventional(
        imu, dss[0].dt_imu, gnss, valid, valid, state, conv_cfg, dss[0].reference,
        t_imu=t_imu, t_gnss=t_gnss, P_init=P, start_imu_index=start,
        store_features=False, store_covariance=True,
    )
    with torch.no_grad():
        rl = run_learned(
            imu, dss[0].dt_imu, gnss, valid, valid, policy, state, None, learned_cfg,
            dss[0].reference, t_imu=t_imu, t_gnss=t_gnss, P_init=None,
            start_imu_index=start, store_features=False, store_covariance=False,
        )
    # Fail loudly on an interface violation before extracting any trial.
    for a, b in dss[0].outage_intervals:
        if any(a <= x < b for x in rl.policy_call_times):
            raise RuntimeError("learned policy was called inside the outage in the batched run")
    outcomes = []
    for b, (s, ds, init) in enumerate(zip(specs, dss, inits)):
        rc_b = _wrap_batch_result(rc, b, "conventional")
        rl_b = _wrap_batch_result(rl, b, "learned")
        outcomes.append(
            _score_outcome(
                ds=ds, init=init, rc=rc_b, rl=rl_b, trial_index=s["trial_index"],
                trial_seed=s["trial_seed"], geometry_seed=s["geometry_seed"],
                outage_mode=outage_mode, fig_stride=fig_stride,
            )
        )
    return outcomes


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate_consistency(trial_rows: List[Dict[str, Any]], dim: int) -> Dict[str, Any]:
    n = sum(r["nis_stats"]["n"] for r in trial_rows)
    if n == 0:
        return {}
    nis_sum = sum(r["nis_stats"].get("mean", float("nan")) * r["nis_stats"]["n"] for r in trial_rows)
    above95 = sum(r["nis_stats"].get("fraction_above_0p95", 0.0) * r["nis_stats"]["n"] for r in trial_rows)
    above999 = sum(r["nis_stats"].get("fraction_above_0p999", 0.0) * r["nis_stats"]["n"] for r in trial_rows)
    nees_n = sum(r["nees_stats"]["n"] for r in trial_rows)
    nees_sum = sum(r["nees_stats"].get("mean", float("nan")) * r["nees_stats"]["n"] for r in trial_rows)
    nees_above = sum(r["nees_stats"].get("fraction_above_0p999", 0.0) * r["nees_stats"]["n"] for r in trial_rows)
    nees_within = sum(r["nees_stats"].get("fraction_within_0p95", 0.0) * r["nees_stats"]["n"] for r in trial_rows)
    mean_nees = nees_sum / nees_n if nees_n else float("nan")
    rng = pc.NEES_MEAN_RANGE_15 if dim == 15 else pc.NEES_MEAN_RANGE_9
    return {
        "nis_n": int(n),
        "nis_mean": float(nis_sum / n),
        "nis_fraction_above_0p95": float(above95 / n),
        "nis_fraction_above_0p999": float(above999 / n),
        "nis_mean_range": list(pc.NIS_MEAN_RANGE),
        "nis_pass_mean": bool(pc.NIS_MEAN_RANGE[0] <= nis_sum / n <= pc.NIS_MEAN_RANGE[1]),
        "nis_pass_tail": bool(above999 / n <= pc.TAIL_FRACTION_MAX),
        "nees_n": int(nees_n),
        "nees_mean": float(mean_nees),
        "nees_fraction_above_0p999": float(nees_above / nees_n) if nees_n else float("nan"),
        "nees_fraction_within_0p95": float(nees_within / nees_n) if nees_n else float("nan"),
        "nees_dim": int(dim),
        "nees_mean_range": list(rng),
        "nees_pass_mean": bool(rng[0] <= mean_nees <= rng[1]),
        "nees_pass_tail": bool((nees_above / nees_n) <= pc.TAIL_FRACTION_MAX if nees_n else False),
    }


def save_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def write_csv(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not isinstance(r[k], (dict, list)):
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["fully_aided", "outage", "both"], required=True)
    ap.add_argument("--policy", choices=["checkpoint", "zero"], default="checkpoint")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "artifacts" / "verification" / "mc"))
    ap.add_argument("--sim-config", default=str(ROOT / "configs" / "sim_mixed.yaml"))
    ap.add_argument("--conventional-config", default=str(ROOT / "configs" / "nav_conventional.yaml"))
    ap.add_argument("--learned-config", default=str(ROOT / "configs" / "nav_learned.yaml"))
    ap.add_argument("--trial-indices", default=None, help="e.g. 0-49 or 0,1,2 (default all 50)")
    ap.add_argument("--dev-pair", default=None, help="GEOMETRY:SEED smoke pair on dev seeds (<10000)")
    ap.add_argument("--dev-pairs", default=None, help="comma-separated GEOMETRY:SEED dev pairs (<10000)")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--no-drift-rule", choices=["v0.5", "equivalence"], default="v0.5",
                    help="no-drift slope rule; 'equivalence' is the active D039 rule (approved/activated 2026-12-21; Gate C accepted D049) and still requires the approval flag/record; default v0.5 remains for non-final/dev runs")
    ap.add_argument("--admissibility-rule", choices=["v0.5", "v0.6"], default="v0.5",
                    help="v0.5 accepts the stronger conventional NIS/NEES gate; v0.6 uses the D038 fallback diagnostic-gate rule and is refused unless v0.6 is accepted in protocol_constants")
    ap.add_argument("--confirm-aided-gate", action="store_true",
                    help="required for final outage runs after a passing fully-aided gate summary")
    ap.add_argument("--torch-threads", type=int, default=4)
    args = ap.parse_args()
    v06_acceptance_meta = None
    if args.admissibility_rule == "v0.6":
        try:
            v06_acceptance_meta = AG.load_v06_acceptance(
                protocol_path=pc.PROTOCOL_PATH,
                approval_path=pc.V06_APPROVAL_PATH,
                approved_flag=pc.V06_PROTOCOL_APPROVED,
                protocol_version=pc.PROTOCOL_VERSION,
                reviewed_draft_path=pc.V06_REVIEWED_DRAFT_PATH,
                reviewed_draft_sha256=pc.V06_REVIEWED_DRAFT_SHA256,
            )
        except ValueError as exc:
            raise SystemExit(f"refusing --admissibility-rule v0.6: {exc}")
    d039_approval_meta = None
    if args.no_drift_rule == "equivalence":
        try:
            d039_approval_meta = AG.load_d039_approval(
                protocol_path=pc.PROTOCOL_PATH,
                approval_path=pc.D039_APPROVAL_PATH,
                approved_flag=pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED,
                protocol_version=pc.PROTOCOL_VERSION,
                reviewed_draft_path=pc.D039_REVIEWED_DRAFT_PATH,
                reviewed_draft_sha256=pc.D039_REVIEWED_DRAFT_SHA256,
            )
        except ValueError as exc:
            raise SystemExit(f"refusing --no-drift-rule equivalence: {exc}")
    dev_specs = args.dev_pairs if args.dev_pairs else args.dev_pair
    if args.policy == "zero" and not dev_specs:
        raise SystemExit(
            "refusing --policy zero without --dev-pair/--dev-pairs: the zero dummy policy is a "
            "dev-seed smoke/cross-check only; final runs require the frozen primary 30-D checkpoint"
        )
    dev_pairs_parsed = None
    if dev_specs:
        dev_pairs_parsed = []
        for i, part in enumerate([x.strip() for x in dev_specs.split(",") if x.strip()]):
            try:
                g_s, s_s = part.split(":")
                g, sd = int(g_s), int(s_s)
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"invalid dev pair {part!r} (expected GEOMETRY:SEED)") from exc
            if not (0 <= g < 10000 and 0 <= sd < 10000):
                raise SystemExit(
                    f"refusing dev pair {part!r}: dev geometry/trial seeds must both be <10000 "
                    "(verification seeds 10000-10004/20000-20049 must never be used as dev pairs)"
                )
            dev_pairs_parsed.append({
                "trial_index": i, "trial_seed": sd, "geometry_seed": g, "dev_smoke": True
            })
    if args.policy == "checkpoint" and not args.checkpoint:
        ap.error("--checkpoint is required for --policy checkpoint")
    torch.set_num_threads(int(args.torch_threads))

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sim_cfg = SimConfig.from_yaml(args.sim_config)
    sim_cfg_no_outage = None
    if args.mode in ("fully_aided", "both"):
        sim_cfg_no_outage = dataclasses.replace(
            sim_cfg, gnss=dataclasses.replace(sim_cfg.gnss, outages=[])
        )
    conv_cfg = FilterConfig.from_yaml(args.conventional_config)
    learned_cfg = dataclasses.replace(
        FilterConfig.from_yaml(args.learned_config), track_covariance=False
    )
    policy, policy_meta = load_policy(args)
    ckpt_role = (
        pc.model_checkpoint_role(policy_meta.get("checkpoint_sha256"))
        if args.policy == "checkpoint" else "zero_dummy_smoke"
    )

    if dev_pairs_parsed is not None:
        pair_list = dev_pairs_parsed
    else:
        pairs = pc.trial_pairs()
        if args.trial_indices:
            idxs = []
            for part in args.trial_indices.split(","):
                if "-" in part:
                    a, b = part.split("-")
                    idxs.extend(range(int(a), int(b) + 1))
                else:
                    idxs.append(int(part))
            pair_list = [dict(pairs[i]) for i in idxs]
        else:
            pair_list = [dict(p) for p in pairs]
        for p in pair_list:
            p["dev_smoke"] = False

    modes = ["fully_aided"] if args.mode == "fully_aided" else (
        ["outage"] if args.mode == "outage" else ["fully_aided", "outage"]
    )
    run_info = {
        "created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "cwd": str(pathlib.Path.cwd()),
        "git": git_state(),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "torch_threads": int(torch.get_num_threads()),
            "device": "cpu",
            "dtype": "float64",
        },
        "configs": {
            "sim": args.sim_config,
            "conventional": args.conventional_config,
            "learned": args.learned_config,
        },
        "config_hashes": config_hashes(
            [pathlib.Path(args.sim_config), pathlib.Path(args.conventional_config),
             pathlib.Path(args.learned_config)]
        ),
        "policy": policy_meta,
        "checkpoint_role": ckpt_role,
        "ai_config_hash_trace": pc.ai_config_hash_trace(),
        "primary_model_label": pc.PRIMARY_MODEL_LABEL,
        "primary_model_frozen": bool(pc.PRIMARY_MODEL_FROZEN),
        "primary_model_checkpoint_sha256": pc.PRIMARY_MODEL_CHECKPOINT_SHA256,
        "ablation_model_checkpoint_sha256": pc.ABLATION_MODEL_CHECKPOINT_SHA256,
        "no_separate_31d_50pair_run": bool(pc.NO_SEPARATE_31D_50PAIR_RUN),
        "learned_config_overrides": {"track_covariance": False},
        "pairs": pair_list,
        "modes": modes,
        "batch_size": int(args.batch_size),
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_sha256": file_sha256(pc.PROTOCOL_PATH),
        "admissibility_rule": args.admissibility_rule,
        "v06_protocol_approved": bool(pc.V06_PROTOCOL_APPROVED),
        "v06_reviewed_draft_path": str(pc.V06_REVIEWED_DRAFT_PATH),
        "v06_reviewed_draft_sha256": pc.V06_REVIEWED_DRAFT_SHA256,
        "v06_acceptance": v06_acceptance_meta,
        "conventional_consistency_gate_required": bool(args.admissibility_rule == "v0.5"),
        "no_drift_rule": args.no_drift_rule,
        "d039_no_drift_equivalence_approved": bool(pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED),
        "d039_reviewed_draft_path": str(pc.D039_REVIEWED_DRAFT_PATH),
        "d039_reviewed_draft_sha256": pc.D039_REVIEWED_DRAFT_SHA256,
        "no_drift_approval": d039_approval_meta,
        "notes": [
            "No training or tuning; frozen configs/checkpoints only.",
            "Both filters receive the same simulated dataset and data-only init per trial.",
            "Learned covariance tracking disabled for verification; no DLKF covariance claim.",
            "Batched path is a runtime optimisation; single-trial path is the reference.",
            "Dev-pair runs (<10000) are smoke/cross-check only and are not verification results.",
        ],
    }
    # Final outage runs must be preceded by a passing fully-aided gate summary for
    # the same frozen configs/checkpoint and all 50 pairs.  Dev-seed / zero-policy
    # smoke runs are exempt (they are not verification results).
    is_final_like = not dev_specs
    if is_final_like and ckpt_role != "primary_30d":
        raise SystemExit(
            "refusing final 50-pair run: D040 requires the frozen primary 30-D checkpoint "
            f"(SHA-256 {pc.PRIMARY_MODEL_CHECKPOINT_SHA256}); got checkpoint role {ckpt_role!r} "
            "(SHA-256 " + str((policy_meta or {}).get("checkpoint_sha256")) + "). "
            "31-D is sensitivity only and must not get a separate 50-pair run."
        )
    if args.mode == "both" and is_final_like:
        raise SystemExit(
            "refusing final --mode both: final 50-pair runs must use the two-step plan: "
            "run --mode fully_aided first, review the gate, then --mode outage --confirm-aided-gate"
        )
    if args.mode == "outage" and is_final_like:
        if not args.confirm_aided_gate:
            raise SystemExit(
                "refusing final outage run: run --mode fully_aided first, review the gate, then pass "
                "--confirm-aided-gate"
            )
        else:
            gate_path = outdir / "fully_aided_sim_summary.json"
            if not gate_path.exists():
                raise SystemExit(f"refusing final outage run: {gate_path} does not exist")
            gs = json.loads(gate_path.read_text(encoding="utf-8"))
            if bool(gs.get("dev_smoke", False)):
                raise SystemExit("refusing outage: fully-aided summary is a dev-smoke run")
            if int(gs.get("n_trials", -1)) != len(pair_list):
                raise SystemExit(
                    f"refusing outage: fully-aided summary has {gs.get('n_trials')} trials, expected {len(pair_list)}"
                )
            if gs.get("config_hashes") != run_info["config_hashes"]:
                raise SystemExit("refusing outage: config hashes differ from the fully-aided summary")
            if (gs.get("policy") or {}).get("checkpoint_sha256") != policy_meta.get("checkpoint_sha256"):
                raise SystemExit("refusing outage: checkpoint hash differs from the fully-aided summary")
            learned_pass = bool(gs.get("filters", {}).get("learned", {}).get("gate", {}).get("pass", False))
            conv_pass = bool(gs.get("filters", {}).get("conventional", {}).get("gate", {}).get("pass", False))
            cons = gs.get("conventional_consistency", {})
            cons_pass = bool(
                cons.get("nis_pass_mean", False) and cons.get("nis_pass_tail", False)
                and cons.get("nees_pass_mean", False) and cons.get("nees_pass_tail", False)
            )
            if gs.get("admissibility_rule") != args.admissibility_rule:
                raise SystemExit(
                    f"refusing outage: fully-aided summary used admissibility rule "
                    f"{gs.get('admissibility_rule')!r}, current run requests {args.admissibility_rule!r}"
                )
            if args.admissibility_rule == "v0.6":
                gate_v06 = gs.get("v06_acceptance") or {}
                cur_v06 = v06_acceptance_meta or {}
                if gate_v06.get("approval_sha256") != cur_v06.get("approval_sha256"):
                    raise SystemExit(
                        "refusing outage: fully-aided summary v0.6 acceptance record differs from current approval"
                    )
            for fname in ("learned", "conventional"):
                used_rule = (
                    gs.get("filters", {}).get(fname, {}).get("gate", {})
                    .get("drift_slopes", {}).get("rule")
                )
                if used_rule != args.no_drift_rule:
                    raise SystemExit(
                        f"refusing outage: fully-aided summary used no-drift rule {used_rule!r}, "
                        f"current run requests {args.no_drift_rule!r}"
                    )
            if args.no_drift_rule == "equivalence":
                gate_ap = gs.get("no_drift_approval") or {}
                cur_ap = d039_approval_meta or {}
                if gate_ap.get("approval_sha256") != cur_ap.get("approval_sha256"):
                    raise SystemExit(
                        "refusing outage: fully-aided summary approval record differs from current D039 approval"
                    )
            if not learned_pass:
                raise SystemExit("refusing outage: learned fully-aided gate did not pass")
            if not conv_pass:
                raise SystemExit("refusing outage: conventional fully-aided gate did not pass")
            if args.admissibility_rule == "v0.5":
                if not cons_pass:
                    raise SystemExit("refusing outage: conventional NIS/NEES consistency did not pass")
            else:
                print(
                    "v0.6 diagnostic-gate rule: conventional NIS/NEES are mandatory diagnostics; "
                    f"original stronger-gate consistency pass={cons_pass} (not blocking under v0.6)"
                )
            run_info["fully_aided_gate_summary"] = str(gate_path)
            run_info["fully_aided_gate_summary_sha256"] = file_sha256(gate_path)
            run_info["fully_aided_conventional_consistency_gate_required"] = bool(args.admissibility_rule == "v0.5")
            run_info["fully_aided_conventional_consistency_pass"] = bool(cons_pass)
            run_info["fully_aided_conventional_consistency"] = cons
            run_info["fully_aided_admissibility_rule"] = args.admissibility_rule
            run_info["fully_aided_no_drift_rule"] = args.no_drift_rule
    save_json(outdir / f"run_info_{args.mode}.json", run_info)
    print(json.dumps({"mode": args.mode, "n_trials": len(pair_list), "batch_size": args.batch_size,
                      "policy": policy_meta.get("policy_mode")}))

    all_outcomes: List[Dict[str, Any]] = []
    for mode in modes:
        cfg = sim_cfg_no_outage if mode == "fully_aided" else sim_cfg
        for start_i in range(0, len(pair_list), max(1, int(args.batch_size))):
            chunk = pair_list[start_i : start_i + max(1, int(args.batch_size))]
            outcomes = run_group(
                sim_cfg=cfg, conv_cfg=conv_cfg, learned_cfg=learned_cfg, policy=policy,
                specs=chunk, outage_mode=(mode == "outage"), batch_size=int(args.batch_size),
            )
            fig_dir = outdir / "figdata" / mode
            fig_dir.mkdir(parents=True, exist_ok=True)
            for out, spec in zip(outcomes, chunk):
                out["mode"] = mode
                out["dev_smoke"] = bool(spec.get("dev_smoke"))
                all_outcomes.append(out)
                for fname, npz in out.get("npz", {}).items():
                    np.savez_compressed(
                        fig_dir / f"trial{spec['trial_index']:02d}_{spec['trial_seed']}_{fname}.npz",
                        **npz,
                    )
                print(
                    f"trial {spec['trial_index']:02d} {mode:11s} seed={spec['trial_seed']} "
                    f"geom={spec['geometry_seed']} "
                    f"conv2D={out['filters']['conventional'].get('rms_2d_m', float('nan')):.3f} "
                    f"learn2D={out['filters']['learned'].get('rms_2d_m', float('nan')):.3f}"
                )

    # ---- aggregate --------------------------------------------------------
    for mode in modes:
        outcomes = [o for o in all_outcomes if o["mode"] == mode]
        rows = []
        for o in outcomes:
            for fname, m in o["filters"].items():
                row = dict(m)
                row["dataset_sha256"] = o["dataset_sha256"]
                row["init_sha256"] = o["init_sha256"]
                row["policy_calls"] = o["policy_calls"]
                row["policy_calls_inside_outage"] = o["policy_calls_inside_outage"]
                rows.append(row)
        write_csv(outdir / f"{mode}_trials.csv", rows)
        summary: Dict[str, Any] = {
            "mode": mode,
            "n_trials": len(outcomes),
            "dev_smoke": bool(any(o.get("dev_smoke") for o in outcomes)),
            "checkpoint_role": ckpt_role,
            "ai_config_hash_trace": pc.ai_config_hash_trace(),
            "primary_model_label": pc.PRIMARY_MODEL_LABEL,
            "primary_model_frozen": bool(pc.PRIMARY_MODEL_FROZEN),
            "primary_model_checkpoint_sha256": pc.PRIMARY_MODEL_CHECKPOINT_SHA256,
            "ablation_model_checkpoint_sha256": pc.ABLATION_MODEL_CHECKPOINT_SHA256,
            "no_separate_31d_50pair_run": bool(pc.NO_SEPARATE_31D_50PAIR_RUN),
            "admissibility_rule": args.admissibility_rule,
            "v06_acceptance": v06_acceptance_meta,
            "v06_reviewed_draft_sha256": pc.V06_REVIEWED_DRAFT_SHA256,
            "conventional_consistency_gate_required": bool(args.admissibility_rule == "v0.5"),
            "no_drift_rule": args.no_drift_rule,
            "no_drift_approval": d039_approval_meta,
            "d039_reviewed_draft_sha256": pc.D039_REVIEWED_DRAFT_SHA256,
            "config_hashes": run_info["config_hashes"],
            "policy": policy_meta,
            "batch_size": int(args.batch_size),
            "filters": {},
        }
        for fname in ("conventional", "learned"):
            frows = [o["filters"][fname] for o in outcomes]
            summary["filters"][fname] = {
                "n": len(frows),
                "mean_primary_2d_rms_m": float(np.nanmean([r.get("rms_2d_m", np.nan) for r in frows])),
                "median_primary_2d_rms_m": float(np.nanmedian([r.get("rms_2d_m", np.nan) for r in frows])),
            }
        if mode == "fully_aided":
            for fname in ("conventional", "learned"):
                frows = [o["filters"][fname] for o in outcomes]
                slopes_n = [r.get("slope_n_m_s", np.nan) for r in frows]
                slopes_e = [r.get("slope_e_m_s", np.nan) for r in frows]
                slopes_d = [r.get("slope_d_m_s", np.nan) for r in frows]
                summary["filters"][fname]["gate"] = M.simulation_aided_gate(
                    frows, slopes_n, slopes_e, slopes_d,
                    no_drift_rule=args.no_drift_rule,
                    require_covariance_pd=(fname == "conventional"),
                )
            summary["conventional_consistency"] = aggregate_consistency(
                [o["filters"]["conventional"] for o in outcomes], dim=15
            )
            summary["interface_checks"] = {
                "policy_calls_inside_outage_total": int(sum(o["policy_calls_inside_outage"] for o in outcomes)),
            }
            save_json(outdir / "fully_aided_sim_summary.json", summary)
        else:
            by_trial = {}
            for o in outcomes:
                by_trial.setdefault(o["trial_index"], o)
            paired_rows = []
            for ti in sorted(by_trial):
                o = by_trial[ti]
                conv = o["filters"]["conventional"]
                learn = o["filters"]["learned"]
                d = learn.get("rms_2d_m", np.nan) - conv.get("rms_2d_m", np.nan)
                win = d < 0 if np.isfinite(d) else None
                paired_rows.append(
                    {
                        "trial_index": ti,
                        "trial_seed": conv["trial_seed"],
                        "geometry_seed": conv["geometry_seed"],
                        "conventional_2d_rms_m": conv.get("rms_2d_m", np.nan),
                        "learned_2d_rms_m": learn.get("rms_2d_m", np.nan),
                        "difference_learned_minus_conventional": d,
                        "win_learned": bool(win) if win is not None else None,
                        "conventional_reacq_s": conv.get("reacquisition_time_s", np.nan),
                        "learned_reacq_s": learn.get("reacquisition_time_s", np.nan),
                        "conventional_reacq_censored": bool(conv.get("reacquisition_censored", False)),
                        "learned_reacq_censored": bool(learn.get("reacquisition_censored", False)),
                    }
                )
            write_csv(outdir / "mc_paired_trials.csv", paired_rows)
            diffs = [r["difference_learned_minus_conventional"] for r in paired_rows]
            wins = [bool(r["win_learned"]) for r in paired_rows]
            clusters = [r["geometry_seed"] for r in paired_rows]
            summary["paired_primary"] = M.paired_bootstrap(diffs, wins)
            summary["paired_primary_clustered"] = M.cluster_bootstrap(diffs, wins, clusters)
            summary["paired_primary"]["differences"] = diffs
            summary["paired_primary"]["wins"] = wins
            secondary = {}
            for key in (
                "rms_3d_m", "final_2d_error_m", "peak_2d_error_m", "velocity_rms_m_s",
                "attitude_rms_rad", "reacquisition_time_s", "pre_outage_aided_2d_rms_m",
            ):
                dd, ww = [], []
                for o in outcomes:
                    lv = o["filters"]["learned"].get(key, np.nan)
                    cv = o["filters"]["conventional"].get(key, np.nan)
                    dd.append(lv - cv)
                    ww.append(bool(lv < cv) if np.isfinite(lv) and np.isfinite(cv) else False)
                secondary[key] = M.paired_bootstrap(dd, ww)
            summary["paired_secondary"] = secondary
            summary["censoring"] = {
                "learned_reacquisition_censored": int(sum(
                    bool(o["filters"]["learned"].get("reacquisition_censored", False)) for o in outcomes)),
                "conventional_reacquisition_censored": int(sum(
                    bool(o["filters"]["conventional"].get("reacquisition_censored", False)) for o in outcomes)),
            }
            summary["conventional_consistency"] = aggregate_consistency(
                [o["filters"]["conventional"] for o in outcomes], dim=15
            )
            summary["interface_checks"] = {
                "policy_calls_inside_outage_total": int(sum(o["policy_calls_inside_outage"] for o in outcomes)),
            }
            save_json(outdir / "mc_outage_summary.json", summary)
        print(f"wrote {outdir / (mode + '_summary')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
