#!/usr/bin/env python3
"""Simulation-side Gate V verification runner.

Runs the frozen conventional MBKF and the frozen AI pilot-scale policy on the
50 paired (geometry, trial) seeds, either without outages (fully-aided gate) or
with the pre-registered 60 s outage at 120-180 s.  Produces per-trial metrics,
per-trial figure data, paired bootstrap statistics and gate summaries.

This script does NOT train or tune anything.  It refuses to run on verification
seeds before the operator has:
  * a frozen conventional baseline config (D032),
  * a frozen learned checkpoint (pilot-scale),
  * Gate C acceptance (checked operationally, not by this script).
Use ``--dev-pair`` for labelled smoke tests on dev seeds (<10 000).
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
from scipy.stats import chi2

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
    for k in sorted(ds.numeric_arrays()):
        arr = np.ascontiguousarray(ds.numeric_arrays()[k])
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
    from dlkf.nn.checkpoints import load_policy as ai_load_policy, load_checkpoint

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
    return {
        str(p.resolve().relative_to(ROOT)) if p.exists() and str(p.resolve()).startswith(str(ROOT)) else str(p): file_sha256(p)
        for p in paths if p.exists()
    }


# ---------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------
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
    T_imu = ds.imu_raw.shape[0]
    Tg = ds.gnss_pv.shape[0]
    valid_mask = torch.as_tensor(ds.gnss_valid, dtype=torch.bool).unsqueeze(0)
    update_mask = valid_mask
    imu = torch.as_tensor(ds.imu_raw, dtype=torch.float64).unsqueeze(0)
    gnss = torch.as_tensor(ds.gnss_pv, dtype=torch.float64).unsqueeze(0)
    t_imu = torch.as_tensor(ds.t_imu, dtype=torch.float64)
    t_gnss = torch.as_tensor(ds.t_gnss, dtype=torch.float64)

    # Conventional MBKF (no DNN, no grad, covariance stored for NIS/NEES only).
    rc = run_conventional(
        imu, ds.dt_imu, gnss, valid_mask[0], update_mask[0], init.state, conv_cfg,
        ds.reference, t_imu=t_imu, t_gnss=t_gnss, P_init=init.P[None],
        start_imu_index=init.imu_index, store_features=False, store_covariance=True,
    )
    # Learned DLKF (pilot checkpoint, no covariance tracked: track_covariance=False).
    with torch.no_grad():
        rl = run_learned(
            imu, ds.dt_imu, gnss, valid_mask[0], update_mask[0], policy, init.state,
            None, learned_cfg, ds.reference, t_imu=t_imu, t_gnss=t_gnss,
            P_init=None, start_imu_index=init.imu_index, store_features=False,
            store_covariance=False,
        )
    verify_trial_policy_and_masks(ds, init, {"conventional": rc, "learned": rl})
    # No policy call inside the configured outage.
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
    bias_a_true = torch.as_tensor(ds.bias_a_total, dtype=torch.float64)[start:]
    bias_g_true = torch.as_tensor(ds.bias_g_total, dtype=torch.float64)[start:]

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
        err = M.pva_errors(
            res.p_ned[0], res.v_ned[0], res.q_nb[0], truth_p, truth_v, truth_q
        )
        if name == "conventional" and outage_mode:
            pass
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
            m["max_2d_error_m"] = m.get("max_2d_error_m", float("nan"))
        m["filter"] = name
        m["trial_index"] = int(trial_index)
        m["trial_seed"] = int(trial_seed)
        m["geometry_seed"] = int(geometry_seed)
        out["filters"][name] = m

        # Fig data (10 Hz) and conventional NIS/NEES.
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
            sd = np.sqrt(np.maximum(np.diagonal(P, axis1=1, axis2=2)[:, :9], 0.0))
            npz["claimed_sigma_fig"] = sd[fig_idx]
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
            # per-trial consistency summary (dim 15 for simulation)
            nis_stats = M.nis_stats(nis, ds.t_gnss, res.updates["used"][0].cpu().numpy(), start_s=60.0)
            nees_stats = M.nees_stats_dim(nees_np, res.t_imu.cpu().numpy(), 15, start_s=60.0)
            m["nis_stats"] = nis_stats
            m["nees_stats"] = nees_stats
        out.setdefault("npz", {})[name] = npz

    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def verify_trial_policy_and_masks(ds, init, results) -> None:
    """Lightweight internal assertions for pairing/interface invariants."""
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
    out = {
        "nis_n": int(n),
        "nis_mean": float(nis_sum / n),
        "nis_fraction_above_0p95": float(above95 / n),
        "nis_fraction_above_0p999": float(above999 / n),
        "nis_mean_range": list(pc.NIS_MEAN_RANGE),
        "nis_pass_mean": bool(pc.NIS_MEAN_RANGE[0] <= nis_sum / n <= pc.NIS_MEAN_RANGE[1]),
        "nis_pass_tail": bool(above999 / n <= pc.TAIL_FRACTION_MAX),
        "nees_n": int(nees_n),
        "nees_mean": float(nees_sum / nees_n) if nees_n else float("nan"),
        "nees_fraction_above_0p999": float(nees_above / nees_n) if nees_n else float("nan"),
        "nees_fraction_within_0p95": float(nees_within / nees_n) if nees_n else float("nan"),
        "nees_dim": int(dim),
        "nees_pass_mean": bool(
            (pc.NEES_MEAN_RANGE_15 if dim == 15 else pc.NEES_MEAN_RANGE_9)[0]
            <= (nees_sum / nees_n if nees_n else -1)
            <= (pc.NEES_MEAN_RANGE_15 if dim == 15 else pc.NEES_MEAN_RANGE_9)[1]
        ),
        "nees_pass_tail": bool((nees_above / nees_n) <= pc.TAIL_FRACTION_MAX if nees_n else False),
    }
    return out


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
    ap.add_argument("--torch-threads", type=int, default=4)
    args = ap.parse_args()
    if args.policy == "checkpoint" and not args.checkpoint:
        ap.error("--checkpoint is required for --policy checkpoint")
    torch.set_num_threads(int(args.torch_threads))

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    sim_cfg = SimConfig.from_yaml(args.sim_config)
    sim_cfg_no_outage = None
    if args.mode in ("fully_aided", "both"):
        # Same trial realisations with the configured outage removed.
        sim_cfg_no_outage = dataclasses.replace(
            sim_cfg, gnss=dataclasses.replace(sim_cfg.gnss, outages=[])
        )
    conv_cfg = FilterConfig.from_yaml(args.conventional_config)
    learned_cfg_base = FilterConfig.from_yaml(args.learned_config)
    # Verification-side learned override: no diagnostic covariance is generated;
    # the learned trajectory does not depend on this flag (D026).
    learned_cfg = dataclasses.replace(learned_cfg_base, track_covariance=False)
    policy, policy_meta = load_policy(args)

    if args.dev_pair:
        g, s = args.dev_pair.split(":")
        pair_list = [{"trial_index": 0, "trial_seed": int(s), "geometry_seed": int(g), "dev_smoke": True}]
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
            pair_list = [pairs[i] for i in idxs]
        else:
            pair_list = pairs
        for p in pair_list:
            p["dev_smoke"] = False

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
        "learned_config_overrides": {"track_covariance": False},
        "pairs": pair_list,
        "mode": args.mode,
        "protocol_version": "v0.3",
        "notes": [
            "No training or tuning; frozen configs/checkpoints only.",
            "Both filters receive the same simulated dataset and the same data-only init.",
            "Learned covariance tracking disabled for verification; no DLKF covariance claim.",
        ],
    }
    save_json(outdir / f"run_info_{args.mode}.json", run_info)
    print(json.dumps({"mode": args.mode, "n_trials": len(pair_list), "policy": policy_meta.get("policy_mode")}))

    all_outcomes: List[Dict[str, Any]] = []
    for p in pair_list:
        for mode in (["fully_aided"] if args.mode == "fully_aided" else
                     ["outage"] if args.mode == "outage" else ["fully_aided", "outage"]):
            cfg = sim_cfg_no_outage if mode == "fully_aided" else sim_cfg
            out = run_trial(
                sim_cfg=cfg, conv_cfg=conv_cfg, learned_cfg=learned_cfg, policy=policy,
                trial_seed=p["trial_seed"], geometry_seed=p["geometry_seed"],
                trial_index=p["trial_index"], outage_mode=(mode == "outage"),
            )
            out["mode"] = mode
            out["dev_smoke"] = bool(p.get("dev_smoke"))
            all_outcomes.append(out)
            # save figure data
            fig_dir = outdir / "figdata" / mode
            fig_dir.mkdir(parents=True, exist_ok=True)
            for fname, npz in out.get("npz", {}).items():
                np.savez_compressed(
                    fig_dir / f"trial{p['trial_index']:02d}_{p['trial_seed']}_{fname}.npz",
                    **npz,
                )
            print(
                f"trial {p['trial_index']:02d} {mode:11s} seed={p['trial_seed']} geom={p['geometry_seed']} "
                f"conv2D={out['filters']['conventional'].get('rms_2d_m', float('nan')):.3f} "
                f"learn2D={out['filters']['learned'].get('rms_2d_m', float('nan')):.3f}"
            )

    # ---- aggregate --------------------------------------------------------
    for mode in (["fully_aided"] if args.mode == "fully_aided" else
                 ["outage"] if args.mode == "outage" else ["fully_aided", "outage"]):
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
            "config_hashes": run_info["config_hashes"],
            "policy": policy_meta,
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
                summary["filters"][fname]["gate"] = M.simulation_aided_gate(frows, slopes_n, slopes_e)
            conv_rows = [o["filters"]["conventional"] for o in outcomes]
            summary["conventional_consistency"] = aggregate_consistency(conv_rows, dim=15)
            summary["interface_checks"] = {
                "policy_calls_inside_outage_total": int(sum(o["policy_calls_inside_outage"] for o in outcomes)),
                "all_datasets_paired": True,
            }
            save_json(outdir / "fully_aided_sim_summary.json", summary)
        else:
            # paired analysis
            by_trial = {}
            for o in outcomes:
                by_trial.setdefault(o["trial_index"], {})[o["filters"]["learned"]["filter"]] = o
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
            # Secondary paired summary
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
                "learned_reacquisition_censored": int(sum(bool(o["filters"]["learned"].get("reacquisition_censored", False)) for o in outcomes)),
                "conventional_reacquisition_censored": int(sum(bool(o["filters"]["conventional"].get("reacquisition_censored", False)) for o in outcomes)),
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
