#!/usr/bin/env python3
"""Runnable navigation smoke CLI.

Simulates one sequence, initializes both filters from data only
(align_gnss_aided), runs the conventional 15-state filter and the learned
9-state shell with a dummy policy (interface demo only; NOT a trained model),
and prints summary metrics.  With --out it saves the dataset and a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))

import numpy as np
import torch

from dlkf.nav import (
    FilterConfig,
    SimConfig,
    align_gnss_aided,
    run_conventional,
    run_learned,
    simulate,
)


class ZeroPolicy:
    """Stateless dummy policy: zero gain and zero IMU correction, for interface smoke only."""

    def __init__(self):
        self.calls = 0
        self.batch_sizes = []

    def __call__(self, cnn_window, features30, hidden):
        self.calls += 1
        self.batch_sizes.append(int(cnn_window.shape[0]))
        b = cnn_window.shape[0]
        return (
            torch.zeros(b, 9, 6, dtype=cnn_window.dtype, device=cnn_window.device),
            torch.zeros(b, 6, dtype=cnn_window.dtype, device=cnn_window.device),
            hidden,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-config", type=Path, default=ROOT / "configs" / "sim_mixed.yaml")
    ap.add_argument("--filter-config", type=Path, default=ROOT / "configs" / "nav_conventional.yaml")
    ap.add_argument("--learned-config", type=Path, default=ROOT / "configs" / "nav_learned.yaml")
    ap.add_argument("--seed", type=int, default=9501,
                    help="trial noise seed (use training/validation <10000 for tuning/playback)")
    ap.add_argument("--geometry-seed", type=int, default=None,
                    help="trajectory geometry seed (overrides sim config if given)")
    ap.add_argument("--out", type=Path, default=None, help="optional output directory")
    args = ap.parse_args()

    sim_cfg = SimConfig.from_yaml(args.sim_config)
    fc = FilterConfig.from_yaml(args.filter_config)
    fl = FilterConfig.from_yaml(args.learned_config)
    ds = simulate(sim_cfg, seed=args.seed, geometry_seed=args.geometry_seed)
    print(f"dataset: {len(ds.t_imu)} IMU samples at {ds.imu_rate_hz:g} Hz, "
          f"{len(ds.t_gnss)} GNSS epochs at {ds.gnss_rate_hz:g} Hz, "
          f"{len(ds.t_truth)} truth samples at {ds.truth_rate_hz:g} Hz")
    print(f"outages: {ds.outage_intervals}; valid GNSS epochs: {int(ds.gnss_valid.sum())}/{ds.gnss_valid.size}")

    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    print(f"data-only init: yaw_source={init.diagnostics['yaw_source']}, "
          f"gnss_epoch={init.diagnostics['gnss_index']}, imu_index={init.imu_index}")

    imu = torch.as_tensor(ds.imu_raw, dtype=torch.float64)[None]
    gnss = torch.as_tensor(ds.gnss_pv, dtype=torch.float64)[None]
    valid = torch.as_tensor(ds.gnss_valid)[None]
    t_imu = torch.as_tensor(ds.t_imu, dtype=torch.float64)
    t_gnss = torch.as_tensor(ds.t_gnss, dtype=torch.float64)
    truth_p = torch.as_tensor(ds.truth_p_ned_imu, dtype=torch.float64)

    with torch.no_grad():
        rc = run_conventional(
            imu, ds.dt_imu, gnss, valid, None, init.state, fc, ds.reference,
            t_imu=t_imu, t_gnss=t_gnss, P_init=init.P[None],
            store_features=False, start_imu_index=init.imu_index,
        )
    t = rc.t_imu
    p = rc.p_ned[0]
    tp = truth_p[rc.start_imu_index:]
    aided = torch.ones_like(t, dtype=torch.bool)
    for a, b in ds.outage_intervals:
        aided &= ~((t >= a) & (t < b))
    pre = aided & (t >= 30.0)
    pos_err = (p - tp).norm(dim=-1)
    used = rc.updates["used"][0]
    nis = rc.updates["nis"][0][used]
    summary = {
        "dataset": {"imu_rate_hz": ds.imu_rate_hz, "gnss_rate_hz": ds.gnss_rate_hz,
                    "outages": ds.outage_intervals, "seed": args.seed,
                    "geometry_seed": ds.geometry_seed},
        "init": {"yaw_source": init.diagnostics["yaw_source"],
                 "gnss_epoch": init.gnss_index, "imu_index": init.imu_index},
        "conventional": {
            "aided_3d_rms_m": float(pos_err[pre].pow(2).mean().sqrt()),
            "used_updates": int(used.sum().item()),
            "nis_mean": float(nis.mean().item()) if nis.numel() else None,
            "outage_intervals": ds.outage_intervals,
        },
    }
    print(f"conventional: aided 3D RMS={summary['conventional']['aided_3d_rms_m']:.3f} m, "
          f"used={int(used.sum())}, NIS mean={summary['conventional']['nis_mean']}")
    for a, b in ds.outage_intervals:
        m = (t >= a) & (t < b)
        if bool(m.any()):
            out_rms = float(pos_err[m].pow(2).mean().sqrt())
            summary["conventional"].setdefault("outage_3d_rms_m", []).append(
                {"interval": [a, b], "value": out_rms}
            )
            print(f"  outage [{a},{b}) 3D RMS={out_rms:.2f} m (interface demo; not a trained-model result)")

    # Learned shell with a dummy zero policy: demonstrates the differentiable
    # runner + policy protocol. This is NOT a trained DNN.
    policy = ZeroPolicy()
    rl = run_learned(
        imu, ds.dt_imu, gnss, valid, None, policy, init.state, None, fl, ds.reference,
        t_imu=t_imu, t_gnss=t_gnss, P_init=init.P[None],
        store_features=True, start_imu_index=init.imu_index,
    )
    call_times = set(round(x, 6) for x in rl.policy_call_times)
    outage_calls = 0
    for a, b in ds.outage_intervals:
        outage_calls += sum(1 for x in call_times if a <= x < b)
    print(f"learned shell (dummy zero policy): policy calls={rl.policy_call_count}, "
          f"calls inside configured outages={outage_calls}, active updates={int(rl.updates['active'].sum())}")
    summary["learned_shell"] = {
        "note": "dummy zero gain/correction policy; interface demonstration only",
        "policy_calls": rl.policy_call_count,
        "policy_calls_inside_outages": outage_calls,
        "active_updates": int(rl.updates["active"].sum().item()),
        "cnn_window_shape": list(rl.features["cnn_windows"].shape) if rl.features else None,
        "features30_shape": list(rl.features["features30"].shape) if rl.features else None,
    }
    if outage_calls:
        raise SystemExit("policy was called during an outage: interface violation")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        checksum = ds.to_npz(args.out / "nav_smoke_dataset.npz")
        with open(args.out / "nav_smoke_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"saved {args.out / 'nav_smoke_dataset.npz'} (sha256 {checksum}) and summary")


if __name__ == "__main__":
    main()
