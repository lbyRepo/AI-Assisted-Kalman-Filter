#!/usr/bin/env python3
"""Dev-seed conventional-MBKF consistency control for the real-pilot NEES question.

Runs the frozen D032 conventional baseline on fully-aided 300 s simulations using
validation seeds (<10 000; never verification seeds), and computes:
  * NIS (6-D),
  * full 15-D NEES (true biases known in simulation),
  * 9-D PVA marginal NEES (the real-pilot extraction).
If the 9-D marginal extraction is consistent in simulation (mean near 9), the
real-pilot NEES failure cannot be attributed to the extraction itself.  This is
a diagnostic/control only; no learned filter and no verification seeds.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import pathlib
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))

from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, run_conventional, simulate  # noqa: E402
import mc_metrics as M  # noqa: E402
import protocol_constants as pc  # noqa: E402


def file_sha256(path: pathlib.Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    outdir = ROOT / "artifacts" / "verification" / "diagnostics"
    outdir.mkdir(parents=True, exist_ok=True)
    conv_path = ROOT / "configs" / "nav_conventional.yaml"
    conv_sha = file_sha256(conv_path)
    if conv_sha != pc.CONVENTIONAL_BASELINE_SHA256:
        raise SystemExit(f"conventional config hash mismatch: {conv_sha}")
    fc = FilterConfig.from_yaml(conv_path)
    base = SimConfig.from_yaml(ROOT / "configs" / "sim_mixed.yaml")
    sim_cfg = dataclasses.replace(base, gnss=dataclasses.replace(base.gnss, outages=[]))
    pairs = [(9004, 9304), (9005, 9305)]  # validation seeds, <10 000
    out = {
        "description": "Dev-seed conventional-MBKF consistency control (diagnostic only; no learned filter, no verification seeds)",
        "created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "config": str(conv_path),
        "config_sha256": conv_sha,
        "sim_config": str(ROOT / "configs" / "sim_mixed.yaml"),
        "sim_config_sha256": file_sha256(ROOT / "configs" / "sim_mixed.yaml"),
        "pairs": [],
    }
    for geometry_seed, trial_seed in pairs:
        ds = simulate(sim_cfg, seed=trial_seed, geometry_seed=geometry_seed)
        init = align_gnss_aided(
            ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc,
            t_imu=ds.t_imu,
        )
        rc = run_conventional(
            torch.as_tensor(ds.imu_raw, dtype=torch.float64)[None], ds.dt_imu,
            torch.as_tensor(ds.gnss_pv, dtype=torch.float64)[None],
            torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None],
            torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None],
            init.state, fc, ds.reference, t_imu=torch.as_tensor(ds.t_imu),
            t_gnss=torch.as_tensor(ds.t_gnss), P_init=init.P[None],
            start_imu_index=init.imu_index, store_features=False, store_covariance=True,
        )
        start = int(init.imu_index)
        nis = rc.updates["nis"][0].cpu().numpy()
        used = rc.updates["used"][0].cpu().numpy()
        nis_stats = M.nis_stats(nis, ds.t_gnss, used, start_s=60.0)
        n15 = M.nees_from_result(
            rc, ds.truth_q_imu, ds.truth_v_ned_imu, ds.truth_p_ned_imu,
            ds.bias_a_total, ds.bias_g_total, start_imu_index=start,
        )
        n9 = M.nees_9d_from_pva(
            rc, ds.truth_q_imu, ds.truth_v_ned_imu, ds.truth_p_ned_imu,
            start_imu_index=start,
        )
        s15 = M.nees_stats_dim(n15["nees"].cpu().numpy(), rc.t_imu.cpu().numpy(), 15, start_s=60.0)
        s9 = M.nees_stats_dim(n9["nees"].cpu().numpy(), rc.t_imu.cpu().numpy(), 9, start_s=60.0)
        out["pairs"].append(
            {
                "geometry_seed": geometry_seed,
                "trial_seed": trial_seed,
                "nis": nis_stats,
                "nees_15d": s15,
                "nees_9d_pva_marginal": s9,
                "start_imu_index": start,
            }
        )
        print(
            f"geom={geometry_seed} seed={trial_seed} NIS mean={nis_stats.get('mean'):.2f} "
            f"NEES15 mean={s15.get('mean'):.2f} NEES9 mean={s9.get('mean'):.2f}"
        )
    (outdir / "dev_seed_consistency_control.json").write_text(
        json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"wrote {outdir / 'dev_seed_consistency_control.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
