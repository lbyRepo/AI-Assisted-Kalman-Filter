#!/usr/bin/env python3
"""Windowed conventional-MBKF NIS/NEES diagnostics from the per-trial verification figdata.

Reads the conventional-filter figdata NPZ files written by
``verification/scripts/run_sim_verification.py`` and reports NIS (6-D) and
NEES (15-D) statistics per trial and aggregated, for several pre-declared
windows (60-120 s, 120-180 s, 180-300 s, 60-180 s, 120-300 s and the original
pre-registered 60-300 s window).  Only the conventional MBKF has a covariance;
this script refuses any learned-filter file.

The original pre-registered bands (NIS mean 4.5-7.5, NIS chi2_6(0.999) tail
<= 0.5%, 15-D NEES mean 11.25-18.75, NEES chi2_15(0.999) tail <= 0.5%) are
included for reference.  D038 failed/closed and D032 is final; under the active v0.6
diagnostic-gate rule (Gate C accepted D049; D039 equivalence active) conventional NIS/NEES are
mandatory conventional-only diagnostics, not admissibility gates, while the original v0.5
stronger-gate result/failure is reported alongside.  No baseline covariance-consistency claim is
made; the diagnostics are reported, not tuned.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import chi2

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verification" / "scripts"))
import protocol_constants as pc  # noqa: E402

WINDOWS: List[Tuple[str, float, float]] = [
    ("aided_60_120", 60.0, 120.0),
    ("outage_120_180", 120.0, 180.0),
    ("post_180_300", 180.0, 300.0),
    ("aided_60_180", 60.0, 180.0),
    ("aided_120_300", 120.0, 300.0),
    ("full_60_300", 60.0, 300.0),
]
NIS_BAND = pc.NIS_MEAN_RANGE
NEES_BAND = pc.NEES_MEAN_RANGE_15


def window_stats(
    nis: np.ndarray, nis_used: np.ndarray, t_nis: np.ndarray,
    nees: np.ndarray, t_nees: np.ndarray, start: float, end: float,
) -> Dict[str, Any]:
    m_nis = (
        np.asarray(nis_used, dtype=bool)
        & np.isfinite(np.asarray(nis, dtype=float))
        & (np.asarray(t_nis) >= start) & (np.asarray(t_nis) < end)
    )
    v = np.asarray(nis, dtype=float)[m_nis]
    out: Dict[str, Any] = {
        "window": [float(start), float(end)],
        "nis_n": int(v.size),
    }
    if v.size:
        out.update({
            "nis_mean": float(v.mean()),
            "nis_median": float(np.median(v)),
            "nis_fraction_above_0p95": float((v > chi2.ppf(0.95, 6)).mean()),
            "nis_fraction_above_0p999": float((v > chi2.ppf(0.999, 6)).mean()),
        })
    m_nees = (
        np.isfinite(np.asarray(nees, dtype=float))
        & (np.asarray(t_nees) >= start) & (np.asarray(t_nees) < end)
    )
    nv = np.asarray(nees, dtype=float)[m_nees]
    out["nees_n"] = int(nv.size)
    if nv.size:
        lo, hi = chi2.ppf(0.025, 15), chi2.ppf(0.975, 15)
        out.update({
            "nees_mean": float(nv.mean()),
            "nees_median": float(np.median(nv)),
            "nees_fraction_above_0p999": float((nv > chi2.ppf(0.999, 15)).mean()),
            "nees_fraction_within_0p95": float(((nv >= lo) & (nv <= hi)).mean()),
        })
    return out


def aggregate_stats(rows: List[Dict[str, Any]], nis_key: str = "nis") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    n = sum(r.get(f"{nis_key}_n", 0) for r in rows)
    out["nis_n"] = int(n)
    if n:
        out["nis_mean"] = float(sum(r.get("nis_mean", 0.0) * r["nis_n"] for r in rows if r.get("nis_n")) / n)
        out["nis_fraction_above_0p95"] = float(
            sum(r.get("nis_fraction_above_0p95", 0.0) * r["nis_n"] for r in rows if r.get("nis_n")) / n
        )
        out["nis_fraction_above_0p999"] = float(
            sum(r.get("nis_fraction_above_0p999", 0.0) * r["nis_n"] for r in rows if r.get("nis_n")) / n
        )
        out["nis_in_pre_registered_band"] = bool(NIS_BAND[0] <= out["nis_mean"] <= NIS_BAND[1])
    n2 = sum(r.get("nees_n", 0) for r in rows)
    out["nees_n"] = int(n2)
    if n2:
        out["nees_mean"] = float(sum(r.get("nees_mean", 0.0) * r["nees_n"] for r in rows if r.get("nees_n")) / n2)
        out["nees_fraction_above_0p999"] = float(
            sum(r.get("nees_fraction_above_0p999", 0.0) * r["nees_n"] for r in rows if r.get("nees_n")) / n2
        )
        out["nees_fraction_within_0p95"] = float(
            sum(r.get("nees_fraction_within_0p95", 0.0) * r["nees_n"] for r in rows if r.get("nees_n")) / n2
        )
        out["nees_in_pre_registered_band"] = bool(
            NEES_BAND[0] <= out["nees_mean"] <= NEES_BAND[1]
        )
    return out


def process_dir(fig_dir: pathlib.Path) -> Dict[str, Any]:
    files = sorted(fig_dir.glob("trial*_conventional.npz"))
    if not files:
        raise FileNotFoundError(f"no conventional figdata in {fig_dir}")
    per_trial: List[Dict[str, Any]] = []
    aggregated: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _, _ in WINDOWS}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            if "nis" not in z.files or "nees" not in z.files or "t_imu_full" not in z.files:
                raise KeyError(f"{f} lacks nis/nees/t_imu_full (rerun with the current runner)")
            nis = z["nis"]
            used = z["nis_used"]
            t_gnss = z["t_gnss"]
            nees = z["nees"]
            t_imu = z["t_imu_full"]
        trial = f.name.split("_")[0]
        for name, a, b in WINDOWS:
            s = window_stats(nis, used, t_gnss, nees, t_imu, a, b)
            s["window_name"] = name
            s["trial_file"] = f.name
            per_trial.append(s)
            aggregated[name].append(s)
    aggregate = {name: aggregate_stats(rows) for name, rows in aggregated.items()}
    return {"n_trials": len(files), "windows": {k: [a, b] for k, a, b in WINDOWS},
            "pre_registered_bands": {"nis_mean": list(NIS_BAND), "nees15_mean": list(NEES_BAND),
                                     "tail_max": pc.TAIL_FRACTION_MAX},
            "aggregate": aggregate, "per_trial": per_trial}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mc-dir", default=str(ROOT / "artifacts" / "verification" / "mc"))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    mc = pathlib.Path(args.mc_dir)
    outdir = pathlib.Path(args.out_dir) if args.out_dir else mc
    all_out = {}
    for mode in ("fully_aided", "outage"):
        fig_dir = mc / "figdata" / mode
        if not fig_dir.exists() or not any(fig_dir.glob("trial*_conventional.npz")):
            continue
        res = process_dir(fig_dir)
        res["mode"] = mode
        res["note"] = (
            "Conventional-MBKF diagnostics only; no learned covariance; original pre-registered "
            "bands shown for reference; D038 failed/closed, D032 final; active v0.6 diagnostic-gate "
            "rule (Gate C accepted D049; D039 equivalence active); original v0.5 stronger-gate failure "
            "reported; no baseline covariance-consistency claim; no tuning."
        )
        all_out[mode] = res
        (outdir / f"consistency_windows_{mode}.json").write_text(
            json.dumps(res, indent=2) + "\n", encoding="utf-8"
        )
        # flattened CSV
        if res["per_trial"]:
            keys = ["trial_file", "window_name", "window", "nis_n", "nis_mean", "nis_median",
                    "nis_fraction_above_0p95", "nis_fraction_above_0p999", "nees_n", "nees_mean",
                    "nees_median", "nees_fraction_above_0p999", "nees_fraction_within_0p95"]
            with (outdir / f"consistency_windows_{mode}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                for r in res["per_trial"]:
                    w.writerow({k: r.get(k, "") for k in keys})
        print(f"{mode}: {res['n_trials']} trials; full_60_300 = {res['aggregate'].get('full_60_300')}")
    if not all_out:
        print("no conventional figdata found")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
