#!/usr/bin/env python3
"""Task-9 nav-engineer root-cause diagnostics for Figure 2 blue/red divergence.

Stages
------
  frozen    Reconstruct the Figure 2 MBKF model-claimed 1σ (blue) and empirical
            1σ (red) from the frozen 50-pair Gate V figdata; recompute
            definitional/aggregation, axis, time-window, geometry and run-level
            decomposition.  READ-ONLY on frozen artifacts; no seed/filter rerun.
  dev       Dev/validation-seed-only outage (300 s, outage [120,180)) D032
            diagnostic with full 15×15 covariance, group NEES and simulator
            D029/GM/on-off/white component ablations.  No verification seeds,
            no tuning, no config changes.
  aggregate Assemble dev mode evidence into one JSON and diagnostic summary.

All outputs go to artifacts/logs/nav_consistency_investigation/ (nav-owned).
Frozen Gate V artifacts, final report, configs and checkpoints are untouched.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dlkf.nav import (  # noqa: E402
    FilterConfig, SimConfig, align_gnss_aided, run_conventional, simulate,
)
from dlkf.nav.frames import dcm_to_quat, quat_to_dcm, rotvec_from_quat  # noqa: E402

OUTDIR = ROOT / "artifacts" / "logs" / "nav_consistency_investigation"
MC_DIR = ROOT / "artifacts" / "verification" / "mc"
FIG_DIR = MC_DIR / "figdata" / "outage"
POST_DIR = ROOT / "artifacts" / "verification" / "post_release_comparison"
CONV_CONFIG = ROOT / "configs" / "nav_conventional.yaml"
SIM_CONFIG = ROOT / "configs" / "sim_mixed.yaml"
CONV_CONFIG_SHA = "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb"
OUTAGE = (120.0, 180.0)
T_PEAK = 179.9

# Dev/validation pairs only (all < 10 000); no verification seeds.
DEV_PAIRS = [
    (9004, 9304), (9005, 9305), (9006, 9306), (9007, 9307), (9008, 9308),
    (9601, 9701), (9602, 9702), (9603, 9703), (9604, 9704), (9605, 9705), (9606, 9706),
]
ABLATION_MODES = ["full", "white_only", "gm_only", "step_only", "constant_only",
                  "no_step", "no_constant", "no_gm"]
GROUPS = {
    "position": list(range(0, 3)),
    "velocity": list(range(3, 6)),
    "attitude": list(range(6, 9)),
    "accel_bias": list(range(9, 12)),
    "gyro_bias": list(range(12, 15)),
    "pva": list(range(0, 9)),
    "bias": list(range(9, 15)),
    "full": list(range(15)),
}
NIS_0P999 = 22.458
NEES15_0P999 = 37.697
NEES9_0P999 = 27.877


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def git_info() -> Dict[str, Any]:
    def run(args):
        try:
            o = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=10)
            return o.stdout.strip() if o.returncode == 0 else None
        except Exception:
            return None
    return {"commit": run(["git", "rev-parse", "HEAD"]),
            "status_short": (run(["git", "status", "--porcelain"]) or "").splitlines()[:40]}


def describe(vals) -> Dict[str, Any]:
    a = np.asarray([float(x) for x in vals], dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()), "max": float(a.max()),
        "p10": float(np.percentile(a, 10)), "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)), "p90": float(np.percentile(a, 90)),
    }


def _load_frozen_50() -> Dict[str, Any]:
    paired = pd.read_csv(MC_DIR / "mc_paired_trials.csv").sort_values("trial_seed")
    geom_map = {int(r.trial_seed): int(r.geometry_seed) for r in paired.itertuples()}
    files = sorted(FIG_DIR.glob("trial*_conventional.npz"))
    if len(files) != 50:
        raise RuntimeError(f"expected 50 conventional figdata files, got {len(files)}")
    seeds, conv, sig, nees, nis, nis_used = [], [], [], [], [], []
    t = tfull = tg = None
    for f in files:
        seed = int(f.name.split("_")[1])
        seeds.append(seed)
        d = np.load(f, allow_pickle=True)
        if t is None:
            t = d["t_fig"]; tfull = d["t_imu_full"]; tg = d["t_gnss"]
        assert np.array_equal(t, d["t_fig"])
        conv.append(d["dp_fig"][:, :3])
        sig.append(d["claimed_sigma_fig"][:, :9])
        nees.append(d["nees"])
        nis.append(d["nis"])
        nis_used.append(d["nis_used"])
    if seeds != list(range(20000, 20050)):
        raise RuntimeError("unexpected seed list")
    geoms = np.array([geom_map[s] for s in seeds], dtype=int)
    return {
        "seeds": np.asarray(seeds), "geoms": geoms, "t": t, "tfull": tfull, "tg": tg,
        "conv": np.stack(conv), "sig": np.stack(sig),
        "nees": np.stack(nees), "nis": np.stack(nis), "nis_used": np.stack(nis_used),
        "files": files,
    }


def _radial_curves(conv: np.ndarray, sig: np.ndarray):
    eN = conv[:, :, 0]; eE = conv[:, :, 1]
    red = np.sqrt(np.var(eN, axis=0, ddof=1) + np.var(eE, axis=0, ddof=1))
    red_ddof0 = np.sqrt(np.var(eN, axis=0, ddof=0) + np.var(eE, axis=0, ddof=0))
    rms = np.sqrt(np.mean(eN ** 2 + eE ** 2, axis=0))
    pN = sig[:, :, 0] ** 2; pE = sig[:, :, 1] ** 2
    blue = np.mean(np.sqrt(pN + pE), axis=0)
    blue_pooled = np.sqrt(np.mean(pN + pE, axis=0))
    return {
        "red": red, "red_ddof0": red_ddof0, "rms_about_zero": rms,
        "blue": blue, "blue_pooled": blue_pooled,
        "eN": eN, "eE": eE, "pN": pN, "pE": pE,
    }


def stage_frozen(outdir: Path) -> Dict[str, Any]:
    D = _load_frozen_50()
    conv = D["conv"]; sig = D["sig"]; t = D["t"]; tfull = D["tfull"]; tg = D["tg"]
    geoms = D["geoms"]; seeds = D["seeds"]
    C = _radial_curves(conv, sig)
    red, rms, blue, blue_pooled = C["red"], C["rms_about_zero"], C["blue"], C["blue_pooled"]
    imax = int(np.argmax(red)); tpk = float(t[imax])
    if abs(tpk - T_PEAK) > 1e-9:
        raise RuntimeError(f"unexpected red peak time {tpk}")
    eNpk = conv[:, imax, 0]; eEpk = conv[:, imax, 1]; eDpk = conv[:, imax, 2]
    pNpk = sig[:, imax, 0] ** 2; pEpk = sig[:, imax, 1] ** 2; pDpk = sig[:, imax, 2] ** 2
    Prad = np.sqrt(pNpk + pEpk)
    mean_err = conv[:, imax, :].mean(axis=0)
    mean2 = float(mean_err[0] ** 2 + mean_err[1] ** 2)

    # Definitional decomposition at peak (algebraic identity + consistent expectation).
    ddof_factor = 50.0 / 49.0
    jensen = float((blue_pooled[imax] ** 2) / (blue[imax] ** 2))
    centered_ddof0 = float(red[imax] ** 2 * (49.0 / 50.0))
    rho_centered = centered_ddof0 / float(blue_pooled[imax] ** 2)
    rho_about_zero = float(rms[imax] ** 2) / float(blue_pooled[imax] ** 2)
    ratio_plotted = float(red[imax] / blue[imax])
    var_ratio = float(red[imax] ** 2 / blue[imax] ** 2)
    var_ratio_to_pooled = float(red[imax] ** 2 / blue_pooled[imax] ** 2)
    jensen_var_share = float((blue_pooled[imax] ** 2 - blue[imax] ** 2) / (red[imax] ** 2 - blue[imax] ** 2))
    cov_var_share_vs_pooled = float((red[imax] ** 2 - blue_pooled[imax] ** 2) / (red[imax] ** 2 - blue[imax] ** 2))
    # Expected consistent red (ddof=1, zero-mean) = sqrt(mean P) up to finite-sample sqrt bias;
    # report both RMS expectation and a Monte-Carlo-free small concavity note.
    expected_consistent_red = float(blue_pooled[imax])

    per_axis = {}
    for j, name in enumerate(("N", "E", "D")):
        e = conv[:, imax, j]; sigv = sig[:, imax, j]; pv = sigv ** 2
        var_c1 = float(e.var(ddof=1)); var_c0 = float(e.var(ddof=0)); meanp = float(pv.mean())
        per_axis[name] = {
            "mean_error_m": float(e.mean()),
            "std_centered_ddof1_m": float(math.sqrt(var_c1)),
            "std_centered_ddof0_m": float(math.sqrt(var_c0)),
            "rms_about_zero_m": float(math.sqrt(np.mean(e ** 2))),
            "mean_claimed_sigma_m": float(sigv.mean()),
            "pooled_claimed_sigma_m": float(math.sqrt(meanp)),
            "var_ratio_centered_ddof1": var_c1 / meanp,
            "var_ratio_centered_ddof0": var_c0 / meanp,
            "var_ratio_about_zero": float(np.mean(e ** 2) / meanp),
            "sigma_ratio_centered_ddof1": float(e.std(ddof=1) / sigv.mean()),
            "fraction_abs_error_gt_claimed_sigma": float(np.mean(np.abs(e) > sigv)),
            "P_axis_variance_std_over_runs_m2": float(pv.std(ddof=1)),
        }
    h = np.sqrt(eNpk ** 2 + eEpk ** 2)
    z_ratio = h / Prad
    per_run = {
        "h_mean": float(h.mean()), "h_median": float(np.median(h)),
        "h_p10": float(np.percentile(h, 10)), "h_p25": float(np.percentile(h, 25)),
        "h_p75": float(np.percentile(h, 75)), "h_p90": float(np.percentile(h, 90)),
        "h_max": float(h.max()),
        "h_over_Prad_mean": float(z_ratio.mean()), "h_over_Prad_median": float(np.median(z_ratio)),
        "h_over_Prad_p10": float(np.percentile(z_ratio, 10)), "h_over_Prad_p25": float(np.percentile(z_ratio, 25)),
        "h_over_Prad_p75": float(np.percentile(z_ratio, 75)), "h_over_Prad_p90": float(np.percentile(z_ratio, 90)),
        "fraction_h_gt_Prad": float(np.mean(h > Prad)),
        "fraction_h_gt_2Prad": float(np.mean(h > 2 * Prad)),
        "fraction_h_gt_3Prad": float(np.mean(h > 3 * Prad)),
        "expected_2d_gaussian_fraction_h_gt_Prad": float(math.exp(-0.5)),
        "expected_2d_gaussian_fraction_h_gt_2Prad": float(math.exp(-2.0)),
        "expected_2d_gaussian_fraction_h_gt_3Prad": float(math.exp(-4.5)),
        "fraction_abs_eN_gt_sigmaN": float(np.mean(np.abs(eNpk) > sig[:, imax, 0])),
        "fraction_abs_eE_gt_sigmaE": float(np.mean(np.abs(eEpk) > sig[:, imax, 1])),
        "expected_1d_gaussian_fraction_abs_gt_1sigma": 0.31731050786291415,
        "top5_seeds_by_h": [
            {"trial_seed": int(seeds[i]), "geometry_seed": int(geoms[i]),
             "h_m": float(h[i]), "h_over_Prad": float(z_ratio[i])}
            for i in np.argsort(h)[-5:][::-1]
        ],
        "peak_error_vs_outage_nees_corr": float(np.corrcoef(
            h, D["nees"][:, (tfull >= 120) & (tfull < 180)].mean(axis=1))[0, 1]),
    }

    # Time-window decomposition.
    windows = {}
    for a, b, name in ((0.0, 60.0, "0-60"), (60.0, 120.0, "aided_60_120"),
                       (120.0, 180.0, "outage_120_180"), (180.0, 300.0, "post_180_300"),
                       (60.0, 300.0, "full_60_300")):
        m = (t >= a) & (t < b)
        if not m.any():
            continue
        rr = red[m] / blue[m]
        axis_ratios = {}
        for j, nm in enumerate(("N", "E", "D")):
            ev = conv[:, m, j]
            pv = sig[:, m, j] ** 2
            axis_ratios[nm] = float(np.mean(ev.var(axis=0, ddof=1) / pv.mean(axis=0)))
        windows[name] = {
            "samples": int(m.sum()),
            "red_mean": float(red[m].mean()), "red_max": float(red[m].max()),
            "blue_mean": float(blue[m].mean()), "blue_max": float(blue[m].max()),
            "ratio_mean": float(rr.mean()), "ratio_max": float(rr.max()),
            "ratio_max_time_s": float(t[m][int(np.argmax(rr))]),
            "centered_rho_mean": float(np.mean((conv[:, m, 0].var(axis=0, ddof=0) + conv[:, m, 1].var(axis=0, ddof=0)) /
                                               (sig[:, m, 0] ** 2 + sig[:, m, 1] ** 2).mean(axis=0))),
            "axis_var_ratios_centered_ddof1": axis_ratios,
        }
    tpoints = []
    for tt in (120.0, 125.0, 130.0, 140.0, 150.0, 160.0, 170.0, 175.0, 179.0, 179.9, 180.0):
        i = int(np.argmin(np.abs(t - tt)))
        tpoints.append({"t_s": float(t[i]), "red_m": float(red[i]), "blue_m": float(blue[i]),
                        "ratio": float(red[i] / blue[i])})

    # Geometry decomposition at peak.
    geo_map = {}
    for gg in sorted(set(geoms)):
        idx = geoms == gg
        e = conv[idx, imax, :2]; pr = np.sqrt(sig[idx, imax, 0] ** 2 + sig[idx, imax, 1] ** 2)
        mu = e.mean(axis=0)
        emp = math.sqrt(np.var(e[:, 0], ddof=1) + np.var(e[:, 1], ddof=1))
        rmsg = math.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2))
        geo_map[str(int(gg))] = {
            "n": int(idx.sum()), "mean_error_N_m": float(mu[0]), "mean_error_E_m": float(mu[1]),
            "mean_error_2d_m": float(np.linalg.norm(mu)),
            "empirical_std_ddof1_m": float(emp), "empirical_rms_m": float(rmsg),
            "model_blue_mean_m": float(pr.mean()),
            "ratio_red_blue": float(emp / pr.mean()),
            "P_rad_min_m": float(pr.min()), "P_rad_max_m": float(pr.max()),
        }
    def anova_one(arr):
        N = arr.size; k = len(set(geoms)); n = N // k
        gm = np.array([arr[geoms == gg].mean() for gg in sorted(set(geoms))])
        wv = np.array([arr[geoms == gg].var(ddof=1) for gg in sorted(set(geoms))])
        grand = arr.mean(); bss = float(n * np.sum((gm - grand) ** 2)); wss = float(np.sum((n - 1) * wv))
        tss = float(np.sum((arr - grand) ** 2))
        return {"within_ss": wss, "between_ss": bss, "total_ss": tss,
                "within_frac": wss / tss, "between_frac": bss / tss,
                "pooled_within_var": wss / (N - k), "between_var_of_means": bss / (k - 1),
                "grand_mean": float(grand)}
    anova = {name: anova_one(conv[:, imax, j]) for j, name in enumerate(("N", "E", "D"))}
    wss2 = anova["N"]["within_ss"] + anova["E"]["within_ss"]
    bss2 = anova["N"]["between_ss"] + anova["E"]["between_ss"]
    anova["radial"] = {"within_ss": wss2, "between_ss": bss2, "total_ss": wss2 + bss2,
                       "within_frac": wss2 / (wss2 + bss2), "between_frac": bss2 / (wss2 + bss2),
                       "total_var_ddof1": (wss2 + bss2) / 49.0}

    # Frozen NEES/NIS recomputation (50 Hz NEES; 1 Hz NIS).
    def nees_window(a, b, thr=NEES15_0P999):
        m = (tfull >= a) & (tfull < b)
        vals = D["nees"][:, m]
        return {"n": int(vals.size), "mean": float(vals.mean()), "median": float(np.median(vals)),
                "fraction_above_0p999": float((vals > thr).mean())}
    def nis_window(a, b):
        basis = (D["tg"] >= a) & (D["tg"] < b)
        m = basis[None, :] & (D["nis_used"] > 0) & np.isfinite(D["nis"])
        vals = D["nis"][m]
        if vals.size == 0:
            return {"n": 0, "mean": None, "median": None, "fraction_above_0p999": None}
        return {"n": int(vals.size), "mean": float(vals.mean()), "median": float(np.median(vals)),
                "fraction_above_0p999": float((vals > NIS_0P999).mean())}
    nees_nis = {
        "nees_full_60_300": nees_window(60, 300),
        "nees_outage_120_180": nees_window(120, 180),
        "nees_aided_60_120": nees_window(60, 120),
        "nees_post_180_300": nees_window(180, 300),
        "nees_full_0_300": nees_window(0, 300),
        "nis_aided_60_120": nis_window(60, 120),
        "nis_outage_120_180": nis_window(120, 180),
        "nis_post_180_300": nis_window(180, 300),
        "nis_full_60_300": nis_window(60, 300),
        "known_frozen_outage_run_consistency": {
            "nees_full_60_300": 47.427072774399036,
            "nees_outage_120_180": 65.15902973406705,
            "nis_full_60_300": 6.6119,
            "note": "Recomputed here from frozen figdata arrays; expected to match consistency_windows_outage.json.",
        },
        "fully_aided_run_context_from_frozen_gate_v": {
            "nees_full_60_300": 43.674186092683364,
            "nis_mean": 6.551338207075315,
            "note": "Separate fully-aided 50-pair run; not the Figure 2 outage-run dataset.",
        },
    }

    # Curve-file: save arrays for plot/audit.
    npz_path = outdir / "frozen_blue_red_curves.npz"
    np.savez_compressed(
        npz_path,
        t_fig=t, red=red, red_ddof0=C["red_ddof0"], rms_about_zero=rms,
        blue=blue, blue_pooled=blue_pooled,
        peak_h=h, peak_P_rad=Prad, peak_eN=eNpk, peak_eE=eEpk, peak_eD=eDpk,
        seeds=seeds, geoms=geoms,
        diagnostic=np.asarray([True]),
    )

    out = {
        "diagnostic": True, "post_release_diagnostic": True, "not_gate_v": True,
        "artifact": "nav-engineer task-9 frozen Figure 2 blue/red reconstruction and root-cause decomposition",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join([sys.executable, *sys.argv]),
        "inputs": {
            "figdata_files": 50, "seeds": "20000-20049", "geometries": "10 per 10000-10004",
            "post_release_provenance": {"path": rel(POST_DIR / "provenance.json"),
                                         "sha256": sha256(POST_DIR / "provenance.json")},
            "post_release_plot_script": {"path": rel(ROOT / "verification/scripts/plot_post_release_comparison.py"),
                                          "sha256": sha256(ROOT / "verification/scripts/plot_post_release_comparison.py")},
            "post_release_captions": {"path": rel(POST_DIR / "captions.md"),
                                       "sha256": sha256(POST_DIR / "captions.md")},
            "curves_npz": {"path": rel(npz_path), "sha256": sha256(npz_path)},
        },
        "peak": {
            "t_s": tpk, "index": imax,
            "red_empirical_ddof1_m": float(red[imax]),
            "red_ddof0_m": float(C["red_ddof0"][imax]),
            "rms_about_zero_m": float(rms[imax]),
            "blue_mean_sqrt_m": float(blue[imax]),
            "blue_pooled_sqrt_mean_P_m": float(blue_pooled[imax]),
            "ratio_red_over_blue": ratio_plotted,
            "variance_ratio_red2_over_blue2": var_ratio,
            "variance_ratio_red2_over_pooledP": var_ratio_to_pooled,
            "rho_red_red2_over_meanP": var_ratio_to_pooled,
            "mean_error_NED_m": [float(x) for x in mean_err],
            "mean_error_2d_norm_m": float(math.sqrt(mean2)),
            "finite_sample_context": {
                "n_runs": 50,
                "centered_2d_df": 98,
                "consistent_2d_gaussian_99p9_variance_upper_factor": float(chi2.ppf(0.999, 98) / 98.0),
                "consistent_2d_gaussian_99p9_sigma_upper_factor": float(math.sqrt(chi2.ppf(0.999, 98) / 98.0)),
                "observed_red2_over_meanP": var_ratio_to_pooled,
                "note": "Even the 99.9% finite-sample upper bound for a consistent 2D Gaussian (variance factor ~1.50, sigma factor ~1.22) is far below the observed ~3.17x variance factor.",
            },
            "definitional": {
                "ddof_factor_50_49": ddof_factor,
                "jensen_variance_factor": jensen,
                "rho_centered_ddof0_over_pooledP": rho_centered,
                "rho_about_zero_over_pooledP": rho_about_zero,
                "mean_offset_variance_ratio": mean2 / float(blue_pooled[imax] ** 2),
                "algebraic_identity_check": ddof_factor * rho_centered * jensen,
                "expected_consistent_red_m": expected_consistent_red,
                "consistent_expectation_note": ("For unbiased errors with covariance P_i, E[ddof=1 sample variance] = mean_i(P_i); "
                                                "the ddof=50/49 factor is the unbiased-variance convention, not an upward bias. "
                                                "Only the mean-of-sqrt vs sqrt-of-mean Jensen factor (~0.03% sigma) and finite-sample "
                                                "concavity are definitional; the plotted red is far above either consistent expectation."),
                "variance_gap_share_consistent_expectation": {
                    "covariance_share": float((red[imax] ** 2 - blue_pooled[imax] ** 2) / (red[imax] ** 2 - blue[imax] ** 2)),
                    "jensen_share": jensen_var_share,
                },
                "before_ddof_centered_share": rho_centered,
            },
            "P_rad": {"mean_m": float(Prad.mean()), "std_m": float(Prad.std(ddof=1)),
                       "cv": float(Prad.std(ddof=1) / Prad.mean()), "min_m": float(Prad.min()),
                       "max_m": float(Prad.max())},
            "per_axis": per_axis,
            "per_run_standardized": per_run,
            "per_geometry": geo_map,
            "geometry_anova": anova,
        },
        "time_windows": windows,
        "time_series_points": tpoints,
        "nees_nis": nees_nis,
        "evidence_roles": {
            "nav_engineer": "frozen reconstruction/decomposition + dev/validation full-P/NEES/component ablation",
            "verification_engineer": "independent frozen check of definitions, curves, DDof/Jensen/geometry and plotting audit; see verification/reports/blue_red_consistency_check.md",
        },
        "caveats": [
            "Frozen figdata stores only diag(P) for the first 9 PVA states at 10 Hz; full 15×15 P and bias-state attribution require dev/validation runs (see dev stage).",
            "Red is a sample variance across 50 runs with ddof=1; finite-sample uncertainty at n=50 is ~10% in sigma for Gaussian errors and does not explain a 1.78× ratio.",
            "No verification seeds, filter rerun, tuning, or frozen-artifact change was made in this frozen stage.",
        ],
    }
    outp = outdir / "frozen_fig2_decomposition.json"
    outp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", outp, "sha", sha256(outp))
    print(f"peak t={tpk} red={red[imax]:.6f} blue={blue[imax]:.6f} ratio={ratio_plotted:.6f} "
          f"rho_centered={rho_centered:.6f} jensen={jensen:.8f}")
    return out


# ---------------------------------------------------------------------------
# Dev/validation-seed diagnostic (full P, group NEES, simulator component ablations)
# ---------------------------------------------------------------------------
def set_components(cfg: SimConfig, mode: str) -> None:
    """Ablate simulator error components in memory (diagnostic only; no config writes)."""
    a, g = cfg.imu.accel, cfg.imu.gyro
    if mode == "full":
        return
    if mode == "white_only":
        for s in (a, g):
            s.bias_instability = 0.0
            s.step_bias.mode = "none"
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "no_constant":
        for s in (a, g):
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "no_step":
        for s in (a, g):
            s.step_bias.mode = "none"
        return
    if mode == "no_gm":
        for s in (a, g):
            s.bias_instability = 0.0
        return
    if mode == "gm_only":
        for s in (a, g):
            s.step_bias.mode = "none"
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "step_only":
        for s in (a, g):
            s.bias_instability = 0.0
            s.turn_on_bias = (0.0, 0.0, 0.0)
            s.random_turn_on_bias_max = 0.0
        return
    if mode == "constant_only":
        for s in (a, g):
            s.bias_instability = 0.0
            s.step_bias.mode = "none"
        return
    raise ValueError(f"unknown ablation mode {mode!r}")


def _group_nees(x: torch.Tensor, P: torch.Tensor, idx: List[int]) -> torch.Tensor:
    xs = x[:, idx]
    Ps = P[:, idx][:, :, idx]
    Ps = 0.5 * (Ps + Ps.transpose(-1, -2))
    try:
        sol = torch.linalg.solve(Ps, xs.unsqueeze(-1)).squeeze(-1)
    except RuntimeError:
        sol = torch.stack([torch.linalg.solve(Ps[i], xs[i]) for i in range(xs.shape[0])], dim=0)
    return torch.sum(xs * sol, dim=-1)


def _win_stats(vals: torch.Tensor, t: np.ndarray, a: float, b: float, thr: float) -> Dict[str, Any]:
    m = (t >= a) & (t < b)
    v = vals[..., m].detach().cpu().numpy().reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "median": None, "fraction_above_0p999": None}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "fraction_above_0p999": float((v > thr).mean())}


def _nis_window(res, ds, a: float, b: float) -> Dict[str, Any]:
    used = res.updates["used"][0].cpu().numpy().astype(bool)
    nis = res.updates["nis"][0].cpu().numpy()
    m = used & (ds.t_gnss >= a) & (ds.t_gnss < b) & np.isfinite(nis)
    v = nis[m]
    if v.size == 0:
        return {"n": 0, "mean": None, "median": None, "fraction_above_0p999": None}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "fraction_above_0p999": float((v > NIS_0P999).mean())}


def _simulate_and_init(cfg: SimConfig, fc: FilterConfig, geom: int, trial: int):
    ds = simulate(cfg, seed=int(trial), geometry_seed=int(geom))
    init = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc,
        t_imu=ds.t_imu,
    )
    return ds, init


def _stack_states(inits):
    from dlkf.nav.state import NavState
    return NavState(
        lat=torch.stack([i.state.lat for i in inits]),
        lon=torch.stack([i.state.lon for i in inits]),
        h=torch.stack([i.state.h for i in inits]),
        v=torch.stack([i.state.v for i in inits]),
        q=torch.stack([i.state.q for i in inits]),
        b_a=torch.stack([i.state.b_a for i in inits]),
        b_g=torch.stack([i.state.b_g for i in inits]),
    ), torch.stack([i.P for i in inits])


def _radial_10hz(err_10: np.ndarray, P_diag_10: np.ndarray, t10: np.ndarray, peak_idx: int) -> Dict[str, Any]:
    """err_10: (B,301,3); P_diag_10: (B,301,15) sqrt not applied? Pass P diag values."""
    eN = err_10[:, :, 0]; eE = err_10[:, :, 1]; eD = err_10[:, :, 2]
    red = np.sqrt(np.var(eN, axis=0, ddof=1) + np.var(eE, axis=0, ddof=1))
    rms = np.sqrt(np.mean(eN ** 2 + eE ** 2, axis=0))
    pN = P_diag_10[:, :, 0]; pE = P_diag_10[:, :, 1]
    blue = np.mean(np.sqrt(pN + pE), axis=0)
    blue_pooled = np.sqrt(np.mean(pN + pE, axis=0))
    out = {"peak_t_s": float(t10[peak_idx]),
           "peak_red_ddof1_m": float(red[peak_idx]),
           "peak_red_ddof0_m": float(np.sqrt(np.var(eN[:, peak_idx], ddof=0) + np.var(eE[:, peak_idx], ddof=0))),
           "peak_rms_about_zero_m": float(rms[peak_idx]),
           "peak_blue_mean_sqrt_m": float(blue[peak_idx]),
           "peak_blue_pooled_m": float(blue_pooled[peak_idx]),
           "peak_ratio": float(red[peak_idx] / blue[peak_idx]),
           "peak_variance_ratio": float(red[peak_idx] ** 2 / blue[peak_idx] ** 2),
           "peak_rho_centered": float((np.var(eN[:, peak_idx], ddof=0) + np.var(eE[:, peak_idx], ddof=0)) / np.mean(pN[:, peak_idx] + pE[:, peak_idx])),
           "peak_rho_about_zero": float(np.mean(eN[:, peak_idx] ** 2 + eE[:, peak_idx] ** 2) / np.mean(pN[:, peak_idx] + pE[:, peak_idx])),
           "peak_mean_error_NED_m": [float(x) for x in err_10[:, peak_idx, :].mean(axis=0)],
           "peak_mean_error_2d_norm_m": float(np.linalg.norm(err_10[:, peak_idx, :2].mean(axis=0))),
           "peak_P_rad_mean_m": float(np.mean(np.sqrt(pN[:, peak_idx] + pE[:, peak_idx]))),
           "peak_P_rad_std_m": float(np.std(np.sqrt(pN[:, peak_idx] + pE[:, peak_idx]), ddof=1)),
           "peak_Jensen": float(np.mean(pN[:, peak_idx] + pE[:, peak_idx]) / (np.mean(np.sqrt(pN[:, peak_idx] + pE[:, peak_idx])) ** 2)),
           "peak_text_concavity_expected_factor": float(np.sqrt(np.mean(pN[:, peak_idx] + pE[:, peak_idx])) and np.mean(np.sqrt(pN[:, peak_idx] + pE[:, peak_idx])) / np.sqrt(np.mean(pN[:, peak_idx] + pE[:, peak_idx]))),
           "peak_fraction_h_gt_Prad": float(np.mean(np.sqrt(eN[:, peak_idx] ** 2 + eE[:, peak_idx] ** 2) > np.sqrt(pN[:, peak_idx] + pE[:, peak_idx]))),
           "peak_per_axis": {},
           "windows": {}}
    for j, nm in enumerate(("N", "E", "D")):
        e = err_10[:, peak_idx, j]; pv = P_diag_10[:, peak_idx, j]
        out["peak_per_axis"][nm] = {
            "mean_error_m": float(e.mean()), "std_ddof1_m": float(e.std(ddof=1)),
            "rms_m": float(np.sqrt(np.mean(e ** 2))), "mean_claimed_sigma_m": float(np.sqrt(pv).mean()),
            "var_ratio_centered_ddof1": float(e.var(ddof=1) / pv.mean()),
            "var_ratio_about_zero": float(np.mean(e ** 2) / pv.mean()),
            "fraction_abs_gt_sigma": float(np.mean(np.abs(e) > np.sqrt(pv))),
        }
    for a, b, name in ((0.0, 60.0, "0-60"), (60.0, 120.0, "aided_60_120"),
                       (120.0, 180.0, "outage_120_180"), (180.0, 300.0, "post_180_300"),
                       (60.0, 300.0, "full_60_300")):
        m = (t10 >= a) & (t10 < b)
        if not m.any():
            continue
        out["windows"][name] = {
            "red_mean": float(red[m].mean()), "red_max": float(red[m].max()),
            "blue_mean": float(blue[m].mean()), "blue_max": float(blue[m].max()),
            "ratio_mean": float(np.mean(red[m] / blue[m])), "ratio_max": float(np.max(red[m] / blue[m])),
            "rho_centered_mean": float(np.mean((np.var(eN[:, m], axis=0, ddof=0) + np.var(eE[:, m], axis=0, ddof=0)) / np.mean(pN[:, m] + pE[:, m], axis=0))),
        }
    return out


def stage_dev_mode(mode: str, outdir: Path, force: bool = False) -> Dict[str, Any]:
    if mode not in ABLATION_MODES:
        raise ValueError(mode)
    mode_json = outdir / f"dev_outage_mode_{mode}.json"
    mode_npz = outdir / f"dev_outage_mode_{mode}.npz"
    if not force and mode_json.exists() and mode_npz.exists():
        old = json.loads(mode_json.read_text())
        print("cached", mode_json)
        return old
    if sha256(CONV_CONFIG) != CONV_CONFIG_SHA:
        raise RuntimeError("frozen D032 config hash mismatch")
    torch.set_num_threads(4)
    fc = FilterConfig.from_yaml(CONV_CONFIG)
    if fc.gate_enabled:
        raise RuntimeError("D032 gate expected disabled")
    base = SimConfig.from_yaml(SIM_CONFIG)
    base.trajectory.duration_s = 300.0
    base.trajectory.start_time_s = 0.0
    base.gnss.outages = [list(OUTAGE)]
    set_components(base, mode)
    dss, inits = [], []
    for geo, trial in DEV_PAIRS:
        assert geo < 10000 and trial < 10000
        ds, init = _simulate_and_init(base, fc, geo, trial)
        dss.append(ds); inits.append(init)
    ref = dss[0].reference
    for ds in dss[1:]:
        if ds.reference.to_dict() != ref.to_dict():
            raise RuntimeError("dev seeds have different reference frames")
        if not np.array_equal(ds.t_imu, dss[0].t_imu):
            raise RuntimeError("dev seeds have different time grids")
    B = len(dss)
    imu = torch.stack([torch.as_tensor(ds.imu_raw, dtype=torch.float64) for ds in dss])
    gnss = torch.stack([torch.as_tensor(ds.gnss_pv, dtype=torch.float64) for ds in dss])
    valid = torch.stack([torch.as_tensor(ds.gnss_valid, dtype=torch.bool) for ds in dss])
    t_imu_t = torch.as_tensor(dss[0].t_imu, dtype=torch.float64)
    t_gnss_t = torch.as_tensor(dss[0].t_gnss, dtype=torch.float64)
    state0, P0 = _stack_states(inits)
    t0 = time.time()
    with torch.no_grad():
        res = run_conventional(
            imu, dss[0].dt_imu, gnss, valid, valid, state0, fc, ref,
            t_imu=t_imu_t, t_gnss=t_gnss_t, P_init=P0, start_imu_index=0,
            store_features=False, store_covariance=True,
        )
    runtime = time.time() - t0
    T = int(res.p_ned.shape[1])
    if res.P_hist is None or tuple(res.P_hist.shape) != (B, T, 15, 15):
        raise RuntimeError(f"unexpected P_hist shape {None if res.P_hist is None else tuple(res.P_hist.shape)}")
    P = res.P_hist
    if not bool(torch.isfinite(P).all()):
        raise RuntimeError("non-finite P_hist")
    # sym and errors per seed
    err = torch.zeros((B, T, 3), dtype=torch.float64)
    dvel = torch.zeros((B, T, 3), dtype=torch.float64)
    datt = torch.zeros((B, T, 3), dtype=torch.float64)
    dba = torch.zeros((B, T, 3), dtype=torch.float64)
    dbg = torch.zeros((B, T, 3), dtype=torch.float64)
    x_all = torch.zeros((B, T, 15), dtype=torch.float64)
    for b in range(B):
        ds = dss[b]
        tp = torch.as_tensor(ds.truth_p_ned_imu, dtype=torch.float64)
        tv = torch.as_tensor(ds.truth_v_ned_imu, dtype=torch.float64)
        tq = torch.as_tensor(ds.truth_q_imu, dtype=torch.float64)
        p_hat = res.p_ned[b]; v_hat = res.v_ned[b]; q_hat = res.q_nb[b]
        dp = tp - p_hat; dv = tv - v_hat
        Rerr = quat_to_dcm(tq) @ quat_to_dcm(q_hat).transpose(-1, -2)
        dpsi = rotvec_from_quat(dcm_to_quat(Rerr))
        b_a_t = torch.as_tensor(ds.bias_a_total, dtype=torch.float64)
        b_g_t = torch.as_tensor(ds.bias_g_total, dtype=torch.float64)
        err[b] = dp; dvel[b] = dv; datt[b] = dpsi
        dba[b] = b_a_t - res.b_a[b]; dbg[b] = b_g_t - res.b_g[b]
        x_all[b] = torch.cat([dp, dv, dpsi, dba[b], dbg[b]], dim=-1)
        P[b] = 0.5 * (P[b] + P[b].transpose(-1, -2))

    # Full 50 Hz NEES and groups; save full NEES, group NEES at 10 Hz.
    t_np = res.t_imu.detach().cpu().numpy()
    idx10 = np.arange(0, T, 5)
    t10 = t_np[idx10]
    peak_idx = int(np.argmin(np.abs(t10 - T_PEAK)))
    assert abs(t10[peak_idx] - T_PEAK) < 1e-9
    group_names = list(GROUPS.keys())
    group_thr = {g: float(chi2.ppf(0.999, len(GROUPS[g]))) for g in group_names}
    nees_full = torch.zeros((B, T), dtype=torch.float64)
    group10 = np.zeros((B, len(idx10), len(group_names)), dtype=float)
    p_min_eig_10 = []
    for b in range(B):
        xb = x_all[b]; Pb = P[b]
        nees_full[b] = _group_nees(xb, Pb, GROUPS["full"])
        for k, g in enumerate(group_names):
            gv = _group_nees(xb, Pb, GROUPS[g])
            group10[b, :, k] = gv[idx10].numpy()
        pe = torch.linalg.eigvalsh(Pb[idx10]).min().item()
        p_min_eig_10.append(float(pe))
    nees_full_np = nees_full.numpy()
    nees_stats = {}
    for g in group_names:
        vals = nees_full if g == "full" else None
        if g != "full":
            # recompute full-time group series for window stats (needed, small)
            # In the interest of exactness we recompute only for 10 Hz? Use 10 Hz for group windows.
            pass
    # Group window stats computed on 10 Hz samples (50 Hz would be identical in mean up to sampling);
    # full NEES uses 50 Hz for direct comparability with frozen 50 Hz NEES.
    group_stats = {}
    for a, bnd, name in ((60.0, 120.0, "aided_60_120"), (120.0, 180.0, "outage_120_180"),
                         (180.0, 300.0, "post_180_300"), (60.0, 300.0, "full_60_300")):
        m10 = (t10 >= a) & (t10 < bnd)
        group_stats[name] = {}
        for k, g in enumerate(group_names):
            v = group10[:, m10, k]
            group_stats[name][g] = {
                "n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
                "fraction_above_0p999": float((v > group_thr[g]).mean()),
            }
    nees_full_stats = {
        "aided_60_120": _win_stats(torch.as_tensor(nees_full_np), t_np, 60.0, 120.0, NEES15_0P999),
        "outage_120_180": _win_stats(torch.as_tensor(nees_full_np), t_np, 120.0, 180.0, NEES15_0P999),
        "post_180_300": _win_stats(torch.as_tensor(nees_full_np), t_np, 180.0, 300.0, NEES15_0P999),
        "full_60_300": _win_stats(torch.as_tensor(nees_full_np), t_np, 60.0, 300.0, NEES15_0P999),
    }
    nis_stats = {
        "aided_60_120": _nis_window(res, dss[0], 60.0, 120.0),
        "outage_120_180": _nis_window(res, dss[0], 120.0, 180.0),
        "post_180_300": _nis_window(res, dss[0], 180.0, 300.0),
        "full_60_300": _nis_window(res, dss[0], 60.0, 300.0),
    }

    # 10 Hz errors / P diag / true component norms
    err10 = err[:, idx10, :].numpy()
    dvel10 = dvel[:, idx10, :].numpy()
    datt10 = datt[:, idx10, :].numpy()
    Pdiag10 = torch.diagonal(P[:, idx10], dim1=-2, dim2=-1).numpy()  # (B,301,15)
    P10 = P[:, idx10].numpy()
    radial = _radial_10hz(err10, Pdiag10, t10, peak_idx)
    # Empirical variance ratios for velocity/attitude groups at peak/outage window.
    group_emp_peak = {}
    for gname, sl in (("velocity", slice(3, 6)), ("attitude", slice(6, 9)), ("accel_bias", slice(9, 12)), ("gyro_bias", slice(12, 15))):
        if gname in ("velocity", "attitude"):
            ed = (dvel10 if gname == "velocity" else datt10)[:, peak_idx, :]
        else:
            ed = (dba[:, idx10, :].numpy() if gname == "accel_bias" else dbg[:, idx10, :].numpy())[:, peak_idx, :]
        meanp = float(np.mean(Pdiag10[:, peak_idx, sl]))
        group_emp_peak[gname] = {
            "empirical_var_sum": float(np.sum(ed.var(axis=0, ddof=1))),
            "mean_model_var_sum": float(meanp),
            "var_ratio_sum": float(np.sum(ed.var(axis=0, ddof=1)) / meanp),
            "empirical_rms_per_axis": [float(x) for x in np.sqrt(np.mean(ed ** 2, axis=0))],
            "mean_claimed_sigma": [float(x) for x in np.sqrt(Pdiag10[:, peak_idx, sl].mean(axis=0))],
        }
    # True error-component norms (body frame) at outage / peak; white recovered as raw-ideal-bias_total.
    comp_norms = {}
    for sensor, sl, bkey in (("accel", slice(0, 3), "bias_a"), ("gyro", slice(3, 6), "bias_g")):
        vals = {}
        for cname in ("total", "const", "gm", "step", "white"):
            per_seed = []
            for b, ds in enumerate(dss):
                if cname == "total":
                    arr = getattr(ds, f"{bkey}_total")[idx10]
                elif cname == "white":
                    raw = ds.imu_raw[idx10, sl]
                    ideal = ds.imu_ideal[idx10, sl]
                    bias = getattr(ds, f"{bkey}_total")[idx10]
                    arr = raw - ideal - bias
                else:
                    arr = getattr(ds, f"{bkey}_{cname}")[idx10]
                m = (t10 >= 120.0) & (t10 < 180.0)
                per_seed.append(float(np.sqrt(np.mean(np.sum(arr[m] ** 2, axis=-1)))) if m.any() else 0.0)
            vals[cname] = {"outage_norm_rms_mean": float(np.mean(per_seed)), "per_seed": per_seed}
        comp_norms[sensor] = vals

    per_seed = []
    for b, (geo, trial) in enumerate(DEV_PAIRS):
        h = float(np.sqrt(err10[b, peak_idx, 0] ** 2 + err10[b, peak_idx, 1] ** 2))
        pr = float(np.sqrt(Pdiag10[b, peak_idx, 0] + Pdiag10[b, peak_idx, 1]))
        per_seed.append({
            "geometry_seed": int(geo), "trial_seed": int(trial),
            "peak_h_m": h, "peak_Prad_m": pr, "peak_h_over_Prad": h / pr,
            "peak_eN_m": float(err10[b, peak_idx, 0]), "peak_eE_m": float(err10[b, peak_idx, 1]),
            "peak_eD_m": float(err10[b, peak_idx, 2]),
            "outage_nees15_mean": float(nees_full_np[b, (t_np >= 120) & (t_np < 180)].mean()),
        })
    # Identity/data checks.
    asym = float(np.max(np.abs(P.numpy() - P.numpy().transpose(0, 1, 3, 2))))
    checks = {
        "P_hist_shape_ok": True,
        "P_finite": True,
        "P_max_asymmetry": asym,
        "P_min_eigenvalue_10hz": float(min(p_min_eig_10)),
        "P_positive_definite": bool(min(p_min_eig_10) > 0.0),
        "n_imu": int(T), "n_p_hist": int(P.shape[1]),
        "n_p_hist_matches_n_imu": int(P.shape[1]) == T,
        "sigma_extraction_10hz_shape": list(Pdiag10.shape),
        "seeds_all_dev_lt10000": all(g < 10000 and t < 10000 for g, t in DEV_PAIRS),
        "no_verification_seeds": True,
        "no_nan_pva_errors": bool(np.isfinite(err10).all()),
    }
    # Save arrays (10 Hz + full NEES at 50 Hz).
    np.savez_compressed(
        mode_npz,
        t10=t10, t_np=t_np, err10=err10, dvel10=dvel10, datt10=datt10,
        P10=P10, Pdiag10=Pdiag10, nees_full=nees_full_np, group10=group10,
        group_names=np.asarray(group_names), seeds_trial=np.asarray([t for _, t in DEV_PAIRS], dtype=int),
        seeds_geometry=np.asarray([g for g, _ in DEV_PAIRS], dtype=int),
        diagnostic=np.asarray([True]), mode=np.asarray([mode]),
    )
    out = {
        "diagnostic": True, "post_release_diagnostic": True, "not_gate_v": True,
        "artifact": f"nav-engineer task-9 dev/validation outage ablation mode={mode}",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join([sys.executable, *sys.argv]),
        "mode": mode,
        "seeds": [{"geometry_seed": g, "trial_seed": t} for g, t in DEV_PAIRS],
        "protocol": {"duration_s": 300.0, "outage_s": list(OUTAGE), "n_seeds": len(DEV_PAIRS)},
        "config_sha256": CONV_CONFIG_SHA,
        "sim_config_sha256": sha256(SIM_CONFIG),
        "runtime_s": float(runtime),
        "implementation_checks": checks,
        "radial_10hz": radial,
        "group_empirical_peak": group_emp_peak,
        "nees_full_50hz": nees_full_stats,
        "nees_group_10hz": group_stats,
        "nis": nis_stats,
        "true_component_norms": comp_norms,
        "per_seed": per_seed,
        "npz": {"path": rel(mode_npz), "sha256": sha256(mode_npz)},
        "labels": {"diagnostic": "DIAGNOSTIC — dev/validation seeds only; NOT Gate V; no tuning"},
        "notes": [
            "Frozen D032 conventional config (gate disabled) and frozen simulator config used; only simulator error components ablated in memory.",
            "P is the filter's own 15x15 covariance from run_conventional; P_hist is full 50 Hz before 10 Hz subsampling. Full 15-D NEES uses 50 Hz P and x=[dp,dv,dpsi,db,dbg]; group NEES window stats use 10 Hz group series for compactness.",
            "White = imu_raw - imu_ideal - bias_total (after bias-total definition); true bias total = const+GM+step.",
        ],
    }
    mode_json.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"[mode={mode}] runtime={runtime:.1f}s peak_red={radial['peak_red_ddof1_m']:.3f} "
          f"peak_blue={radial['peak_blue_mean_sqrt_m']:.3f} ratio={radial['peak_ratio']:.3f} "
          f"NEES_out={nees_full_stats['outage_120_180']['mean']:.3f} -> {mode_json}")
    return out


def stage_aggregate(outdir: Path) -> Dict[str, Any]:
    modes = {}
    for m in ABLATION_MODES:
        p = outdir / f"dev_outage_mode_{m}.json"
        if p.exists():
            modes[m] = json.loads(p.read_text())
    if not modes:
        raise RuntimeError("no dev mode evidence found")
    rows = {}
    for m, d in modes.items():
        r = d["radial_10hz"]; ne = d["nees_full_50hz"]; ng = d["nees_group_10hz"]
        rows[m] = {
            "peak_red_m": r["peak_red_ddof1_m"],
            "peak_rms_about_zero_m": r["peak_rms_about_zero_m"],
            "peak_blue_m": r["peak_blue_mean_sqrt_m"],
            "peak_ratio": r["peak_ratio"],
            "peak_rho_centered": r["peak_rho_centered"],
            "peak_rho_about_zero": r["peak_rho_about_zero"],
            "peak_mean_error_2d_m": r["peak_mean_error_2d_norm_m"],
            "outage_red_mean": r["windows"]["outage_120_180"]["red_mean"],
            "outage_blue_mean": r["windows"]["outage_120_180"]["blue_mean"],
            "outage_ratio_mean": r["windows"]["outage_120_180"]["ratio_mean"],
            "outage_ratio_max": r["windows"]["outage_120_180"]["ratio_max"],
            "aided_ratio_mean": r["windows"]["aided_60_120"]["ratio_mean"],
            "post_ratio_mean": r["windows"]["post_180_300"]["ratio_mean"],
            "nees15_outage_mean": ne["outage_120_180"]["mean"],
            "nees15_outage_tail": ne["outage_120_180"]["fraction_above_0p999"],
            "nees15_full60_300_mean": ne["full_60_300"]["mean"],
            "nees15_aided_mean": ne["aided_60_120"]["mean"],
            "nees15_post_mean": ne["post_180_300"]["mean"],
            "nis_aided_mean": d["nis"]["aided_60_120"]["mean"],
            "nis_post_mean": d["nis"]["post_180_300"]["mean"],
            "nis_full_mean": d["nis"]["full_60_300"]["mean"],
            "nis_full_tail": d["nis"]["full_60_300"]["fraction_above_0p999"],
            "group_nees_outage": {g: ng["outage_120_180"][g]["mean"] for g in ng["outage_120_180"]},
            "group_nees_outage_tail": {g: ng["outage_120_180"][g]["fraction_above_0p999"] for g in ng["outage_120_180"]},
            "group_nees_aided": {g: ng["aided_60_120"][g]["mean"] for g in ng["aided_60_120"]},
            "true_component_rms_outage": {
                sens: {c: d["true_component_norms"][sens][c]["outage_norm_rms_mean"] for c in d["true_component_norms"][sens]}
                for sens in d["true_component_norms"]
            },
        }
    # Full vs ablation variance reductions at peak (descriptive; nonlinear modes).
    reductions = {}
    if "full" in rows:
        f2 = rows["full"]["peak_red_m"] ** 2
        for m in ("no_step", "no_constant", "no_gm", "white_only", "gm_only", "step_only", "constant_only"):
            if m in rows:
                reductions[m] = {
                    "peak_variance_fraction_removed_vs_full": float(1.0 - (rows[m]["peak_red_m"] ** 2) / f2) if f2 > 0 else None,
                    "peak_ratio_change_vs_full": float(rows[m]["peak_ratio"] - rows["full"]["peak_ratio"]),
                    "nees15_outage_change_vs_full": float(rows[m]["nees15_outage_mean"] - rows["full"]["nees15_outage_mean"]),
                }
    p_blue_vals = [rows[m]["peak_blue_m"] for m in rows]
    p_blue_invariance = {"mean": float(np.mean(p_blue_vals)), "std": float(np.std(p_blue_vals, ddof=1)),
                         "min": float(np.min(p_blue_vals)), "max": float(np.max(p_blue_vals))}
    attrib = {}
    if "full" in rows and "white_only" in rows:
        f2 = rows["full"]["peak_red_m"] ** 2; w2 = rows["white_only"]["peak_red_m"] ** 2
        for m in ("step_only", "no_step", "constant_only", "no_constant", "gm_only", "no_gm", "white_only"):
            if m in rows:
                r2 = rows[m]["peak_red_m"] ** 2
                attrib[m] = {
                    "peak_variance_fraction_removed_vs_full": float(1.0 - r2 / f2) if f2 > 0 else None,
                    "peak_excess_over_white_fraction": float((r2 - w2) / (f2 - w2)) if (f2 - w2) > 0 else None,
                }
    dev_vs_frozen = None
    fp = outdir / "frozen_fig2_decomposition.json"
    if fp.exists() and "full" in rows:
        fr = json.loads(fp.read_text())
        dev_vs_frozen = {
            "frozen_50_run_peak_red_m": fr["peak"]["red_empirical_ddof1_m"],
            "dev_11_run_peak_red_m": rows["full"]["peak_red_m"],
            "frozen_peak_blue_m": fr["peak"]["blue_mean_sqrt_m"],
            "dev_peak_blue_m": rows["full"]["peak_blue_m"],
            "blue_dev_vs_frozen_relative": float(rows["full"]["peak_blue_m"] / fr["peak"]["blue_mean_sqrt_m"] - 1.0),
            "frozen_peak_ratio": fr["peak"]["ratio_red_over_blue"],
            "dev_peak_ratio": rows["full"]["peak_ratio"],
            "frozen_outage_nees15": fr["nees_nis"]["nees_outage_120_180"]["mean"],
            "dev_outage_nees15": rows["full"]["nees15_outage_mean"],
            "note": "Dev n=11 uses 11 distinct dev/validation geometries/trials; it is an attribution diagnostic, not a replacement for the frozen 50-run Figure 2. Blue matches frozen closely; red/NEES differ due to ensemble composition.",
        }
    expected_dfs = {"position": 3, "velocity": 3, "attitude": 3, "accel_bias": 3, "gyro_bias": 3, "bias": 6, "pva": 9, "full": 15}
    group_ratios = {}
    if "full" in rows:
        group_ratios["outage"] = {g: {"expected_df": d, "mean_nees": rows["full"]["group_nees_outage"][g],
                                       "ratio_to_expected": rows["full"]["group_nees_outage"][g] / d}
                                   for g, d in expected_dfs.items()}
        group_ratios["aided_60_120"] = {g: {"expected_df": d, "mean_nees": rows["full"]["group_nees_aided"][g],
                                             "ratio_to_expected": rows["full"]["group_nees_aided"][g] / d}
                                         for g, d in expected_dfs.items()}
    out = {
        "diagnostic": True, "post_release_diagnostic": True, "not_gate_v": True,
        "artifact": "nav-engineer task-9 dev/validation outage full-P/group-NEES/component-ablation aggregate",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": [{"geometry_seed": g, "trial_seed": t} for g, t in DEV_PAIRS],
        "modes_present": sorted(modes.keys()),
        "rows": rows,
        "variance_reductions_vs_full": reductions,
        "component_attribution": attrib,
        "P_blue_invariance_across_modes": p_blue_invariance,
        "dev_vs_frozen_figure2": dev_vs_frozen,
        "group_nees_ratios_full_mode": group_ratios,
        "expected_df": expected_dfs,
        "full_identity_checks": modes.get("full", {}).get("implementation_checks"),
        "notes": [
            "All dev/validation seeds (<10000) only: 9004-9008/9304-9308 and 9601-9606/9701-9706; no verification seeds.",
            "D032 config and fast/white QRs frozen; no tuning and no config changes. Component ablations act only on the simulator in memory.",
            "n=11 ensemble is descriptive and not a replacement for the 50-run frozen Figure 2; it is used to attribute the outage P-vs-error gap to modeled/unmodeled IMU-error processes and state groups.",
            "Full 15-D NEES uses frozen 50 Hz P and x; group NEES window stats use 10 Hz downsample.",
        ],
    }
    outp = outdir / "dev_outage_ablation.json"
    outp.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", outp, "sha", sha256(outp))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["frozen", "dev", "aggregate", "all"], required=True)
    ap.add_argument("--modes", nargs="+", default=ABLATION_MODES)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--outdir", default=str(OUTDIR))
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("frozen", "all"):
        stage_frozen(outdir)
    if args.stage in ("dev", "all"):
        for mode in args.modes:
            stage_dev_mode(mode, outdir, force=args.force)
    if args.stage in ("aggregate", "all"):
        stage_aggregate(outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
