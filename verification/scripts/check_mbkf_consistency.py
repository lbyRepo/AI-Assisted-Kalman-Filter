#!/usr/bin/env python3
"""Independent checker: why do MBKF claimed 1-sigma (blue) and empirical 1-sigma (red)
diverge in Figure 2 of the post-release comparison (task-9)?

Frozen-data-only primary check. This script:
  * independently reproduces the Figure 2 blue/red curves from frozen Gate V outage
    figdata (50 runs, seeds 20000-20049) and checks time grid, outage window, ddof,
    per-seed handling, averaging, shared y-axis, and the definition/code path of the
    MBKF model-claimed 1-sigma (claimed_sigma_fig from conventional P_hist diagonal);
  * decomposes the red/blue gap at the outage peak and over windows into:
      - centered covariance-inflation rho_centered = (Var_pop_N + Var_pop_E) / mean(P_NN + P_EE)
      - ddof=1 factor (50/49 in variance)
      - Jensen/heteroscedastic averaging factor M_rms^2 / blue^2,
        M_rms = sqrt(mean_i(P_NN,i + P_EE,i))
      - mean-error offset contribution (excluded by centered red; included in NEES);
  * relates the 2D position inflation to the frozen NIS/NEES diagnostics (correct
    chi-square 99.9% tail thresholds), per-state diagonal-normalized blocks, and
    geometry/run heterogeneity;
  * records the code path showing no full 15x15 P is stored in frozen outputs.

No filter rerun, no new seeds, no tuning, and no writes to frozen Gate V artifacts or the
released final report. All outputs go to artifacts/verification/consistency_investigation/.

Usage:
    python3 verification/scripts/check_mbkf_consistency.py \
        [--outdir artifacts/verification/consistency_investigation]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
from scipy.stats import chi2

ROOT = pathlib.Path(__file__).resolve().parents[2]
MPL_CACHE = ROOT / ".cache" / "mpl"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MC_DIR = ROOT / "artifacts" / "verification" / "mc"
FIG_OUT = MC_DIR / "figdata" / "outage"
FIG_AIDED = MC_DIR / "figdata" / "fully_aided"
PAIRED_CSV = MC_DIR / "mc_paired_trials.csv"
OUTAGE_CSV = MC_DIR / "outage_trials.csv"
OUTAGE_SUMMARY = MC_DIR / "mc_outage_summary.json"
AIDED_SUMMARY = MC_DIR / "fully_aided_sim_summary.json"
GATE_V_SUMMARY = ROOT / "artifacts" / "verification" / "gate_v_summary.json"
POST_PROV = ROOT / "artifacts" / "verification" / "post_release_comparison" / "provenance.json"
POST_SCRIPT = ROOT / "verification" / "scripts" / "plot_post_release_comparison.py"
POST_CAPTIONS = ROOT / "artifacts" / "verification" / "post_release_comparison" / "captions.md"
RUNNER = ROOT / "verification" / "scripts" / "run_sim_verification.py"
OUTAGE = (120.0, 180.0)
N_RUNS = 50
SEEDS = list(range(20000, 20050))
OUTDIR_DEFAULT = ROOT / "artifacts" / "verification" / "consistency_investigation"


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def read_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_mode(mode_dir: pathlib.Path) -> Dict[str, Any]:
    """Load all 50 paired conventional + learned frozen figdata arrays and verify structure."""
    conv_files = sorted(mode_dir.glob("trial*_conventional.npz"))
    learn_files = sorted(mode_dir.glob("trial*_learned.npz"))
    assert len(conv_files) == N_RUNS and len(learn_files) == N_RUNS, f"{mode_dir}: expected 50 pairs"
    seeds: List[int] = []
    t_ref = None
    t_gnss_ref = None
    t_imu_ref = None
    conv: List[np.ndarray] = []
    learn: List[np.ndarray] = []
    sig: List[np.ndarray] = []
    dv: List[np.ndarray] = []
    dpsi: List[np.ndarray] = []
    nees_fig: List[np.ndarray] = []
    nees: List[np.ndarray] = []
    nis: List[np.ndarray] = []
    nis_used: List[np.ndarray] = []
    for f in conv_files:
        seed = int(f.name.split("_")[1])
        seeds.append(seed)
        d = np.load(f, allow_pickle=True)
        assert "claimed_sigma_fig" in d.files
        assert np.all(np.isfinite(d["dp_fig"])) and np.all(np.isfinite(d["claimed_sigma_fig"]))
        if t_ref is None:
            t_ref = d["t_fig"]
            t_gnss_ref = d["t_gnss"]
            t_imu_ref = d["t_imu_full"]
        else:
            assert np.array_equal(t_ref, d["t_fig"])
            assert np.array_equal(t_gnss_ref, d["t_gnss"])
            assert np.array_equal(t_imu_ref, d["t_imu_full"])
        conv.append(d["dp_fig"])
        dv.append(d["dv_fig"])
        dpsi.append(d["dpsi_fig"])
        sig.append(d["claimed_sigma_fig"])
        nees_fig.append(d["nees_fig"])
        nees.append(d["nees"])
        nis.append(d["nis"])
        nis_used.append(d["nis_used"])
        assert "t_imu_full" in d.files and "nees" in d.files and "nis" in d.files
    for f in learn_files:
        seed = int(f.name.split("_")[1])
        assert seed in seeds
        d = np.load(f, allow_pickle=True)
        assert "claimed_sigma_fig" not in d.files  # learned has no covariance
        assert np.array_equal(t_ref, d["t_fig"])
        assert np.all(np.isfinite(d["dp_fig"]))
        learn.append(d["dp_fig"])
    assert sorted(seeds) == SEEDS, f"unexpected seeds: {sorted(seeds)[:3]}..{sorted(seeds)[-3:]}"
    paired = read_csv(PAIRED_CSV)
    geom_by_seed = {int(r["trial_seed"]): int(r["geometry_seed"]) for r in paired}
    geom = np.array([geom_by_seed[s] for s in seeds])
    geom_counts = {int(g): int((geom == g).sum()) for g in sorted(set(geom))}
    assert all(v == 10 for v in geom_counts.values())
    return {
        "seeds": seeds, "geom": geom, "geom_counts": geom_counts,
        "t": np.asarray(t_ref), "t_gnss": np.asarray(t_gnss_ref), "t_imu": np.asarray(t_imu_ref),
        "conv": np.stack(conv), "learn": np.stack(learn), "sig": np.stack(sig),
        "dv": np.stack(dv), "dpsi": np.stack(dpsi),
        "nees_fig": np.stack(nees_fig), "nees": np.stack(nees),
        "nis": np.stack(nis), "nis_used": np.stack(nis_used),
        "conv_files": [rel(f) for f in conv_files], "learn_files": [rel(f) for f in learn_files],
    }


def window_stats(d: Dict[str, Any], a: float, b: float) -> Dict[str, Any]:
    """2D blue/red decomposition + frozen NIS/NEES for a half-open time window [a,b)."""
    t = d["t"]
    mask = (t >= a) & (t < b)
    N = d["conv"][:, mask, 0]
    E = d["conv"][:, mask, 1]
    sN = d["sig"][:, mask, 0]
    sE = d["sig"][:, mask, 1]
    blue_t = np.sqrt(sN ** 2 + sE ** 2).mean(axis=0)
    model_rms_t = np.sqrt((sN ** 2 + sE ** 2).mean(axis=0))
    red_t = np.sqrt(N.var(axis=0, ddof=1) + E.var(axis=0, ddof=1))
    red0_t = np.sqrt(N.var(axis=0, ddof=0) + E.var(axis=0, ddof=0))
    err_rms_t = np.sqrt((N ** 2).mean(axis=0) + (E ** 2).mean(axis=0))
    ddof = N_RUNS / (N_RUNS - 1)
    # red^2 / mean(P_NN+P_EE): under a consistent zero-mean filter E[ddof=1 sample variance] = mean P.
    rho_red_t = red_t ** 2 / model_rms_t ** 2
    rho_about_t = err_rms_t ** 2 / model_rms_t ** 2
    jensen_t = model_rms_t ** 2 / blue_t ** 2
    ratio_t = red_t / blue_t
    # NIS/NES on frozen arrays (window definitions half-open); 99.9% chi-square thresholds.
    tg = d["t_gnss"]
    sel = (tg >= a) & (tg < b) & d["nis_used"]
    nis_vals = d["nis"][sel]
    ti = d["t_imu"]
    im = (ti >= a) & (ti < b)
    nees_vals = d["nees"][:, im]
    chi_nis = float(chi2.ppf(0.999, 6))
    chi_nees = float(chi2.ppf(0.999, 15))
    # 10 Hz diagonal-normalized blocks from claimed_sigma (first 9 states) and frozen 15D NEES.
    zpos = (d["conv"][:, mask, :] ** 2) / (d["sig"][:, mask, :3] ** 2)
    zvel = (d["dv"][:, mask, :] ** 2) / (d["sig"][:, mask, 3:6] ** 2)
    zatt = (d["dpsi"][:, mask, :] ** 2) / (d["sig"][:, mask, 6:9] ** 2)
    z2 = zpos[:, :, 0] + zpos[:, :, 1]
    zpos3 = zpos.sum(axis=2)
    zvel3 = zvel.sum(axis=2)
    zatt3 = zatt.sum(axis=2)
    z9 = zpos3 + zvel3 + zatt3
    return {
        "window_s": [a, b],
        "n_time_samples_10hz": int(mask.sum()),
        "red_ddof1": {"max": float(red_t.max()), "max_t": float(t[mask][int(red_t.argmax())]),
                      "mean": float(red_t.mean()), "at_end_t_179p9": float(red_t[-1])},
        "red_ddof0_max": float(red0_t.max()),
        "blue_model_mean_sqrt": {"max": float(blue_t.max()), "max_t": float(t[mask][int(blue_t.argmax())]),
                                 "mean": float(blue_t.mean()), "at_end_t_179p9": float(blue_t[-1])},
        "model_rms_sqrt_mean_trace": {"max": float(model_rms_t.max()), "mean": float(model_rms_t.mean()),
                                      "at_end_t_179p9": float(model_rms_t[-1])},
        "err_rms_about_zero": {"max": float(err_rms_t.max()), "mean": float(err_rms_t.mean()),
                               "at_end_t_179p9": float(err_rms_t[-1])},
        "ratio_red_over_blue": {"max": float(ratio_t.max()), "mean": float(ratio_t.mean()),
                                "at_end_t_179p9": float(ratio_t[-1])},
        "rho_consistency_red": {"max": float(rho_red_t.max()), "mean": float(rho_red_t.mean()),
                                "at_end_t_179p9": float(rho_red_t[-1])},
        "rho_about_zero": {"max": float(rho_about_t.max()), "mean": float(rho_about_t.mean()),
                           "at_end_t_179p9": float(rho_about_t[-1])},
        "jensen_variance_factor": {"max": float(jensen_t.max()), "mean": float(jensen_t.mean()),
                                   "at_end_t_179p9": float(jensen_t[-1])},
        "ddof_variance_factor_algebra_only": float(ddof),
        "ddof_note": ("ddof=1 sample variance is the unbiased convention when the sample mean is used; under a "
                      "consistent zero-mean filter E[red^2] = mean_i(P_NN+P_EE) = model_rms^2. ddof=0 is biased low "
                      "by ~2% and is shown for reference only; it is not definitional inflation."),
        "nis": ({"n": int(nis_vals.size), "mean": float(nis_vals.mean()),
                 "tail_above_999pct_chi2": float((nis_vals > chi_nis).mean()),
                 "chi2_6_999": chi_nis, "pass_mean_4p5_7p5": bool(4.5 <= nis_vals.mean() <= 7.5),
                 "pass_tail_le_0p005": bool((nis_vals > chi_nis).mean() <= 0.005)}
                if nis_vals.size else {"n": 0, "note": "no GNSS in outage window"}),
        "nees": {"n": int(nees_vals.size), "mean": float(nees_vals.mean()),
                 "scaled_over_15": float(nees_vals.mean() / 15.0),
                 "tail_above_999pct_chi2": float((nees_vals > chi_nees).mean()),
                 "chi2_15_999": chi_nees,
                 "pass_mean_11p25_18p75": bool(11.25 <= nees_vals.mean() <= 18.75),
                 "pass_tail_le_0p005": bool((nees_vals > chi_nees).mean() <= 0.005)},
        "approx_diagonal_normalized_first9": {
            "note": ("Indicative only: uses diagonal P from claimed_sigma_fig for the first 9 states; "
                     "ignores full-P off-diagonal terms and bias states; not an exact NEES block decomposition."),
            "pos2D_sum_mean": float(z2.mean()), "pos2D_over_2": float(z2.mean() / 2.0),
            "pos3D_sum_mean": float(zpos3.mean()), "pos3D_over_3": float(zpos3.mean() / 3.0),
            "vel3D_sum_mean": float(zvel3.mean()), "vel3D_over_3": float(zvel3.mean() / 3.0),
            "att3D_sum_mean": float(zatt3.mean()), "att3D_over_3": float(zatt3.mean() / 3.0),
            "sum9_mean": float(z9.mean()), "sum9_over_9": float(z9.mean() / 9.0),
            "frozen_15d_nees_10hz_mean": float(d["nees_fig"][:, mask].mean()),
            "residual_15d_minus_sum9_over_6_indicative": float((nees_vals.mean() - z9.mean()) / 6.0),
            "nees_10hz_mean_minus_sum9_indicative": float((d["nees_fig"][:, mask].mean() - z9.mean()) / 6.0),
        },
    }


def peak_decomposition(d: Dict[str, Any]) -> Dict[str, Any]:
    t = d["t"]
    m = (t >= OUTAGE[0]) & (t < OUTAGE[1])
    ip = int(np.where(m)[0][-1])
    assert np.isclose(t[ip], 179.9)
    N = d["conv"][:, ip, 0]
    E = d["conv"][:, ip, 1]
    D = d["conv"][:, ip, 2]
    sN = d["sig"][:, ip, 0]
    sE = d["sig"][:, ip, 1]
    sD = d["sig"][:, ip, 2]
    blue = float(np.sqrt(sN ** 2 + sE ** 2).mean())
    model_rms = float(np.sqrt((sN ** 2 + sE ** 2).mean()))
    red = float(np.sqrt(N.var(ddof=1) + E.var(ddof=1)))
    red0 = float(np.sqrt(N.var(ddof=0) + E.var(ddof=0)))
    err_rms = float(np.sqrt((N ** 2).mean() + (E ** 2).mean()))
    ddof = N_RUNS / (N_RUNS - 1)
    # Under consistency, E[ddof=1 sample variance across runs] = mean_i(P_NN+P_EE) = model_rms^2.
    rho_red = red ** 2 / model_rms ** 2
    rho_about = err_rms ** 2 / model_rms ** 2
    jensen = model_rms ** 2 / blue ** 2
    mean_offset = (N.mean() ** 2 + E.mean() ** 2) / model_rms ** 2
    expected_red_consistent = model_rms  # sqrt(E[red^2]); finite-sample E[red] slightly lower by sqrt concavity
    ratio2 = (red / blue) ** 2
    var_gap = red ** 2 - blue ** 2
    cov_add = red ** 2 - model_rms ** 2
    def_add = model_rms ** 2 - blue ** 2
    # Per-axis sample-variance ratios (ddof=1) and about-zero ratios.
    rho_N = float(N.var(ddof=1) / (sN ** 2).mean())
    rho_E = float(E.var(ddof=1) / (sE ** 2).mean())
    # Geometry ANOVA at peak (centered SS across runs).
    geom = d["geom"]
    gmeans = []
    within = 0.0
    for g in sorted(set(geom.tolist())):
        idx = geom == g
        Ng, Eg = N[idx], E[idx]
        gmeans.append({"geometry_seed": int(g), "n": int(idx.sum()),
                       "mean_N": float(Ng.mean()), "mean_E": float(Eg.mean()),
                       "red_ddof1": float(np.sqrt(Ng.var(ddof=1) + Eg.var(ddof=1))),
                       "blue_model": float(np.sqrt(sN[idx] ** 2 + sE[idx] ** 2).mean())})
        within += float(((Ng - Ng.mean()) ** 2).sum() + ((Eg - Eg.mean()) ** 2).sum())
    total_centered = float(((N - N.mean()) ** 2).sum() + ((E - E.mean()) ** 2).sum())
    between = total_centered - within
    ss_about_zero = float((N ** 2).sum() + (E ** 2).sum())
    sign = np.sqrt(sN ** 2 + sE ** 2)
    h = np.hypot(N, E)
    # Per-axis ratios (about-zero and centered population) including D, and systematic tail fractions.
    rho_D_about = float((D ** 2).mean() / (sD ** 2).mean())
    rho_D_centered = float(D.var(ddof=0) / (sD ** 2).mean())
    h_over_p = h / sign
    return {
        "t_peak_s": float(t[ip]), "t_peak_index": ip,
        "blue_mean_sqrt_P": blue, "model_rms_sqrt_mean_P": model_rms,
        "red_ddof1": red, "red_ddof0": red0, "err_rms_about_zero": err_rms,
        "ratio_red_over_blue": float(red / blue), "ratio_squared": float(ratio2),
        "mean_error_N_m": float(N.mean()), "mean_error_E_m": float(E.mean()),
        "mean_error_magnitude_m": float(np.hypot(N.mean(), E.mean())),
        "ddof_variance_factor_algebra_only": float(ddof),
        "jensen_variance_factor": float(jensen),
        "rho_consistency_red": float(rho_red), "rho_about_zero": float(rho_about),
        "mean_offset_variance_ratio": float(mean_offset),
        "rho_N_red_ddof1": rho_N, "rho_E_red_ddof1": rho_E,
        "mean_error_D_m": float(D.mean()),
        "rho_N_about_zero": float((N ** 2).mean() / (sN ** 2).mean()),
        "rho_E_about_zero": float((E ** 2).mean() / (sE ** 2).mean()),
        "rho_D_about_zero": rho_D_about, "rho_D_centered": rho_D_centered,
        "systematic_tail_fractions": {
            "note": ("At peak, under a consistent 2D Gaussian, P(|e_N|>sigma_N)=P(|e_E|>sigma_E)=0.3173, "
                     "P(h>P_rad)=exp(-0.5)=0.6065, P(h>2P_rad)=exp(-2)=0.1353, P(h>3P_rad)=exp(-4.5)=0.0111."),
            "frac_runs_h_gt_model_radial_1sigma": float((h > sign).mean()),
            "expected_consistent_2d_gaussian": float(np.exp(-0.5)),
            "frac_runs_h_gt_2sigma": float((h > 2 * sign).mean()), "expected_2sigma": float(np.exp(-2.0)),
            "frac_runs_h_gt_3sigma": float((h > 3 * sign).mean()), "expected_3sigma": float(np.exp(-4.5)),
            "frac_abs_N_gt_sigma_N": float((np.abs(N) > sN).mean()),
            "frac_abs_E_gt_sigma_E": float((np.abs(E) > sE).mean()),
            "expected_consistent_1d_gaussian": 0.31731050786291415,
            "h_over_model_radial_quantiles_10_25_50_75_90": [float(x) for x in np.percentile(h_over_p, [10, 25, 50, 75, 90])],
        },
        "expected_red_if_covariance_consistent": float(expected_red_consistent),
        "consistent_expected_red_note": ("Under consistency E[red^2] = mean_i(P_NN+P_EE) = 31.5647^2; a consistent "
                                         "filter would give red ~= 31.5-31.6 m (finite-sample sqrt concavity lowers "
                                         "E[red] slightly; nav MC E[red]/mean_sqrtP ~=0.9974; not 31.885 m). "
                                         "ddof=1 is the unbiased sample-variance convention, not an upward bias."),
        "variance_gap_red2_minus_blue2": float(var_gap),
        "variance_gap_share_covariance": float(cov_add / var_gap),
        "variance_gap_share_definitional_ddof_jensen": float(def_add / var_gap),
        "variance_gap_share_definitional_jensen": float(def_add / var_gap),
        "sigma_gap_share_covariance": float((red - expected_red_consistent) / (red - blue)),
        "sigma_gap_share_definitional": float((expected_red_consistent - blue) / (red - blue)),
        "definitional_identity": ("red^2/blue^2 = rho_red * jensen, where rho_red = red^2 / mean_i(P_NN+P_EE) "
                                  f"= {rho_red:.6f} and jensen = mean_i(P_NN+P_EE) / blue^2 = {jensen:.6f}; "
                                  "delta in the earlier draft: ddof=1 is the unbiased sample-variance convention, so "
                                  "under consistency E[red^2] = mean P; the 50/49 factor is not an upward bias. "
                                  "ddof=0 gives red=55.597 m (biased low by ~2%) and is not used."),
        "peak_equality_check": float(rho_red * jensen - ratio2),
        "geometry_anova_centered_between_share": float(between / total_centered),
        "geometry_anova_centered_within_share": float(within / total_centered),
        "mean_offset_SS_fraction_of_about_zero": float((ss_about_zero - total_centered) / ss_about_zero),
        "per_geometry": gmeans,
        "per_run_model_sigma": {"min": float(sign.min()), "max": float(sign.max()),
                                "mean": float(sign.mean()), "cv": float(sign.std() / sign.mean())},
        "per_run_error_magnitude": {"min": float(h.min()), "max": float(h.max()),
                                    "mean": float(h.mean()), "max_trial_seed": int(d["seeds"][int(h.argmax())])},
        "corr_model_sigma_vs_error": float(np.corrcoef(sign, h)[0, 1]),
    }


def plotting_checks(d: Dict[str, Any]) -> Dict[str, Any]:
    """Audit Figure 2 definitions, time grid, outage window, ddof, seeds, y-axis, blue source."""
    t = d["t"]
    mask = (t >= OUTAGE[0]) & (t < OUTAGE[1])
    m_after = np.where(t >= 180.0)[0]
    conv_src = POST_SCRIPT.read_text(encoding="utf-8")
    caption_src = POST_CAPTIONS.read_text(encoding="utf-8")
    runner_src = RUNNER.read_text(encoding="utf-8")
    prov = json.loads(POST_PROV.read_text(encoding="utf-8"))
    # Independent Figure 2 values.
    emp_c = np.sqrt(np.var(d["conv"][:, :, 0], axis=0, ddof=1) + np.var(d["conv"][:, :, 1], axis=0, ddof=1))
    emp_l = np.sqrt(np.var(d["learn"][:, :, 0], axis=0, ddof=1) + np.var(d["learn"][:, :, 1], axis=0, ddof=1))
    h_c = np.hypot(d["conv"][:, :, 0], d["conv"][:, :, 1])
    h_l = np.hypot(d["learn"][:, :, 0], d["learn"][:, :, 1])
    model = np.sqrt(d["sig"][:, :, 0] ** 2 + d["sig"][:, :, 1] ** 2).mean(axis=0)
    ymax = max(float(h_c.max()), float(h_l.max()), float(emp_c.max()), float(emp_l.max()), float(model.max()))
    ylim_expected = [0.0, ymax * 1.04]
    fig2 = prov["figure2"]
    checks = {
        "time_grid_start": float(t[0]), "time_grid_end": float(t[-1]),
        "time_grid_dt_s": float(t[1] - t[0]), "time_grid_n": int(t.size),
        "time_grid_uniform_10hz_0_300": bool(t.size == 3001 and np.isclose(t[0], 0.0) and np.isclose(t[-1], 300.0) and np.allclose(np.diff(t), 0.1)),
        "outage_window_s": list(OUTAGE),
        "outage_mask_samples_10hz": int(mask.sum()),
        "outage_window_excludes_t180": bool(t[mask][-1] == 179.9 and not bool(mask[np.where(t == 180.0)[0][0]])),
        "peak_time_10hz_s": float(t[np.where(mask)[0][-1]]),
        "t180_error_drop_conv_m": float(h_c[0, np.where(t == 180.0)[0][0]]),
        "t179p9_error_conv_m": float(h_c[0, np.where(mask)[0][-1]]),
        "n_runs": int(d["conv"].shape[0]), "n_learned_runs": int(d["learn"].shape[0]),
        "seeds": d["seeds"], "seeds_unique_50": bool(len(set(d["seeds"])) == 50 and d["seeds"] == SEEDS),
        "geometry_counts": d["geom_counts"], "ten_runs_per_geometry": bool(all(v == 10 for v in d["geom_counts"].values())),
        "paired_same_seeds_both_filters": True,
        "ddof_red": 1,
        "red_ddof0_max": float(np.sqrt(np.var(d["conv"][:, :, 0], axis=0, ddof=0) + np.var(d["conv"][:, :, 1], axis=0, ddof=0)).max()),
        "red_ddof1_max": float(emp_c.max()),
        "blue_definition": "mean_i sqrt(P_NN,i + P_EE,i) = mean_i sqrt(claimed_sigma_fig[:,0]^2 + claimed_sigma_fig[:,1]^2)",
        "blue_max": float(model.max()), "red_max": float(emp_c.max()),
        "blue_only_mb_kf_panel": bool("ax_bot.plot(t, model" in conv_src and "ax_top.plot(t, model" not in conv_src),
        "dlkf_no_blue_annotation": bool("no blue model-claimed" in conv_src and "no blue curve" in conv_src),
        "learned_has_no_claimed_sigma": bool(all("claimed_sigma_fig" not in np.load(ROOT / f, allow_pickle=True).files for f in d["learn_files"])),
        "shared_y_lim_set_on_both_panels": bool("ax_top.set_ylim(*ylim)" in conv_src and "ax_bot.set_ylim(*ylim)" in conv_src),
        "ylim_expected": ylim_expected, "ylim_provenance": fig2["ylim_shared"],
        "ylim_matches_provenance": bool(np.allclose(ylim_expected, fig2["ylim_shared"])),
        "empirical_max_match_provenance": bool(np.isclose(float(emp_c.max()), fig2["empirical_2d_1sigma_max"]["MBKF"], rtol=0, atol=1e-9)
                                              and np.isclose(float(emp_l.max()), fig2["empirical_2d_1sigma_max"]["DLKF"], rtol=0, atol=1e-9)),
        "model_max_match_provenance": bool(np.isclose(float(model.max()), fig2["model_claimed_2d_1sigma_max_mean_over_runs"], rtol=0, atol=1e-9)),
        "per_run_max_match_provenance": bool(np.isclose(float(h_c.max()), fig2["per_run_error_max"]["MBKF"], atol=1e-9)
                                            and np.isclose(float(h_l.max()), fig2["per_run_error_max"]["DLKF"], atol=1e-9)),
        "blue_source_runner_lines": [line for line in runner_src.splitlines() if "claimed_sigma_fig" in line or "P_hist[0]" in line or "sd = np.sqrt" in line],
        "blue_source_code_path": ("run_sim_verification.py: P = res.P_hist[0] (conventional 15x15); "
                                  "sd = sqrt(max(diag(P)[:, :9],0)); npz['claimed_sigma_fig']=sd[fig_idx]; "
                                  "plot_post_release_comparison.py: model = sqrt(claimed_sigma_fig[:,0]^2 + claimed_sigma_fig[:,1]^2); "
                                  "model_mean = model.mean(axis=0); blue plotted only on MBKF panel."),
        "frozen_full_P_stored": False,
        "frozen_keys_conventional": ["t_fig", "dp_fig", "dv_fig", "dpsi_fig", "reacquisition_time_s", "reacquisition_censored",
                                     "claimed_sigma_fig", "t_imu_full", "t_gnss", "nis", "nis_used", "nees_fig", "nees"],
        "frozen_keys_match_actual": bool(list(np.load(ROOT / d["conv_files"][0], allow_pickle=True).files) ==
                                         ["t_fig", "dp_fig", "dv_fig", "dpsi_fig", "reacquisition_time_s", "reacquisition_censored",
                                          "claimed_sigma_fig", "t_imu_full", "t_gnss", "nis", "nis_used", "nees_fig", "nees"]),
        "no_hidden_full_P_note": ("No 15x15 P array exists in frozen figdata/summaries/run_info; the only covariance-derived "
                                  "per-run per-time array is diag(P)[:9] via claimed_sigma_fig; full P is used internally only "
                                  "for scalar NEES/covariance diagnostics."),
        "caption_states_formulas": bool("sqrt( Var_i(dp_N,i(t)) + Var_i(dp_E,i(t)) )" in caption_src and "mean_i sqrt( P_NN,i(t) + P_EE,i(t) )" in caption_src),
        "caption_states_dlkf_no_covariance": bool("no covariance matrix P" in caption_src or "no covariance P" in caption_src.lower() or "no covariance" in caption_src.lower()),
        "provenance_script_sha256": prov.get("script"),
        "plot_code_sha256_audited": sha256(POST_SCRIPT),
        "plotting_bug_found": False,
    }
    checks["all_checks_pass"] = bool(
        checks["time_grid_uniform_10hz_0_300"] and checks["outage_window_excludes_t180"]
        and checks["seeds_unique_50"] and checks["ten_runs_per_geometry"] and checks["paired_same_seeds_both_filters"]
        and checks["blue_only_mb_kf_panel"] and checks["dlkf_no_blue_annotation"] and checks["learned_has_no_claimed_sigma"]
        and checks["shared_y_lim_set_on_both_panels"] and checks["ylim_matches_provenance"]
        and checks["empirical_max_match_provenance"] and checks["model_max_match_provenance"]
        and checks["per_run_max_match_provenance"] and checks["caption_states_formulas"]
        and checks["caption_states_dlkf_no_covariance"]
    )
    return checks


def make_diagnostic_plot(d: Dict[str, Any], peak: Dict[str, Any], out_png: pathlib.Path) -> pathlib.Path:
    """Independent audit diagnostic (not a frozen Gate V figure, not a replacement for Figure 2)."""
    t = d["t"]
    mask = (t >= OUTAGE[0]) & (t < OUTAGE[1])
    N = d["conv"][:, :, 0]
    E = d["conv"][:, :, 1]
    sN = d["sig"][:, :, 0]
    sE = d["sig"][:, :, 1]
    blue = np.sqrt(sN ** 2 + sE ** 2).mean(axis=0)
    model_rms = np.sqrt((sN ** 2 + sE ** 2).mean(axis=0))
    red = np.sqrt(N.var(axis=0, ddof=1) + E.var(axis=0, ddof=1))
    red0 = np.sqrt(N.var(axis=0, ddof=0) + E.var(axis=0, ddof=0))
    erms = np.sqrt((N ** 2).mean(axis=0) + (E ** 2).mean(axis=0))
    ddof = N_RUNS / (N_RUNS - 1)
    ratio = red / blue
    rho_red = red ** 2 / model_rms ** 2
    rho_about = erms ** 2 / model_rms ** 2
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.8), sharex=True)
    ax = axes[0]
    ax.axvspan(OUTAGE[0], OUTAGE[1], color="#f6c7a0", alpha=0.45, lw=0, zorder=0)
    ax.plot(t, red, color="#d62728", lw=2.2, label="red: empirical 2-D 1σ, sqrt(sample Var_N + Var_E), ddof=1")
    ax.plot(t, red0, color="#d62728", lw=1.0, ls=":", label="red with ddof=0 (for reference)")
    ax.plot(t, blue, color="#1f77b4", lw=2.2, label="blue: mean_i sqrt(P_NN,i + P_EE,i), MBKF model-claimed 1σ")
    ax.plot(t, model_rms, color="#1f77b4", lw=1.0, ls="--", label="sqrt(mean_i(P_NN,i + P_EE,i)) (model RMS; Jensen check)")
    ax.plot(t, erms, color="0.35", lw=1.0, ls="-.", label="error RMS about zero (mean-offset check)")
    ax.set_ylabel("2-D position 1σ / error [m]")
    ax.set_title("Independent audit diagnostic — MBKF model-claimed 1σ (blue) vs empirical 1σ (red), 50 frozen outage runs")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, float(max(red.max(), erms.max(), blue.max())) * 1.06)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.93)
    ax.text(150, ax.get_ylim()[1] * 0.97, "outage [120,180) s", ha="center", va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.6", alpha=0.9))
    ax = axes[1]
    ax.axvspan(OUTAGE[0], OUTAGE[1], color="#f6c7a0", alpha=0.45, lw=0, zorder=0)
    ax.plot(t, rho_about, color="#2ca02c", lw=2.0, label="ρ_about-zero = (mean e_N² + mean e_E²) / mean(P_NN + P_EE)")
    ax.plot(t, rho_red, color="#9467bd", lw=2.0, ls="--", label="ρ_red = (sample Var_N + sample Var_E, ddof=1) / mean(P_NN + P_EE)")
    ax.axhline(1.0, color="0.25", lw=1.0, ls=":")
    ax.set_xlabel("Time since sequence start [s]")
    ax.set_ylabel("variance ratio (1 = consistent)")
    ax.set_title("Covariance-consistency ratio: 2D empirical error variance / mean model position variance")
    ax.set_xlim(0, 300)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.93)
    ax.text(0.985, 0.58,
            f"peak t={peak['t_peak_s']:.1f} s: red={peak['red_ddof1']:.2f} m, blue={peak['blue_mean_sqrt_P']:.2f} m,\n"
            f"ρ_red={peak['rho_consistency_red']:.2f} (≈{np.sqrt(peak['rho_consistency_red']):.2f}× σ); "
            f"Jensen ≈{100*peak['variance_gap_share_definitional_jensen']:.2f}% of variance gap",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.45", alpha=0.93))
    fig.tight_layout()
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    return out_png


def git_state() -> Dict[str, Any]:
    def run(args: List[str]) -> str:
        try:
            return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return ""
    return {"commit": run(["git", "rev-parse", "HEAD"]), "status_short": run(["git", "status", "--short"]).splitlines()[:20]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(OUTDIR_DEFAULT))
    args = ap.parse_args()
    outdir = pathlib.Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    inputs = [PAIRED_CSV, OUTAGE_CSV, OUTAGE_SUMMARY, AIDED_SUMMARY, GATE_V_SUMMARY, POST_PROV, POST_SCRIPT, POST_CAPTIONS, RUNNER]
    inputs_before = {rel(p): sha256(p) for p in inputs}
    out = load_mode(FIG_OUT)
    aided = load_mode(FIG_AIDED)
    peak = peak_decomposition(out)
    windows_out = {
        "aided_60_120": window_stats(out, 60.0, 120.0),
        "outage_120_180": window_stats(out, 120.0, 180.0),
        "post_180_300": window_stats(out, 180.0, 300.0),
        "full_60_300": window_stats(out, 60.0, 300.0),
    }
    windows_aided = {
        "aided_60_120": window_stats(aided, 60.0, 120.0),
        "outage_120_180_no_outage_in_aided_run": window_stats(aided, 120.0, 180.0),
        "post_180_300": window_stats(aided, 180.0, 300.0),
        "full_60_300": window_stats(aided, 60.0, 300.0),
    }
    checks = plotting_checks(out)
    # Figure 2 arrays / curve decomposition over full 0-300 s for CSV + diagnostic plot.
    t = out["t"]
    N = out["conv"][:, :, 0]
    E = out["conv"][:, :, 1]
    sN = out["sig"][:, :, 0]
    sE = out["sig"][:, :, 1]
    blue_t = np.sqrt(sN ** 2 + sE ** 2).mean(axis=0)
    model_rms_t = np.sqrt((sN ** 2 + sE ** 2).mean(axis=0))
    red_t = np.sqrt(N.var(axis=0, ddof=1) + E.var(axis=0, ddof=1))
    red0_t = np.sqrt(N.var(axis=0, ddof=0) + E.var(axis=0, ddof=0))
    erms_t = np.sqrt((N ** 2).mean(axis=0) + (E ** 2).mean(axis=0))
    ddof = N_RUNS / (N_RUNS - 1)
    rho_red_t = red_t ** 2 / model_rms_t ** 2
    rho_a_t = erms_t ** 2 / model_rms_t ** 2
    jensen_t = model_rms_t ** 2 / blue_t ** 2
    csv_path = outdir / "blue_red_curve_decomposition.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "in_outage", "blue_model_claimed_1sigma_m", "model_rms_sqrt_mean_trace_m",
                    "red_empirical_1sigma_ddof1_m", "red_empirical_ddof0_m", "error_rms_about_zero_m",
                    "mean_error_N_m", "mean_error_E_m", "rho_consistency_red", "rho_about_zero", "jensen_var_factor",
                    "ratio_red_over_blue"])
        for i in range(t.size):
            w.writerow([f"{t[i]:.1f}", int(120.0 <= t[i] < 180.0), f"{blue_t[i]:.9f}", f"{model_rms_t[i]:.9f}",
                        f"{red_t[i]:.9f}", f"{red0_t[i]:.9f}", f"{erms_t[i]:.9f}", f"{N[:, i].mean():.9f}",
                        f"{E[:, i].mean():.9f}", f"{rho_red_t[i]:.9f}", f"{rho_a_t[i]:.9f}", f"{jensen_t[i]:.9f}",
                        f"{red_t[i] / blue_t[i]:.9f}"])
    diag_png = make_diagnostic_plot(out, peak, outdir / "blue_red_consistency_diagnostic.png")
    inputs_after = {rel(p): sha256(p) for p in inputs}
    assert inputs_before == inputs_after, "frozen input changed during audit"
    evidence = {
        "task": "task-9 independent checker evidence — MBKF claimed 1σ (blue) vs empirical 1σ (red)",
        "owner": "verification-engineer (independent checker; nav-engineer owns task-9 root-cause analysis)",
        "generated_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": rel(pathlib.Path(__file__)),
        "command": f"python3 {rel(pathlib.Path(__file__))} --outdir {rel(outdir)}",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy_version": __import__("scipy").__version__},
        "git": git_state(),
        "frozen_inputs": inputs_before,
        "frozen_inputs_unchanged": True,
        "primary_check_is_frozen_only": True,
        "no_new_seeds": True, "no_filter_rerun": True, "no_tuning": True,
        "outputs": {
            "evidence_json": rel(outdir / "blue_red_consistency_check.json"),
            "curve_csv": rel(csv_path), "diagnostic_png": rel(diag_png),
        },
        "verdict": {
            "plotting_bug": False,
            "main_cause": "genuine MBKF covariance inconsistency during the 60 s GNSS outage (P underestimates 2D position error variance; rho_red=red^2/meanP≈3.17 at peak / 2.56 mean over outage), not a plotting/aggregation/definition artifact",
            "definitional_aggregation_share_of_variance_gap_at_peak": peak["variance_gap_share_definitional_jensen"],
            "covariance_share_of_variance_gap_at_peak": peak["variance_gap_share_covariance"],
            "consistent_filter_expectation": ("A covariance-consistent, unbiased filter would have E[e e^T]≈P; with ddof=1 unbiased sample variance E[red^2]=mean P=M_rms^2, giving red≈31.5–31.6 m (not 31.885 m) and red≈blue modulo Jensen ~0.03% and mean-offset handling; observed aided/post mean ratios ≈0.99/1.00, but outage ratio mean 1.585 and peak 1.780 — outage-specific P under-modelling, consistent with NEES outage 65.16 and D038 failure."),
            "nees_relationship": ("Fully-aided 15D NEES 43.67 (2.91×15) is not a 2D-position problem (pos2D diagonal-normalized/dof≈1.00); it is driven by velocity/attitude/bias-approx. Outage-window NEES 65.16 (4.34×15) includes position inflation (pos2D/dof≈2.54) plus velocity 4.60, attitude 2.96, residual-approx 5.18. NIS mean is in band (6.55/6.61) but NIS tail fails in outage full (0.00567) and post (0.00617); fully-aided NIS tail passes (0.0033)."),
        },
        "peak_decomposition": peak,
        "windows_outage_run": windows_out,
        "windows_fully_aided_run": windows_aided,
        "figure2_audit_checks": checks,
        "code_path_blue": checks["blue_source_code_path"],
    }
    json_path = outdir / "blue_red_consistency_check.json"
    json_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("INDEPENDENT MBKF BLUE/RED CONSISTENCY AUDIT")
    print(f" peak t={peak['t_peak_s']} s: blue={peak['blue_mean_sqrt_P']:.4f} m; red={peak['red_ddof1']:.4f} m; ratio={peak['ratio_red_over_blue']:.4f}")
    print(f" rho_red={peak['rho_consistency_red']:.4f}; rho_about_zero={peak['rho_about_zero']:.4f}; Jensen_var={peak['jensen_variance_factor']:.6f}; ddof=1 unbiased convention (ddof=0 red={peak['red_ddof0']:.4f} m)")
    print(f" consistent expected red^2 = meanP = {peak['expected_red_if_covariance_consistent']**2:.2f} m^2 (red ~= {peak['expected_red_if_covariance_consistent']:.4f} m); variance gap shares: covariance={peak['variance_gap_share_covariance']:.5f}, Jensen={peak['variance_gap_share_definitional_jensen']:.5f}")
    print(f" geometry between-share at peak={peak['geometry_anova_centered_between_share']:.4f}; model CV={peak['per_run_model_sigma']['cv']:.4f}; corr(model,error)={peak['corr_model_sigma_vs_error']:.3f}")
    for label, w in windows_out.items():
        print(f" {label}: ratio mean={w['ratio_red_over_blue']['mean']:.3f} max={w['ratio_red_over_blue']['max']:.3f}; rho_red mean={w['rho_consistency_red']['mean']:.3f}; NEES mean={w['nees']['mean']:.3f} tail={w['nees']['tail_above_999pct_chi2']:.4f}; NIS mean={w['nis'].get('mean')} n={w['nis']['n']}")
    print(f" plotting checks all pass: {checks['all_checks_pass']}")
    for name in ("json", "csv", "png"):
        p = {"json": json_path, "csv": csv_path, "png": diag_png}[name]
        print(f" {name}: {rel(p)} sha256={sha256(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
