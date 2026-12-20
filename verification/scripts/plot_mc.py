#!/usr/bin/env python3
"""Monte Carlo plots for Gate V (grey/red/blue contract; D026/D027).

Plot language adapted from Sensor Fusion with Extended Kalman Filters, Lesson 4
"Monte Carlo Validation (Grey / Red / Blue)":
  https://lbyrepo.github.io/SensorFusionDemo/#lesson-4
  https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md
  (MIT license; see docs/references.md).

Required contract:
  * light grey = every individual run's error trace (50 runs);
  * blue = empirical 1-sigma across the 50 runs;
  * red = filter-claimed 1-sigma = sqrt(diag(P)) averaged over runs, ONLY for the
    conventional MBKF;
  * the learned/DLKF filter has no covariance P in the paper's formulation, so it
    gets grey + blue only and an explicit no-covariance annotation.  This module
    raises if a red/claimed-sigma argument is supplied for the learned filter.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pathlib
import sys
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
_MPL_CACHE = pathlib.Path(__file__).resolve().parents[2] / ".cache" / "mpl"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import chi2  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verification" / "scripts"))
import protocol_constants as pc  # noqa: E402

GREY = "0.72"
BLUE = "#1f77b4"
RED = "#d62728"
ORANGE = "#e67e22"
OUTAGE_SHADE = "#f6c7a0"

LEARNED_ANNOTATION = (
    "No covariance P: the DLKF outputs only a learned 9x6 gain and 6-D IMU corrections. "
    "No claimed 1-sigma, NEES or consistency claim is made for this filter."
)
CITATION = (
    "Plot language adapted from Sensor Fusion with Extended Kalman Filters, Lesson 4 "
    "(https://lbyrepo.github.io/SensorFusionDemo/#lesson-4; "
    "source https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md, MIT)."
)


def _load_figdata(fig_dir: pathlib.Path, filter_name: str) -> Dict[str, np.ndarray]:
    files = sorted(fig_dir.glob(f"trial*_{filter_name}.npz"))
    if not files:
        raise FileNotFoundError(f"no figdata for {filter_name} in {fig_dir}")
    out = {"_files": np.array([str(f) for f in files], dtype=object)}
    stack: Dict[str, List[np.ndarray]] = {}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            for k in z.files:
                stack.setdefault(k, []).append(z[k])
    for k, vals in stack.items():
        if k in ("t_fig", "t_gnss"):
            out[k] = vals[0]
        elif k in ("reacquisition_time_s", "reacquisition_censored"):
            out[k] = np.array([np.asarray(v).reshape(-1)[0] for v in vals])
        elif k in ("dp_fig", "dv_fig", "dpsi_fig", "claimed_sigma_fig", "nees_fig"):
            out[k] = np.stack(vals, axis=0)
        elif k == "nis":
            out[k] = np.stack(vals, axis=0)
        elif k == "nis_used":
            out[k] = np.stack(vals, axis=0)
        elif k == "nees":
            out[k] = np.stack(vals, axis=0)
        else:
            out[k] = np.stack(vals, axis=0) if np.ndim(vals[0]) else np.array(vals)
    return out


def _robust_limit(arrays: Sequence[np.ndarray], q: float = 99.5) -> float:
    vals = np.concatenate([np.abs(np.asarray(a, dtype=float)).reshape(-1) for a in arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    return float(max(np.percentile(vals, q) * 1.1, 1e-9))


def _component_figure(
    *,
    data: Dict[str, np.ndarray],
    filter_name: str,
    quantity: str,
    out_path: pathlib.Path,
    outage_window: Optional[Tuple[float, float]] = (120.0, 180.0),
    scale: float = 1.0,
    unit: str = "",
) -> pathlib.Path:
    if filter_name == "learned" and "claimed_sigma_fig" in data:
        raise ValueError("a claimed sigma was supplied for the learned filter; refusing to plot red")
    if filter_name == "conventional":
        if "claimed_sigma_fig" not in data:
            raise ValueError("conventional plot requires claimed_sigma_fig")
    key = {"position": "dp_fig", "velocity": "dv_fig", "attitude": "dpsi_fig"}[quantity]
    comps = data[key] * scale  # (n_runs, T, 3)
    t = data["t_fig"]
    n = comps.shape[0]
    emp = np.std(comps, axis=0, ddof=1 if n > 1 else 0)
    claimed = None
    if filter_name == "conventional":
        claimed_full = data["claimed_sigma_fig"]  # (n, T, 9)
        idx = {"position": slice(0, 3), "velocity": slice(3, 6), "attitude": slice(6, 9)}[quantity]
        claimed = np.mean(claimed_full[:, :, idx], axis=0) * scale
    comp_names = ["N", "E", "D"] if quantity != "attitude" else ["δψ_N", "δψ_E", "δψ_D"]
    ylabels = {
        "position": "position error [m]",
        "velocity": "velocity error [m/s]",
        "attitude": "attitude error [deg]",
    }[quantity]
    fig, axes = plt.subplots(3, 1, figsize=(11.0, 9.0), sharex=True)
    for k, ax in enumerate(axes):
        for i in range(n):
            ax.plot(t, comps[i, :, k], color=GREY, alpha=0.55, lw=0.55, zorder=1)
        ax.plot(t, emp[:, k], color=BLUE, lw=1.6, label="empirical 1σ (50 runs)" if n == 50 else f"empirical 1σ ({n} runs)", zorder=4)
        ax.plot(t, -emp[:, k], color=BLUE, lw=1.6, zorder=4)
        if claimed is not None:
            ax.plot(t, claimed[:, k], color=RED, lw=1.4, ls="--", zorder=5,
                    label="MBKF claimed 1σ (sqrt diag P; mean over runs)")
            ax.plot(t, -claimed[:, k], color=RED, lw=1.4, ls="--", zorder=5)
        if outage_window is not None:
            a, b = outage_window
            ax.axvspan(a, b, color=OUTAGE_SHADE, alpha=0.55, lw=0, zorder=0, label="60 s GNSS outage")
        ylim = _robust_limit([comps[:, :, k], emp[:, k], claimed[:, k] if claimed is not None else np.zeros(1)])
        ax.set_ylim(-ylim, ylim)
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_ylabel(ylabels)
        ax.set_title(f"{quantity.capitalize()} error — {'N' if k == 0 else 'E' if k == 1 else 'D'}"
                     if quantity != "attitude" else f"Attitude error — {comp_names[k]}", fontsize=10)
        # reacquisition rug and median line
        if "reacquisition_time_s" in data and outage_window is not None:
            rt = np.asarray(data["reacquisition_time_s"], dtype=float)
            cens = np.asarray(data.get("reacquisition_censored", np.zeros_like(rt)), dtype=bool)
            abs_rt = outage_window[1] + rt
            ymin, ymax = ax.get_ylim()
            span = ymax - ymin
            ax.scatter(abs_rt[~cens], np.full((~cens).sum(), ymin + 0.035 * span),
                       marker="|", s=60, color=ORANGE, alpha=0.8, zorder=6)
            if cens.any():
                ax.scatter(abs_rt[cens], np.full(cens.sum(), ymin + 0.035 * span),
                           marker="x", s=24, color="0.35", alpha=0.8, zorder=6)
            unc = rt[~cens]
            if len(unc):
                ax.axvline(outage_window[1] + float(np.median(unc)), color=ORANGE, ls="--", lw=1.0, zorder=3,
                           label="median reacquisition (uncensored)")
        handles, labels = ax.get_legend_handles_labels()
        handles = [Line2D([0], [0], color=GREY, lw=0.8)] + handles
        labels = [f"individual run ({n})"] + labels
        # add a rug legend entry
        if "reacquisition_time_s" in data and outage_window is not None:
            handles.append(Line2D([0], [0], marker="|", color=ORANGE, linestyle="none", markersize=8))
            labels.append("reacquisition (per run; × = censored at 60 s)")
        if k == 0:
            ax.legend(handles, labels, loc="upper left", fontsize=7.5, framealpha=0.9, ncol=2)
    if outage_window is not None:
        axes[-1].set_xlabel("Time since sequence start [s]")
        axes[-1].axvline(outage_window[1], color="0.3", lw=0.8, ls=":")
    else:
        axes[-1].set_xlabel("Time since sequence start [s]")
    title = (
        f"Monte Carlo {n} paired runs — {'conventional MBKF' if filter_name == 'conventional' else 'learned DLKF'} — "
        f"{quantity} error"
    )
    fig.suptitle(title, fontsize=12)
    footer = CITATION + "\nErrors are true − estimate (filter convention). y-limits are 1.1× the 99.5th percentile of |errors|/envelopes; full distributions are in the per-trial CSVs."
    if filter_name == "learned":
        footer = LEARNED_ANNOTATION + "\n" + footer
    # Wrap long citation/annotation lines so the footer fits inside the figure instead of clipping.
    footer = "\n".join(
        textwrap.fill(line, width=118, break_long_words=False, break_on_hyphens=False)
        for line in footer.split("\n")
    )
    n_footer_lines = footer.count("\n") + 1
    fig.text(0.5, 0.005, footer, ha="center", va="bottom", fontsize=6.6,
             bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9, boxstyle="round,pad=0.35"))
    fig.tight_layout(rect=[0, min(0.16, 0.03 + 0.023 * n_footer_lines), 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_component_sets(fig_dir: pathlib.Path, out_dir: pathlib.Path, *, outage_mode: bool = True) -> List[pathlib.Path]:
    paths: List[pathlib.Path] = []
    specs = [
        ("position", "dp_fig", 1.0, "m"),
        ("velocity", "dv_fig", 1.0, "m/s"),
        ("attitude", "dpsi_fig", 180.0 / np.pi, "deg"),
    ]
    for filter_name in ("conventional", "learned"):
        data = _load_figdata(fig_dir, filter_name)
        if not outage_mode:
            # Fully-aided figures have no outage/reacquisition marks; still use the same language.
            data = {k: v for k, v in data.items() if k not in ("reacquisition_time_s", "reacquisition_censored")}
        for quantity, _key, scale, unit in specs:
            p = _component_figure(
                data=data, filter_name=filter_name, quantity=quantity,
                out_path=out_dir / f"mc_{filter_name}_{quantity}{'' if outage_mode else '_fully_aided'}.png",
                outage_window=(120.0, 180.0) if outage_mode else None, scale=scale, unit=unit,
            )
            paths.append(p)
    return paths


def plot_conventional_consistency(fig_dir: pathlib.Path, out_dir: pathlib.Path) -> List[pathlib.Path]:
    """NIS/NEES plots for the conventional MBKF only (never for the learned filter)."""
    data = _load_figdata(fig_dir, "conventional")
    out: List[pathlib.Path] = []
    # NIS histogram (all trials, used updates after 60 s)
    t_gnss = data["t_gnss"]
    nis = data["nis"]
    used = data["nis_used"]
    vals = []
    for i in range(nis.shape[0]):
        m = used[i].astype(bool) & (t_gnss >= 60.0) & np.isfinite(nis[i])
        vals.append(nis[i][m])
    vals = np.concatenate(vals) if vals else np.array([])
    if vals.size:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        xmax = max(float(np.percentile(vals, 99.5)) * 1.2, 25.0)
        n, bins, _ = ax.hist(vals, bins=60, range=(0, xmax), density=True, color="0.65", alpha=0.8,
                             label=f"empirical NIS (n={vals.size})")
        xs = np.linspace(0, xmax, 500)
        ax.plot(xs, chi2.pdf(xs, 6), color=RED, lw=1.6, label="χ²₆ reference")
        ax.axvline(chi2.ppf(0.95, 6), color="0.3", ls=":", lw=1, label=f"χ²₆ 95% = {chi2.ppf(0.95, 6):.2f}")
        ax.axvline(chi2.ppf(0.999, 6), color="0.2", ls="--", lw=1, label=f"χ²₆ 99.9% = {chi2.ppf(0.999, 6):.2f}")
        ax.axvline(float(vals.mean()), color=BLUE, ls="-", lw=1.2,
                   label=f"mean = {vals.mean():.2f}")
        ax.set_xlabel("NIS (6-D)")
        ax.set_ylabel("density")
        ax.set_title("Conventional MBKF NIS (6-D) — conventional baseline only")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        p = out_dir / "mc_conventional_nis_hist.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=160)
        plt.close(fig)
        out.append(p)
    # NEES histogram and time series
    nees = data["nees"]  # full IMU rate for conventional
    t_imu = data.get("nees_t", None)
    if "nees" in data and nees.ndim == 2:
        # reconstruct the IMU time grid from the run time base: use the figdata t_fig for fig; full-rate
        # NEES is stored with the run's 50 Hz time axis; reconstruct it from length.
        # The runner stores t_fig at 10 Hz; full NEES length = 50 Hz.  The simulation t_imu starts at 0.
        # Approximate the full time axis from the total duration and the data length.
        pass
    # NEES time series from 10 Hz fig data
    if "nees_fig" in data:
        # Consistency is evaluated after the pre-registered 60 s burn-in.
        burn = data["t_fig"] >= 60.0
        t = data["t_fig"][burn]
        nees_fig = data["nees_fig"][:, burn]
        n = nees_fig.shape[0]
        mean = np.nanmean(nees_fig, axis=0)
        q05 = np.nanpercentile(nees_fig, 5, axis=0)
        q95 = np.nanpercentile(nees_fig, 95, axis=0)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.axvspan(120, 180, color=OUTAGE_SHADE, alpha=0.55, lw=0, label="60 s GNSS outage")
        ax.fill_between(t, q05, q95, color=BLUE, alpha=0.18, label="5–95% across runs")
        ax.plot(t, mean, color=BLUE, lw=1.5, label="mean NEES (15-D)")
        ax.axhline(chi2.ppf(0.025, 15), color="0.3", ls=":", lw=1, label="χ²₁₅ 95% bounds")
        ax.axhline(chi2.ppf(0.975, 15), color="0.3", ls=":", lw=1)
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.set_xlabel("Time since sequence start [s]")
        ax.set_ylabel("NEES (15-D)")
        ax.set_title("Conventional MBKF NEES (15-D, after 60 s burn-in) — conventional baseline only")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
        fig.tight_layout()
        p = out_dir / "mc_conventional_nees_time.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=160)
        plt.close(fig)
        out.append(p)
        vals = nees_fig.reshape(-1)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            xmax = max(float(np.percentile(vals, 99.5)) * 1.2, 35.0)
            ax.hist(vals, bins=60, range=(0, xmax), density=True, color="0.65", alpha=0.8,
                    label=f"empirical NEES (n={vals.size})")
            xs = np.linspace(0, xmax, 500)
            ax.plot(xs, chi2.pdf(xs, 15), color=RED, lw=1.6, label="χ²₁₅ reference")
            ax.axvline(chi2.ppf(0.999, 15), color="0.2", ls="--", lw=1,
                       label=f"χ²₁₅ 99.9% = {chi2.ppf(0.999, 15):.2f}")
            ax.axvline(float(vals.mean()), color=BLUE, ls="-", lw=1.2, label=f"mean = {vals.mean():.2f}")
            ax.set_xlabel("NEES (15-D)")
            ax.set_ylabel("density")
            ax.set_title("Conventional MBKF NEES (15-D, after 60 s burn-in) — conventional baseline only")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="upper right")
            fig.tight_layout()
            p = out_dir / "mc_conventional_nees_hist.png"
            fig.savefig(p, dpi=160)
            plt.close(fig)
            out.append(p)
    return out


def _read_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _pair_summary(summary_path: pathlib.Path, csv_path: pathlib.Path):
    rows = _read_csv(csv_path)
    conv = np.array([float(r["conventional_2d_rms_m"]) for r in rows])
    learn = np.array([float(r["learned_2d_rms_m"]) for r in rows])
    diff = learn - conv
    geom = np.array([int(r["geometry_seed"]) for r in rows])
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    return rows, conv, learn, diff, geom, summary


def plot_outage_boxes_and_differences(out_dir: pathlib.Path, csv_path: pathlib.Path, summary_path: pathlib.Path) -> List[pathlib.Path]:
    out: List[pathlib.Path] = []
    if not csv_path.exists():
        return out
    rows, conv, learn, diff, geom, summary = _pair_summary(summary_path, csv_path)
    # primary endpoint paired boxplot
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    positions = [1, 2]
    bp = ax.boxplot([conv, learn], positions=positions, widths=0.5, patch_artist=True,
                    showfliers=True, medianprops=dict(color="0.2"), whiskerprops=dict(color="0.4"),
                    capprops=dict(color="0.4"), flierprops=dict(marker="o", markersize=3, alpha=0.5))
    for patch, color in zip(bp["boxes"], ["#bdbdbd", BLUE]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    # paired lines
    for i in range(len(conv)):
        ax.plot([1, 2], [conv[i], learn[i]], color="0.55", lw=0.5, alpha=0.55, zorder=0)
    ax.scatter(np.full(len(conv), 1), conv, s=10, color="0.25", zorder=3)
    ax.scatter(np.full(len(learn), 2), learn, s=10, color="0.25", zorder=3)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["conventional MBKF", "learned DLKF (pilot-scale)"])
    ax.set_ylabel("2D position RMS during 60 s outage [m]")
    if np.nanmax(np.r_[conv, learn]) / max(np.nanmin(np.r_[conv, learn]), 1e-9) > 10:
        ax.set_yscale("log")
    pp = summary.get("paired_primary", {})
    title = f"Primary endpoint — {len(conv)} paired trials (60 s outage)"
    if pp:
        title += (
            f"\nmean diff (learned−conv) = {pp.get('mean_difference', float('nan')):.2f} m, "
            f"95% CI [{pp.get('mean_ci95_low', float('nan')):.2f}, {pp.get('mean_ci95_high', float('nan')):.2f}], "
            f"win rate = {pp.get('win_rate', float('nan')):.2f}"
        )
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = out_dir / "mc_primary_endpoint_boxplot.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=160)
    plt.close(fig)
    out.append(p)

    # paired differences
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax = axes[0]
    ax.hist(diff[np.isfinite(diff)], bins=20, color=BLUE, alpha=0.65, edgecolor="white")
    ax.axvline(0, color="0.3", lw=1, ls="-")
    if pp:
        ax.axvline(pp.get("mean_difference", np.nan), color=RED, lw=1.4, label="mean difference")
        ax.axvline(pp.get("mean_ci95_low", np.nan), color=RED, lw=1.0, ls="--", label="95% paired-bootstrap CI")
        ax.axvline(pp.get("mean_ci95_high", np.nan), color=RED, lw=1.0, ls="--")
    ax.set_xlabel("learned − conventional 2D RMS [m] (negative favors learned)")
    ax.set_ylabel("number of trials")
    ax.set_title("Paired difference distribution")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax = axes[1]
    for gi in sorted(set(geom)):
        vals = diff[geom == gi]
        ax.boxplot([vals], positions=[gi - 9999.5], widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#bdbdbd", alpha=0.6), medianprops=dict(color="0.2"))
        ax.scatter(np.full(len(vals), gi - 9999.5), vals, s=12, color=BLUE, alpha=0.7)
    ax.axhline(0, color="0.3", lw=1)
    ax.set_xticks([g - 9999.5 for g in sorted(set(geom))])
    ax.set_xticklabels([f"geom\n{g}" for g in sorted(set(geom))])
    ax.set_ylabel("learned − conventional 2D RMS [m]")
    ax.set_title("Paired difference by trajectory")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = out_dir / "mc_paired_differences.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    out.append(p)
    return out


def plot_reacquisition(out_dir: pathlib.Path, csv_path: pathlib.Path) -> List[pathlib.Path]:
    if not csv_path.exists():
        return []
    rows = _read_csv(csv_path)
    conv = np.array([float(r["conventional_reacq_s"]) for r in rows])
    learn = np.array([float(r["learned_reacq_s"]) for r in rows])
    cconv = np.array([r["conventional_reacq_censored"] == "True" for r in rows])
    clearn = np.array([r["learned_reacq_censored"] == "True" for r in rows])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bp = ax.boxplot([conv, learn], positions=[1, 2], widths=0.5, patch_artist=True,
                    showfliers=True, medianprops=dict(color="0.2"))
    for patch, color in zip(bp["boxes"], ["#bdbdbd", BLUE]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.scatter(np.full(len(conv), 1) + np.random.default_rng(1).normal(0, 0.04, len(conv)), conv,
               s=12, color="0.25", zorder=3)
    ax.scatter(np.full(len(learn), 2) + np.random.default_rng(2).normal(0, 0.04, len(learn)), learn,
               s=12, color="0.25", zorder=3)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["conventional MBKF", "learned DLKF (pilot-scale)"])
    ax.set_ylabel("reacquisition time after outage [s]")
    ax.set_title(
        "Reacquisition (D017; 5 consecutive epochs; censored at 60 s)\n"
        f"censored: conventional {int(cconv.sum())}/{len(cconv)}, learned {int(clearn.sum())}/{len(clearn)}",
        fontsize=10,
    )
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    p = out_dir / "mc_reacquisition.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=160)
    plt.close(fig)
    return [p]


def make_all(mc_dir: pathlib.Path, out_dir: Optional[pathlib.Path] = None) -> List[pathlib.Path]:
    out_dir = out_dir or (mc_dir / "plots")
    out: List[pathlib.Path] = []
    fig_dir = mc_dir / "figdata" / "outage"
    if fig_dir.exists() and any(fig_dir.glob("trial*_conventional.npz")):
        out.extend(plot_component_sets(fig_dir, out_dir, outage_mode=True))
        out.extend(plot_conventional_consistency(fig_dir, out_dir))
        out.extend(plot_outage_boxes_and_differences(
            out_dir, mc_dir / "mc_paired_trials.csv", mc_dir / "mc_outage_summary.json"
        ))
        out.extend(plot_reacquisition(out_dir, mc_dir / "mc_paired_trials.csv"))
    else:
        print(f"no outage figdata in {fig_dir}; skipping MC outage plots")
    aided_dir = mc_dir / "figdata" / "fully_aided"
    if aided_dir.exists() and any(aided_dir.glob("trial*_conventional.npz")):
        out.extend(plot_component_sets(aided_dir, out_dir, outage_mode=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc-dir", default=str(ROOT / "artifacts" / "verification" / "mc"))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    paths = make_all(pathlib.Path(args.mc_dir), pathlib.Path(args.out_dir) if args.out_dir else None)
    for p in paths:
        print(p)
