#!/usr/bin/env python3
"""Post-release supplemental comparison figures from frozen Gate V evidence (task-8).

Two supplementary illustrations derived from the frozen Gate V 50-pair primary outage run:
  Fig. 1  Trial 23 (trial_seed 20023, geometry_seed 10002) 2-D horizontal N/E trajectory map:
          deterministic truth + MBKF + DLKF trajectories, with the maximum horizontal error
          during the 60 s outage [120, 180) s marked and the outage-end errors reported.
  Fig. 2  2x1 horizontal-error-versus-time plot over all 50 frozen primary runs (0-300 s):
          top (2,1,1) = DLKF; bottom (2,1,2) = MBKF. Grey = per-run horizontal error magnitude;
          red = empirical 2-D 1-sigma across runs, sqrt(sample_var_N + sample_var_E) (ddof=1);
          blue (MBKF only) = mean over runs of sqrt(P_NN + P_EE).

Frozen Gate V artifacts are read-only here; no filter rerun, no new seeds, no tuning, and no
changes to frozen results or the frozen Gate V figures. The historical Gate V figures keep their
earlier colour mapping. Figure 2 uses grey = runs, red = empirical 1-sigma, blue = model-claimed
1-sigma. Figure 1 is a trajectory map with its own legend colours (black truth, blue MBKF, orange
DLKF, thick grey outage truth path); it has no per-run/1-sigma series.

Usage:
    PYTHONPATH=src python3 verification/scripts/plot_post_release_comparison.py \
        [--outdir artifacts/verification/post_release_comparison]

Outputs: fig1_trial23_trajectory_comparison.{png,pdf},
         fig2_50run_horizontal_error.{png,pdf}, captions.md, provenance.json, README.md.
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
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
MPL_CACHE = ROOT / ".cache" / "mpl"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# dlkf is used only for deterministic simulator truth + data-only initialisation hash checks.
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))
from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, simulate  # noqa: E402
import run_sim_verification as sim_runner  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen evidence paths
# ---------------------------------------------------------------------------
MC_DIR = ROOT / "artifacts" / "verification" / "mc"
FIG_DIR = MC_DIR / "figdata" / "outage"
OUTAGE_CSV = MC_DIR / "outage_trials.csv"
PAIRED_CSV = MC_DIR / "mc_paired_trials.csv"
OUTAGE_SUMMARY = MC_DIR / "mc_outage_summary.json"
FULLY_AIDED_SUMMARY = MC_DIR / "fully_aided_sim_summary.json"
GATE_V_SUMMARY = ROOT / "artifacts" / "verification" / "gate_v_summary.json"
GATE_V_REPORT = ROOT / "verification" / "reports" / "verification_report.md"
SIM_CFG_PATH = ROOT / "configs" / "sim_mixed.yaml"
CONV_CFG_PATH = ROOT / "configs" / "nav_conventional.yaml"
LEARNED_CFG_PATH = ROOT / "configs" / "nav_learned.yaml"
CHECKPOINT = ROOT / "artifacts" / "checkpoints" / "ai" / "pilot_30d" / "best.pt"
PROTOCOL = ROOT / "verification" / "protocol.md"
V06_APPROVAL = ROOT / "verification" / "protocol_approvals" / "V06_protocol_acceptance.json"
D039_APPROVAL = ROOT / "verification" / "protocol_approvals" / "D039_no_drift_equivalence_approval.json"
ACTIVATION_RECORD = ROOT / "verification" / "protocol_approvals" / "ACTIVATION_RECORD.json"

TRIAL_INDEX = 23
TRIAL_SEED = 20023
GEOMETRY_SEED = 10002
OUTAGE = (120.0, 180.0)
SEED_RANGE = (20000, 20049)
N_TRIALS = 50

COL_RUN = "#b8b8b8"
COL_EMP = "#d62728"
COL_MODEL = "#1f77b4"
COL_TRUTH = "#000000"
COL_MBKF = "#1f77b4"
COL_DLKF = "#e67e22"
COL_OUTAGE = "#f6c7a0"

FONT = 10


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def git_state() -> Dict[str, Any]:
    def run(args: List[str]) -> str:
        try:
            return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return ""
    status = run(["git", "status", "--porcelain"]).splitlines()
    return {"commit": run(["git", "rev-parse", "HEAD"]),
            "dirty": bool(status), "status_lines": status[:30]}


def load_npz(path: pathlib.Path) -> Dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def read_csv_rows(path: pathlib.Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def trial23_selection_check(paired_rows: List[Dict[str, str]]) -> Dict[str, Any]:
    diffs = np.array([float(r["difference_learned_minus_conventional"]) for r in paired_rows])
    seeds = [int(r["trial_seed"]) for r in paired_rows]
    med = float(np.median(diffs))
    dist = np.abs(diffs - med)
    closest = int(np.argmin(dist))
    order = np.argsort(dist)[:3]
    row = next(r for r in paired_rows if int(r["trial_index"]) == TRIAL_INDEX)
    assert int(row["trial_seed"]) == TRIAL_SEED and int(row["geometry_seed"]) == GEOMETRY_SEED
    return {
        "rule": "trial 23 = pre-declared closest-to-median paired outage-difference (learned minus conventional 2D RMS)",
        "median_paired_difference_m": med,
        "trial23_seed": int(row["trial_seed"]),
        "trial23_geometry_seed": int(row["geometry_seed"]),
        "trial23_paired_difference_m": float(row["difference_learned_minus_conventional"]),
        "trial23_abs_distance_to_median_m": float(abs(float(row["difference_learned_minus_conventional"]) - med)),
        "closest_seed_by_index": int(seeds[closest]),
        "top3_closest": [{"trial_seed": int(seeds[i]), "difference_m": float(diffs[i]),
                          "abs_distance_to_median_m": float(dist[i])} for i in order],
        "tie_note": ("seed 20023 and seed 20033 are tied at abs distance 0.5432 m from the median; "
                     "trial 23 (seed 20023) is used as specified by task-8/lead; no reselection."),
    }


def reconstruct_trial23() -> Dict[str, Any]:
    """Deterministic truth + frozen 10 Hz errors -> positions; verify frozen dataset/init hashes."""
    sim_cfg = SimConfig.from_yaml(str(SIM_CFG_PATH))
    conv_cfg = FilterConfig.from_yaml(str(CONV_CFG_PATH))
    ds = simulate(sim_cfg, seed=TRIAL_SEED, geometry_seed=GEOMETRY_SEED)
    d_hash = sim_runner.hash_dataset(ds)
    init = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference,
        conv_cfg, t_imu=ds.t_imu,
    )
    i_hash = sim_runner.hash_init(init)
    trials = read_csv_rows(OUTAGE_CSV)
    rows = {r["filter"]: r for r in trials if int(r["trial_seed"]) == TRIAL_SEED}
    assert set(rows) == {"conventional", "learned"}
    assert d_hash == rows["conventional"]["dataset_sha256"] == rows["learned"]["dataset_sha256"]
    assert i_hash == rows["conventional"]["init_sha256"] == rows["learned"]["init_sha256"]
    assert int(init.imu_index) == 0
    conv = load_npz(FIG_DIR / f"trial{TRIAL_INDEX:02d}_{TRIAL_SEED}_conventional.npz")
    learn = load_npz(FIG_DIR / f"trial{TRIAL_INDEX:02d}_{TRIAL_SEED}_learned.npz")
    t = conv["t_fig"]
    assert np.array_equal(t, learn["t_fig"])
    fig_idx = np.arange(0, ds.t_imu.size, 5)
    assert t.size == fig_idx.size and np.allclose(t, ds.t_imu[fig_idx])
    # Error arrays are true - estimate (mc_metrics.pva_errors); positions = truth - error.
    truth = ds.truth_p_ned_imu[fig_idx, :2]
    est_conv = truth - conv["dp_fig"][:, :2]
    est_learn = truth - learn["dp_fig"][:, :2]
    outage_mask = (t >= OUTAGE[0]) & (t < OUTAGE[1])
    err_conv = np.hypot(conv["dp_fig"][:, 0], conv["dp_fig"][:, 1])
    err_learn = np.hypot(learn["dp_fig"][:, 0], learn["dp_fig"][:, 1])
    i_peak = int(np.where(outage_mask)[0][-1])  # 10 Hz max + last pre-GNSS 10 Hz sample (t=179.9)
    assert t[i_peak] == 179.9
    assert np.isclose(err_conv[outage_mask].max(), err_conv[i_peak])
    assert np.isclose(err_learn[outage_mask].max(), err_learn[i_peak])
    metrics = {}
    for name, row, e in (("MBKF", rows["conventional"], err_conv), ("DLKF", rows["learned"], err_learn)):
        metrics[name] = {
            "frozen_50hz_max_2d_outage_m": float(row["max_2d_error_m"]),
            "frozen_50hz_outage_end_2d_m": float(row["final_2d_error_m"]),
            "frozen_50hz_rms_2d_outage_m": float(row["rms_2d_m"]),
            "observed_10hz_max_2d_outage_m": float(e[outage_mask].max()),
            "observed_10hz_last_outage_sample_t_s": float(t[i_peak]),
            "observed_10hz_last_outage_sample_2d_m": float(e[i_peak]),
            "first_post_outage_10hz_t_s": float(t[np.argmin(np.abs(t - 180.0))]),
            "first_post_outage_10hz_2d_m": float(e[np.argmin(np.abs(t - 180.0))]),
            "frozen_50hz_reacquisition_time_s": float(row["reacquisition_time_s"]),
            "frozen_50hz_policy_calls_inside_outage": int(row["policy_calls_inside_outage"]),
            "frozen_50hz_dataset_sha256": row["dataset_sha256"],
            "frozen_50hz_init_sha256": row["init_sha256"],
        }
        assert metrics[name]["frozen_50hz_outage_end_2d_m"] >= metrics[name]["observed_10hz_last_outage_sample_2d_m"] - 1e-9
    return {
        "dataset_sha256_reconstructed": d_hash,
        "dataset_sha256_frozen": rows["conventional"]["dataset_sha256"],
        "dataset_hash_match": True,
        "init_sha256_reconstructed": i_hash,
        "init_sha256_frozen": rows["conventional"]["init_sha256"],
        "init_hash_match": True,
        "truth_source": ("deterministic simulator trajectory: dlkf.nav.simulate(configs/sim_mixed.yaml, "
                         "seed=20023, geometry_seed=10002); truth = truth_p_ned_imu[init.imu_index:][::5]; "
                         "truth depends on geometry seed and frozen config only; dataset/init hashes verified"),
        "position_reconstruction": ("estimate_N = truth_N - dp_fig[:,0]; estimate_E = truth_E - dp_fig[:,1]; "
                                    "dp_fig = true - estimate (frozen conventional/learned 10 Hz figdata)"),
        "t_fig": t, "truth": truth, "est_conv": est_conv, "est_learn": est_learn,
        "err_conv": err_conv, "err_learn": err_learn,
        "outage_mask": outage_mask, "i_peak": i_peak, "t_peak": float(t[i_peak]),
        "metrics": metrics,
        "init_diagnostics": init.diagnostics,
    }


def load_50run_arrays() -> Dict[str, Any]:
    files = sorted(FIG_DIR.glob("trial*_conventional.npz"))
    assert len(files) == N_TRIALS, f"expected 50 conventional figdata files, got {len(files)}"
    by_seed: Dict[int, Dict[str, pathlib.Path]] = {}
    for f in files:
        stem = f.name.replace("_conventional.npz", "")
        idx = int(stem.split("_")[0].replace("trial", ""))
        seed = int(stem.split("_")[1])
        by_seed.setdefault(seed, {})["conventional"] = f
    for f in sorted(FIG_DIR.glob("trial*_learned.npz")):
        stem = f.name.replace("_learned.npz", "")
        seed = int(stem.split("_")[1])
        by_seed.setdefault(seed, {})["learned"] = f
    seeds = sorted(by_seed)
    assert seeds == list(range(SEED_RANGE[0], SEED_RANGE[1] + 1)), "unexpected/truncated seed set"
    t = None
    err_conv: List[np.ndarray] = []
    err_learn: List[np.ndarray] = []
    model_conv: List[np.ndarray] = []
    used_paths: List[str] = []
    geom_counts: Dict[int, int] = {}
    paired = {int(r["trial_seed"]): r for r in read_csv_rows(PAIRED_CSV)}
    for seed in seeds:
        p = by_seed[seed]
        dc = load_npz(p["conventional"])
        dl = load_npz(p["learned"])
        assert np.array_equal(dc["t_fig"], dl["t_fig"])
        if t is None:
            t = dc["t_fig"]
        else:
            assert np.array_equal(t, dc["t_fig"])
        err_conv.append(dc["dp_fig"][:, :2])
        err_learn.append(dl["dp_fig"][:, :2])
        sig = dc["claimed_sigma_fig"]
        assert sig.shape == (t.size, 9) and np.all(np.isfinite(sig))
        model_conv.append(np.sqrt(sig[:, 0] ** 2 + sig[:, 1] ** 2))
        geom = int(paired[seed]["geometry_seed"])
        geom_counts[geom] = geom_counts.get(geom, 0) + 1
        used_paths.extend([rel(p["conventional"]), rel(p["learned"])])
    assert t is not None and t.size == 3001 and np.isclose(t[0], 0.0) and np.isclose(t[-1], 300.0)
    assert all(v == 10 for v in geom_counts.values()) and len(geom_counts) == 5
    conv = np.stack(err_conv)      # (50, 3001, 2) N/E errors
    learn = np.stack(err_learn)
    model = np.stack(model_conv)   # (50, 3001) per-run sqrt(P_NN + P_EE)
    assert conv.shape == (N_TRIALS, t.size, 2) and learn.shape == conv.shape and model.shape == (N_TRIALS, t.size)
    assert np.all(np.isfinite(conv)) and np.all(np.isfinite(learn)) and np.all(np.isfinite(model))
    h_conv = np.hypot(conv[:, :, 0], conv[:, :, 1])
    h_learn = np.hypot(learn[:, :, 0], learn[:, :, 1])
    # Empirical 2-D 1-sigma: sqrt(sample var_N + sample var_E) across 50 runs at each time (ddof=1).
    emp_conv = np.sqrt(np.var(conv[:, :, 0], axis=0, ddof=1) + np.var(conv[:, :, 1], axis=0, ddof=1))
    emp_learn = np.sqrt(np.var(learn[:, :, 0], axis=0, ddof=1) + np.var(learn[:, :, 1], axis=0, ddof=1))
    model_mean = model.mean(axis=0)
    assert np.all(emp_conv >= 0) and np.all(emp_learn >= 0) and np.all(model_mean > 0)
    return {
        "t": t, "conv": conv, "learn": learn, "model": model,
        "h_conv": h_conv, "h_learn": h_learn,
        "emp_conv": emp_conv, "emp_learn": emp_learn, "model_mean": model_mean,
        "seeds": seeds, "geom_counts": geom_counts, "used_paths": sorted(used_paths),
    }


def make_fig1(t23: Dict[str, Any], outdir: pathlib.Path) -> Tuple[pathlib.Path, pathlib.Path]:
    """Trial 23 horizontal N/E trajectory map: truth + MBKF + DLKF, outage-end error marks/inset."""
    t = t23["t_fig"]
    truth = t23["truth"]
    est_c = t23["est_conv"]
    est_l = t23["est_learn"]
    mask = t23["outage_mask"]
    ip = t23["i_peak"]
    m = t23["metrics"]
    out_png = outdir / "fig1_trial23_trajectory_comparison.png"
    out_pdf = outdir / "fig1_trial23_trajectory_comparison.pdf"
    fig, ax = plt.subplots(figsize=(10.4, 10.0))
    # Trajectories (x=East, y=North; local NED origin). Truth on top so overlapping aided tracks stay visible.
    ax.plot(truth[:, 1], truth[:, 0], color=COL_TRUTH, lw=2.3, label="truth (deterministic simulator)", zorder=5)
    ax.plot(est_c[:, 1], est_c[:, 0], color=COL_MBKF, lw=1.5, alpha=0.92, label="MBKF (D032 baseline)", zorder=3)
    ax.plot(est_l[:, 1], est_l[:, 0], color=COL_DLKF, lw=1.5, alpha=0.92, label="DLKF (30-D pilot)", zorder=4)
    ax.plot(truth[mask, 1], truth[mask, 0], color="0.35", lw=4.6, alpha=0.30, solid_capstyle="round",
            label=f"truth outage path [{int(OUTAGE[0])},{int(OUTAGE[1])}) s", zorder=2)
    # Start / end / outage-start markers.
    ax.plot(truth[0, 1], truth[0, 0], marker="o", ms=7, mfc="white", mec="0.2", mew=1.3, zorder=9)
    ax.annotate("start (t=0 s)", xy=(truth[0, 1], truth[0, 0]), xytext=(-80, -250),
                fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9))
    ax.plot(truth[-1, 1], truth[-1, 0], marker="s", ms=6.5, mfc="0.2", mec="0.2", zorder=9)
    ax.annotate("end (t=300 s)", xy=(truth[-1, 1], truth[-1, 0]), xytext=(1030, -1725),
                fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9))
    i120 = int(np.argmin(np.abs(t - 120.0)))
    ax.plot(truth[i120, 1], truth[i120, 0], marker="o", ms=5.5, mfc="white", mec="0.3", mew=1.0, zorder=8)
    ax.annotate(f"outage start (t={int(t[i120])} s)", xy=(truth[i120, 1], truth[i120, 0]),
                xytext=(720, -280), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="0.35", lw=0.9))
    # Outage-end (10 Hz peak) truth/estimate markers and error vectors.
    tp = truth[ip]
    ec = est_c[ip]
    el = est_l[ip]
    ax.plot(tp[1], tp[0], marker="*", ms=16, mfc="gold", mec="0.1", mew=1.1, zorder=11,
            label=f"truth at 10 Hz outage peak/end (t={t23['t_peak']:.1f} s)")
    ax.plot(ec[1], ec[0], marker="X", ms=10.5, color=COL_MBKF, mec="0.1", mew=0.6, zorder=11)
    ax.plot(el[1], el[0], marker="X", ms=10.5, color=COL_DLKF, mec="0.1", mew=0.6, zorder=11)
    ax.plot([tp[1], ec[1]], [tp[0], ec[0]], color=COL_MBKF, lw=2.4, ls="--", zorder=10)
    ax.plot([tp[1], el[1]], [tp[0], el[0]], color=COL_DLKF, lw=2.4, ls="--", zorder=10)
    ax.annotate(
        f"MBKF outage-end error\n50 Hz: {m['MBKF']['frozen_50hz_max_2d_outage_m']:.2f} m\n"
        f"10 Hz: {m['MBKF']['observed_10hz_max_2d_outage_m']:.2f} m",
        xy=((tp[1] + ec[1]) / 2, (tp[0] + ec[0]) / 2),
        xytext=(1020, -1010), fontsize=8.3, color=COL_MBKF, ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=COL_MBKF, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=COL_MBKF, lw=1.2),
    )
    ax.annotate(
        f"DLKF outage-end error\n50 Hz: {m['DLKF']['frozen_50hz_max_2d_outage_m']:.2f} m\n"
        f"10 Hz: {m['DLKF']['observed_10hz_max_2d_outage_m']:.2f} m",
        xy=((tp[1] + el[1]) / 2, (tp[0] + el[0]) / 2),
        xytext=(1020, -720), fontsize=8.3, color="#b35300", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=COL_DLKF, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=COL_DLKF, lw=1.2),
    )
    # Summary box (upper-right; room created by ylim/legend layout).
    summary = (
        f"Trial 23: trial_seed {TRIAL_SEED}, geometry_seed {GEOMETRY_SEED}\n"
        f"60 s GNSS outage [{int(OUTAGE[0])}, {int(OUTAGE[1])}) s; error = truth − estimate\n"
        f"Outage end (50 Hz): MBKF {m['MBKF']['frozen_50hz_outage_end_2d_m']:.2f} m; "
        f"DLKF {m['DLKF']['frozen_50hz_outage_end_2d_m']:.2f} m\n"
        f"10 Hz peak (t=179.9 s): MBKF {m['MBKF']['observed_10hz_max_2d_outage_m']:.2f} m; "
        f"DLKF {m['DLKF']['observed_10hz_max_2d_outage_m']:.2f} m"
    )
    ax.text(0.988, 0.988, summary, transform=ax.transAxes, va="top", ha="right", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.35", alpha=0.96), zorder=13)
    ax.set_xlabel("East [m] (local NED; origin = configured trajectory datum)")
    ax.set_ylabel("North [m] (local NED)")
    ax.set_title("Trial 23 horizontal trajectory comparison — truth vs MBKF vs DLKF (30-D pilot)\n"
                 "Frozen Gate V primary outage run; deterministic truth + frozen 10 Hz error artifacts",
                 fontsize=11.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-170, 1530)
    ax.set_ylim(-1830, 760)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.94, ncol=1)
    # Inset zoom around outage-end error vectors (empty lower-left region of the map).
    axins = ax.inset_axes([0.055, 0.065, 0.34, 0.30])
    seg = (t >= 168.0) & (t <= 192.0)
    axins.plot(truth[seg, 1], truth[seg, 0], color=COL_TRUTH, lw=1.7, zorder=4)
    axins.plot(est_c[seg, 1], est_c[seg, 0], color=COL_MBKF, lw=1.3, zorder=3)
    axins.plot(est_l[seg, 1], est_l[seg, 0], color=COL_DLKF, lw=1.3, zorder=3)
    axins.plot(tp[1], tp[0], marker="*", ms=12, mfc="gold", mec="0.1", zorder=10)
    axins.plot(ec[1], ec[0], marker="X", ms=8.5, color=COL_MBKF, mec="0.1", zorder=10)
    axins.plot(el[1], el[0], marker="X", ms=8.5, color=COL_DLKF, mec="0.1", zorder=10)
    axins.plot([tp[1], ec[1]], [tp[0], ec[0]], color=COL_MBKF, lw=1.9, ls="--", zorder=9)
    axins.plot([tp[1], el[1]], [tp[0], el[0]], color=COL_DLKF, lw=1.9, ls="--", zorder=9)
    axins.set_xlim(730, 850)
    axins.set_ylim(-1265, -1160)
    axins.set_aspect("equal", adjustable="box")
    axins.set_title(f"zoom: outage end (t={t23['t_peak']:.1f} s); × = estimate", fontsize=7.6, pad=2.5)
    axins.set_xticks([740, 780, 820])
    axins.set_yticks([-1240, -1200, -1160])
    axins.tick_params(axis="x", labelsize=6.2, length=2, pad=1)
    axins.tick_params(axis="y", labelleft=False, length=2)
    axins.grid(alpha=0.25)
    for sp in axins.spines.values():
        sp.set_edgecolor("0.35")
        sp.set_linewidth(1.0)
    fig.tight_layout()
    fig.savefig(out_png, dpi=190)
    fig.savefig(out_pdf, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return out_png, out_pdf


def make_fig2(arrays: Dict[str, Any], outdir: pathlib.Path) -> Tuple[pathlib.Path, pathlib.Path]:
    t = arrays["t"]
    h_c, h_l = arrays["h_conv"], arrays["h_learn"]
    emp_c, emp_l = arrays["emp_conv"], arrays["emp_learn"]
    model = arrays["model_mean"]
    ymax = max(float(np.nanmax(h_c)), float(np.nanmax(h_l)),
               float(np.nanmax(emp_c)), float(np.nanmax(emp_l)), float(np.nanmax(model)))
    ylim = (0.0, ymax * 1.04)
    out_png = outdir / "fig2_50run_horizontal_error.png"
    out_pdf = outdir / "fig2_50run_horizontal_error.pdf"
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 8.8), sharex=True)
    ax_top, ax_bot = axes[0], axes[1]  # (2,1,1)=DLKF top; (2,1,2)=MBKF bottom
    # --- top: DLKF (no covariance P; no blue model-claimed line) ---
    for i in range(h_l.shape[0]):
        ax_top.plot(t, h_l[i], color=COL_RUN, lw=0.55, alpha=0.42, zorder=1,
                    label="50 frozen runs: per-run 2-D horizontal error" if i == 0 else None)
    ax_top.plot(t, emp_l, color=COL_EMP, lw=2.2, zorder=4,
                label="empirical 2-D 1σ: sqrt(Var_N + Var_E) across 50 runs")
    ax_top.axvspan(OUTAGE[0], OUTAGE[1], color=COL_OUTAGE, alpha=0.40, lw=0, zorder=0)
    ax_top.set_title("(a) DLKF (learned 30-D pilot) — no covariance P; no model-claimed 1σ (no blue curve)",
                     fontsize=11, loc="left")
    ax_top.set_ylabel("2-D horizontal position error [m]")
    ax_top.set_xlim(0, 300)
    ax_top.set_ylim(*ylim)
    ax_top.grid(alpha=0.25)
    ax_top.legend(loc="upper left", fontsize=8.2, framealpha=0.93)
    ax_top.text(0.985, 0.955,
                "No covariance P for the learned DLKF:\nno blue model-claimed 1σ curve is fabricated;\n"
                "grey runs + red empirical 2-D 1σ only; no NIS/NEES/consistency claim.",
                transform=ax_top.transAxes, ha="right", va="top", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#b35300", alpha=0.93), zorder=6)
    ax_top.text(150, ylim[1] * 0.975, "outage [120,180) s", ha="center", va="top", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.6", alpha=0.9), zorder=6)
    # --- bottom: MBKF (grey runs + red empirical + blue model-claimed) ---
    for i in range(h_c.shape[0]):
        ax_bot.plot(t, h_c[i], color=COL_RUN, lw=0.55, alpha=0.42, zorder=1,
                    label="50 frozen runs: per-run 2-D horizontal error" if i == 0 else None)
    ax_bot.plot(t, emp_c, color=COL_EMP, lw=2.2, zorder=4,
                label="empirical 2-D 1σ: sqrt(Var_N + Var_E) across 50 runs")
    ax_bot.plot(t, model, color=COL_MODEL, lw=2.2, zorder=5,
                label="MBKF model-claimed 2-D 1σ: mean over runs of sqrt(P_NN + P_EE)")
    ax_bot.axvspan(OUTAGE[0], OUTAGE[1], color=COL_OUTAGE, alpha=0.40, lw=0, zorder=0)
    ax_bot.set_title("(b) MBKF (conventional D032 baseline) — grey runs, red empirical 1σ, blue model-claimed 1σ",
                     fontsize=11, loc="left")
    ax_bot.set_xlabel("Time since sequence start [s]")
    ax_bot.set_ylabel("2-D horizontal position error [m]")
    ax_bot.set_xlim(0, 300)
    ax_bot.set_ylim(*ylim)
    ax_bot.grid(alpha=0.25)
    ax_bot.legend(loc="upper left", fontsize=8.2, framealpha=0.93)
    ax_bot.text(0.985, 0.955,
                "blue = mean_i sqrt(P_NN,i + P_EE,i) over 50 runs\n(conventional 15-state covariance; "
                "MBKF model-claimed 2-D 1σ)",
                transform=ax_bot.transAxes, ha="right", va="top", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=COL_MODEL, alpha=0.93), zorder=6)
    ax_bot.text(150, ylim[1] * 0.975, "outage [120,180) s", ha="center", va="top", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.6", alpha=0.9), zorder=6)
    # captions/formula footnote inside figure
    import textwrap
    footer = (
        "Colors for this post-release figure: grey = individual runs; red = empirical 2-D 1σ = "
        "sqrt(sample var_N + sample var_E) (ddof=1, 50 runs); blue = MBKF model-claimed 2-D 1σ = "
        "mean over runs of sqrt(P_NN + P_EE).\n"
        "DLKF has no covariance P: no blue/model-claimed 1σ line. Frozen Gate V evidence; "
        "0–300 s; 60 s outage [120,180) s."
    )
    footer = "\n".join(textwrap.fill(line, width=138, break_long_words=False, break_on_hyphens=False)
                       for line in footer.split("\n"))
    nlines = footer.count("\n") + 1
    fig.text(0.5, 0.006, footer, ha="center", va="bottom", fontsize=7.5,
             bbox=dict(facecolor="white", edgecolor="0.7", alpha=0.9, boxstyle="round,pad=0.3"))
    fig.tight_layout(rect=[0, min(0.16, 0.022 + 0.019 * nlines), 1, 1])
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_pdf, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return out_png, out_pdf


def build_captions(t23: Dict[str, Any], arrays: Dict[str, Any], provenance: Dict[str, Any]) -> str:
    m = t23["metrics"]
    sel = provenance["trial23_selection"]
    return f"""# Captions and definitions — post-release supplemental comparison figures

Generated by `verification/scripts/plot_post_release_comparison.py` from the **frozen Gate V
50-pair primary outage evidence** (Gate V report SHA-256
`{provenance['sources']['gate_v_report_sha256']}`, summary SHA-256
`{provenance['sources']['gate_v_summary_sha256']}`, frozen Gate V commit
`{provenance['sources']['gate_v_commit']}`). These are supplementary illustrations only, not new
verification endpoints. No filter rerun, no new seeds, no tuning; frozen Gate V artifacts, final
report, README and AGENTS.md were not modified. **Figure 2 (the 50-run error figure) uses the
post-release colour mapping (grey = individual runs, red = empirical 1σ, blue = model-claimed 1σ).
Figure 1 is a trajectory map with its own legend colours (black = truth, blue = MBKF, orange = DLKF,
thick grey = outage truth path); it has no per-run/1σ series, so the grey/red/blue mapping does not
apply to it. The historical Gate V figures keep their earlier red-claimed/blue-empirical mapping
and were not changed.**

## Figure 1 — `fig1_trial23_trajectory_comparison.{{png,pdf}}`

**Caption.** 2-D horizontal (East–North, local NED) trajectory comparison for frozen Gate V
primary trial 23 (`trial_seed=20023`, `geometry_seed=10002`; selected by the pre-declared
closest-to-median paired outage-difference rule; median paired difference
{sel['median_paired_difference_m']:.4f} m, trial-23 difference
{sel['trial23_paired_difference_m']:.4f} m; seeds 20023 and 20033 are tied at 0.5432 m from the
median and trial 23 is used as specified). Black = deterministic truth trajectory; blue = MBKF
(D032 baseline); orange = DLKF (frozen 30-D pilot checkpoint
`611d1e98…`); thick grey = truth path during the 60 s GNSS outage `[120,180)` s. Errors are
`e = truth − estimate` (frozen convention). The gold star marks the truth position at the 10 Hz
outage peak (`t={t23['t_peak']:.1f} s`), and the blue/orange `×` markers and dashed vectors show
each filter's estimate and horizontal error vector at that instant (the same 10 Hz sample is the
last pre-GNSS sample; the inset zooms this outage-end region). Frozen **50 Hz** metrics from
`outage_trials.csv`: MBKF maximum horizontal outage error = **{m['MBKF']['frozen_50hz_max_2d_outage_m']:.4f} m**,
DLKF = **{m['DLKF']['frozen_50hz_max_2d_outage_m']:.4f} m**; error at outage end (last sample before
the first post-outage GNSS update) = MBKF **{m['MBKF']['frozen_50hz_outage_end_2d_m']:.4f} m**,
DLKF **{m['DLKF']['frozen_50hz_outage_end_2d_m']:.4f} m**. The frozen 10 Hz figdata recover
{m['MBKF']['observed_10hz_max_2d_outage_m']:.4f} m (MBKF) and
{m['DLKF']['observed_10hz_max_2d_outage_m']:.4f} m (DLKF) at the outage-end 10 Hz sample; the
50 Hz frozen values are the exact primary metrics (the 10 Hz sampling slightly under-resolves the
outage-end peak). After GNSS returns at `t=180 s`, the 10 Hz error at `t=180.0 s` drops to
{m['MBKF']['first_post_outage_10hz_2d_m']:.3f} m (MBKF) and
{m['DLKF']['first_post_outage_10hz_2d_m']:.3f} m (DLKF).

**Reconstruction (no filter rerun).** Truth N/E positions were reconstructed from the
deterministic simulator using the frozen configs and the exact trial/geometry seeds:
`simulate(SimConfig.from_yaml('configs/sim_mixed.yaml'), seed=20023, geometry_seed=10002)`; the
reconstructed dataset SHA-256 exactly matches the frozen trial-23 `dataset_sha256`
`{t23['dataset_sha256_frozen']}`, and the data-only initialisation SHA-256 matches the frozen
`init_sha256` `{t23['init_sha256_frozen']}`. Positions were reconstructed from frozen Gate V
10 Hz error artifacts (`dp_fig`) as `estimate = truth − dp_fig`; `dp_fig = true − estimate` is the
frozen error definition. No filter was rerun and no new seed was consumed. The small 10 Hz vs
50 Hz peak difference noted above is the only sampling caveat.

## Figure 2 — `fig2_50run_horizontal_error.{{png,pdf}}`

**Caption.** Horizontal position-error magnitude versus time over **all 50 frozen Gate V primary
outage runs** (`trial_seeds 20000–20049`; 10 per geometry `10000–10004`; 0–300 s; outage
`[120,180)` s shaded). Top `(2,1,1)` = DLKF (learned 30-D pilot); bottom `(2,1,2)` = MBKF
(conventional D032 baseline). Both panels use the same y-axis scale.

- **Grey lines:** each of the 50 runs' 2-D horizontal error magnitude
  `h_i(t) = sqrt(dp_N,i(t)^2 + dp_E,i(t)^2)`, with `dp = true − estimate` from the frozen 10 Hz
  figdata.
- **Red line:** empirical 2-D 1σ across the 50 runs at each time,
  `σ_emp(t) = sqrt( Var_i(dp_N,i(t)) + Var_i(dp_E,i(t)) )`, where `Var_i` is the sample variance
  across the 50 runs (`ddof=1`).
- **Blue line (MBKF only):** model-claimed 2-D 1σ from the conventional filter covariance,
  `σ_model(t) = mean_i sqrt( P_NN,i(t) + P_EE,i(t) )`, computed from the frozen per-run
  `claimed_sigma_fig` (`sqrt(P_NN)`, `sqrt(P_EE)`) and averaged over the 50 runs; it is the
  conventional MBKF's claimed horizontal 1σ, not an empirical spread.
- **DLKF:** the learned filter has **no covariance matrix P**; no blue/model-claimed 1σ curve is
  shown or fabricated for it, and no NIS/NEES/consistency claim is made. Its panel shows grey runs
  and the red empirical 2-D 1σ only, with an explicit annotation.

**Colour mapping note (Figure 2):** grey = individual runs; red = empirical 1σ; blue = model-claimed
1σ. This mapping applies to Figure 2's run/1σ lines. Figure 1 uses its own trajectory colours
(black = truth, blue = MBKF, orange = DLKF, thick grey = outage truth path; no run/1σ series). The
frozen Gate V figures retain their historical red-claimed/blue-empirical mapping and are unchanged.

## Provenance / reproducibility

All source hashes, output hashes, array definitions, commands and self-check results are in
`provenance.json` (and summarized in `README.md`). Regenerate with:
`PYTHONPATH=src python3 verification/scripts/plot_post_release_comparison.py`.
"""


def build_readme(t23: Dict[str, Any], arrays: Dict[str, Any], outputs: Dict[str, str], provenance: Dict[str, Any]) -> str:
    m = t23["metrics"]
    return f"""# Post-release supplemental comparison figures (task-8)

Derived from the **frozen Gate V 50-pair primary outage evidence** (Gate V commit `93bee84`; report
SHA-256 `{provenance['sources']['gate_v_report_sha256']}`). Supplementary illustrations only: no
new verification endpoints, no new seeds, no filter rerun, no tuning; frozen Gate V outputs and the
released final report were not modified.

## Files

| File | Description | SHA-256 |
|---|---|---|
| `fig1_trial23_trajectory_comparison.png` | Trial 23 truth/MBKF/DLKF N/E trajectory map with outage-end error marks and inset zoom (PNG, 190 dpi) | `{outputs.get('fig1_png','')}` |
| `fig1_trial23_trajectory_comparison.pdf` | Same figure (vector PDF) | `{outputs.get('fig1_pdf','')}` |
| `fig2_50run_horizontal_error.png` | 2×1 DLKF (top) / MBKF (bottom) 50-run horizontal error, empirical 1σ, MBKF model-claimed 1σ (PNG, 180 dpi) | `{outputs.get('fig2_png','')}` |
| `fig2_50run_horizontal_error.pdf` | Same figure (vector PDF) | `{outputs.get('fig2_pdf','')}` |
| `captions.md` | Captions, formulas, definitions and reconstruction caveats | `{outputs.get('captions','')}` |
| `provenance.json` | Source/output hashes, commands, self-checks, selection rule, array definitions | self-referential hash reported in final message (see `provenance.json` for hashes of all other files) |

Regenerate (deterministic; output directory is the only write target):
```bash
PYTHONPATH=src python3 verification/scripts/plot_post_release_comparison.py \\
  --outdir artifacts/verification/post_release_comparison
```

## Key numbers

- **Trial 23** (`trial_seed 20023`, `geometry_seed 10002`): frozen 50 Hz outage maximum/outage-end
  horizontal error = **MBKF {m['MBKF']['frozen_50hz_max_2d_outage_m']:.4f} m**, **DLKF {m['DLKF']['frozen_50hz_max_2d_outage_m']:.4f} m**
  (frozen 10 Hz samples: {m['MBKF']['observed_10hz_max_2d_outage_m']:.4f} m / {m['DLKF']['observed_10hz_max_2d_outage_m']:.4f} m at `t=179.9 s`).
- **50-run empirical 2-D 1σ maxima:** MBKF {arrays['emp_conv'].max():.2f} m; DLKF {arrays['emp_learn'].max():.2f} m.
- **MBKF model-claimed 2-D 1σ maximum (mean over runs):** {arrays['model_mean'].max():.2f} m at `t={arrays['t'][int(np.argmax(arrays['model_mean']))]:.1f} s`.
- **Per-run horizontal error maxima (grey):** MBKF {arrays['h_conv'].max():.2f} m; DLKF {arrays['h_learn'].max():.2f} m.
- **Shared y-axis** used for both Figure 2 panels: 0–{provenance['figure2']['ylim_shared'][1]:.1f} m.

## Colour mapping

- **Figure 2 (50-run horizontal-error figure):** grey = individual runs; red = empirical 2-D 1σ;
  blue = MBKF model-claimed 2-D 1σ (MBKF panel only). This is the post-release mapping.
- **Figure 1 (trial-23 trajectory map):** black = deterministic truth; blue = MBKF; orange = DLKF;
  thick grey = truth path during the outage; gold star / × markers = truth/estimates at the 10 Hz
  outage peak. Figure 1 has no per-run/1σ series, so the grey/red/blue mapping does not apply to it.
- Historical Gate V figures keep their earlier red-claimed/blue-empirical mapping and are unchanged.

## Reconstruction caveat

Truth for Figure 1 was reconstructed deterministically from the frozen simulator configuration and
the exact trial/geometry seeds; the reconstructed dataset and data-only initialisation hashes match
the frozen trial-23 hashes exactly. Estimates were reconstructed as `truth − dp_fig` from frozen
Gate V 10 Hz error artifacts; no filter was rerun. Frozen 50 Hz metrics are reported as the exact
primary numbers; the 10 Hz trajectory sampling gives slightly smaller outage-end peaks
({m['MBKF']['observed_10hz_max_2d_outage_m']:.2f} m vs {m['MBKF']['frozen_50hz_max_2d_outage_m']:.2f} m for MBKF;
{m['DLKF']['observed_10hz_max_2d_outage_m']:.2f} m vs {m['DLKF']['frozen_50hz_max_2d_outage_m']:.2f} m for DLKF) and is shown transparently in the figure/annotations. Trial 23 is the
pre-declared closest-to-median paired outage-difference trial (tied with seed 20033 at 0.5432 m
from the median; trial 23 used as specified). The learned DLKF has no covariance matrix P; no
model-claimed 1σ curve is fabricated for it. See `captions.md` for formulas and definitions.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=str(ROOT / "artifacts" / "verification" / "post_release_comparison"))
    args = ap.parse_args()
    outdir = pathlib.Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    # --- input hashes before generation ---
    input_paths = [OUTAGE_CSV, PAIRED_CSV, OUTAGE_SUMMARY, FULLY_AIDED_SUMMARY, GATE_V_SUMMARY, GATE_V_REPORT,
                   SIM_CFG_PATH, CONV_CFG_PATH, LEARNED_CFG_PATH, CHECKPOINT, PROTOCOL, V06_APPROVAL,
                   D039_APPROVAL, ACTIVATION_RECORD]
    inputs_before = {rel(p): sha256(p) for p in input_paths}
    # --- checks / data ---
    paired_rows = read_csv_rows(PAIRED_CSV)
    assert len(paired_rows) == N_TRIALS
    sel = trial23_selection_check(paired_rows)
    t23 = reconstruct_trial23()
    arrays = load_50run_arrays()
    # --- figures ---
    fig1_png, fig1_pdf = make_fig1(t23, outdir)
    fig2_png, fig2_pdf = make_fig2(arrays, outdir)
    # --- inputs unchanged (read-only discipline) ---
    inputs_after = {rel(p): sha256(p) for p in input_paths}
    assert inputs_before == inputs_after, "frozen input hash changed during generation"
    # --- provenance + captions + README ---
    git = git_state()
    figdata_files = sorted(FIG_DIR.glob("trial*.npz"))
    figdata_manifest = {rel(f): sha256(f) for f in figdata_files}
    outputs_meta: Dict[str, str] = {}
    for key, p in (("fig1_png", fig1_png), ("fig1_pdf", fig1_pdf), ("fig2_png", fig2_png), ("fig2_pdf", fig2_pdf)):
        outputs_meta[key] = sha256(p)
    provenance: Dict[str, Any] = {
        "task": "task-8 — user-requested post-release supplemental comparison figures",
        "generated_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": rel(pathlib.Path(__file__)),
        "command": f"PYTHONPATH=src python3 {rel(pathlib.Path(__file__))} --outdir {rel(outdir)}",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "cwd": str(ROOT),
        },
        "git": git,
        "frozen_gate_v_commit": "93bee84",
        "post_release_spec_commit": "fced123",
        "sources": {
            "gate_v_report": rel(GATE_V_REPORT), "gate_v_report_sha256": inputs_before[rel(GATE_V_REPORT)],
            "gate_v_summary": rel(GATE_V_SUMMARY), "gate_v_summary_sha256": inputs_before[rel(GATE_V_SUMMARY)],
            "gate_v_commit": "93bee84",
            "outage_trials_csv": rel(OUTAGE_CSV), "outage_trials_csv_sha256": inputs_before[rel(OUTAGE_CSV)],
            "mc_paired_trials_csv": rel(PAIRED_CSV), "mc_paired_trials_csv_sha256": inputs_before[rel(PAIRED_CSV)],
            "mc_outage_summary": rel(OUTAGE_SUMMARY), "mc_outage_summary_sha256": inputs_before[rel(OUTAGE_SUMMARY)],
            "fully_aided_sim_summary": rel(FULLY_AIDED_SUMMARY),
            "fully_aided_sim_summary_sha256": inputs_before[rel(FULLY_AIDED_SUMMARY)],
            "sim_config": rel(SIM_CFG_PATH), "sim_config_sha256": inputs_before[rel(SIM_CFG_PATH)],
            "conventional_config": rel(CONV_CFG_PATH), "conventional_config_sha256": inputs_before[rel(CONV_CFG_PATH)],
            "learned_config": rel(LEARNED_CFG_PATH), "learned_config_sha256": inputs_before[rel(LEARNED_CFG_PATH)],
            "primary_30d_checkpoint": rel(CHECKPOINT), "primary_30d_checkpoint_sha256": inputs_before[rel(CHECKPOINT)],
            "protocol": rel(PROTOCOL), "protocol_sha256": inputs_before[rel(PROTOCOL)],
            "v06_approval": rel(V06_APPROVAL), "v06_approval_sha256": inputs_before[rel(V06_APPROVAL)],
            "d039_approval": rel(D039_APPROVAL), "d039_approval_sha256": inputs_before[rel(D039_APPROVAL)],
            "activation_record": rel(ACTIVATION_RECORD), "activation_record_sha256": inputs_before[rel(ACTIVATION_RECORD)],
            "figdata_files_count": len(figdata_manifest),
            "figdata_manifest": figdata_manifest,
        },
        "frozen_inputs_unchanged_during_generation": True,
        "trial23_selection": sel,
        "trial": {
            "trial_index": TRIAL_INDEX, "trial_seed": TRIAL_SEED, "geometry_seed": GEOMETRY_SEED,
            "outage_s": list(OUTAGE), "n_runs": N_TRIALS, "seed_range": list(SEED_RANGE),
            "dataset_sha256_reconstructed": t23["dataset_sha256_reconstructed"],
            "dataset_sha256_frozen": t23["dataset_sha256_frozen"],
            "dataset_hash_match": t23["dataset_hash_match"],
            "init_sha256_reconstructed": t23["init_sha256_reconstructed"],
            "init_sha256_frozen": t23["init_sha256_frozen"],
            "init_hash_match": t23["init_hash_match"],
            "truth_source": t23["truth_source"],
            "position_reconstruction": t23["position_reconstruction"],
            "metrics": t23["metrics"],
            "checks": {
                "dataset_hash_match": t23["dataset_hash_match"],
                "init_hash_match": t23["init_hash_match"],
                "t_fig_matches_imu_grid_10hz": True,
                "outage_peak_at_last_pre_gnss_10hz_sample": True,
                "50hz_metrics_ge_10hz_sampled_peak": True,
                "no_filter_rerun": True,
                "no_new_seeds": True,
            },
        },
        "figure1": {
            "outputs": {"png": rel(fig1_png), "pdf": rel(fig1_pdf)},
            "axes": {"x": "East [m] (local NED)", "y": "North [m] (local NED)", "aspect": "equal"},
            "trial": {"trial_seed": TRIAL_SEED, "geometry_seed": GEOMETRY_SEED},
            "error_definition": "e = truth - estimate (frozen convention); dp_fig = true - estimate",
            "max_outage_error_definition": "maximum horizontal error sqrt(dp_N^2+dp_E^2) for t in [120,180) s",
            "outage_end_error_definition": "frozen final_2d_error_m: horizontal error at last IMU sample before first post-outage GNSS update (t=179.98 s, 50 Hz)",
            "trajectory_sampling": "10 Hz frozen figdata (every 5th 50 Hz sample); peaks/outage-end exact values from frozen 50 Hz CSV",
            "color_mapping": "black = deterministic truth; blue = MBKF; orange = DLKF; thick grey = truth outage path; gold star / x = truth/estimates at 10 Hz outage peak. No per-run/1-sigma series; post-release grey/red/blue run/1-sigma mapping applies to Figure 2 only.",
        },
        "figure2": {
            "outputs": {"png": rel(fig2_png), "pdf": rel(fig2_pdf)},
            "layout": "2x1; top (2,1,1) = DLKF; bottom (2,1,2) = MBKF",
            "n_runs": N_TRIALS,
            "time_s": {"start": float(arrays["t"][0]), "end": float(arrays["t"][-1]), "dt": float(arrays["t"][1] - arrays["t"][0]), "n": int(arrays["t"].size)},
            "outage_s": list(OUTAGE),
            "ylim_shared": [0.0, float((max(float(arrays["h_conv"].max()), float(arrays["h_learn"].max()), float(arrays["emp_conv"].max()), float(arrays["emp_learn"].max()), float(arrays["model_mean"].max())) * 1.04))],
            "definitions": {
                "grey": "h_i(t) = sqrt(dp_N,i(t)^2 + dp_E,i(t)^2), one grey line per frozen run i=1..50",
                "red": "sigma_emp(t) = sqrt(Var_i(dp_N,i(t)) + Var_i(dp_E,i(t))), sample variance across 50 runs, ddof=1",
                "blue": "sigma_model(t) = mean_i sqrt(P_NN,i(t) + P_EE,i(t)); conventional MBKF only; per-run sqrt(P_NN), sqrt(P_EE) from claimed_sigma_fig columns 0,1",
                "DLKF": "no covariance P; no blue/model-claimed 1-sigma line is fabricated; grey+red only; no NIS/NEES/consistency claim",
            },
            "empirical_2d_1sigma_max": {"MBKF": float(arrays["emp_conv"].max()), "DLKF": float(arrays["emp_learn"].max())},
            "model_claimed_2d_1sigma_max_mean_over_runs": float(arrays["model_mean"].max()),
            "per_run_error_max": {"MBKF": float(arrays["h_conv"].max()), "DLKF": float(arrays["h_learn"].max())},
            "seeds": arrays["seeds"],
            "geometry_counts": {str(k): int(v) for k, v in sorted(arrays["geom_counts"].items())},
            "color_mapping": "grey = individual runs; red = empirical 2-D 1-sigma; blue = MBKF model-claimed 2-D 1-sigma (MBKF panel only). Post-release mapping; historical Gate V figures unchanged.",
        },
        "color_mapping_note": "Figure 2 (50-run error figure): grey = runs; red = empirical 1-sigma; blue = MBKF model-claimed 1-sigma. Figure 1 (trajectory map) uses its own legend colours (black truth, blue MBKF, orange DLKF, thick grey outage truth path) and has no per-run/1-sigma series. Historical Gate V figures keep their earlier red-claimed/blue-empirical mapping and are unchanged.",
        "no_frozen_artifacts_modified": True,
        "no_final_report_or_readme_or_agents_modified": True,
    }
    captions_text = build_captions(t23, arrays, provenance)
    captions_path = outdir / "captions.md"
    captions_path.write_text(captions_text, encoding="utf-8")
    outputs_meta["captions"] = sha256(captions_path)
    # README needs output hashes; include provenance placeholder omitted (README does not list provenance hash).
    provenance["outputs"] = dict(outputs_meta)
    readme_text = build_readme(t23, arrays, outputs_meta, provenance)
    readme_path = outdir / "README.md"
    readme_path.write_text(readme_text, encoding="utf-8")
    outputs_meta["readme"] = sha256(readme_path)
    provenance["outputs"] = dict(outputs_meta)
    prov_path = outdir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    # final self-check summary
    print("POST-RELEASE COMPARISON FIGURES GENERATED")
    print(" trial 23 selection:", sel["rule"])
    print(" trial 23: diff", sel["trial23_paired_difference_m"], "median", sel["median_paired_difference_m"], "tie:", sel["tie_note"])
    print(" dataset hash match:", t23["dataset_hash_match"], "init hash match:", t23["init_hash_match"])
    for name in ("MBKF", "DLKF"):
        mm = t23["metrics"][name]
        print(f" {name}: frozen 50Hz max/outage-end {mm['frozen_50hz_max_2d_outage_m']:.4f} m / "
              f"{mm['frozen_50hz_outage_end_2d_m']:.4f} m; 10Hz peak {mm['observed_10hz_max_2d_outage_m']:.4f} m at t={mm['observed_10hz_last_outage_sample_t_s']} s")
    print(f" fig2 empirical 2D 1sigma max: MBKF {arrays['emp_conv'].max():.2f} m, DLKF {arrays['emp_learn'].max():.2f} m; model mean max {arrays['model_mean'].max():.2f} m")
    print(" outputs:")
    for k, p in (("fig1_png", fig1_png), ("fig1_pdf", fig1_pdf), ("fig2_png", fig2_png), ("fig2_pdf", fig2_pdf),
                 ("captions", captions_path), ("readme", readme_path), ("provenance", prov_path)):
        print(f"  {k}: {rel(p)} sha256={sha256(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
