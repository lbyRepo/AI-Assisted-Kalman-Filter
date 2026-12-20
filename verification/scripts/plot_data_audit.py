#!/usr/bin/env python3
"""Data-audit sanity plots for the accessible i2Nav-Robot subset.

AUDIT ONLY: the reference truth is used here to characterise GNSS quality and the
constant evaluation-frame alignment.  It is never a filter input.  These plots
support the Gate V data-sanity evidence.
"""
from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import matplotlib

_MPL_CACHE = pathlib.Path(__file__).resolve().parents[2] / ".cache" / "mpl"
_MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CACHE))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))
import i2nav_prep as P  # noqa: E402
import protocol_constants as pc  # noqa: E402


def main() -> int:
    outdir = ROOT / "artifacts" / "verification" / "data_audit"
    outdir.mkdir(parents=True, exist_ok=True)
    for seq in pc.ALL_REAL_SEQUENCES:
        p = P.prepare_sequence(seq)
        t_g = p["gnss"]["t_gnss"]
        pg = p["gnss"]["p_ned_antenna"]
        std = p["gnss"]["gnss_std_ned"]
        off = np.asarray(p["frame_alignment"]["offset_ned_m"], dtype=float)
        lever = np.asarray(p["lever_arm_body"], dtype=float)
        tr = P.truth_at_times(p["truth_rel"], t_g, off)
        valid = tr["valid"]
        p_ant_truth = tr["pos_ned"] + np.einsum("nij,j->ni", tr["rot_nb"], lever)
        res = pg - p_ant_truth
        truth_t = p["truth_rel"][:, 0]
        truth_pos = p["truth_rel"][:, 1:4] + off[None, :]
        anchor = float(p["anchor_sow_s"])
        t_g_abs = t_g + anchor
        t0 = p["first_valid_gnss_time_rel"]
        t1 = t0 + 300.0
        t0_abs, t1_abs = anchor + t0, anchor + t1
        fig, ax = plt.subplots(3, 1, figsize=(11.0, 10.0))
        # trajectory
        ax[0].plot(truth_pos[:, 1], truth_pos[:, 0], color="0.25", lw=1.2, label="reference truth (MM/INS or GNSS/INS)")
        ax[0].scatter(pg[:, 1], pg[:, 0], s=3, color="#1f77b4", alpha=0.45, label="OEM7 GNSS positions (NED)")
        ax[0].set_xlabel("East [m]")
        ax[0].set_ylabel("North [m]")
        ax[0].set_title(f"{seq} — {p['truth_type']} truth; "
                        f"{'qualified' if seq in pc.QUALIFIED_REAL_SEQUENCES else 'stress-only (degraded GNSS)'}")
        ax[0].grid(alpha=0.25)
        ax[0].legend(fontsize=8)
        # Limit the trajectory panel to the reference extent; gross GNSS outliers are
        # shown in the residual panel and would otherwise dominate the autoscale.
        xmin, xmax = float(truth_pos[:, 1].min()), float(truth_pos[:, 1].max())
        ymin, ymax = float(truth_pos[:, 0].min()), float(truth_pos[:, 0].max())
        margin = max(xmax - xmin, ymax - ymin) * 0.1 + 1.0
        ax[0].set_xlim(xmin - margin, xmax + margin)
        ax[0].set_ylim(ymin - margin, ymax + margin)
        ax[0].set_aspect("equal", adjustable="box")
        ax[0].text(0.01, 0.01, "axis limited to reference extent; gross GNSS outliers are in the residual panel",
                   transform=ax[0].transAxes, fontsize=6.5, color="0.35")
        # residual vs truth (audit)
        for k, col in enumerate(["#1f77b4", "#2ca02c", "#d62728"]):
            ax[1].plot(t_g_abs[valid], res[valid, k], color=col, lw=0.6, alpha=0.8, label=["N", "E", "D"][k])
        ax[1].set_yscale("symlog", linthresh=1.0)
        ax[1].set_ylabel("GNSS antenna − truth antenna [m]")
        ax[1].set_xlabel("GPS SOW [s]")
        ax[1].set_title("Audit residual vs aligned reference truth (outliers visible; not a filter input)")
        ax[1].grid(alpha=0.25)
        ax[1].legend(fontsize=8, ncol=3)
        # reported std
        for k, col in enumerate(["#1f77b4", "#2ca02c", "#d62728"]):
            ax[2].plot(t_g_abs, std[:, k], color=col, lw=0.7, label=["std N", "std E", "std D"][k])
        ax[2].set_yscale("log")
        ax[2].set_ylabel("reported GNSS std [m]")
        ax[2].set_xlabel("GPS SOW [s]")
        ax[2].set_title("OEM7 reported standard deviations (metadata only; used for the constant R)")
        ax[2].grid(alpha=0.25)
        ax[2].legend(fontsize=8, ncol=3)
        for a in ax:
            a.axvspan(t0_abs, t1_abs, color="#f6c7a0", alpha=0.25, lw=0)
        ax[1].text(0.01, 0.02, "shaded: pre-registered 300 s pilot window", transform=ax[1].transAxes,
                   fontsize=7, color="0.3")
        fig.suptitle(f"i2Nav data audit — {seq} (audit only; reference used for checks)", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out = outdir / f"{seq}_data_audit.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
