#!/usr/bin/env python3
"""Generate Allan-deviation evidence for the ADIS16465-class and BNO055-class
simulated IMU profiles.

For each profile:
  * simulate a long static noise series (white + stationary Gauss-Markov),
    compute overlapping Allan deviation per axis, and estimate ARW/VRW and the
    GM bias-instability stationary sigma;
  * simulate a 300 s bias series including on/off step bias and turn-on bias
    and plot the generated bias against time (steps visible);
  * save a 2x2 figure under artifacts/verification and a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dlkf.nav.allan import allan_deviation, estimate_arw, estimate_bi
from dlkf.nav.config import ImuProfile
from dlkf.nav.imu import generate_static_error_series

PROFILES = [
    ("adis16465", ROOT / "configs" / "nav_imu_adis16465.yaml",
     {"arw": (0.5, 5.0), "bi_tau_factors": (0.5, 8.0)}),
    ("bno055", ROOT / "configs" / "nav_imu_bno055.yaml",
     {"arw": (0.2, 2.0), "bi_tau_factors": (0.5, 8.0)}),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--rate-hz", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--outdir", type=Path, default=ROOT / "artifacts" / "verification")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / args.rate_hz
    n = int(round(args.hours * 3600.0 / dt))
    summary = {
        "rate_hz": args.rate_hz,
        "hours": args.hours,
        "seed": args.seed,
        "dt": dt,
        "profiles": {},
    }
    for name, path, opts in PROFILES:
        profile = ImuProfile.from_yaml(path)
        series = generate_static_error_series(
            profile, n, dt, seed=args.seed, include_step=False, include_turn_on=False
        )
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f"{name}: {args.hours:g} h static error simulation at {args.rate_hz:g} Hz (seed {args.seed})",
                     fontsize=11)
        prof_summary = {"profile_path": str(path), "name": profile.name, "sensors": {}}
        for col, (which, spec) in enumerate([("gyro", profile.gyro), ("accel", profile.accel)]):
            x = series[which]["total"]
            taus, adev = allan_deviation(x, dt)
            ax = axes[0, col]
            for axis in range(3):
                ax.loglog(taus, adev[:, axis], label=f"axis {axis}", lw=1.0)
            arw = [estimate_arw(taus, adev[:, k], *opts["arw"]) for k in range(3)]
            bi = [
                estimate_bi(taus, adev[:, k], spec.gm_tau_s, *opts["bi_tau_factors"], arw=arw[k])
                for k in range(3)
            ]
            unit = "rad/s/sqrt(s)" if which == "gyro" else "m/s/sqrt(s)"
            ax.set_xlabel("averaging time tau [s]")
            ax.set_ylabel("Allan deviation")
            ax.grid(True, which="both", alpha=0.3)
            ax.set_title(
                f"{name} {which} Allan deviation\n"
                f"ARW median est/cfg = {np.median(arw):.3e}/{spec.white_noise_density:.3e} {unit}; "
                f"BI median est/cfg = {np.median(bi):.3e}/{spec.bias_instability:.3e}",
                fontsize=8,
            )
            # configured ARW slope reference (white-noise-limited region)
            sel = (taus >= opts["arw"][0] * 0.5) & (taus <= opts["arw"][1] * 2.0)
            if np.any(sel):
                ax.loglog(taus[sel], spec.white_noise_density / np.sqrt(taus[sel]), "k--", lw=1.2,
                          label="N_cfg/sqrt(tau)")
            tau_c = spec.gm_tau_s
            ax.axvline(1.89 * tau_c, color="gray", ls=":", lw=1.0)
            ax.axhline(0.664 * spec.bias_instability, color="gray", ls="-.", lw=1.0,
                       label="0.664*BI_cfg (GM peak)")
            ax.legend(fontsize=7, loc="best")
            prof_summary["sensors"][which] = {
                "configured_arw": spec.white_noise_density,
                "estimated_arw_per_axis": arw,
                "estimated_arw_median": float(np.median(arw)),
                "configured_bias_instability": spec.bias_instability,
                "estimated_bias_instability_per_axis": bi,
                "estimated_bias_instability_median": float(np.median(bi)),
                "gm_tau_s": tau_c,
                "white_noise_limited_tau_window": list(opts["arw"]),
                "allan_peak_factor": 0.664,
                "allan_peak_tau_factor": 1.89,
            }
        # short bias series with steps/turn-on for visibility
        short = generate_static_error_series(
            profile, int(round(300.0 / dt)), dt, seed=args.seed + 1,
            include_step=True, include_turn_on=True,
        )
        prof_summary["short_bias_demo"] = {
            "duration_s": 300.0,
            "seed": args.seed + 1,
            "turn_on_draw_accel": [float(x) for x in short["turn_on_draw"]["accel"]],
            "turn_on_draw_gyro": [float(x) for x in short["turn_on_draw"]["gyro"]],
            "note": "bias panel = GM + on/off step + fixed/random constant turn-on; Allan ARW/BI series above excluded step/turn-on",
        }
        for col, which in enumerate(["gyro", "accel"]):
            ax = axes[1, col]
            t = np.arange(short[which]["bias_total"].shape[0]) * dt
            for axis in range(3):
                ax.plot(t, short[which]["bias_total"][:, axis], lw=0.9, label=f"axis {axis} bias")
                ax.plot(t, short[which]["step"][:, axis], lw=0.7, ls="--", alpha=0.7,
                        label=f"axis {axis} step")
            ax.set_xlabel("time [s]")
            ax.set_ylabel("bias component (SI)")
            ax.set_title(f"{name} {which} bias: GM + on/off step + turn-on (300 s)", fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6, ncol=2, loc="best")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        out = args.outdir / f"nav_allan_{name}.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        prof_summary["figure"] = str(out)
        summary["profiles"][name] = prof_summary
        print(f"wrote {out}")
    with open(args.outdir / "nav_allan_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {args.outdir / 'nav_allan_summary.json'}")


if __name__ == "__main__":
    main()
