#!/usr/bin/env python3
"""Diagnostic plot for task-9 nav consistency investigation (not a Gate V figure)."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "logs" / "nav_consistency_investigation"
F = json.loads((OUT / "frozen_fig2_decomposition.json").read_text())
C = np.load(OUT / "frozen_blue_red_curves.npz")
A = json.loads((OUT / "dev_outage_ablation.json").read_text())
t = C["t_fig"]
red = C["red"]; blue = C["blue"]; bp = C["blue_pooled"]

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5})
fig, ax = plt.subplots(2, 2, figsize=(13.0, 9.2))
fig.suptitle("Task-9 diagnostic (nav-engineer): MBKF model 1σ vs empirical 1σ in frozen Figure 2 + dev outage ablation — DIAGNOSTIC, NOT GATE V", fontsize=9.5)

# A: curves
a = ax[0, 0]
a.axvspan(120, 180, color="0.88", label="outage [120,180) s")
a.plot(t, red, color="crimson", lw=1.6, label="empirical 2-D 1σ (red, ddof=1)")
a.plot(t, blue, color="royalblue", lw=1.6, label="MBKF model-claimed 1σ (blue, mean √(P_NN+P_EE))")
a.plot(t, bp, color="royalblue", lw=1.0, ls="--", label="√(mean(P_NN+P_EE))")
a.plot(t, C["rms_about_zero"], color="0.35", lw=1.0, ls=":", label="error RMS about zero")
a.set_xlim(0, 300); a.set_ylabel("horizontal 1σ / RMS [m]")
a.set_title("A. Frozen 50-run Figure 2 curves")
a.annotate(f"t=179.9 s: red {F['peak']['red_empirical_ddof1_m']:.2f} m\nblue {F['peak']['blue_mean_sqrt_m']:.2f} m (ratio {F['peak']['ratio_red_over_blue']:.2f})",
           xy=(179.9, F['peak']['red_empirical_ddof1_m']), xytext=(205, 43),
           fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
a.legend(fontsize=7.2, loc="upper left"); a.grid(alpha=0.25)

# B: variance ratios vs time (centered ddof1 / mean P)
b = ax[0, 1]
conv = None
import pandas as pd
from pathlib import Path as _P
# Reload needed arrays quickly from frozen curves npz? only curves saved; recompute per-axis ratios from figdata
FIG = ROOT / "artifacts" / "verification" / "mc" / "figdata" / "outage"
sigs=[]; errs=[]; tt=None
for f in sorted(FIG.glob("trial*_conventional.npz")):
    d=np.load(f,allow_pickle=True)
    if tt is None: tt=d["t_fig"]
    errs.append(d["dp_fig"][:,:3]); sigs.append(d["claimed_sigma_fig"][:,:9])
errs=np.stack(errs); sigs=np.stack(sigs)
for j,nm,col in ((0,"N","tab:blue"),(1,"E","tab:orange"),(2,"D","tab:green")):
    ratio=(errs[:,:,j].var(axis=0,ddof=1))/(sigs[:,:,j]**2).mean(axis=0)
    b.plot(tt, ratio, lw=1.2, color=col, label=f"{nm} axis")
rad=(errs[:,:,0].var(axis=0,ddof=1)+errs[:,:,1].var(axis=0,ddof=1))/((sigs[:,:,0]**2+sigs[:,:,1]**2).mean(axis=0))
b.plot(tt, rad, lw=2.0, color="black", label="2-D radial (N+E)")
b.axvspan(120,180,color="0.88"); b.axhline(1.0,color="0.4",ls="--",lw=0.9)
b.set_yscale("log"); b.set_xlim(0,300); b.set_ylabel("empirical var / mean claimed P  (log)")
b.set_title("B. Variance ratio vs time: outage-specific inflation")
b.legend(fontsize=7.2, loc="upper left"); b.grid(alpha=0.25, which="both")

# C: per-geometry peak
c = ax[1, 0]
geos = sorted(F["peak"]["per_geometry"], key=lambda x:int(x))
emp=[F["peak"]["per_geometry"][g]["empirical_std_ddof1_m"] for g in geos]
mod=[F["peak"]["per_geometry"][g]["model_blue_mean_m"] for g in geos]
x=np.arange(len(geos)); w=0.36
c.bar(x-w/2, emp, w, color="crimson", label="empirical std (n=10/geom)")
c.bar(x+w/2, mod, w, color="royalblue", label="mean model √(P_NN+P_EE)")
for i,g in enumerate(geos):
    c.text(i, max(emp[i],mod[i])+2.0, f"{emp[i]/mod[i]:.2f}×", ha="center", fontsize=8)
c.set_xticks(x); c.set_xticklabels(geos); c.set_ylim(0, max(emp)*1.16)
c.set_ylabel("peak horizontal 1σ at t=179.9 s [m]")
c.set_title("C. Frozen per-geometry peak: P ≈ 30–32 m while empirical varies")
c.legend(fontsize=7.2, loc="upper left"); c.grid(axis="y", alpha=0.25)

# D: dev ablation peak curves
d = ax[1, 1]
order=["full","step_only","no_gm","no_constant","no_step","constant_only","gm_only","white_only"]
labels={"full":"full","step_only":"step only","no_gm":"no GM","no_constant":"no D029 const","no_step":"no step","constant_only":"D029 const only","gm_only":"GM only","white_only":"white only"}
rr=[A["rows"][m]["peak_red_m"] for m in order]; bb=[A["rows"][m]["peak_blue_m"] for m in order]
x=np.arange(len(order)); w=0.36
d.bar(x-w/2, rr, w, color="crimson", label="empirical 2-D 1σ")
d.bar(x+w/2, bb, w, color="royalblue", label="model-claimed 1σ")
for i,m in enumerate(order):
    d.text(i, max(rr[i],bb[i])+2.0, f"{A['rows'][m]['peak_ratio']:.2f}×", ha="center", fontsize=7.2)
d.set_xticks(x); d.set_xticklabels([labels[m] for m in order], rotation=22, ha="right", fontsize=7.3)
d.set_ylim(0, max(rr)*1.16); d.set_ylabel("peak horizontal 1σ at t=179.9 s [m]")
d.set_title("D. Dev (n=11) outage ablation: on/off step bias dominates")
d.legend(fontsize=7.2, loc="upper right"); d.grid(axis="y", alpha=0.25)

fig.tight_layout(rect=[0,0,1,0.96])
out = OUT / "fig2_consistency_diagnostic.png"
fig.savefig(out, dpi=160)
print("wrote", out)
