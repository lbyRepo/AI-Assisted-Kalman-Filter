# Post-release supplemental comparison figures (task-8)

Derived from the **frozen Gate V 50-pair primary outage evidence** (Gate V commit `93bee84`; report
SHA-256 `727975f1dea0ef3957bf170fdefe7a63100cd6d62884a95206e408b13891f33a`). Supplementary illustrations only: no
new verification endpoints, no new seeds, no filter rerun, no tuning; frozen Gate V outputs and the
released final report were not modified.

## Files

| File | Description | SHA-256 |
|---|---|---|
| `fig1_trial23_trajectory_comparison.png` | Trial 23 truth/MBKF/DLKF N/E trajectory map with outage-end error marks and inset zoom (PNG, 190 dpi) | `56028978618cbccecda1e0d657511e5f19dd9e9c48dcaeef88820d58ad338656` |
| `fig1_trial23_trajectory_comparison.pdf` | Same figure (vector PDF) | `5a2e8b8b509588015b4143b24664c056be696124204e1ffbbbc0ed380ff87ce1` |
| `fig2_50run_horizontal_error.png` | 2×1 DLKF (top) / MBKF (bottom) 50-run horizontal error, empirical 1σ, MBKF model-claimed 1σ (PNG, 180 dpi) | `3294fbe7ca84044389965e7fd8314b1dbe76ff9d342183e10f9df88d68589412` |
| `fig2_50run_horizontal_error.pdf` | Same figure (vector PDF) | `2c9b4dce711607d899000c006f2445516dfc2926aed0a6d2b0f139ed12ce375d` |
| `captions.md` | Captions, formulas, definitions and reconstruction caveats | `19ac97000b69881e2f4322767d2471ec1f3dbbfdaee003c4a826a7d4d2948014` |
| `provenance.json` | Source/output hashes, commands, self-checks, selection rule, array definitions | self-referential hash reported in final message (see `provenance.json` for hashes of all other files) |

Regenerate (deterministic; output directory is the only write target):
```bash
PYTHONPATH=src python3 verification/scripts/plot_post_release_comparison.py \
  --outdir artifacts/verification/post_release_comparison
```

## Key numbers

- **Trial 23** (`trial_seed 20023`, `geometry_seed 10002`): frozen 50 Hz outage maximum/outage-end
  horizontal error = **MBKF 34.9558 m**, **DLKF 69.2444 m**
  (frozen 10 Hz samples: 34.7968 m / 68.9871 m at `t=179.9 s`).
- **50-run empirical 2-D 1σ maxima:** MBKF 56.16 m; DLKF 97.23 m.
- **MBKF model-claimed 2-D 1σ maximum (mean over runs):** 31.55 m at `t=179.9 s`.
- **Per-run horizontal error maxima (grey):** MBKF 122.23 m; DLKF 182.84 m.
- **Shared y-axis** used for both Figure 2 panels: 0–190.1 m.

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
(34.80 m vs 34.96 m for MBKF;
68.99 m vs 69.24 m for DLKF) and is shown transparently in the figure/annotations. Trial 23 is the
pre-declared closest-to-median paired outage-difference trial (tied with seed 20033 at 0.5432 m
from the median; trial 23 used as specified). The learned DLKF has no covariance matrix P; no
model-claimed 1σ curve is fabricated for it. See `captions.md` for formulas and definitions.
