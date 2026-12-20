# 30-D primary vs 31-D ablation/sensitivity pilot comparison (D040; task-7)

Owner: `ai-engineer`.  **D040 (lead decision; supersedes D006)** designates the
paper-consistent **30-D** model as the **primary verification candidate** and retains the
**31-D** CNN-scalar extension as a reported **ablation/sensitivity only**, with no
separate 50-pair run.  Both runs are **pilot-scale only** and use the same training
protocol, data seeds, validation seeds, optimizer/schedule, and CPU float64 path.  The
30-D primary bypasses the CNN (`30 features` only, no CNN parameters); the 31-D ablation
adds the CNN scalar (`[CNN scalar, 30 features]`).  No verification seeds were used.
Machine-readable evidence: `artifacts/logs/ai/pilot_comparison.json`, per-seed 120 s
metrics in each run's `validation_per_seed_120s.json`, and 300 s validation-seed
diagnostics in each run's `burnin_validation.json`.  Config basenames are retained;
header comments were corrected under D040 m-2 without changing YAML values (originals
and hashes are in the errata archive).

**M-1 sign erratum.** All reported errors and slopes use the frozen convention
`e = true − estimate` (contracts §3, D003, verification §4.4).  Earlier AI analog
outputs used `estimate − truth`; the sign was corrected in both `analyze_pilot.py`
scripts, `compare_pilots.py`, `float32_vs_float64_check.py` and the affected
summaries/docs.  Only signs of signed errors/slopes and mirrored CIs changed; magnitudes,
checks and conclusions are unchanged (no AI TOST/equivalence statistic).  Originals and
original/corrected SHA-256 hashes are in
`artifacts/logs/ai/errata_M1_estimate_minus_truth/`; historical estimate−truth slopes
are retained there and below only as clearly labelled history.  All reported slopes
use `e=true−estimate`.

## Runs

| run | role (D040) | input mode | params | training windows | epochs / steps | batch | wall (train+val) | best epoch | best validation loss |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `pilot_30d` | **primary verification candidate (paper-consistent)** | 30 (CNN bypass) | 2,152,252 | 100 × 60 s = 1.667 h | 80 / 160 | 50 | 1355.5 s (22.6 min) | 69 | **0.828773** |
| `pilot_31d` | ablation/sensitivity | 31 (CNN scalar + 30) | 2,154,845 | 100 × 60 s = 1.667 h | 80 / 160 | 50 | 1171.4 s (19.5 min) | 79 | **0.828322** |

* Same data/training seeds: geometry 2000–2099, trial 4000–4099; validation geometry
  9601–9606, trial 9701–9706.  Same D029 profile/constant-bias draws (same trial seeds).
  Same AI code SHA-256 `b1fbb69b...`; 30-D git HEAD `97f8552...`, 31-D git HEAD
  `f5acd39...` (other agents committed in between; AI source unchanged, `git_dirty=true`).
  Run-recorded 30-D config hash `c220cb95...` (current comment-corrected file hash
  `fe054418...`); run-recorded 31-D config hash `7e6d3717...` (current file hash
  `9f66056c...`).  The config comments were corrected under D040 m-2 without changing
  YAML values; originals/hashes are in the errata archive.
* 30-D wall time was longer; the machine was concurrently loaded during that run
  (per-epoch times inflated), so this is not a controlled timing comparison.  The 30-D
  run finished within the ≤25 min task budget.
* Checkpoints:
  * **Frozen verification candidate — 30-D primary:** `artifacts/checkpoints/ai/pilot_30d/best.pt`,
    SHA-256 `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`;
  * **31-D ablation/sensitivity:** `artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
    `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`.
  * Last/initial/artifact hashes: `artifacts/logs/ai/pilot_31d/artifact_hashes.txt`
    (31-D run files) and `artifacts/logs/ai/pilot_30d/artifact_hashes.txt` (30-D files
    plus the final comparison JSON/MD/script and per-seed metrics).

## Pre-registered 120 s validation (outage [60,90), stride 1; seeds 9601–9606/9701–9706)

Both initial (K_init) policies are behaviourally identical: 0.0 difference in aggregate
and per-seed validation loss (and all metrics), as expected for zero head weights with
the same K_init.  Best checkpoints:

| metric (validation seeds 9601–9606) | 30-D primary best | 31-D ablation best | paired 31-D − 30-D mean | 31-D better | 95% paired bootstrap CI of mean diff |
|---|---:|---:|---:|---:|---:|
| unweighted validation loss | 0.828773 | 0.828322 | **−0.000451** | 3/6 | [−0.078329, 0.060411] |
| outage 2D RMS [m] | 9.43244 | 9.11361 | −0.00266 | 3/6 | [−0.83982, 0.76352] |
| aided 2D RMS [m] | 0.67627 | 0.67301 | −0.00291 | 2/6 | [−0.01523, 0.00583] |
| loss position | 0.79114 | 0.79155 | +0.000414 | 3/6 | [−0.07192, 0.05729] |
| loss velocity | 0.03759 | 0.03673 | −0.000865 | 3/6 | [−0.00640, 0.00323] |
| loss attitude | 4.48e-5 | 4.44e-5 | ≈0 | 3/6 | [−1.3e-5, 1.3e-5] |

Other 120 s metrics (31-D ablation vs 30-D primary): outage 3D RMS 9.52693 vs 9.82917 m;
outage velocity 0.96653 vs 0.98928 m/s; outage attitude 0.00909 vs 0.01071 rad; aided
3D RMS 0.80857 vs 0.81104 m; aided velocity 0.09852 vs 0.09933 m/s; aided attitude
0.00954 vs 0.00902 rad.  All paired CIs on the pre-registered validation metrics include
zero.  The 31-D ablation validation loss is 0.05% lower and wins on 3/6 seeds — a
numerically tiny, non-significant difference.

## 300 s validation-seed analog (6 runs; post-pilot diagnostic, not the 50-pair gate)

| metric | 30-D primary best | 31-D ablation best |
|---|---:|---:|
| fully-aided [60,300) 2D RMS [m] | 0.63966 | 0.63819 |
| fully-aided [60,300) 3D RMS [m] | 0.77556 | 0.77475 |
| fully-aided [60,300) velocity 3D RMS [m/s] | 0.08970 | 0.08912 |
| fully-aided [60,300) geodesic attitude RMS [rad] | 0.02040 | 0.01726 |
| fully-aided max 2D error [m] | 1.57880 | 1.57572 |
| fully-aided mean slope N [m/s] (CI) | **+8.717e-5** ([−1.963e-4, 3.568e-4]) | +8.812e-5 ([−1.959e-4, 3.573e-4]) |
| fully-aided mean slope E [m/s] (CI) | **−3.966e-4** ([−7.700e-4, −7.125e-5]) | −3.959e-4 ([−7.696e-4, −6.954e-5]) |
| 300 s / 60 s-outage 2D RMS [m] | 40.848 | 39.843 |
| 300 s / 60 s-outage 3D RMS [m] | 43.282 | 42.368 |
| 300 s / 60 s-outage velocity 3D RMS [m/s] | 2.1998 | 2.1756 |
| 300 s / 60 s-outage attitude RMS [rad] | 0.0199 | 0.0167 |

Paired over the 6 validation seeds: 300 s aided 2D difference (31-D − 30-D) =
**−0.001039 m** (31-D lower on 6/6; bootstrap CI [−0.001227, −0.000874]) — a ~1 mm
difference, practically negligible; 300 s outage 2D difference = −0.8463 m (31-D lower
on 4/6; CI [−2.146, +0.441], includes 0).  Both best models pass all indicative
fully-aided magnitude thresholds (2D ≤1.0, 3D ≤1.5, velocity ≤0.20, attitude ≤0.03,
per-run 2D ≤2.0, max 2D ≤5.0, half-split drift) but **both fail the E-axis slope-CI
condition** on these 6 validation seeds — the warning applies to **both** the 30-D
primary and 31-D ablation models; the formal 50-pair gate is verification's.  Both 60 s
outage analogs are far worse than the 30 s-outage validation protocol, as expected from
the D035 out-of-distribution 60 s outage; neither is a 50-trial comparison claim.
All reported slopes use `e = true − estimate` (M-1 corrected).  Historical
estimate−truth E slopes were +3.97e-4 (30-D) and +3.96e-4 (31-D), with N signs flipped;
these are preserved only in the M-1 archive as clearly labelled history.

## Conclusion: D040 designation

**D040 adopted; the 31-D extension is not justified by this pilot.**  The 31-D
CNN-scalar extension and the 30-D paper-consistent model are statistically
indistinguishable on the pre-registered validation loss and on the outage/aided metrics
(all paired 95% CIs include zero); the 31-D best loss is only 0.05% lower, wins on 3/6
seeds, and the only paired difference with a CI excluding zero is a ≈1 mm 300 s aided 2D
RMS effect, which is practically negligible.  The 31-D model adds 2,593 parameters (the
CNN and one LSTM input column, ≈0.12%) and shows no meaningful performance gain; the
30-D configuration matches the paper's stated 1×30 LSTM input and is the simpler,
paper-consistent choice.  **D040 (lead decision; supersedes D006)** therefore designates
the 30-D model as the **primary verification candidate** (frozen checkpoint
`artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`) and retains the 31-D
CNN-scalar extension as a **reported ablation/sensitivity only** (checkpoint
`artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
`1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`), with no separate
50-pair run.  Both checkpoints and all results/hashes are preserved.  This conclusion is
limited to one training run per architecture, six validation seeds that were used for
model selection for both runs (not an independent test), 60 s t=0 training windows, and
pilot-scale training (D035); it does not rule out a small advantage under paper-scale
training.  The 6-seed 300 s fully-aided analog E-slope CI warning applies to both models.
No 30-D/31-D 50-pair runs have been performed; Gate C (critic audit) is active.  No further training is
launched here.
