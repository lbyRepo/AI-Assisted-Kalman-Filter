# 31-D primary vs 30-D ablation pilot comparison (task-7)

Owner: `ai-engineer`. Both runs are **pilot-scale only** and use the same training
protocol, data seeds, validation seeds, optimizer/schedule, and CPU float64 path.
The 31-D primary adds the CNN scalar (`[CNN scalar, 30 features]`); the 30-D ablation
bypasses the CNN (`30 features` only, no CNN parameters).  No verification seeds were
used.  Machine-readable evidence: `artifacts/logs/ai/pilot_comparison.json`,
per-seed 120 s metrics in each run's `validation_per_seed_120s.json`, and 300 s
validation-seed diagnostics in each run's `burnin_validation.json`.

## Runs

| run | input mode | params | training windows | epochs / steps | batch | wall (train+val) | best epoch | best validation loss |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `pilot_31d` | 31 (CNN scalar + 30) | 2,154,845 | 100 × 60 s = 1.667 h | 80 / 160 | 50 | 1171.4 s (19.5 min) | 79 | **0.828322** |
| `pilot_30d` | 30 (CNN bypass) | 2,152,252 | 100 × 60 s = 1.667 h | 80 / 160 | 50 | 1355.5 s (22.6 min) | 69 | **0.828773** |

* Same data/training seeds: geometry 2000–2099, trial 4000–4099; validation geometry
  9601–9606, trial 9701–9706.  Same D029 profile/constant-bias draws (same trial seeds).
  Same AI code SHA-256 `b1fbb69b...`; 31-D git HEAD `f5acd39...`, 30-D git HEAD
  `97f8552...` (other agents committed in between; AI source unchanged, `git_dirty=true`).
  31-D config hash `7e6d3717...`; 30-D config hash `c220cb95...`.
* 30-D wall time was longer; the machine was concurrently loaded during that run
  (per-epoch times inflated), so this is not a controlled timing comparison.  The 30-D
  run finished within the ≤25 min task budget.
* Checkpoints: `artifacts/checkpoints/ai/pilot_31d/best.pt` SHA-256
  `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`;
  `artifacts/checkpoints/ai/pilot_30d/best.pt` SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`.
  Last/initial/artifact hashes: `artifacts/logs/ai/pilot_31d/artifact_hashes.txt`
  (31-D run files) and `artifacts/logs/ai/pilot_30d/artifact_hashes.txt` (30-D files
  plus the final comparison JSON/MD/script and per-seed metrics).

## Pre-registered 120 s validation (outage [60,90), stride 1; seeds 9601–9606/9701–9706)

Both initial (K_init) policies are behaviourally identical: 0.0 difference in
aggregate and per-seed validation loss (and all metrics), as expected for zero head
weights with the same K_init.  Best checkpoints:

| metric (validation seeds 9601–9606) | 31-D best | 30-D best | 31-D − 30-D (paired mean) | 31-D better | 95% paired bootstrap CI of mean diff |
|---|---:|---:|---:|---:|---:|
| unweighted validation loss | 0.828322 | 0.828773 | **−0.000451** | 3/6 | [−0.078329, 0.060411] |
| outage 2D RMS [m] | 9.11361 | 9.43244 | −0.00266 | 3/6 | [−0.83982, 0.76352] |
| aided 2D RMS [m] | 0.67301 | 0.67627 | −0.00291 | 2/6 | [−0.01523, 0.00583] |
| loss position | 0.79155 | 0.79114 | +0.000414 | 3/6 | [−0.07192, 0.05729] |
| loss velocity | 0.03673 | 0.03759 | −0.000865 | 3/6 | [−0.00640, 0.00323] |
| loss attitude | 4.44e-5 | 4.48e-5 | ≈0 | 3/6 | [−1.3e-5, 1.3e-5] |

Outage 3D RMS 9.52693 vs 9.82917 m; outage velocity 0.96653 vs 0.98928 m/s; outage
attitude 0.00909 vs 0.01071 rad; aided 3D RMS 0.80857 vs 0.81104 m; aided velocity
0.09852 vs 0.09933 m/s; aided attitude 0.00954 vs 0.00902 rad.  All primary paired CIs
include zero.  The 31-D best validation loss is 0.05% lower and wins on 3/6 seeds — a
numerically tiny, non-significant difference.

## 300 s validation-seed analog (6 runs; post-pilot diagnostic, not the 50-pair gate)

| metric | 31-D best | 30-D best |
|---|---:|---:|
| fully-aided [60,300) 2D RMS [m] | 0.63819 | 0.63966 |
| fully-aided [60,300) 3D RMS [m] | 0.77475 | 0.77556 |
| fully-aided [60,300) velocity 3D RMS [m/s] | 0.08912 | 0.08970 |
| fully-aided [60,300) geodesic attitude RMS [rad] | 0.01726 | 0.02040 |
| fully-aided max 2D error [m] | 1.57572 | 1.57880 |
| fully-aided E-axis mean slope [m/s] (CI) | +3.96e-4 ([6.95e-5, 7.70e-4]) | +3.97e-4 ([7.13e-5, 7.70e-4]) |
| 300 s / 60 s-outage 2D RMS [m] | 39.843 | 40.848 |
| 300 s / 60 s-outage 3D RMS [m] | 42.368 | 43.282 |
| 300 s / 60 s-outage velocity 3D RMS [m/s] | 2.1756 | 2.1998 |
| 300 s / 60 s-outage attitude RMS [rad] | 0.0167 | 0.0199 |

Paired over the 6 validation seeds: 300 s aided 2D difference (31-D − 30-D) =
**−0.001039 m** (31-D lower on 6/6; bootstrap CI [−0.001227, −0.000874]) — a ~1 mm
difference, practically negligible; 300 s outage 2D difference = −0.8463 m (31-D lower
on 4/6; CI [−2.146, +0.441], includes 0).  Both best models pass all indicative
fully-aided magnitude thresholds (2D ≤1.0, 3D ≤1.5, velocity ≤0.20, attitude ≤0.03,
per-run 2D ≤2.0, max 2D ≤5.0, half-split drift) but **both fail the E-axis slope-CI
condition** on these 6 validation seeds (same marginal no-drift warning as the 31-D
pilot; formal 50-pair gate is verification's).  Both 60 s-outage analogs are far worse
than the 30 s-outage validation protocol, as expected from the D035 out-of-distribution
60 s outage; neither is a 50-trial comparison claim.

## Conclusion: is the 31-D extension justified?

**Not by this pilot.**  The 31-D CNN-scalar extension and the 30-D CNN-bypass ablation
are statistically indistinguishable on the pre-registered validation loss and on the
outage/aided metrics (all primary paired 95% CIs include zero); the 31-D best loss is
only 0.05% lower, wins on 3/6 seeds, and the only paired difference with a CI excluding
zero is a ≈1 mm 300 s aided 2D RMS effect, which is practically negligible.  The 31-D
model adds 2,593 parameters (the CNN and one LSTM input column, ≈0.12%) and shows no
meaningful performance gain; the 30-D configuration matches the paper's stated 1×30
LSTM input and is the simpler, paper-consistent choice.  This conclusion is limited to
one training run per architecture, six validation seeds that were used for model
selection for both runs (not an independent test), 60 s t=0 training windows, and
pilot-scale training (D035); it does not rule out a small advantage under paper-scale
training, but the burden of proof for the D006 31-D extension is not met at pilot scale.
Both checkpoints are delivered; the 31-D is the approved primary per D006 and remains
the verification candidate unless the lead/orchestrator chooses the 30-D checkpoint as
the paper-consistent configuration.  No further training is launched here.
