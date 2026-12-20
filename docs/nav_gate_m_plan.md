# Gate M mechanism investigation — preparation and frozen-evidence analysis

Owner: nav-engineer.  Status: **preparation**, not the final Gate M report.
Task-6 has not been claimed: it is assigned by the lead after Gate V / task-5
completes.  This note uses only the frozen Gate V evidence under
`artifacts/verification/mc/`, the frozen 30-D checkpoint, the frozen D032
conventional baseline and existing AI/AI-validation/critic artifacts.  **No new
simulations, no training, no tuning, no new verification seeds, and no edits to
verification/AI files were made for this preparation.**

Machine-readable frozen-evidence summary:
`artifacts/logs/nav_gate_m_frozen_analysis.json` (independent recomputation;
all summary-aggregate checks pass), produced by
`scripts/nav_gate_m_frozen_analysis.py`.

## 1. Framing (binding)

The primary 50-pair result is an **honest negative for this pilot-scale 30-D
model under the OOD 300 s / 60 s-outage protocol** (80 epochs, t=0-only 60 s
training, D035), **not a refutation of the paper's paper-scale claim**.  The
primary result is frozen and must be preserved exactly: no rerun, no retuning,
no architecture swap and no post-hoc change.  A larger retraining effort would
require a separate lead-approved pre-registered follow-up after Gate M; it is
not part of this investigation.

## 2. What the frozen Gate V evidence already establishes

Primary (50 paired verification trials, outage [120,180)):

| quantity | conventional (D032) | learned (frozen 30-D) |
|---|---:|---:|
| mean 2D RMS over outage | 19.955 m | 36.145 m |
| mean 3D RMS over outage | 21.31 m | 38.18 m |
| mean velocity RMS over outage | 1.126 m/s | 1.935 m/s |
| mean attitude RMS over outage | 0.00784 rad | 0.02031 rad |
| mean pre-outage aided 2D RMS [60,120) | 0.217 m | 0.635 m |
| mean reacquisition time | 0.18 s | 1.60 s |
| mean max 2D error | 49.64 m | 88.32 m |
| per-trial wins | 37 | 13 |

- Paired learned−conventional 2D difference: **+16.19 m** (trial 95% CI
  [10.56, 21.87]; cluster CI [9.64, 22.97]); win rate 13/50.  Reacquisition
  difference: paired mean +1.42 s, median +1.00 s.
- Zero policy calls inside the outage; independent filter implementations share
  one mechanization/propagation core.  Both filters pass v0.6 fully-aided
  admissibility.
- Fully aided 50-pair (300 s, scored 60–300 s): conventional vs learned
  2D **0.223 vs 0.638 m**, 3D **0.281 vs 0.782 m**, velocity **0.0544 vs
  0.0905 m/s**, attitude **0.004558 vs 0.028005 rad** (6.1×).  The learned
  attitude error is close to the 0.03 rad admissibility threshold.
- Learned is worse in **all five held-out geometry clusters** (paired mean
  differences +4.7 to +26.0 m; learned wins 1–4 of 10 per cluster).  The
  negative result is systematic, not an outlier cluster.
- Conventional fully-aided NIS mean 6.55 is in band, but 15-D NEES mean 43.67
  and tail 0.412 fail (mandatory diagnostic).  D032 remains the final frozen
  baseline; D038 failed to find a consistent, fair replacement.  This is a known
  model-class limitation of the baseline, not evidence of unfair baseline tuning.

Frozen time-window analysis from `figdata` (10 Hz error arrays) reinforces the
pre-outage/outage picture:

| window/filter | conventional | learned |
|---|---:|---:|
| fully aided 60–120 s: pos2d / att | 0.216 m / 0.0046 rad | 0.635 m / 0.0126 rad |
| fully aided 120–240 s: att | 0.0044 rad | 0.0221 rad |
| fully aided 240–300 s: att | 0.0033 rad | 0.0317 rad |
| outage run pre 60–120 s: pos2d / att | 0.216 m / 0.0046 rad | 0.635 m / 0.0125 rad |
| outage start (120–121 s): pos2d / att | 0.205 m / 0.0043 rad | 0.615 m / 0.0159 rad |
| outage end (179–180 s): pos2d / att | 48.48 m / 0.0111 rad | 86.31 m / 0.0245 rad |
| outage (120–180 s): pos2d / att | 19.91 m / 0.0078 rad | 36.07 m / 0.0203 rad |
| post-outage 180–240 s: pos2d / att | 0.262 m / 0.0048 rad | 1.383 m / 0.0443 rad |

The learned filter is already worse when aided, its attitude error grows over
the 300 s horizon (0.0126 → 0.0221 → 0.0317 rad in the three windows) while
conventional attitude error stays flat, and its outage degradation starts from
a worse state.  Because there are no policy calls during an outage, only the
state at outage start, the **held** correction and the propagation model can
differ in that interval.

## 3. Training adequacy and D035 distribution shift

Frozen AI records for the D040 primary (checkpoint SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`,
2,152,252 parameters, input mode 30, CNN bypassed):

- 100 training windows × 60 s, all t=0 starts (mid-trajectory starts were
  dropped after data-only alignment failed) = **1.667 h** simulated training
  data, 80 epochs, 160 optimizer steps, batch 50; wall 1355 s CPU float64.
  Paper-scale reference is 8 h × 500 epochs; **not run** (`paper_scale=false`).
- Training windows 20 s warm-up, 60 s from epoch 40; outage augmentation only
  from epoch 40 with durations **10–30 s**.  Validation is 120 s with a 30 s
  outage [60,90), six dev seeds 9601–9606/9701–9706.
- Verification is 300 s with a 60 s outage [120,180), late trajectory
  manoeuvres and 1 Hz update stride.  The outage is 2× the longest training
  outage and the horizon is 5× training; the start at 120 s and late manoeuvres
  are out of the training distribution.
- The learned model's own 6-seed 300 s/60 s validation analog gives **40.85 m**
  2D outage RMS (initial/K_init policy: **186.21 m**), while its 120 s/30 s
  validation gives **9.43 m** (initial: 29.27 m).  Gate V's 50-pair learned
  outage mean, **36.14 m**, is consistent with the 300 s/60 s validation analog
  and not an artifact of the verification seed set.  (The conventional baseline
  on its own D032 validation seeds 9004–9008 had mean 23.5 m; not the same
  seeds, so this is contextual, not a paired test.)
- The fully-aided 300 s validation analog (6 seeds) gives learned **0.6397 m**
  2D and **0.0204 rad** attitude (initial: 0.6919 m/0.0340 rad); Gate V gives
  learned 0.6384 m/0.0280 rad.  Thus the learned fully-aided deficit is stable
  across dev/validation and held-out seeds; it is not solely a final-run
  anomaly.

## 4. Working mechanism hypotheses (ranked; to be quantified)

1. **Pilot-scale training adequacy + D035 OOD (high confidence).**  The model
   was trained on 1.667 h / 80 epochs, 60 s t=0 windows, 10–30 s outages and
   saw neither 60 s outages nor a 300 s horizon with late manoeuvres.  The
   validation→verification gap for learned outage error (9.43 m in-distribution
   vs 40.85 m 300 s/60 s analog vs 36.14 m Gate V) is large and directly
   consistent with scale/distribution, not with an implementation failure.
2. **No learned bias states / limited persistent correction (medium-high).**
   The learned filter has only `[dp, dv, dpsi]`, no bias states.  Its 6-D IMU
   correction is a per-update policy output, then **held** across the outage.
   The frozen checkpoint's correction-head biases are small (accel
   ≈ [-0.00093,-0.00053,0.00139] m/s²; gyro ≈ [6.3e-5,1.4e-5,1.2e-4] rad/s);
   critic diagnostics report correction magnitude about 1.1e-3–1.6e-3 on a dev
   rollout.  The initial policy's gain is K_init with position diagonal 0.973 and
   velocity diagonal 0.990; the trained checkpoint's gain-head bias is position
   ≈0.900–0.907 and velocity ≈0.939–0.964 with attitude rows up to 0.0145 (head
   bias only; input-dependent head weights vary).  D029 random constant draws and on/off step amplitudes can be up to
   ±0.02 m/s² and ±0.0002 rad/s (stress bounds).  A per-run residual bias of
   order 1e-4 rad/s is enough to explain tens of milliradians of attitude drift
   over 100 s, matching the learned late-window growth; the conventional
   15-state filter has bias states with high Q to adapt, whereas the learned
   filter must rely on the policy correction.
3. **Training objective / selection and weaker attitude tracking
   (medium-high for the fully-aided deficit).**  Training uses adaptive
   smooth-L1 weights; the selection metric is the unweighted validation total,
   which is dominated by position (best-validation components: position 0.791,
   velocity 0.0376, attitude 4.5e-5).  Critic analysis records that the
   adaptive inverse-EMA attitude weight exceeds the clip and is underweighted
   ~60×.  The selected epoch 69 is the overall-loss minimum but is not the
   minimum for aided attitude (epoch 64), aided 2D (54), outage 2D (74) or
   outage attitude (39) in the validation history.  Learned fully-aided
   attitude error is 6.1× conventional and grows late; this is a plausible
   contribution to both fully-aided and outage errors.
4. **Outage-start state + held correction + OOD propagation (medium; causal
   decomposition pending).**  At outage start the learned filter already has
   ~3× larger pre-outage position error and ~3.6× larger attitude error; it
   reaches 86.3 m mean 2D error at outage end vs 48.5 m for conventional.
   Freezing/zeroing the correction and gain interventions will quantify how
   much of this is carried state, gain choice, policy correction, or the
   unmodelled bias during outage.
5. **Baseline known limitation (context, not cause).**  D032 has high bias Q,
   NIS consistent but NEES inconsistent; D038's consistency regrid failed.
   The learned filter loses even to this known model-deficient baseline, so
   the negative result cannot be explained away as an unfairly perfect oracle.
6. **Implementation/leakage defect (currently ruled out by frozen evidence;
   final dev/validation replay planned).**  Independent recomputation of Gate V
   aggregates from trial-level rows matches the frozen summaries; policy calls
   inside outages are zero; the primary checkpoint hash/config/no-seed-leakage
   checks are recorded by the run and critic audits; the 30-D primary has no
   CNN; reference data are used only for loss/scoring.  No implementation or
   leakage defect has been found.  A deterministic dev/validation replay with
   the frozen checkpoint (after task-6 assignment) will close the reproduction
   requirement; it will not use verification seeds.

## 5. Planned mechanism experiments (after task-6 assignment)

Constraints: no retraining, no tuning, no architecture swap, no new
verification seeds, no modification of the primary result or frozen
verification/AI files.  Use **dev/validation seeds only** — proposed primary
set: the six AI validation pairs 9601–9606/9701–9706 (same seeds as the
existing 30-D 300 s analog); optional secondary set: D032 validation pairs
9004–9008/9304–9308.  Same 300 s fully-aided and 300 s/60 s-outage protocols;
data-only initialization; gate disabled.  No new 50-pair primary run.

**Policy intervention matrix.**  Operational definitions are proposed here and
flagged for orchestrator/critic confirmation before execution; they are
diagnostic variants, not new primary results:

1. `learned_normal`: frozen 30-D checkpoint (learned gain and correction).
2. `K_init`: frozen initial checkpoint (`K_init` constant gain, correction 0).
3. `freeze_gain`: replace the learned gain with constant `K_init` gain while
   retaining the learned correction and hidden updates; isolates gain
   adaptation/degradation from correction.
4. `zero_correction`: retain learned gain but force the 6-D IMU correction to
   zero; isolates whether the learned correction helps or hurts during fully
   aided and when held through the outage (normal-mode held correction = last
   pre-outage value; zero-correction variant holds zero).
5. `zero_policy`: zero gain and zero correction (pure propagation from the
   data-only initial state; negative control).
6. `conventional`: D032 15-state MBKF.
7. Optional only if needed: a constant learned-gain variant frozen at the first
   active update, or MBKF-gain-in-9-state-shell; these must be labelled
   diagnostic and may not alter the frozen primary.

**Trajectory/diagnostic logging** (independent, read-only replay):
- Policy gain and IMU correction at every active update; conventional MBKF gain
  and bias estimates at matching epochs; true simulated total IMU bias
  (`bias_a_total`, `bias_g_total`) from the same dataset.
- State error components at outage start/end and during fully aided: position,
  velocity, geodesic attitude, learned correction vs true bias, conventional
  bias estimate vs true bias.
- PVA error and attitude/velocity growth over time; outage-start state
  conditions; reacquisition; geometry-cluster summaries.
- Compare learned gain (magnitude, diagonal/off-diagonal and attitude rows) to
  MBKF gain and `K_init`.  Quantify whether learned corrections reduce or
  increase true IMU-bias error, and whether learned gains differ from MBKF
  gains in steady aid.
- Run the same seed set with 120 s/30 s outage for an in-distribution contrast
  to separate D035 horizon/outage length from structural effects.

**Interpretation rules.**  If zero-correction/freeze-gain improve fully-aided
or outage errors, identify the learned component responsible; if K_init is
better/worse than trained, quantify learning value; if learned corrections
are systematically farther from true biases than MBKF estimates, support the
no-bias-state limitation; if the dev/validation 120 s results remain worse than
the 300 s pattern only after horizon changes, support the OOD explanation.  All
intervention results are diagnostic and must not be used to retune or replace
the frozen checkpoint or to change the primary 50-pair result.

## 6. Reproduction / leakage checks

- Already performed here: independent recomputation of the 50-pair primary,
  fully-aided metrics, paired win count, pre-outage/outage/attitude/velocity
  aggregates and geometry-cluster summaries from `mc_paired_trials.csv`,
  `outage_trials.csv`, `fully_aided_trials.csv` and `figdata`; all checks match
  the frozen summaries.  Checkpoint and run/config hashes recorded.
- Planned after task-6 assignment: deterministic replay of the frozen checkpoint
  on dev/validation seeds; verify checkpoint reload parity, zero policy calls
  inside outages, no reference arrays entering features/policy, and reproduce
  the learned 300 s/60 s validation analog (AI record: 40.85 m) with the same
  checkpoint; compare to Gate V's 36.14 m trend.  Use no verification seeds.
- Existing independent audits (Gate A/critic) already verify training/validation
  seed disjointness, normalization-from-training-only, checkpoint integrity,
  policy-call/hidden-freeze semantics and no-reference-input checks.

## 7. Deliverable after task-6

A final mechanism report/evidence package will quantify the six required
items, state which hypotheses are supported/refuted, preserve the exact primary
negative result and its framing, and conclude on data sufficiency.  It will
not propose retraining as a correction; any follow-up scale study would require
a separate, pre-registered, lead-approved protocol after Gate M.
