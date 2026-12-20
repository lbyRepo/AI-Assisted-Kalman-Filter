# Gate M — mechanism investigation and data-sufficiency conclusion

Status: **Gate M task-6 mechanism report** (DIAGNOSTIC; not Gate V evidence).
Owner: nav-engineer.  Inputs: frozen Gate V evidence, frozen 30-D primary and
initial checkpoints, frozen D032 baseline, and the task-6 diagnostic matrix on
the six pre-declared primary dev/validation pairs.  Primary Gate V and real-pilot
results are preserved exactly and were not rerun or altered.

## 0. Framing and bottom line (D050)

The Gate V primary remains an **honest negative for this pilot-scale 30-D model
under the OOD 60 s outage / 300 s horizon protocol (80 epochs, t=0-only 60 s
training, D035), not a refutation of the paper's paper-scale claim**.  The
frozen primary result is unchanged: conventional mean 2D outage RMS 19.96 m vs
learned 36.14 m; paired learned−conventional +16.19 m (trial 95% CI
[10.56, 21.87]; cluster [9.64, 22.97]); 13/50 learned wins; zero policy calls
inside the outage; fully-aided learned 0.638 m / 0.0280 rad versus conventional
0.223 m / 0.00456 rad.  Real-pilot results stand as reported.

The diagnostic evidence supports a **multi-cause, predominantly structural and
pilot-training explanation**, not an implementation or leakage defect:

1. **The learned 9-state filter has no bias states and its trained policy is
   effectively static and too weak** to cancel the simulated D029 total IMU
   bias.  Its learned gain varies negligibly across active updates and its
   correction is an order of magnitude smaller than the true per-run bias;
   residual bias stays near 100% of the true bias, whereas the conventional
   15-state MBKF reduces residual bias substantially.  A 9-state initial-gain
   control already shows the structural fully-aided deficit (K_init 0.692 m vs
   conventional 0.215 m), and training closes only part of it (0.640 m).
2. **Training adequacy/objective**: the pilot saw 1.667 h, 80 epochs/160 steps,
   60 s t=0 windows and 10–30 s outages; the verification horizon/outage and
   late manoeuvres are out of distribution.  The policy did not develop
   dynamic gain/correction adaptation; attitude rows of the learned gain are
   near zero and attitude error grows over the 300 s horizon while selecting
   on an unweighted total loss dominated by position.
3. **OOD amplifies an already-present gap**: on the same six seeds the learned
   filter is already worse in-distribution (120 s / 30 s outage: learned 8.72 m
   mean vs conventional 6.13 m), and the gap grows in the 300 s / 60 s protocol
   (39.76 m vs 26.29 m; Gate V 36.14 vs 19.96 m).
4. **The held outage correction is not the cause**: normal−zero_held
   (outage-only zeroed correction) 300 s outage 2D is −0.32 m on average
   (normal slightly better; range −1.37 to +1.27 m); it is small and
   seed-dependent.
   Learned correction helps position slightly during the outage and is
   neutral-to-slightly-harmful for attitude in full aid.
5. **Known baseline limitations do not invalidate the comparison**: D032 is NIS
   consistent (6.55) but NEES-inconsistent (43.67, tail 0.412) with high bias
   Q; D038 failed and D032 remains frozen.  It is a model-deficient baseline,
   not an oracle, and it still clearly outperforms the pilot learned filter.
6. **Implementation/leakage/reproduction excluded**: the default no-hook path
   reproduced the pre-hook AI analogs exactly for 300 s/60 s and 120 s/30 s and
   within 1.3e-5 relative for fully aided; the outage-only hook is default-off,
   integration-checked (zeroed 3000/1500, no outage calls, hidden frozen,
   post-outage correction resumed), and the full test suite passes (116 passed).

The six-seed intervention comparisons are **descriptive and unpowered**; no
significance, confidence-interval or “learning helps” claims are made from
them.  The 50-pair Gate V primary remains the authoritative outcome evidence.

## 1. Scope, provenance and reproduction

- Code scope committed at `fae7ccc`; frozen addendum v2
  `docs/nav_gate_m_task6_protocol_addendum.md` SHA-256
  `e82f17c449cf291ee121f61031504a8048b14b48922825796ba2eb863f2752d0`;
  plan `fb1c3150…`; frozen analysis `d9ab16c6…`; primary checkpoint
  `611d1e98…`; initial checkpoint `39938e6e…`; D032 config `62ef439f…`.
- The only code change is the approved default-off diagnostic hook
  `diagnostic_zero_correction_interval_s` in `src/dlkf/nav/runners.py`
  (`39adf1c1…`) with two regression tests in `tests/test_nav_learned.py`
  (`78fa1401…`); it is learned-only, finite-interval validated, restores the
  held correction in `finally`, and default `None` is byte-identical to the
  production path.  No config, checkpoint, verification or AI file was edited.
- Primary seeds: 9601–9606 / 9701–9706 (six AI validation pairs).  Optional
  secondary 9004–9008 / 9304–9308 was pre-declared but **not run**; no
  result-driven seed selection occurred.  No verification seed
  (10000–10004 / 20000–20049) was used.
- Protocols: 300 s fully aided (scored 60–300 s); 300 s with known outage
  [120,180); 120 s with known outage [60,90).  Identical data, data-only
  initial state and target epochs were used for all variants per seed.
  Same-seed conventional D032 was run on 9601–9606 (not compared against
  its historical 9004–9008 means).
- **Reproduction gate (default no-hook path, pre-hook AI baselines):**

| anchor | AI baseline | this replay | relative difference |
|---|---:|---:|---:|
| learned 300 s/60 s outage 2D | 40.848034 m | 40.848034 m | 0.0 |
| K_init 300 s/60 s outage 2D | 186.209838 m | 186.209838 m | 0.0 |
| learned 120 s/30 s outage 2D | 9.432443 m | 9.432443 m | 0.0 |
| K_init 120 s/30 s outage 2D | 29.273426 m | 29.273426 m | 0.0 |
| learned 300 s fully aided 2D | 0.639659 m | 0.639667 m | +1.2e-5 |
| K_init 300 s fully aided 2D | 0.691931 m | 0.691940 m | +1.3e-5 |

  All within the pre-registered 2% material-mismatch criterion.
  **Per-seed convention note:** the AI `per_run_pos2d_rms_m` values are
  per-axis RMS (1/√2 of the total-2D-RMS convention used by the aggregates and
  by this work).  After normalizing by 1/√2, per-seed values match the AI
  records to ~1e-16 relative for 300 s outage and within 5.2e-5 for fully
  aided.  This is a reporting-convention normalization, not a data/init/hook
  discrepancy.
- Hook integration: all `zero_held_correction_at_outage` runs recorded 3000
  zeroed IMU steps for 300 s [120,180) and 1500 for 120 s [60,90), first/last
  zeroed times 120.02/180.0 s and 60.02/90.0 s, zero policy calls inside the
  outage, hidden-state freeze across the outage, causal hidden chaining, and
  post-outage correction resumption.  All other learned runs likewise had zero
  calls inside the outage.  Full pytest: **116 passed in 69.47 s**; nav suite:
  73 passed.

## 2. Confirmed intervention results (six primary pairs, descriptive)

**Reporting convention.** In this section, **mean** is the mean of per-seed RMS
values, while **aggregate** is the pooled RMS over all seeds and samples
(matching the Gate V / AI-analog convention).  Narrative start/end/pre values
are means unless stated otherwise; tables label both mean and aggregate where
both are shown.

### 2.1 300 s outage [120,180) — primary mechanism protocol

Values are per-seed mean [range]; aggregate is the pooled 2D RMS; wins are
versus `learned_normal`; no significance claims.  Paired differences are
variant minus `learned_normal`.

| variant | outage 2D mean [range] (m) | aggregate 2D (m) | outage attitude mean (rad) | outage velocity mean (m/s) | wins vs learned |
|---|---:|---:|---:|---:|---:|
| learned_normal | 39.76 [28.54, 54.03] | 40.85 | 0.01769 | 2.128 | — |
| K_init | 176.14 [80.75, 243.03] | 186.21 | 0.02932 | 7.696 | 0/6 |
| freeze_gain (K_init gain + learned c) | 173.80 [72.04, 235.61] | 183.80 | 0.03088 | 7.594 | 0/6 |
| zero_correction | 40.32 [28.26, 56.85] | 41.55 | 0.01635 | 2.158 | 2/6 |
| zero_held_correction_at_outage | 40.09 [27.93, 55.40] | 41.26 | 0.01736 | 2.149 | 2/6 |
| zero_policy (K=0,c=0) | 955.81 [252.05, 1351.17] | 1041.12 | 0.02922 | 17.98 | 0/6 |
| conventional D032 | 26.29 [14.60, 36.45] | 27.25 | 0.00782 | 1.414 | 4/6 |

Paired 2D differences: conventional−learned mean **−13.48 m** (median −20.02,
range −27.18 to +7.89; 4/6 seeded conventional wins); K_init−learned +136.37 m;
freeze_gain−learned +134.04 m; zero_correction−learned +0.56 m;
zero_held−learned +0.32 m; zero_policy−learned +916.05 m.

Pre-outage conditions already differ: at outage start the learned filter has
mean 2D 0.694 m vs conventional 0.135 m, attitude 0.0123 vs 0.0046 rad, and
velocity 0.0809 vs 0.0401 m/s.  At outage end: 97.53 vs 65.42 m 2D, 0.0227 vs
0.0110 rad, 4.34 vs 2.92 m/s.  The learned pre-outage aided 2D is 0.609 m vs
conventional 0.216 m; pre-aided attitude 0.00868 vs 0.00522 rad.

**Held-correction decomposition** (paired, normal−zero_held): outage 2D mean
−0.32 m (median −0.68; range −1.37 to +1.27), end 2D −0.98 m, velocity
−0.021 m/s, attitude **+0.0003 rad** (normal slightly worse).  Aided-phase
correction (zero_held−zero_correction): 2D −0.23 m, attitude +0.0010 rad.
Total correction (normal−zero_correction): 2D −0.56 m, attitude +0.0013 rad.
Normal and zero_held are exactly identical at outage start (start-error
difference 0.0), so these effects isolate held-outage versus aided-phase
correction.  **Held correction is not the cause of the outage loss**; its 2D
benefit is small and attitude effect slightly adverse.

### 2.2 300 s fully aided (scored 60–300 s)

| variant | aided 2D mean [range] (m) | aggregate 2D (m) | attitude mean [range] (rad) | velocity mean (m/s) |
|---|---:|---:|---:|---:|
| learned_normal | 0.6395 [0.622, 0.656] | 0.6397 | 0.01617 [0.00467, 0.0410] | 0.0896 |
| K_init | 0.6918 [0.671, 0.706] | 0.6919 | 0.03249 [0.0220, 0.0507] | 0.1657 |
| freeze_gain | 0.6917 [0.670, 0.706] | 0.6919 | 0.03465 [0.0256, 0.0543] | 0.1646 |
| zero_correction | 0.6395 [0.622, 0.656] | 0.6397 | 0.01469 [0.00520, 0.0353] | 0.0892 |
| zero_policy | 2641.99 [~1.0e3, 3.62e3] | 2809.03 | 0.03213 | 29.65 |
| conventional D032 | 0.2147 [0.196, 0.233] | 0.2150 | 0.00417 [0.00337, 0.00537] | 0.0564 |

Conventional wins all 6 pairs (paired mean −0.425 m).  Learned gain vs K_init
improves aided 2D 0.692→0.640 m and attitude 0.0325→0.0162 rad; the learned
correction itself is effectively neutral for 2D (0.63967 vs 0.63969 m) and
slightly adverse for attitude (normal 0.01617 vs zero_correction 0.01469 rad
mean; 0.02040 vs 0.01787 rad aggregate).  Freeze_gain (K_init gain + learned
correction) shows **no material improvement** over K_init: outage 2D is
slightly lower (173.80 vs 176.14 m mean; 183.80 vs 186.21 m aggregate),
fully-aided 2D is equal (0.6917 vs 0.6918 m mean; 0.6919 m aggregate), and
attitude is worse (0.03465 vs 0.03249 rad mean); this indicates the learned
correction does not compensate the bias when paired with the initial gain.

### 2.3 120 s / 30 s in-distribution contrast (same seeds)

| variant | outage 2D mean [range] (m) | aggregate 2D (m) | outage attitude mean (rad) |
|---|---:|---:|---:|
| learned_normal | 8.72 [3.81, 14.37] | 9.43 | 0.00997 |
| K_init | 26.96 [8.10, 38.0] | 29.27 | 0.01714 |
| freeze_gain | 26.91 [7.43, 38.2] | 29.30 | 0.01786 |
| zero_correction | 8.78 [4.42, 13.9] | 9.42 | 0.00924 |
| zero_held_correction_at_outage | 8.72 [3.78, 14.5] | 9.45 | 0.00978 |
| zero_policy | 152.26 [87.1, 191] | 157.75 | 0.01712 |
| conventional D032 | 6.13 [1.95, 10.4] | 6.94 | 0.00734 |

Learned is still worse than conventional in-distribution (paired mean
learned−conventional +2.59 m; conventional wins 5/6), though the gap is much
smaller than at 300 s/60 s (+13.48 m mean).  Both filters degrade with
horizon/outage length: learned mean 8.72→39.76 m, conventional 6.13→26.29 m.
OOD amplifies an already-existing structural gap; it is not the sole origin of
the negative result.

## 3. D050 required quantifications

### 3.1 Training adequacy / D035 OOD

Frozen D040 pilot facts: 100 training windows × 60 s, all t=0 starts
(`start_mode=zero`, `start0_fraction=1.0`) = **1.667 h** simulated training
data; 80 epochs, 160 optimizer steps, batch 50; outage augmentation only from
epoch 40 with 10–30 s durations; validation 120 s with 30 s outage.  The paper
reference scale is 8 h × 500 epochs; `paper_scale=false`.  Selection metric is
unweighted total validation loss; best epoch 69 (0.82877; initial 2.3709).

Frozen AI and Gate V anchors: learned 120 s/30 s 9.43 m; 300 s/60 s analog
40.85 m; Gate V 50-pair 36.14 m.  K_init analog is 186.21 m (300/60) and
29.27 m (120/30).  On the six diagnostic pairs, our reproduction preserves
these exact anchors (see §1).

Quantified OOD observation: on the same seeds, learned 300 s outage mean is
4.56× its 120 s mean (39.76 vs 8.72 m; aggregate 40.85 vs 9.43); per-seed
ratios range 1.99–12.51.  Conventional also degrades (26.29 vs 6.13 m mean;
4.29×), so horizon/outage-length degradation affects both filters; the learned
filter starts from a worse in-distribution baseline and the absolute gap grows
from +2.59 m mean at 120 s to +13.48 m at 300 s.  Training is clearly below
paper scale, and the 60 s outage, 300 s horizon and late manoeuvres were
outside the training distribution (D035), but OOD alone does not explain the
fully-aided deficit or the in-distribution gap.

### 3.2 Learned vs true IMU errors

True total bias from the simulator (`bias_a_total`, `bias_g_total` = constant
turn-on + Gauss–Markov + on/off step; white noise excluded) was compared with
the learned 6-D correction and conventional 15-state bias estimates.  Residual
is `e = true total bias − applied correction/estimate` in body FRD.  The
learned correction is a control signal, not an explicit bias state; the
conventional quantity is a bias estimate.

Outage [120,180) norms (mean across seeds): true total bias RMS is
accel 0.0229 m/s², gyro 0.000235 rad/s (component norms: accel const 0.0196,
GM 6.7e-5, step 0.0093; gyro const 2.27e-4, GM 1.9e-5, step 1.28e-4).  The
learned correction RMS is only accel 0.00145 m/s² and gyro 2.8e-5 rad/s —
roughly 6% and 12% of the true total bias norms — and leaves residual/true
ratios of **1.025 (accel) and 1.066 (gyro)**, i.e. it does not reduce the total
bias residual (and is slightly larger than the true bias due to its fixed
offset).  The conventional estimates are accel 0.0248 m/s² and gyro 0.000217
rad/s, leaving residual/true ratios **0.639** and **0.804**.  During fully
aided 60–300 s, learned residual/true is 1.024 (accel) and 1.029 (gyro) versus
conventional **0.597** and **0.497**.

Temporal correlations in fully aided windows are low for learned normal
(accel 0.106, gyro −0.014) and higher for conventional (accel 0.239, gyro 0.381).
During the outage, held corrections/estimates are constant (std ≈ 0), so
within-run temporal correlation is undefined; this itself reflects the
open-loop held behavior.  The learned gain/correction are effectively static:
mean absolute correction per axis [accel 0.00080, 0.00056, 0.00108 m/s²;
gyro 2.0e-6, 1.4e-5, 2.4e-5 rad/s] with mean over-seed/call std ≈ 4.8e-7.

**Open-loop residual drift prediction** (outage window, observed initial errors
plus integrated residual): for learned_normal, observed change RMS vs predicted
change RMS is attitude 0.0083 vs 0.0116 rad (correlation 0.872), velocity 2.11
vs 1.42 m/s (0.958), position 41.87 vs 26.20 m (0.927).  For conventional:
attitude 0.0051 vs 0.0055 rad (0.893), velocity 1.40 vs 0.93 m/s (0.843),
position 27.12 vs 16.36 m (0.799).  The residual model captures the shape of
the outage drift well for learned_normal but underestimates its magnitude; it
is an approximate open-loop linearization, not a full closed-loop explanation.
For fully-aided windows the open-loop residual prediction diverges from the
closed-loop observed trajectory because measurement updates dominate, so it is
not used to claim full-aided attribution.  The bias-residual norms/correlations
and observed window errors are the primary fully-aided evidence.

**Boundary convention for zero_held effective residual.** The outage-only hook
zeroes the held correction for IMU propagation endpoints in `(lo, hi]`.  The
`[120,180)` residual window therefore retains the t=120.0 pre-outage boundary
sample in the zero_held effective-correction series (a tiny ~2.7e-5 m/s² accel
RMS contribution).  Zero_held residual ratios are not used in this report's
conclusions; any future ratio comparison should exclude t=120.0 or state the
same boundary convention.

### 3.3 Learned gain vs K_init and descriptive MBKF gain

K_init (initial checkpoint exactly) has position/velocity diagonal 0.973/0.990
and zero attitude rows.  The trained 30-D policy outputs a mean 9×6 gain with
position diagonal 0.902, velocity diagonal 0.952, pos_pos block RMS 0.521,
vel_vel 0.550, cross blocks 0.015/0.008, and attitude blocks att_pos 0.00021,
att_vel 0.00675.  Its RMS deviation from K_init is 0.021 over all entries
(max 0.075), mainly reduced position/velocity diagonal and small cross terms;
**time variation over active calls is only ~1e-6** (std), so the policy is
effectively a static gain rather than an adapting gain.  Learned gain is the
main beneficial learned component: replacing it with K_init (freeze_gain or
K_init) raises 300 s outage 2D from 39.76 to ~174–176 m and fully-aided 2D from
0.640 to 0.692 m.  Learned attitude rows are tiny, consistent with the observed
attitude drift.

The conventional D032 MBKF gain is 15×6 and includes bias-state rows and
bias/PVA cross-couplings.  Descriptively (not a 9×6 gain; no 15→9 mapping or
injection is fabricated), its PVA blocks have much smaller position/velocity
components (pos_pos RMS 0.0565, pos_vel 0.398, vel_vel 0.135; att_vel 0.0024)
plus bias rows (bias_pos 7e-5, bias_vel 0.0040 at full aided).  State dimensions
and filter structures differ, so this is only a structural-contrast indicator:
the conventional gain/covariance mechanism exploits bias states and cross-
covariances that the 9-state shell does not have.

### 3.4 Outage decomposition

- **Start state:** learned already has worse pre-outage 2D (0.609 vs 0.216 m),
  attitude (0.00868 vs 0.00522 rad), start 2D (0.694 vs 0.135 m), start attitude
  (0.0123 vs 0.0046 rad) and start velocity (0.081 vs 0.040 m/s) than
  conventional.
- **Held correction:** normal vs outage-only zero-held gives +0.32 m mean 2D
  penalty when removed (normal better), −0.021 m/s velocity, +0.0003 rad
  attitude.  It is not the cause of the large deficit.
- **Aided-phase correction:** zero-held vs zero-correction gives −0.23 m 2D;
  normal vs zero-correction gives −0.56 m 2D but +0.0013 rad attitude.  The
  learned correction has only small mixed effects.
- **Learned gain/policy value:** K_init 176.14 m and freeze_gain 173.80 m vs
  learned_normal 39.76 m; zero_policy 955.81 m.  Learned gain is essential to
  prevent catastrophic outage drift, but conventional still reaches 26.29 m.
- **Growth/posture:** end−start 2D mean growth is 96.8 m (learned), 65.3 m
  (conventional), 395.6 m (K_init), 1003.1 m (zero_policy).  Attitude growth is
  0.0104 rad (learned) vs 0.0064 rad (conventional); velocity growth 4.26 vs
  2.88 m/s.  The learned deficit is dominated by propagation/bias dynamics
  during the 60 s outage, not by held-correction harm.

### 3.5 Attitude-growth mechanism and selection/objective

Fully-aided attitude error (per-seed mean) in windows 60–120/120–240/240–300 s:
learned 0.01036 → 0.01986 → 0.02773 rad (growth +0.01737); conventional
0.00558 → 0.00366 → 0.00370 rad (growth −0.00189); K_init 0.02022 → 0.03367 →
0.04402 rad; zero_correction 0.00947 → 0.01756 → 0.02389 rad.  The learned
filter begins with smaller early attitude error than conventional (0–60 s:
0.00454 vs 0.03624 rad; conventional has an early bias/attitude transient that
is outside the 60–300 s scoring window), but then drifts while conventional
converges and stays flat.  This is consistent with the near-zero attitude gain,
tiny/static gyro correction and absent bias states; late horizon effects
(training only saw 60 s) compound the drift.

Selection/objective evidence: unweighted total validation loss selects epoch
69, but component minima occur at different epochs (aided attitude 64, aided
2D 54, outage 2D 74, outage attitude 39, attitude loss 64); best-epoch loss
components are position 0.791, velocity 0.0376, attitude 4.48e-5.  Training
uses adaptive weights; the frozen critic diagnostics record ~60× attitude
underweighting from the adaptive clip.  The position-dominated selection and
tiny attitude loss plausibly contribute to the learned attitude/gain weakness,
although structural no-bias dynamics are also implicated.  No retraining or
reweighting was performed as part of Gate M.

### 3.6 Baseline / known limitations

D032 conventional MBKF is the frozen final baseline: NIS mean 6.55 (in band),
NIS tail 0.00332 (pass), but NEES mean 43.67 and tail 0.412 fail (mandatory
diagnostic); it uses high bias Q and fails full covariance consistency.  D038's
consistency regrid failed at tuning; no baseline was retuned or replaced after
Gate V.  The baseline is therefore a known model-deficient comparator, not a
clean oracle; the learned filter nevertheless loses to it in both primary and
diagnostic comparisons.  The learned filter has no covariance and makes no
NIS/NEES claim.  Real-pilot results remain as reported (learned 0/5 qualified
tracking; conventional 4/5; no gate-qualified real outage; no real-world claim).

### 3.7 Implementation, leakage and reproduction

- Reproduction and no-hook default-path checks passed as in §1.
- All learned runs had zero outage policy calls; all outage runs had hidden
  state frozen; hook runs had 3000/1500 zeroed steps at exact bounds and
  post-outage correction resumption passed; no integration failures were
  recorded.  Detailed hook counts and bounds are stored in every run JSON.
- Seed policy: only primary 9601–9606/9701–9706 used; no verification seeds;
  secondary 9004–9008 pre-declared but not run.  No 50-pair primary rerun,
  31-D run, retraining, tuning or architecture change occurred.
- Input isolation: filters received only IMU, GNSS PV/valid/mask, data-only
  initial states and the frozen checkpoint; truth/bias arrays were used only
  for scoring and analysis.  Existing D005/D007/critic audits and tests remain
  the independent evidence for no truth leakage; the new default-off hook
  affects propagation only and adds no reference input.
- Full pytest: 116 passed (69.47 s); nav suite: 73 passed; selftest: all checks
  pass; code signatures consistent across all runs; pre-execution manifest,
  run manifest and raw hashes recorded under `artifacts/logs/nav_gate_m/`.
- **No implementation or leakage defect was found.**  The negative result is
  not explained by a pipeline, seed, checkpoint or timing error.

## 4. Hypotheses: supported / refuted

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Pilot-scale training adequacy and D035 OOD drive the loss | **Partially supported / major contributor, not sole cause** | 1.667 h/80 epochs/60 s t=0/10–30 s outages; learned 120/30 9.43 m → 300/60 40.85 m on same seeds; late attitude growth; but in-distribution learned already worse (8.72 vs 6.13 m) and fully-aided structurally worse |
| H2 | Learned 9-state shell lacks bias states; policy cannot cancel per-run D029 bias | **Supported** | correction RMS 0.00145/2.8e-5 vs true bias 0.0229/2.35e-4; residual/true 1.025/1.066 vs conventional 0.639/0.804; correction effectively static; K_init/zero_correction structure |
| H3 | Weak/static learned gain and attitude tracking, plus position-dominated objective/selection, contribute | **Supported** | gain std ~1e-6, attitude gain rows ~1e-3/7e-3, correction std ~5e-7; attitude growth +0.0174 rad vs conventional −0.0019; selection minima mismatch; attitude loss 4.5e-5 |
| H4 | Held outage correction causes the outage loss | **Not supported** | normal−zero_held outage 2D mean −0.32 m (small help; range −1.37..+1.27); not the +13.5 m gap vs conventional |
| H5 | Learned correction helps during fully aided | **Not supported / neutral-to-adverse for attitude** | normal vs zero_correction aided 2D 0.63967 vs 0.63969; attitude improved without correction (0.01617→0.01469 mean); K_init+learned correction (freeze_gain) shows no material improvement over K_init (outage 2D slightly lower, fully aided equal, attitude worse) |
| H6 | Baseline deficiency explains the learned loss | **Not supported as a cause** | D032 NEES fails and high bias Q, yet conventional 26.29 vs learned 39.76 m outage and 0.215 vs 0.640 m aided; D038 unchanged baseline |
| H7 | Implementation/leakage defect explains the negative result | **Refuted / not supported** | exact/no-hook reproduction; hook checks; 0 outage calls; hidden freeze; seed/hash isolation; 116 tests pass |

## 5. Why the fully-aided learned error is worse

The fully-aided deficit is not merely a horizon effect and not an outlier:

- Even in the first 60 s, learned 2D (0.636 m) is worse than conventional
  (0.272 m), while learned early attitude (0.0045 rad) is much better than the
  conventional early transient (0.0362 rad).  The conventional filter's early
  attitude transient is excluded from the Gate V 60–300 s scoring window and
  resolves by 60 s.
- After 60 s the learned filter's attitude error grows (0.0104 → 0.0277 rad)
  while conventional stays ~0.004 rad.  The learned gyro correction is tiny
  and static relative to the total gyro bias, attitude gain rows are near zero,
  and there are no bias states to estimate the residual bias.
- The 9-state structure alone already limits fully-aided accuracy: K_init
  (same shell, initial gain, zero correction) gives 0.692 m vs conventional
  0.215 m; training improves it only to 0.640 m.  Learned gain helps, learned
  correction does not further improve 2D and is slightly adverse for attitude.
- Training/selection likely contributes: the policy learned an effectively
  static gain/correction; selection on unweighted total loss is dominated by
  position, with a tiny attitude component; training left attitude rows nearly
  zero and did not improve fully-aided tracking much beyond K_init.
- The horizon OOD (60 s training vs 300 s verification) compounds the drift in
  the late window, but the fully-aided deficit is already present early and
  in-distribution; it is primarily structural + training/objective, with OOD
  amplification.

## 6. Data-sufficiency conclusion

- The simulation suite (50 paired held-out verification trials with D029
  stress, ADIS-class IMU model, 60 s outage, pre-registered protocol) is
  adequate to support the **frozen negative result for this pilot-scale 30-D
  model under the OOD protocol**; the six-seed mechanism matrix is adequate for
  **diagnostic mechanism ranking**, not for new statistical claims.
- Paper-scale evidence is not reproduced: the paper's proprietary 42 h data,
  8 h training set, code and real sensor stream are unavailable; the pilot is
  1.667 h / 80 epochs and uses an ADIS-class simulated IMU (not the paper's
  BNO055 real data).  Real public data support only a pilot and do not support
  a real-world/paper-scale claim.
- The six diagnostic seeds are the AI validation seeds (used for model
  selection), so the mechanism comparison is dev/validation evidence, not a
  pristine test; the 50 held-out Gate V pairs remain the authoritative primary
  evidence.  Optional secondary 9004–9008 was pre-declared but not run; no
  outcome-driven seed selection occurred.
- No retraining, tuning, architecture swap, 31-D run, 50-pair primary rerun or
  post-hoc change was performed.  Any paper-scale follow-up needs a separate
  lead-approved, pre-registered protocol after Gate M.

## 7. Proposed final claim / limit wording

> **Simulation primary.** In the frozen 50-pair Gate V simulation (300 s,
> 60 s GNSS outage at 120–180 s), the pilot-scale 30-D learned filter did not
> outperform the D032 conventional 15-state MBKF: mean 2D outage RMS 36.14 m
> vs 19.96 m (paired learned−conventional +16.19 m, trial 95% CI
> [10.56, 21.87]; cluster [9.64, 22.97]; 13/50 learned wins), and it was also
> worse under full aid (0.638 m vs 0.223 m; attitude 0.0280 rad vs
> 0.00456 rad).  These are honest negative results for this pilot-scale model
> under this OOD protocol; they are not a refutation of the paper's paper-scale
> claim.
>
> **Mechanism (D050).** Diagnostic interventions on six dev seeds indicate that
> the negative result is overdetermined by model-class and pilot-training
> limitations rather than an implementation or leakage defect.  The learned
> 9-state filter has no bias states, and its trained 9×6 gain and 6-D IMU
> correction are effectively static; the correction is far smaller than the
> simulated D029 total bias and leaves residual bias near 100% (versus
> substantial reduction by the conventional 15-state bias estimates).  The
> conventional filter's early transient aside, it converges while the learned
> attitude error grows over 300 s.  The pilot training budget (1.667 h, 80
> epochs, 60 s t=0 windows, 10–30 s outages) is far below the paper-scale 8 h /
> 500 epochs, and the 300 s/60 s protocol and late manoeuvres are out of
> distribution; OOD amplifies an already-present in-distribution gap.  The
> held outage correction is not the primary cause (removing it only worsens
> 2D by ~0.3 m on average); learned gain helps substantially over K_init but
> does not close the gap to the conventional MBKF.  The conventional baseline
> is itself model-deficient (NEES failing, high bias Q), so the comparison is
> not against an ideal oracle.  Reproduction and hook checks found no
> implementation or leakage defect.  No retraining or scale follow-up was
> performed as part of Gate M; any such work requires a separate
> lead-approved, pre-registered protocol after Gate M.  The mechanism
> comparisons have n=6 and are descriptive/unpowered; the 50-pair Gate V
> primary remains authoritative.
>
> **Real data and limits.** Real-pilot results stand as reported (learned 0/5
> qualified tracking; conventional 4/5; no gate-qualified real outage; public
> data pilot only).  No paper-scale, real-world or BNO055-based claim is made.
>
> **Bottom line.** For this pilot-scale 30-D model, under the OOD 60 s outage /
> 300 s horizon protocol, the learned filter does not beat the conventional
> baseline; the evidence is an honest negative for this model and protocol,
> not a refutation of the paper's paper-scale claim.

## 8. Artifact index

- `artifacts/logs/nav_gate_m/mechanism_evidence.json` — full machine-readable
  metrics, bias/drift/gain/outage/attitude sections, reproduction and
  implementation checks.
- `artifacts/logs/nav_gate_m/reproduction_gate.json` and
  `reproduction_gate_normalized.json` — analog reproduction and per-seed
  convention check.
- `artifacts/logs/nav_gate_m/raw/` — per-run error arrays, policy gain/correction
  logs, hidden fingerprints, hook metadata; `datasets__*.npz` and
  `inits__*.npz` hold the shared truth/bias/init data.
- `artifacts/logs/nav_gate_m/selftest.json`, `full_pytest.log`,
  `nav_gate_m_tests.log`, `pre_execution_manifest.json`, `run_manifest.json`,
  `final_manifest.json`.
- `docs/nav_gate_m_task6_protocol_addendum.md` (frozen v2);
  `docs/nav_gate_m_plan.md`; `artifacts/logs/nav_gate_m_frozen_analysis.json`.
- Code: `src/dlkf/nav/runners.py` (default-off hook), `tests/test_nav_learned.py`
  (hook tests), `scripts/nav_gate_m_policies.py`,
  `scripts/nav_gate_m_metrics.py`, `scripts/nav_gate_m_run.py`,
  `scripts/nav_gate_m_analyze.py`, `scripts/nav_gate_m_selftest.py`.
  `scripts/nav_gate_m_analyze.py` SHA-256
  `4cbfa8f42984d9dc47551220a4f9f215b390e863174c0844b71239c607bc8e2c`.

**m-15 metadata corrections.** After the critic audit, metadata-only
corrections were applied without reruns or result changes: the
`run_manifest.json` `matrix_stdout.log` 0-byte entry was corrected and the
original discrepancy recorded in `artifacts/logs/nav_gate_m/m15_erratum.json`;
the H5/freeze_gain wording was changed to “no material improvement” (outage 2D
slightly lower, fully aided equal, attitude worse); the mean-vs-aggregate
convention footnote and the optional zero_held t=120 boundary convention note
were added.  Raw data, `mechanism_evidence.json`, the hook, addendum,
checkpoints, configs, and all primary/real-pilot results are unchanged.

All Gate M outputs are labelled **DIAGNOSTIC — NOT GATE V** and were written
only under `artifacts/logs/nav_gate_m/` (plus this report).  Gate V evidence,
checkpoints, configs, verification and AI files were not modified.
