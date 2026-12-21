# Task-9 root-cause investigation — MBKF model-claimed 1σ vs empirical 1σ in Figure 2

**Task:** shared post-release diagnostic (task-9). **Owner / lead:** `nav-engineer`.
**Independent checker / co-investigator:** `verification-engineer` (their separate report is
`verification/reports/blue_red_consistency_check.md`, current SHA-256
`f323f68e9471b577b0188cc2a36aff2caa1d200845507b9a41fb4df87d34c78d`; this includes their
independent cross-check of the nav dev outage aggregate, D038 ablation/white-matched
diagnostics and D038 closure records, commit `94b417d`).
**Scope:** read-only diagnosis of the frozen Gate V 50-pair evidence and the post-release
Figure 2 (`artifacts/verification/post_release_comparison/fig2_50run_horizontal_error.*`).
No verification seeds, no filter rerun, no tuning, no retraining, no changes to frozen Gate V
artifacts, final report, checkpoints or configs. Additional numerical diagnostics used dev/
validation seeds only and are labelled DIAGNOSTIC. All interpretation preserves the frozen
Gate V result and D050 framing.

**Evidence produced by `nav-engineer`:**
- `scripts/nav_consistency_fig2.py` (frozen reconstruction/decomposition + dev outage ablation)
- `scripts/nav_consistency_plot.py` (diagnostic plot)
- `artifacts/logs/nav_consistency_investigation/`:
  `frozen_fig2_decomposition.json`, `frozen_blue_red_curves.npz`,
  `dev_outage_ablation.json`, `dev_outage_mode_*.json/.npz`,
  `fig2_consistency_diagnostic.png`, stdout logs, `manifest.json`.
- This report.

**Evidence produced independently by `verification-engineer`:**
`verification/reports/blue_red_consistency_check.md` (`f323f68e…`),
`verification/scripts/check_mbkf_consistency.py` (`bd05fbe3…`),
`artifacts/verification/consistency_investigation/` (`blue_red_consistency_check.json`
`8faeb95d…`, `blue_red_curve_decomposition.csv` `97bec54e…`,
`blue_red_consistency_diagnostic.png` `3edf5e57…`).  Their independent frozen recomputation
matches ours.

## 1. Bottom-line answer

1. **This is a genuine MBKF covariance-inconsistency effect, concentrated in the 60 s GNSS
   outage; it is not a plotting bug, not a unit error, and only a small part is a
   definitional/averaging artifact.**
   At `t = 179.9 s` (last 10 Hz outage sample), the frozen Figure 2 curves are:
   **red (empirical 2-D 1σ) = 56.1616 m**, **blue (mean per-run MBKF model-claimed
   `sqrt(P_NN+P_EE)`) = 31.5539 m**, ratio **1.7799**, variance ratio **3.1679**.  Under a
   correctly specified, consistent, zero-mean filter, the expected red is
   `sqrt(mean_i(P_NN,i+P_EE,i))` = **31.5647 m** (finite-sample `√` concavity lowers
   `E[red]` slightly), not 56.16 m.  The observed variance is **3.1657×** the consistent
   expectation.  The mean-of-`sqrt` Jensen averaging effect is only **0.032%** of the variance
   gap; `ddof=1` is the unbiased sample-variance convention, not an upward bias.  The observed
   ratio is far beyond finite-sample noise (the 99.9% upper variance factor for a consistent
   2-D Gaussian with 98 centred df is ~1.50 vs observed 3.17).
2. **The inconsistency is outage-specific for the 2-D position block.**  In GNSS-aided windows
   the frozen 2-D position red/blue ratio is consistent: mean **0.988** (aided 60–120 s) and
   **1.001** (post-outage 180–300 s), corresponding to `rho_red = red²/mean P` means
   **0.980** and **1.008**.  During the outage the red/blue ratio rises to mean **1.585** and
   peak **1.780** (`rho_red` mean **2.562**, peak **3.166**).  On the same seeds, fully-aided
   2-D position consistency is also ~1.00.
3. **It is the position-block manifestation of a broader covariance mismatch.**  Frozen
   15-D NEES is already **43.67** (tail 0.412) in the fully-aided 50-pair run although aided 2-D
   position is consistent; velocity, attitude and bias-related states drive that aided NEES.
   In the outage run, NEES is **65.16** in the outage window (4.34× expected 15), and the
   2-D position block also becomes inconsistent.  NIS mean remains in its band (6.55
   fully-aided; 6.61 outage-run) but NIS tail fails in the outage-run full/post windows
   (0.00567/0.00617 vs 0.005), and **NIS mean in band does not validate state covariance or
   outage error growth.**
4. **Dev/validation-seed component ablation identifies the unmodelled on/off step bias as the
   dominant cause of the outage P-vs-error gap.**  With the frozen D032 config and full
   15×15 P (n=11 dev/validation pairs), full-mode peak `red/blue` is 69.09/31.58 m
   (ratio 2.19, NEES outage 53.67).  `step_only` is 68.12/31.58 m (2.16×, NEES 53.43);
   `no_step` and `white_only` drop to 18.79/18.88 m (0.60×, NEES ~5.7).
   `constant_only` (D029 constant turn-on stress alone) and `gm_only` also stay at
   ~18.8 m (0.60×), while `no_constant` stays at full level (69.22 m).  Thus on/off step bias
   explains ~97% of the full excess variance over the white-only baseline; the D029 constant
   turn-on stress, GM and white noise do not explain the gap in this outage ablation.
   The model's blue curve stays essentially invariant (~31.58 m, std 0.0013 m) across all
   modes: the filter's P is not adapting to which error process is actually present.
5. **A properly tuned/consistent filter should show blue ≈ red, but D032 is not that filter,
   and simple Q scaling cannot reconcile it.**  D032 is tuned for NIS/outage fairness, not
   state covariance consistency: its high bias-Q inflation absorbs step biases enough to keep
   NIS mean in band and reduce outage error, but P still underestimates the outage error
   spread from the unmodelled step-bias process.  D038's pre-registered Q/R/P0 regrid found no
   candidate passing both NIS+NEES and outage fairness: increasing `q_bias` drove NEES down
   (below the expected band) while degrading outage error (e.g. q_bias×30: NEES 7.72,
   outage 27.56 m vs incumbent 41.57 / 14.69 m on tuning seeds).  A properly specified model
   (e.g. explicit step/adaptive bias states, or otherwise matched error covariance) with a
   consistent update/gain would be expected to show red ≈ blue; a model-matched white-only
   diagnostic (`artifacts/logs/nav_nees_diagnostic_white_matched.json`) already gives
   NEES15 = 16.54 vs expected 15, NIS 5.70, showing the implementation itself can be
   consistent when the model matches.

## 2. Reconstruction and definition audit

- **Blue source:** `artifacts/verification/mc/figdata/outage/trial*_conventional.npz`
  `claimed_sigma_fig` (10 Hz, 3001×9) is the sole source.  `run_sim_verification.py` computes
  `sd = sqrt(diag(P_hist)[:9])`, then extracts every fifth 50 Hz sample; columns 0/1 are
  `sqrt(P_NN)`/`sqrt(P_EE)`.  Blue = `mean_i sqrt(P_NN,i + P_EE,i)`.  No full 15×15 P is stored
  in frozen outputs; the learned DLKF has no claimed-sigma or blue curve.
- **Red source:** `dp_fig[:,0:2]` from the same 100 frozen NPZ files;
  red = `sqrt(sample Var_N + sample Var_E)` across 50 runs, `ddof=1`, at each of the 3001
  10 Hz samples.
- **Time grid / outage:** 3001 samples over [0,300] s at 10 Hz; outage shading `[120,180)`;
  the maximum occurs at the last outage sample, t=179.9 s.  t=180.0 s is post-outage and is
  excluded from the outage window.
- **Seed/axis audit:** 50 unique trial seeds 20000–20049, 10 per geometry 10000–10004; shared
  y-axis 0–190.1498 m; 50 unique seeds; no hidden extra P; learned panel has no blue.  The
  independent verification-engineer audit reached the same conclusions: **no plotting bug**.
- We reproduce exactly: red 56.161633, blue 31.553877, peak t=179.9 s.  Both agents also
  reproduced the full curves and Figure 2 inputs independently.

## 3. Definitional and aggregation decomposition

At the peak (all 50 runs), with `M_rms² = mean_i(P_NN,i+P_EE,i)` and
`blue = mean_i sqrt(P_NN,i+P_EE,i)`:

| quantity | value |
|---|---:|
| empirical red (ddof=1, centred about sample mean) | 56.1616 m |
| empirical red ddof=0 (centred) | 55.5972 m |
| error RMS about zero | 55.9289 m |
| MBKF blue (`mean_i sqrt(P_NN+P_EE)`) | 31.5539 m |
| `M_rms = sqrt(mean_i(P_NN+P_EE))` (blue pooled) | 31.5647 m |
| `red² / M_rms²` (observed variance / consistent expectation) | **3.1657** |
| `red² / blue²` (as plotted) | **3.1679** |
| Jensen factor `M_rms²/blue²` (mean-of-√ vs √-of-mean) | 1.000688 |
| `ddof=1` vs `ddof=0` factor | 50/49 = 1.020408 (unbiased convention) |
| mean error (N, E, D) | (+5.806, −1.813, +3.468) m |
| mean 2-D error magnitude | 6.082 m |
| mean-offset variance ratio `mean²/M_rms²` | 0.0371 |
| variance gap shares under consistent expectation | covariance **99.97%**, Jensen **0.032%** |

- **Correct consistent expectation:** for zero-mean errors with covariance `P_i`,
  `E[ddof=1 sample variance] = mean_i(P_i)` (the `(n−1)/n` centring bias belongs to
  `ddof=0`).  Hence a consistent filter's expected red is `M_rms ≈ 31.56 m` (minus a small
  finite-sample √-concavity), not 31.89 m.  If one still writes the algebraic identity
  `red²/blue² = (50/49) × rho_centred × Jensen` with
  `rho_centred = (centred ddof=0 variance)/M_rms² = 3.1024`, the `50/49` is the unbiased
  ddof convention, not definitional inflation; the genuine covariance factor is
  `red²/M_rms² = 3.1657` (`rho_centred` 3.1024 × 50/49).  The earlier independent note's
  algebraic 99.0/1.0 split (and 31.89 m) was corrected by verification-engineer after
  agreement on this point; the corrected note uses 99.97/0.032%.
- **About-zero vs centred:** red is centred about the sample mean; mean error is 6.08 m at
  peak.  Using the about-zero RMS (55.929 m) instead gives `rho_about_zero = 3.1396`; the mean
  offset contributes only ~1.2% of the about-zero second moment and cannot explain the gap.
- **Heteroscedastic pooling & geometry:** per-run `P_rad` CV is 2.65% at peak (mean 31.55 m,
  std 0.84 m, range 29.88–32.23 m), so Jensen is only 0.069% in variance algebraically and
  ~0.032% versus consistent expectation.  Geometry between-group share of peak radial
  variance is **5.04%** (within-geometry 94.96%); per-geometry empirical std varies 34.2–84.9 m
  while mean model P_rad is nearly invariant 29.9–32.1 m.  Thus neither heteroscedastic
  averaging nor geometry pooling explains the gap.
- **Finite sample:** a consistent 2-D Gaussian's 99.9% upper variance factor with 98 centred
  df is 1.50 (σ factor 1.22); observed 3.17 is far outside sampling noise.
- **Conclusion:** definitional/aggregation effects are <1% (≈0.03% under the corrected
  consistent expectation); >99% of the gap is real covariance underestimation.

## 4. Frozen 50-run decomposition

### 4.1 Time dependence

Frozen outage-run curves (mean over time of `red/blue`; `rho_red = red²/mean P`):

| window | red mean | blue mean | red/blue mean (max) | rho_red mean |
|---|---:|---:|---:|---:|
| 0–60 s | 0.251 | 0.250 | 0.949 | 0.907 |
| aided 60–120 s | 0.228 | 0.222 | **0.988** (1.123) | 0.980 |
| outage 120–180 s | 18.91 | 9.18 | **1.585** (1.780) | 2.562 |
| post 180–300 s | 0.252 | 0.235 | **1.001** (1.227) | 1.008 |
| full 60–300 s | 4.91 | 2.47 | 1.144 (1.780) | 1.390 |

The ratio starts near 0.91 at t=120, rises monotonically through the outage
(1.15 at 125 s, 1.38 at 130 s, 1.59 at 140 s, 1.68 at 150 s, 1.73 at 160 s,
1.77 at 170 s, 1.78 at 179.9 s), and collapses to ~1.0 when GNSS returns.  The
inconsistency is generated during GNSS denial, not by a constant P scaling or a
position-unit error.

### 4.2 Axes, state blocks and run-level behaviour

At peak, centred `ddof=1` empirical variance / mean claimed P:
**N 2.65, E 3.68, D 8.17** (about-zero ratios N 2.66, E 3.61, D 8.42; centred `ddof=0`
N 2.60, E 3.60, D 8.01).  Fraction of runs exceeding claimed 1σ: 50% (N), 58% (E),
while expected for a consistent 1σ axis is 31.7%.  The 2-D radial `h/P_rad` distribution is
systematically inflated: median 1.44 (consistent 2-D median 1.18), 78% of runs above
`P_rad` (expected 60.7%), 20% above 2× (expected 13.5%), 8% above 3× (expected 1.1%);
quantiles are 0.63/1.06/1.44/1.86/2.68 (10/25/50/75/90%).  This is a systematic
across-run effect, not a few outliers.  The worst 5 runs (h 95–122 m) are spread over
geometries 10001/10002 and are not the only source of the pooled ratio.

### 4.3 Geometry and P heterogeneity

| geometry | n | mean peak error (N,E) m | empirical std (m) | mean model P_rad (m) | empirical/P |
|---|---:|---:|---:|---:|---:|
| 10000 | 10 | (+10.91, +0.11) | 40.60 | 31.74 | 1.28 |
| 10001 | 10 | (+6.47, −4.99) | 84.91 | 31.99 | 2.65 |
| 10002 | 10 | (+2.27, +14.17) | 63.65 | 32.12 | 1.98 |
| 10003 | 10 | (−8.16, −5.40) | 47.20 | 29.92 | 1.58 |
| 10004 | 10 | (+17.54, −12.97) | 34.21 | 32.00 | 1.07 |

The model P_rad varies only 29.9–32.1 m across geometries while empirical std varies
34.2–84.9 m; the model does not capture geometry-specific outage error growth.
Between-geometry mean differences account for 5.04% of the peak radial variance; within-
geometry 94.96%.  Four of five geometries are 1.5–2.65× while the best (10004) is 1.07×.
Finite-sample group effects are bounded by this ANOVA, but the pooled gap remains
overwhelmingly within-geometry/variance-driven.

### 4.4 NEES / NIS relationship

From the frozen 50-run outage-run figdata (50 Hz NEES; 1 Hz NIS), independently recomputed:

| window | NEES15 mean (expected 15) | NEES tail >37.697 | NIS mean (expected 6) | NIS tail >22.458 |
|---|---:|---:|---:|---:|
| outage-run aided 60–120 | 49.97 | 0.429 | 6.751 | 0.00467 (pass) |
| outage-run outage 120–180 | **65.16** | **0.698** | n/a (no GNSS) | n/a |
| outage-run post 180–300 | 37.29 | 0.361 | 6.542 | 0.00617 (fail) |
| outage-run full 60–300 | 47.43 | 0.462 | 6.612 | 0.00567 (fail) |
| separate fully-aided 50-run, full 60–300 | **43.67** | **0.412** | 6.551 | 0.00333 (pass) |

Per-run outage-window NEES mean ranges 19.4–215.7 (median 53.7); essentially all runs
exceed the expected 15.  NIS mean in its band only says the innovation sequence is
acceptable on average; it does not validate the state error covariance.  NIS tail fails in
the outage-run full/post windows even while the mean is in band.  Verification-engineer's
independent diagonal-normalized block estimates (biases not stored in frozen figdata) show
that fully-aided NEES failure is driven by velocity/attitude/bias-related states (2-D
position block ~consistent), whereas the outage window adds position-block inflation
(~2.54× expected per dof) plus velocity (~4.60), attitude (~2.96) and a bias residual
(~5.18).  This matches the dev full-P group decomposition below.

## 5. Dev/validation full-P, group-NEES and component-ablation evidence

**Seeds (all <10 000; no verification seeds):** 9004–9008/9304–9308 and
9601–9606/9701–9706 (11 pairs; 11 distinct trajectories/trials).  **Setup:** frozen
`configs/sim_mixed.yaml` 300 s with outage [120,180), frozen D032
`configs/nav_conventional.yaml` (SHA `62ef439f…`), gate disabled, data-only init,
`run_conventional(..., store_covariance=True)`; full `P_hist` shape `(11,15001,15,15)`.
Component ablations alter only the simulator's IMU error components in memory; the filter
config/Q/R/P0 is unchanged (no tuning).  The n=11 ensemble is descriptive and not a
replacement for the frozen 50-run Figure 2.

### 5.1 Full-P identity and implementation checks (full mode)

- `P_hist` shape `(11,15001,15,15)`; all finite; maximum asymmetry 0.0; minimum 10 Hz
  eigenvalue 4.21e-10 (>0); `n_p_hist == n_imu`; PVA errors finite; all seeds <10 000; no
  verification seeds.
- Blue from full P at peak = **31.5808 m**, matching the frozen 50-run blue **31.5539 m**
  within 0.085% (different ensemble).  P_rad CV = 4.19%; Jensen = 1.0016.
- Recomputing 15-D NEES from `x=[dp,dv,dψ,db_a,db_g]` and full P yields outage mean
  **53.67 m** (n=11) vs frozen 65.16; aided 67.5, post 45.5; NIS full mean 7.42,
  tail 0.0111.  The dev ensemble has the same qualitative failure and NIS mean-in-band /
  tail-fail pattern; absolute magnitudes differ because n=11 uses distinct geoms/trials.
- The filter P is **not sensitive to the true error components**: peak blue is
  31.5806–31.5832 m across all eight modes (std 0.00125 m).  The error components change
  red/NEES dramatically while P stays fixed.
- **Independent cross-check:** verification-engineer recomputed the full-P identity,
  group NEES and all eight mode aggregate numbers from the delivered NPZs and reported
  **no discrepancy** (`artifacts/verification/consistency_investigation/nav_dev_crosscheck.json`,
  SHA-256 `65f734ae7125c5ebfb721fc44ba7ed03df3fac5aba11c0af116a0b07ce6d40c5`; script
  `verification/scripts/check_nav_dev_crosscheck.py`, SHA-256
  `9f039ba5e092616be243e76169d35a096858f75c75976811aba926f2dfc17ed3`; commit `94b417d`,
  built on their dev cross-check commit `536117e`).  They independently obtained full
  outage NEES 53.66933, position group 9.514943, aided position 3.174947, and the same
  mode ordering/ratios.  They also independently reproduced the D038 ablation and
  white-matched numbers and confirmed D038 closure hashes (`2a673a62…`, `3b864407…`,
  config SHA unchanged `62ef439f…`).

### 5.2 Full-P group NEES

Expected group means equal the group dimension.  Ratios to expected (full mode, n=11):

| state group (df) | outage 120–180 mean (ratio) | aided 60–120 mean (ratio) |
|---|---:|---:|
| position (3) | **9.51 (3.17×)** | 3.17 (1.06×) |
| velocity (3) | 12.80 (4.27×) | 8.56 (2.85×) |
| attitude (3) | 10.14 (3.38×) | 14.37 (4.79×) |
| accel bias (3) | 13.15 (4.38×) | 23.92 (7.97×) |
| gyro bias (3) | 8.21 (2.74×) | 9.07 (3.02×) |
| bias combined (6) | 20.99 (3.50×) | 34.02 (5.67×) |
| PVA marginal (9) | 29.95 (3.33×) | 32.41 (3.60×) |
| full 15-D (15) | **53.68 (3.58×)** | 67.50 (4.50×) |

In the aided window the 2-D position block is essentially consistent (position group 3.17
vs expected 3), while velocity/attitude/bias groups fail; this explains why the fully-aided
50-run 2-D position curves can be consistent while full NEES is 43.7.  In the outage window
position also becomes strongly inconsistent (3.17× expected), matching the Figure 2
blue/red gap.

### 5.3 D029 / GM / on-off step / white component ablation

Peak `red/blue` (n=11 dev seeds; D032 fixed; outage [120,180); 10 Hz):

| mode | components present | peak red (m) | peak blue (m) | ratio | NEES outage | NEES aided | NIS full mean/tail |
|---|---|---:|---:|---:|---:|---:|---:|
| full | white+GM+step+D029 const | 69.09 | 31.58 | **2.188** | 53.67 | 67.52 | 7.42 / 0.0111 |
| step_only | white+step | 68.12 | 31.58 | **2.157** | 53.43 | 67.50 | 7.39 / 0.0111 |
| no_gm | full minus GM | 67.98 | 31.58 | 2.152 | 53.39 | 67.33 | 7.39 / 0.0111 |
| no_constant | full minus D029 const | 69.22 | 31.58 | 2.192 | 53.71 | 67.68 | 7.42 / 0.0111 |
| no_step | full minus step | 18.79 | 31.58 | **0.595** | 5.70 | 10.05 | 6.03 / 0.0056 |
| constant_only | white+D029 const | 18.86 | 31.58 | 0.597 | 5.63 | 9.97 | 6.03 / 0.0056 |
| gm_only | white+GM | 18.79 | 31.58 | 0.595 | 5.71 | 10.11 | 6.03 / 0.0056 |
| white_only | white | 18.88 | 31.58 | 0.598 | 5.64 | 10.02 | 6.03 / 0.0056 |

- **Step bias dominates the outage gap.**  `step_only` reproduces the full outcome
  (68.12/31.58, NEES 53.43 vs full 53.67); removing steps drops to 18.79 m and NEES 5.70.
  Using the full mode as reference: removing step removes **92.6%** of the full peak
  variance; `step_only` explains **96.96%** of the full excess variance over the white-only
  baseline.  `no_constant` changes variance by −0.38% (no reduction); removing GM explains
  ~3.2% of full peak variance; `constant_only` and `gm_only` are indistinguishable from
  white-only.
- **D029 constant stress does not cause this outage gap.**  It is a large true component
  (accel const RMS 0.0178 m/s²; gyro 2.39e-4 rad/s) but the filter's high bias-Q random walk
  and 120 s aided updates absorb it; constant-only is over-conservative (ratio 0.597) and
  no_constant stays at full inconsistency.  Step bias RMS is smaller (accel 0.0116 m/s²,
  gyro 1.22e-4 rad/s) but switches on/off unpredictably; it is the process the 15-state
  model does not represent.
- True component norms (outage RMS, full mode): accel const 0.01782, GM 6.0e-5,
  step 0.01163, white 0.00276, total 0.02189 m/s²; gyro const 0.000239, GM 1.7e-5,
  step 0.000122, white 0.000529, total 0.000245 rad/s.  GM is negligible.
- **P is over-conservative when only white/GM/D029-const are present** (ratio 0.60,
  NEES 5.6–5.7 vs expected 15) **and under-conservative for step/full** (ratio 2.16–2.19,
  NEES 53+).  This is the signature of a fixed, misspecified bias process, not a unit or
  extraction bug.

## 6. D032 / D038 assumptions, and what "properly tuned" means

- **D032 config:** `q_accel=5.087e-8`, `q_gyro=1.9038e-9` match the ADIS white-noise PSDs;
  `q_accel_bias=2.4927e-7 = 1e4×GM`, `q_gyro_bias=5.641e-11 = 30×GM` are deliberately
  inflated above the GM driving noise to absorb unmodelled on/off step biases
  (`docs/nav_assumptions.md`); R = 0.5 m / 0.05 m/s; P0 nominal (position 3 m, velocity
  0.5 m/s, roll/pitch 2°, yaw 20°, accel bias 0.05 m/s², gyro bias 0.005 rad/s).  The
  inflated bias Qs are tuned values, not datasheet/derived values.  The 15-state model has
  no discrete on/off step-bias state and no explicit step timing.
- **Why Q inflation cannot fix it:** larger bias Q makes the bias state appear more
  uncertain, which lets the filter track steps better during aided updates but also makes
  P grow/predict differently during an outage and changes gain/outage accuracy.  No single
  Q matches both a white/GM/constant-only truth and a step-dominated truth: the same P
  cannot be both over-conservative (ratio 0.60) in one and under-conservative (2.16×) in
  the other.
- **D038 attempt:** pre-registered grid (12 candidates; Q bias scales, PVA Q, P0, R) found
  **no candidate eligible** at tuning (`artifacts/logs/nav_d038_result.json`, SHA-256
  `2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab`).  Examples
  (tuning seeds; NEES band 11.25–18.75,
  tail ≤0.005; NIS band 4.5–7.5):
  `d032_incumbent`: NEES 41.57/tail 0.392, outage 14.69 m;
  `q_bias_x3_both`: NEES 19.59/tail 0.096, outage 14.87 m;
  `q_bias_a15_g3`: NEES 11.26/tail 0.008, outage 16.45 m;
  `q_bias_x10_both`: NEES 10.59/tail 0.013, outage 21.53 m;
  `q_bias_x30_both`: NEES 7.72/tail 0.000, outage 27.56 m;
  `p0_x4`: NEES 42.97/tail 0.405, outage 11.88 m; `r_cov2`: NIS 3.40 (ineligible).
  D032 remains the frozen final baseline; D038 did not produce a validated replacement.
- **Model-matched sanity check:** with white-only truth and bias Q=0 / small P0 bias
  (`artifacts/logs/nav_nees_diagnostic_white_matched.json`, SHA-256
  `187fb8f734235b33c931e8dec093876213974bce279d128331f9a44a4bae8d75`; command/seed in
  file, seed 9601), NEES15 = 16.54 (expected 15), NIS 5.70, group position 2.70 (expected
  3).  This confirms the conventional implementation can be consistent when the assumed
  error model matches the simulator; the full-distribution inconsistency is model
  misspecification, not an implementation/unit defect.
- **Existing D038 fully-aided ablation matches the outage result.** On seed 9601
  (`artifacts/logs/nav_nees_diagnostic_ablation.json`, SHA-256
  `f74535c97ae9fa249c3149f166b8d9aabc25fd3d34be6ced85051967ff0f77cf`):
  `full` NEES15 41.40, `step_only` 41.11, `no_step` 7.15, `white_only` 6.89,
  `constant_only` 6.90, `no_constant` 41.39, `no_gm` 41.11, `gm_only` 7.14.  Step bias
  dominates fully-aided NEES too; D029 constant and GM do not.  Verification-engineer
  independently reproduced these values and the white-matched values (NEES15 16.5431,
  NEES9 7.1918, NIS 5.7006, position 2.6972; no discrepancy; commit `94b417d`).

## 7. Would a properly tuned filter show blue ≈ red?

- **Yes, for a correctly specified, consistent filter in expectation.**  If the model
  includes the dominant error processes (or its Q/P equivalently represents them), P is
  unbiased for the actual error covariance and errors are zero-mean, then
  `E[Var_N+Var_E] = E[P_NN+P_EE]`, so `red ≈ sqrt(mean P_NN+P_EE) ≈ blue` up to sampling
  (~10% in σ at n=50), finite-sample √ concavity (~0.3%), mean-of-√ Jensen (~0.03%) and a
  small mean-offset term.  The observed 1.78× ratio is far beyond those effects.
- **No simple Q/R/P0 retune of the current 15-state model made it consistent in D038.**
  Bias-Q inflation improves NEES/tail by inflating P/state covariance, but overshoots the
  NEES band or degrades outage error; D038 found no eligible candidate.  A properly tuned
  filter for **this simulator** would need either explicit step/adaptive bias modeling or
  covariance inflation sufficient to represent the actual step-error growth; a filter tuned
  only to minimize outage error can remain overconfident (NIS in band, NEES and blue/red
  inconsistent).  Any such model/tuning change would require separate approval and is
  explicitly outside task-9.
- D032's outage error remains better than the learned candidate (and its NIS mean is in
  band), but its 2-D position covariance during GNSS denial is not calibrated: the model
  should claim about **31.6 m** at the peak if it were consistent, yet empirical spread is
  **56.2 m**.  Its covariance is instead consistent in aided/post position windows, so the
  problem is specifically outage error-process modeling, not a global P scale or unit bug.

## 8. Implementation / plotting / unit-bug exclusion

- **Purple/Red/Blue** definitions and Figure 2 are correct per post-release spec/captions:
  grey individual runs, red empirical 2-D 1σ, blue MBKF model-claimed 2-D 1σ only, shared
  y-axis, outage [120,180), learned no covariance/no blue.  Both nav and verification
  independently reproduce both curves and peak numbers exactly; no plotting bug.
- **Blue source is the MBKF covariance diagonal**, not an ad-hoc scaled curve.  Frozen
  NPZ contains only `claimed_sigma_fig` (first 9 diagonals) and scalar NEES; no hidden full
  P; no learned blue.
- **Full-P dev check** verifies P symmetry (max asym 0), positive-definiteness, finiteness,
  shape/row count, and that `sqrt(diag(P))` / group NEES can be computed directly from P;
  blue from dev full P reproduces frozen blue within 0.085%; NEES from P/errors is large in
  outage and matches the known frozen failure pattern.  NIS mean in band while state
  NEES/blue-red are inconsistent is expected because they test different quantities.
- **No evidence of a unit bug** (P in m², errors in m, sigma = √P; no swaps) or an
  implementation bug in propagation/update; existing D038 independent reproduction and
  white-matched consistency (NEES 16.54 vs 15) support this.

## 9. Limitations and what was not changed

- Frozen Figure 2 uses 10 Hz figdata and only the first 9 covariance diagonals (no full P,
  no bias states).  Full 15×15 P, group NEES and component ablations are from dev/validation
  seeds (n=11; no verification seeds); they are diagnostic and not a replacement primary
  result.
- The n=50 frozen empirical red has finite-sample uncertainty; sampling cannot explain 3.17×
  (99.9% upper variance factor ~1.50 for a consistent 2-D Gaussian).
- Component ablation uses a fixed D032 filter and in-memory simulator ablations; nonlinear
  interactions mean variance shares are descriptive, not an exact additive decomposition.
  It does not tune or retrain anything.
- No changes were made to frozen Gate V artifacts, post-release figures, final report,
  checkpoints, configs or the learned filter.  No verification seeds, filter rerun,
  retraining, tuning or primary 50-pair rerun occurred.  All task-9 outputs are labelled
  DIAGNOSTIC and live under the paths listed in §10 and verification-engineer's paths.

## 10. Evidence map, commands and hashes

**nav-engineer evidence (task-9):**
- `scripts/nav_consistency_fig2.py` — SHA-256 `848f13315ad577f9165049b9c75ae46e0a8d1d6a8d3d801cfaabd60e117ebf0c`
- `scripts/nav_consistency_plot.py` — SHA-256 `920977ceff19e48246ee0753b61e481ef69dd30f1bcf3ca07e8d09e9e57f0d77`
- `artifacts/logs/nav_consistency_investigation/frozen_fig2_decomposition.json` — SHA-256 `82027fc4d2218554941543e00ed1abc9c73a9cf25591e7ae43069b73285c5735`
- `artifacts/logs/nav_consistency_investigation/frozen_blue_red_curves.npz` — SHA-256 `290538bc6cc020766561b23b24cffaacba2278dd1036f7cd6633d0f8f18cbda7`
- `artifacts/logs/nav_consistency_investigation/dev_outage_ablation.json` — SHA-256 `166ad127bb97a550d1935facc4a0b6fd0b019b620718ea95f1e1963a6fc7e5fc`
- `artifacts/logs/nav_consistency_investigation/dev_outage_mode_*.json/.npz` — per-mode
  full-P/NEES/component evidence (8 modes); `fig2_consistency_diagnostic.png` — SHA-256
  `b58776853798d09b65c9fde2b9424947534b7af4f26c48981d82c0788ea16786`.
- `artifacts/logs/nav_consistency_investigation/manifest.json` — complete file hashes,
  commands, seeds and input hashes.
- `docs/nav_consistency_investigation.md` — this report.

**verification-engineer independent evidence (task-9; current as of nav report):**
- `verification/reports/blue_red_consistency_check.md` — SHA-256 `f323f68e9471b577b0188cc2a36aff2caa1d200845507b9a41fb4df87d34c78d`
- `artifacts/verification/consistency_investigation/nav_dev_crosscheck.json` — SHA-256 `65f734ae7125c5ebfb721fc44ba7ed03df3fac5aba11c0af116a0b07ce6d40c5`;
  `verification/scripts/check_nav_dev_crosscheck.py` — SHA-256 `9f039ba5e092616be243e76169d35a096858f75c75976811aba926f2dfc17ed3`;
  cross-check commits `536117e` and `94b417d` (no discrepancy; includes D038/white-matched).
- `verification/scripts/check_mbkf_consistency.py` — SHA-256 `bd05fbe305e09ad7c8a320449a1e402fdae822db1ed6b0f2d79cc731c08c58e2`
- `artifacts/verification/consistency_investigation/blue_red_consistency_check.json` —
  SHA-256 `8faeb95d73585093cb5c06820974035871aad8871c60ac08bceaf49b9867b4a9`;
  `blue_red_curve_decomposition.csv` — SHA-256 `97bec54e256b00da2c71e6454c038e6b5d78e846d81a88614e96be5cbb520bca`;
  `blue_red_consistency_diagnostic.png` — SHA-256 `3edf5e57bfaa153e44a1a7bc366132f01d1960baac454291ff0d8c36ad5b570d`.
  Their corrected report/evidence (`bcab30e`) confirms the definitional correction and
  frozen-only audit; no filter rerun or seed use.

**Existing nav evidence used (produced earlier under D038; not new task-9 runs):**
- `artifacts/logs/nav_nees_diagnostic_ablation.json` — SHA-256 `f74535c97ae9fa249c3149f166b8d9aabc25fd3d34be6ced85051967ff0f77cf`
- `artifacts/logs/nav_nees_diagnostic_white_matched.json` — SHA-256 `187fb8f734235b33c931e8dec093876213974bce279d128331f9a44a4bae8d75`
- `artifacts/logs/nav_d038_result.json` — SHA-256 `2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab`;
  `artifacts/logs/nav_d038_tuning.json` — SHA-256 `3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334`;
  script `scripts/nav_nees_diagnose.py` — SHA-256 `35c0c1837b42df322895565a7dd57054f19948aae69e6230a55e1d16fbc4b92f`.

**Commands:**
```bash
PYTHONPATH=src python3 scripts/nav_consistency_fig2.py --stage frozen
PYTHONPATH=src python3 scripts/nav_consistency_fig2.py --stage dev \
  --modes full white_only gm_only step_only constant_only no_step no_constant no_gm
PYTHONPATH=src python3 scripts/nav_consistency_fig2.py --stage aggregate
MPLCONFIGDIR=.cache/mpl PYTHONPATH=src python3 scripts/nav_consistency_plot.py
```
Frozen inputs read only: 50 `figdata/outage/*_conventional.npz`, `mc_paired_trials.csv`,
`mc_outage_summary.json`, `fully_aided_sim_summary.json`, `consistency_windows_*.json`,
post-release `provenance.json`/`captions.md`/plot script, plus frozen D032/sim configs and
the dev/validation simulator.  No frozen output was modified.
