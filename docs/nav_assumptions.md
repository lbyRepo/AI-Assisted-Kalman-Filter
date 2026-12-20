# Navigation assumptions, deviations and Gate N evidence

Owner: nav-engineer.  Scope: navigation core, simulator, features, and the
conventional baseline.  This file records what the paper leaves under-specified,
what was chosen, how the baseline was tuned (only on seeds < 10 000), what was
tested, and what was **not** verified at Gate N.  The D029 addendum (per-seed
constant turn-on bias for the ADIS primary profile) and the D032 pre-registered
baseline-fairness regrid are recorded in Sections 2 and 5; neither required a
change to the frozen navigation config/filter.  The later D038 consistency/
outage-fairness regrid failed at its pre-registered tuning gate; following the
pre-registered fallback and the lead's confirmation of option (2), D032 remains
the frozen final conventional baseline (not superseded) and no config changed.

## 1. Paper under-specification and chosen conventions

| item | paper status | implementation |
|---|---|---|
| Initial alignment | not specified (filter initial state, initial covariance, lever arm handling) | data-only `align_gnss_aided`: first valid GNSS p/v, accelerometer levelling over a 1 s window, GNSS-velocity heading when moving else configured yaw prior, zero initial biases, P0 from config. Oracle truth init exists only in `align_oracle_truth` for labelled tests. Both filters receive the same initial state and PVA covariance. |
| LSTM input width | text/figure say 1×30; text also concatenates CNN output | nav core returns 30 engineered features + a raw `(M,15)` CNN window. The 30-D primary (paper-consistent; D040) and the 31-D CNN-scalar extension as a reported ablation/sensitivity (D006 superseded) are implemented in the AI policy. |
| Feature timing | feature names appear to use the current posterior | causal one-update lag: `[xpost_{k-1}-xpost_{k-2}, xpost_{k-1}-xpred_{k-1}, y_k-y_{k-1}, innovation_k]` (D007). In closed loop xpred=0 so groups 2 and 4 equal previous xpost and current innovation; the current xpost is never used. |
| Missing feature history | unspecified | term-wise zero fill (literal D007). At the first active update groups 1 and 2 are zero, group 3 is the absolute `y_0`, group 4 is the innovation. AI normalization should account for this. |
| Attitude in features | "3-D attitude" unspecified | ZYX Euler `(roll,pitch,yaw)` in radians; yaw is wrapped to `[-pi,pi]`, so long turns can show ±π jumps in the CNN window. The policy may unwrap/replace this feature if desired; the core does not silently modify it. |
| CNN window timing | M=50 at 50 Hz, “last 1 s” | last 50 state rows ending at the mapped GNSS epoch, zero-padded at sequence start. Rows carry 50 interval IMU samples = 1.0 s of IMU, while their state timestamps span 0.98 s; sample numbering/timing is documented in `docs/nav_api.md`. |
| Raw vs normalized features | approved contract says normalized; D009 gives normalization to the AI policy | nav core passes raw physical units (position m, velocity m/s, angles rad, accel m/s², gyro rad/s) and does no normalization. The AI owns training-derived normalization buffers. |
| GNSS timestamp alignment | real data has gaps/irregular epochs; paper does not specify | explicit GNSS→nearest-IMU-epoch mapping with returned mapped times/timing errors; no interpolation; optional tolerance; ceil rule available via `map_gnss_to_imu`. |
| Feedback/reset and feature snapshots | paper says error states are reset after correction | closed-loop feedback every update; `xpred=0`; `xpost` snapshots are pre-reset; features are recorded before the current gain is applied. |
| IMU error model for simulation | paper simulation used constant biases + white noise; real data BNO055; no GM/step details | primary ADIS16465-class: white ARW/VRW, stationary first-order GM bias with σ = datasheet BI and τ_c = 100 s, on/off step bias, and the D029 per-seed constant turn-on bias draw (uniform ±0.02 m/s² accel / ±0.0002 rad/s gyro per axis; stress assumption, not datasheet); secondary BNO055-like with fixed turn-on bias and no D029 draw. Realized per-run bias = fixed turn-on + D029 draw + GM + on/off step + white. See `docs/nav_imu_profiles.md` for sources/assumptions. |
| Bias random-walk PSD | paper real-data PSDs given but not the simulated source; no GM | GM driving-noise PSD is `2σ²/τ_c` (dimensionally correct); the tuned baseline inflates it for unmodeled steps. See Section 2. |
| Gating | paper describes no gating | primary configs disable gating for both filters. Gating is a sensitivity with the same NIS rule for both filters; enabling learned gating requires tracked covariance (raises otherwise). |
| Simulator GNSS | paper used Spirent RF at 100 Hz; our approved scope is loose PV at 50 Hz IMU/1 Hz GNSS | direct PV at the antenna with white/correlated noise/outliers and configurable outages; no RF/pseudorange simulation. |
| Reference origin | unspecified | the origin is the configured trajectory datum, not truth at t0. Truth/NED measurements/features share this data-side datum; slices keep the parent datum. No truth-derived origin enters the pipeline (D005 strictness). |
| Slice/origin | unspecified | `slice_subtrajectories` keeps the parent ReferenceFrame; position features are not re-zeroed at slice start. The AI may normalize or the caller may originate separately. |
| Truth replay tolerance | none | interval-averaged IMU + RK2 captures Earth/transport/gravity; measured ideal replay error ~0.002 m (60 s) growing to ~0.27 m (300 s) due to 50 Hz coning/sculling discretisation. Tests assert <0.02 m over 60 s. |
| Learned covariance | DNN gain is not a Kalman gain | 9x9 P is propagated with the shared core and updated in Joseph form with the DNN gain and lever-arm-aware H; it is diagnostic only, never used to compute the gain. NIS consistency of a learned run should be reported, not hidden. |

### Position-error parameterisation approximation (requested by orchestrator)

Internal position is geodetic; external `p` and `δp` are origin-NED.  Error
injection uses local geodetic increments (`dlat=δp_N/(R_M+h)`, `dlon=...`,
`dh=-δp_D`) while the measurement residual is the origin-NED difference, and
`H` position rows are identity.  The frame rotation between local NED at the
current position and NED at the origin is O(displacement/R).  For the 300 s
trajectories, displacement reaches ~2.5 km ⇒ ~4e-4 rad; a 1 m aided position error
is affected at the sub-millimetre level, a 100 m outage error at ~4 cm.  This is
negligible relative to the metre-level/outage errors reported, but it is an
approximation, not an exact coordinate transformation.  Error-state χ² tests
(NEES/NIS) were run on the actual propagation, with the usual finite-sample
interpretation.  The F/H finite-difference tests use the actual nonlinear
propagation and H function.

### Other conventions worth restating

* `x = true − estimate`; attitude `R_true = Exp([δψ]×) R_hat`; bias errors are FRD;
  feedback adds and resets.  All H signs follow from this (see
  `docs/nav_conventions.md`); the lever-arm gyro-bias block is **+R[l_b]×**,
  correcting the earlier draft minus sign (accepted by the orchestrator, D004).
* Lever-arm antenna velocity uses the **Earth-relative** body rate
  `ω_eb = ω_ib − C_n^b ω_ie^n` in truth, the filter correction and H; using `ω_ib`
  would give a stationary body spurious antenna velocity.  The neglected O(Ω·l)
  attitude dependence of ω_eb in H is documented.
* Earth-referenced velocity convention: `v_ant = v_imu + C(ω_eb × l_b)`; there is
  no transport-rate cross-term for Earth-referenced velocity.
* Gauss–Markov bias: stationary initialization `b0~N(0,σ²)`; BI is interpreted as
  the stationary 1-sigma, not a generic Allan minimum.  For a first-order GM the
  Allan deviation peaks near 1.89τ_c at ~0.664σ; τ_c is an assumption (100 s ADIS,
  50 s BNO055).  Sources and the recorded discrepancy (ADIS accel BI 3.6 µg, not
  50 mGal) are in `docs/nav_imu_profiles.md`.
* Q mapping: the GM driving-noise one-sided PSD is `q=2σ²/τ_c`; using `2σ²τ_c`
  was dimensionally wrong and was removed.  Unit test
  `test_gm_driving_noise_psd_mapping_and_sensitivity_config` checks the mapping
  and the GM sensitivity config.
* IMU sample timing: sample k≥1 is the interval average over `(t_{k-1},t_k]` and
  propagates t_{k-1}→t_k; sample 0 is instantaneous at t0 and is only the first
  CNN row.  This makes features causal; the interval convention is why a 1 s
  window is 50 rows.  Simulator truth, GNSS truth and all drivers share it.
* No hidden initial-error draw is used.  Initial errors arise from GNSS noise and
  data-only alignment; per-trial seeds control all IMU/GNSS noise streams and the
  D029 constant turn-on draw (dedicated streams `accel_turn_on`/`gyro_turn_on`),
  while geometry seeds control only the trajectory (seed→stream mapping in
  `docs/nav_api.md`).  The D029 draw is independent of the GM initial state,
  white noise, on/off schedule and GNSS noise, and is identical for both filters
  and for all geometries sharing a trial seed.

## 2. Conventional baseline tuning (seeds < 10 000 only)

**Tuning seeds**: geometry seeds 9001/9002 with trial seeds 9301/9302 (all
< 10 000).  **Disjoint validation seeds**: geometries 9004–9008 with trial seeds 9304–9308.
No seed in 10 000–10 004 or 20 000–20 049 was used for Q/R/P0 tuning, model
selection, or normalization.  The frozen primary config is
`configs/nav_conventional.yaml` (SHA-256
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`, unchanged
through D032); the verification engineer runs it unchanged.

**Setup**: 300 s mixed ADIS16465-class simulation, outage [120,180) s, data-only
alignment, gate disabled (same for both filters), R = simulated GNSS noise
(0.5 m position, 0.05 m/s velocity per axis), white-noise PSDs fixed to the
ADIS-derived values, P0 from config (D032 tested P0 alternatives; none confirmed
under validation on the disjoint seeds).  GM driving-noise bias PSDs
are `q_ba=2.492736359e-11 m²/s⁵` and `q_bg=1.880354443e-12 rad²/s³`.

**Grid and selection (initial pre-D029 tuning).**  We scanned bias-PSD multipliers
relative to the GM driving-noise values.  The grid below was run before D029 was
added and is retained as the initial tuning record; the D029 re-validation of the
frozen candidate is below.  Tuning results (mean over the two tuning sequences;
`NIS` is the mean over all used updates; `out2d` is the 2D position RMS during the
60 s outage; `pre` is the 3D aided RMS over 30–120 s):

| q_accel_bias ×GM | q_gyro_bias ×GM | out2d [m] | NIS mean | pre [m] |
|---:|---:|---:|---:|---:|
| 1 | 1 | 25.44 | 17.05 | 0.239 |
| 1 | 100 | 19.37 | 13.25 | 0.250 |
| 100 | 100 | 18.73 | 8.06 | 0.252 |
| 100 | 1000 | 28.71 | 7.70 | 0.257 |
| 100 | 3000 | 33.75 | 7.49 | 0.259 |
| 100 | 10000 | 38.76 | 7.19 | 0.260 |
| 1000 | 100 | 17.19 | 6.59 | 0.256 |
| 3000 | 100 | 16.40 | 6.28 | 0.259 |
| 10000 | 100 | 15.71 | 6.05 | 0.261 |
| 100000 | 100 | 16.12 | 5.79 | 0.265 |
| 1000000 | 100 | 18.75 | 5.58 | 0.268 |
| **10000** | **30** | **14.84** | **6.17** | **0.259** |
| 10000 | 300 | 21.57 | 5.97 | 0.262 |

The out2d/pre columns are means over the two tuning seeds; raw per-seed values
and the full grid are in `artifacts/logs/nav_baseline_tuning_grid.json`.
Although the tuning runs were launched before the gating-asymmetry correction,
the 0.999 gate rejected zero updates in every tuning run (gate count 0 per seed),
so the results are identical to the gate-disabled protocol now frozen.  The
GM-derivation row (1,1) is the correct-Q sensitivity; it
is statistically inconsistent (mean NIS ~17 for 6 dof) because the simulator adds
large unmodelled on/off step biases that the 15-state bias random walk does not
model.  Inflating the bias PSDs is the conventional remedy (option (ii) agreed by
the orchestrator): the chosen values are **tuned, not GM-equivalent**, and are
labelled so in the YAML.  The GM derivation is preserved in
`configs/nav_conventional_gm.yaml`.

**Selection criterion**: among candidates with tuning NIS mean in the
approximately consistent range 5.5–6.5 (expected 6, finite/correlated sample), choose
the one with the lowest mean outage 2D RMS, then confirm on the disjoint validation
seeds.  Candidate (10000, 30) met this.  (10000, 100) was close; (10000, 30) was
better on outage and still had NIS ≈ 6.17.  Smaller gyro-bias PSDs were not
explored beyond the consistency boundary; reducing q_gyro_bias further would
increase NIS above the consistent band.  The tuned values are:
`q_accel_bias = 2.492736359e-7 m²/s⁵` (10 000 × GM), `q_gyro_bias =
5.641063329e-11 rad²/s³` (30 × GM).

**Pre-D029 tuning/validation summary (historical).**  The initial grid above was
run on the pre-D029 distribution.  On the initial five-seed validation the tuned
candidate had aided pre 3D RMS 0.283 m, outage 2D RMS 23.59 ± 9.62 m, post 0.322 m,
NIS 6.63; the 1e4× accel / 100× gyro alternative was statistically indistinguishable
(outage 23.93 ± 14.62 m, NIS 6.45); the GM-derivation sensitivity had outage
19.13 ± 8.55 m but NIS 62.75 and aided pre 3D 0.760 m.

**D029 re-validation (final distribution, frozen config unchanged).**
`scripts/nav_validate_baseline.py` now evaluates the frozen tuned candidate and
the GM-derivation sensitivity on both the tuning seeds (9001/9002, trials
9301/9302) and the five disjoint validation seeds (geometries 9004–9008, trials
9304–9308) with the ADIS D029 per-seed constant turn-on bias enabled.  Results
(`artifacts/logs/nav_baseline_validation.json`):

| subset | candidate | aided pre 3D RMS [m] | outage 2D RMS [m] mean ± sd | post-outage 2D RMS [m] | NIS mean over used updates |
|---|---|---:|---:|---:|---:|
| tuning (2 seeds) | frozen tuned (1e4× accel, 30× gyro GM) | 0.2595 | 14.69 ± 15.15 | 0.2455 | 6.17 |
| validation (5 seeds) | frozen tuned | 0.2833 | 23.52 ± 9.67 | 0.3221 | 6.63 |
| tuning (2 seeds) | GM-derivation sensitivity | 0.2391 | 25.32 ± 0.31 | 0.3071 | 17.06 |
| validation (5 seeds) | GM-derivation sensitivity | 0.7602 | 19.09 ± 8.43 | 0.5209 | 62.74 |

The frozen conventional config was **not changed** by the D029 addendum: no retune
of Q/R/P0 was required (tuning NIS 6.17, validation NIS 6.63, NEES consistent;
pre-outage/aided metrics essentially unchanged from the pre-D029 run).  The
alternative 1e4×/100× candidate was not re-run in the D029 validation (it was
statistically equivalent pre-D029; the frozen config is unchanged).  Tuning-seed
outage spread is large (two seeds, sd 15 m) and outage performance is dominated by
random on/off step realizations; consistency and aided metrics are the stable
criteria.  These D029 re-validation numbers were the pre-D032 incumbent evidence;
the D032 pre-registered fairness regrid below is the final selection/freeze
evidence under the same distribution.

Fully-aided consistency evidence for the frozen config under the final D029
distribution (120 s, no outage, data-only init, gate disabled, seed
9601/geometry 9601, NEES sampled every 0.5 s over 30–110 s;
`artifacts/logs/nav_nees_nis_evidence.json`): NEES mean 15.50 (expected 15 for 15
error states; median 11.68), NIS mean 5.69 (expected 6 for 6 dof; median 4.96,
max 17.67 below the 0.999 threshold 22.46), final covariance minimum eigenvalue
4.73e-10 > 0.  Constant-bias convergence with noiseless IMU/GNSS (D029 draw
disabled for the known-bias test): accelerometer-bias error < 5e-3 m/s² and
gyro-bias error < 5e-5 rad/s after 120 s (the test uses tighter observed bounds).

### D029 addendum implementation

* Bounds (stress assumption, not a datasheet claim): each body axis independent,
  uniform on ±0.02 m/s² (accel) and ±0.0002 rad/s (gyro), per trial seed.
* Seed streams: dedicated child indices 9/10 of `SeedSequence([seed, 2]).spawn(11)`
  (`accel_turn_on`, `gyro_turn_on`); first nine streams are unchanged from Gate N
  and the draw is independent of GM initial state, white noise, on/off schedule and
  GNSS noise.  Geometry seed never enters the draw.  `sample_turn_on_bias(profile,
  seed)` exposes the deterministic realization; the same seed gives the same draw
  for both filters and any geometry.
* Dataset recording: realized bias = fixed turn-on + D029 draw + GM + on/off step
  + white; `bias_a_const`/`bias_g_const` contain the total constant component
  (fixed + draw), `bias_*_total = gm + step + const`, and
  `metadata["turn_on_bias"]` records bounds, fixed/random/total vectors, stream
  names and the stress-feature flag.  Raw IMU = ideal + total bias + white.
* Generic profile feature: `AxisNoiseSpec.random_turn_on_bias_max` (0=off).  Enabled
  only for the ADIS primary; BNO055 secondary unchanged (fixed turn-on biases,
  random draw 0), documented in its YAML and `docs/nav_imu_profiles.md`.
* Tests added: distribution/spread/bounds over 6000 trial seeds, same-seed
  determinism, different-seed difference, geometry independence, independent
  GM/white stream correlation check, dataset-level bias component sum and white
  reconstruction, metadata fields, secondary-profile no-draw behavior, and both
  filters consuming the same realization (the existing identical-init/mechanisation
  test now runs under D029).  Verification seeds were not used.

### D032 pre-registered baseline-fairness regrid (final freeze)

**Pre-registration (written before any D032 grid run).**  File
`artifacts/logs/nav_baseline_regrid_prereg.json`, created 2026-12-20T15:26:38Z,
SHA-256 `21ff8a6962c4434a2089a271f5497e019fd1065ad52c473769d0ccd866ffc854`
(sidecar `artifacts/logs/nav_baseline_regrid_prereg.sha256`; candidate-grid
SHA-256 `2e72f9338e6a44351a31688dca3f501bb302ca2bc93424a1fdc2cf7daad20b29`;
the file was made read-only after registration).  The runner
`scripts/nav_baseline_regrid_d029.py` verifies the pre-registration hash and the
frozen base-config/profile/sim hashes before running.  The grid and rules were
created after the D029 certification and before any D032 tuning/validation run.

**Pre-registered candidate grid and rules.**  Eleven candidates, all gate-off and
otherwise identical, on the same D029 simulator and 300 s/60 s-outage protocol
with data-only alignment.  `q_a`/`q_g` are multipliers of the incumbent bias
random-walk PSDs (`q_accel_bias`/`q_gyro_bias`); `R×s` scales the GNSS covariance
by s; `P0×s` scales all 15 P0 variances by s.  Grid: (1) incumbent
`q_incumbent_a1e4_g30`; Q variants `q_a3e3_g30`, `q_a3e4_g30`, `q_a1e4_g10`,
`q_a1e4_g100`, `q_a3e3_g100`, `q_a3e4_g100`; R variants `r_cov2`, `r_cov0p5`
(incumbent Q/P0); P0 variants `p0_x4`, `p0_x0p25` (incumbent Q/R).  These are the
incumbent plus enough nearby Q/R/P0 alternatives to test fairness.  Tuning seeds
are (geometry, trial) (9001,9301), (9002,9302); validation seeds are (9004,9304)
through (9008,9308); no verification seed or 50-run outage result is used.

The primary selection metric is the mean 2D N/E outage RMS over the two tuning
seeds.  Eligibility is mean NIS over used updates across the two tuning seeds in
[5.0,7.0] (expected 6; an approximate-consistency guard, not the objective).
Ranking is by ascending mean outage; an incumbent-protection/tie margin of 2%
keeps the incumbent if its mean is within 2% of the best eligible mean.  The
pre-registered validation set is the incumbent plus the highest-ranked eligible
non-incumbent challenger.  Validation can confirm or veto the tuning finalist but
cannot promote a non-finalist.  A challenger replaces the incumbent only if its
validation mean 2D outage is lower, it is lower on at least 4 of 5 validation
seeds, its validation mean NIS is in [5.0,7.0], and its mean 3D outage is lower.
The full rules are in the pre-registration file.

**Tuning results** (per-seed outage and aggregates; command
`PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 scripts/nav_baseline_regrid_d029.py --phase tuning --workers 2`;
evidence `artifacts/logs/nav_baseline_regrid_tuning.json`, created 2026-12-20T15:32:30Z):

| candidate | modification | seed 9001 out2d [m] | seed 9002 out2d [m] | mean out2d [m] | mean out3d [m] | mean NIS | eligible |
|---|---|---:|---:|---:|---:|---:|---|
| q_incumbent_a1e4_g30 | incumbent | 3.980 | 25.406 | 14.693 | 18.399 | 6.169 | yes |
| q_a3e3_g30 | q_a×0.3 | 3.327 | 25.642 | 14.484 | 18.630 | 6.419 | yes |
| q_a3e4_g30 | q_a×3 | 6.160 | 25.452 | 15.806 | 18.571 | 6.000 | yes |
| q_a1e4_g10 | q_g×0.333333 | 11.855 | 25.234 | 18.544 | 20.557 | 6.315 | yes |
| q_a1e4_g100 | q_g×3.33333 | 4.173 | 27.244 | 15.709 | 19.403 | 6.050 | yes |
| q_a3e3_g100 | q_a×0.3, q_g×3.33333 | 5.175 | 27.622 | 16.399 | 19.913 | 6.275 | yes |
| q_a3e4_g100 | q_a×3, q_g×3.33333 | 3.142 | 27.582 | 15.362 | 19.110 | 5.908 | yes |
| r_cov2 | R×2 | 8.966 | 26.553 | 17.759 | 20.348 | 3.206 | no |
| r_cov0p5 | R×0.5 | 1.925 | 24.485 | 13.205 | 17.548 | 12.077 | no |
| p0_x4 | P0×4 | 0.741 | 23.023 | 11.882 | 16.983 | 6.418 | yes |
| p0_x0p25 | P0×0.25 | 4.936 | 27.150 | 16.043 | 19.438 | 6.149 | yes |

R candidates were NIS-ineligible (mean NIS 3.206 for R×2 and 12.077 for R×0.5).
Among eligible candidates, **p0_x4** had the lowest mean tuning outage (11.882 m,
before protection) vs the incumbent's 14.693 m, so the 2% incumbent protection did
not apply and p0_x4 was the tuning finalist and best non-incumbent challenger.
The nearest Q alternative (`q_a3e3_g30`) was 1.4% better than the incumbent
(14.484 m) and therefore within the pre-registered protection margin; all other Q
alternatives were worse.  P0×0.25 was eligible but worse (16.043 m).  All 11
candidates had per-seed fields in the tuning artifact; no NIS/NEES-only argument
was used for the choice.

**Validation confirmation** (command
`PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 scripts/nav_baseline_regrid_d029.py --phase validation --workers 2`;
evidence `artifacts/logs/nav_baseline_regrid_validation.json`, created 2026-12-20T15:35:22Z):

| seed (geo,trial) | incumbent out2d [m] | p0_x4 out2d [m] | incumbent NIS | p0_x4 NIS |
|---|---:|---:|---:|---:|
| (9004,9304) | 28.285 | 28.652 | 7.160 | 7.371 |
| (9005,9305) | 17.506 | 16.855 | 6.552 | 6.655 |
| (9006,9306) | 19.635 | 20.358 | 6.479 | 6.579 |
| (9007,9307) | 38.081 | 37.754 | 5.969 | 5.965 |
| (9008,9308) | 14.117 | 19.103 | 7.010 | 7.186 |

Means: incumbent outage 2D 23.525 m, outage 3D 23.905 m, NIS 6.634; p0_x4 outage 2D 24.544 m, outage 3D 24.925 m, NIS 6.751.  p0_x4 was lower on only 2 of 5 validation seeds and failed the pre-registered mean-2D, 4/5-seed, and mean-3D confirmation checks (NIS passed).  The pre-registered rule therefore **retains the incumbent**; no baseline parameter changed.
This is a direct example of why tuning-seed outage alone was not trusted and why
the validation confirmation/incumbent protection was pre-registered.

**Final freeze.**  Final selected candidate: `q_incumbent_a1e4_g30`.
`configs/nav_conventional.yaml` is unchanged and byte-identical to the
pre-registered base; SHA-256
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`.  Final parameters: q_accel_bias
2.492736359e-7 m²/s⁵, q_gyro_bias 5.641063329e-11 rad²/s³, q_accel 5.087e-8,
q_gyro 1.9038e-9, R/GNSS 0.5 m / 0.05 m/s, P0 unchanged as in Section 1, gate
disabled.  The freeze record is
`artifacts/logs/nav_baseline_regrid_frozen.json` (frozen 2026-12-20T15:36:14Z,
SHA-256 `358ed1f979605bbe5c9c1e2895058a729931c427aad3f54dca4029d8480e758d`).  No
verification seed, no 50-run outage result and no DNN result influenced the grid
or choice.  The optional 0.5×/2× step-bias amplitude sensitivity was not run; it
is not a Gate A blocker (recorded in the freeze record).

**Not tuned / D032 final status**: the frozen Q/R/P0 above, gate (disabled) and
update stride (every valid GNSS epoch) are unchanged.  R×2 and R×0.5 were tested
and NIS-ineligible; P0×4 was tuning-best but failed validation; P0×0.25 was worse;
all nearby Q alternatives are either within the 2% incumbent-protection margin or
worse.  The learned filter's PVA-only Q is diagnostic; the AI engineer may propose
a different Q for training, but it must not be tuned on verification seeds.

**Gating sensitivity**: both primary configs have `gate_enabled: false`; the
`FilterConfig` default is false.  If a gate-enabled sensitivity is run, the same
NIS rule/threshold (6 dof) applies to both filters and the learned filter requires
tracked covariance.  A gate-only-on-baseline comparison is explicitly disallowed.
The core test constructs both cores with a 100 m outlier and confirms equal NIS and
identical rejection.

### D038 pre-registered consistency/outage-fairness regrid — stopped at tuning; fallback option (2)

**Pre-registration and approval.**  File `artifacts/logs/nav_d038_prereg.json`
(created 2026-12-20T16:11:49Z; SHA-256
`0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9`; sidecar
`artifacts/logs/nav_d038_prereg.sha256`; candidate-grid SHA-256
`c288bb626889e6d7c1836158e380f3956d26ab7d422fd1a75d749a991847a222`).  The
orchestrator reviewed and approved this pre-registration **before any D038 grid
run**.  It fixes 12 Q/R/P0-only candidates (15-state architecture), tuning seeds
9001/9301 and 9002/9302, validation seeds 9004–9008/9304–9308, fully-aided
300 s scoring at 60–300 s, NIS band 4.5–7.5 with tail >22.458 ≤0.005, 15-D NEES
band 11.25–18.75 with tail >37.697 ≤0.005, the 9-D PVA band as reported-only, and
the outage-fairness tolerance (means ≤1.10× incumbent, per-seed 2D ≤1.50×).  No
verification seed, real-pilot datum, DNN result or 50-run outage result was used.
The grid was run with
`PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 scripts/nav_d038_regrid.py --phase tuning --workers 4`;
no validation phase was run.

**Diagnostic basis — no implementation defect.**  Independent reproduction of the
frozen D032 300 s fully-aided results matched verification exactly (9601/9601:
NEES15 41.397, NEES9 17.226, NIS 6.336; 9004/9304: 62.215/28.598/7.261;
9005/9305: 31.444/14.019/6.513; 120 s values also matched).  P_hist row counts
match state epochs and all P are positive definite.  Simulator-component ablation
on 9601/9601, 300 s, frozen filter:
full 41.397 NEES15 / 17.226 NEES9 / NIS 6.336; on/off-step-only
41.105 / 17.175 / 6.328; no-step 7.151 / 5.335 / 5.613; GM-only
7.140 / 5.326 / 5.613; constant-D029-only 6.899 / 5.206 / 5.608; white-only
6.890 / 5.198 / 5.608.  A model-matched white-only diagnostic (filter bias
Q=0, P0 bias ×0.01) gives NEES15 16.543, NEES9 7.192, NIS 5.701 with zero tail
fractions.  The failure therefore tracks the unmodelled on/off step-bias process
(the known 15-state random-walk bias-model deficiency), not extraction, timing,
GM or the D029 constant draw.  Group marginals for 9601 (300 s, t≥60) are
position 2.47, velocity 6.28, attitude 5.26, accel bias 14.99, gyro bias 6.21
(expected 3 per 3-state group), PVA 17.23 (expected 9), full 41.40 (expected 15);
for 9004 accel bias is 24.43, gyro bias 12.06, PVA 28.60, and for 9005 accel bias
8.64, gyro bias 7.85, PVA 14.02.  The accel-bias group is the largest, matching
verification's observation.  Evidence:
`artifacts/logs/nav_nees_diagnostic_frozen.json`,
`nav_nees_diagnostic_ablation.json`, `nav_nees_diagnostic_white_matched.json`,
`nav_d038_probe_*.json`; diagnostic script `scripts/nav_nees_diagnose.py`.

**Pre-registered candidate table (tuning phase, per-seed outage and pooled
consistency; all seeds <10 000).**  Tail columns are fractions above the respective
χ² 0.999 thresholds.  Every candidate was run in both fully-aided and 60 s-outage
modes on the two tuning seeds; scale fields are relative to the D032 frozen
values.  "Eligible" means all four gating consistency checks pass.

| candidate | 9001 out2d [m] | 9002 out2d [m] | mean out2d [m] | mean out3d [m] | NIS mean | NIS tail | NEES15 mean | NEES15 tail | eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| d032_incumbent | 3.980 | 25.406 | 14.693 | 18.399 | 6.417 | 0.0041 | 41.574 | 0.3920 | no |
| q_bias_x3_both | 2.441 | 27.307 | 14.874 | 18.871 | 6.060 | 0.0021 | 19.593 | 0.0961 | no |
| q_bias_x10_both | 11.354 | 31.704 | 21.529 | 23.088 | 5.833 | 0.0000 | 10.587 | 0.0133 | no |
| q_bias_x30_both | 20.983 | 34.135 | 27.559 | 28.073 | 5.710 | 0.0000 | 7.719 | 0.0000 | no |
| q_bias_a6_g3 | 3.002 | 27.553 | 15.278 | 18.744 | 5.953 | 0.0000 | 14.896 | 0.0389 | no |
| q_bias_a10_g3 | 4.226 | 27.564 | 15.895 | 18.645 | 5.885 | 0.0000 | 12.592 | 0.0171 | no |
| q_bias_a15_g3 | 5.483 | 27.411 | 16.447 | 18.565 | 5.836 | 0.0000 | 11.259 | 0.0079 | no |
| q_bias_a10_g3_p0x4 | 4.433 | 25.985 | 15.209 | 17.952 | 5.891 | 0.0000 | 12.607 | 0.0172 | no |
| q_bias_a10_g3_pva2 | 4.580 | 27.545 | 16.063 | 18.718 | 5.880 | 0.0000 | 12.368 | 0.0165 | no |
| q_bias_a10_g3_r2 | 5.072 | 26.758 | 15.915 | 18.764 | 3.017 | 0.0000 | 9.483 | 0.0105 | no |
| p0_x4 | 0.741 | 23.023 | 11.882 | 16.983 | 6.464 | 0.0041 | 42.969 | 0.4047 | no |
| r_cov2 | 8.966 | 26.553 | 17.759 | 20.348 | 3.395 | 0.0000 | 37.143 | 0.3314 | no |

**Stage where D038 stopped and result.**  Stage 1 (tuning) stopped: **no candidate
passed the pre-registered consistency gate**, so the validation phase was not
invoked.  No `artifacts/logs/nav_d038_validation.json` exists.  The binding
constraint was the 15-D NEES tail: q_bias_a15_g3 had mean 11.259 (inside the band)
but tail 0.0079 > 0.005; q_bias_a10_g3 had 12.592/0.0171;
q_bias_a10_g3_pva2 12.368/0.0165; q_bias_x10_both had mean 10.587 (below the lower
band) with tail 0.0133; q_bias_x30_both tail 0.0000 but mean 7.719 (over-corrected
below band); q_bias_x3_both 19.593/0.0961.  All candidates except `r_cov2`
(NIS 3.395) and `q_bias_a10_g3_r2` (NIS 3.017) had NIS mean inside 4.5–7.5, and
NIS tail passed all.  Tuning outage also degraded for the more conservative
candidates: mean outage 2D was 14.693 m for the incumbent vs 21.529 m
(q_bias_x10_both, 1.465×), 27.559 m (q_bias_x30_both, 1.876×), 16.447 m
(q_bias_a15_g3, 1.119×), 15.895 m (q_bias_a10_g3, 1.082×).  This is the
pre-registered early-fallback condition: the stronger consistency bands are not
satisfied by the narrow Q/R/P0 grid, and the candidates that reduce NEES tail
most either over-correct the mean, violate NIS, or degrade outage fairness.
Evidence: `artifacts/logs/nav_d038_tuning.json` (created 2026-12-20T16:19:50Z,
SHA-256 `3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334`), `artifacts/logs/nav_d038_result.json`,
and the pre-registration above.

**Final status (lead-confirmed fallback option (2)).**  The lead confirmed option
(2): **D032 remains the frozen final conventional baseline; no further Q/R/P0
regrids and no config change.**  `configs/nav_conventional.yaml` is byte-identical
to its D032 hash
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb` (no new
baseline hash).  D032 evidence in this file and under `artifacts/logs/` is
preserved; D032 is **not** labeled superseded.  The failed D038 pre-registration,
tuning evidence and no-defect/step-bias ablation are retained for critic audit;
option (2)'s verification-protocol amendment is a lead/verification/orchestrator
matter.  Navigation test rerun after D038:
`MPLCONFIGDIR=.cache/mpl python3 -m pytest tests/test_nav_*.py -q` → **71 passed in
61.01 s** (2026-12-20; no navigation code or config was changed by D038).


## 3. Evidence map

* Test command: `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` (or
  `PYTHONPATH=src ...`; `tests/conftest.py` inserts `src` for a clean checkout).
* Frame conventions, quaternion/Euler/ω_eb and lever-arm stationarity:
  `tests/test_nav_frames.py`.
* Shared mechanisation, F/H finite differences (all 15/9 columns, lever arm,
  gyro-bias sign, l=0 reduction, high-velocity v-v and psi-v coupling blocks),
  Earth-term activation, zero-motion and constant-velocity invariants, known-bias
  drift, Q units, covariance PD, injection: `tests/test_nav_mechanization.py`.
* Simulator shapes/rates/determinism, paired seed streams, outages/NaNs, motion
  diversity, antenna lever arm truth, 60 s ideal replay, 100 Hz IMU option, origin
  not truth-derived, D029 constant-draw determinism/geometry independence/Bias
  component sums/metadata/secondary-profile no-draw:
  `tests/test_nav_simulator.py`.
* Conventional data-only fully-aided/outage run, NEES/NIS consistency, covariance
  PD, constant-bias convergence, gating symmetry, true lever-arm run, GM PSD
  mapping, shells and no-policy/no-grad path: `tests/test_nav_filters.py`.
* Learned features/causality/CNN windows, policy-only-active and hidden freeze,
  outage/no-call, irregular timestamps mapping, gradients (autograd + finite
  differences), covariance optional path: `tests/test_nav_learned.py`.
* Data-only alignment, first-valid-GNSS selection, production path does not read
  reference arrays, identical init/mechanisation for both filters, oracle label:
  `tests/test_nav_alignment.py`.
* GNSS mapping, outage masks, stride scheduling, training-outage sampler, slicing,
  NPZ round-trip/checksum, config validation: `tests/test_nav_data.py`.
* IMU white/GM/step generation, Allan ARW/BI recovery, step visibility, D029
  uniform distribution/spread/stream independence over 6000 seeds:
  `tests/test_nav_imu.py`; figures/summary: `artifacts/verification/nav_allan_*`.
* Smoke CLI: `scripts/nav_smoke.py` (writes `nav_smoke_dataset.npz`, summary and
  checksum under `artifacts/verification/` when given `--out`).
* Baseline tuning/validation: this file, `configs/nav_conventional*.yaml`,
  `scripts/nav_validate_baseline.py`, `artifacts/logs/nav_baseline_tuning_grid.json`
  (pre-D029 initial tuning grid), `artifacts/logs/nav_baseline_validation.json`
  (D029 re-validation on tuning + validation seeds), and
  `artifacts/logs/nav_nees_nis_evidence.json` (D029).
* D032 fairness regrid: pre-registration
  `artifacts/logs/nav_baseline_regrid_prereg.json` (+ `.sha256`), runner
  `scripts/nav_baseline_regrid_d029.py`, per-seed tuning
  `artifacts/logs/nav_baseline_regrid_tuning.json`, validation
  `artifacts/logs/nav_baseline_regrid_validation.json`, final freeze
  `artifacts/logs/nav_baseline_regrid_frozen.json` (config SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`).
* Exact test run at Gate N / D029 addendum: `MPLCONFIGDIR=.cache/mpl python3 -m pytest
  tests -q` from the repository root → **71 passed** (53.37 s on 2026-12-20;
  `tests/conftest.py` puts `src` on the path, so `PYTHONPATH=src` is optional).
  `scripts/nav_smoke.py` and `scripts/nav_allan.py` were also re-run under D029
  and their artifacts are in `artifacts/verification/`.  D032 added the runner
  script and artifacts but changed no navigation code or YAML parameters; the
  certified nav suite and frozen-config hash are unchanged.
* D038 consistency/fairness regrid: pre-registration
  `artifacts/logs/nav_d038_prereg.json` (+ `.sha256`), runner
  `scripts/nav_d038_regrid.py`, tuning evidence
  `artifacts/logs/nav_d038_tuning.json`, outcome record
  `artifacts/logs/nav_d038_result.json`, and NEES diagnostics
  `artifacts/logs/nav_nees_diagnostic_{frozen,ablation,white_matched}.json` plus
  `nav_d038_probe_*.json`.  D038 stopped at tuning and validated no candidate; D032
  remains frozen at SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`.

## 4. Known limitations, assumptions and what was NOT verified

Not verified at Gate N / D029 addendum (by design/scope):

* No CNN-LSTM implementation, training, ablation (30-D primary vs 31-D CNN-scalar
  extension; D040), or learned outage
  performance.  The learned shell was exercised with dummy policies and gradient
  finite-difference checks only.  No claim about the paper's 0.63 m / 1.43 m outage
  results is made.
* No open-data verification: i2Nav-Robot, UrbanNav, real BNO055 drives, and the
  paper's proprietary 42 h/8 h/9 h datasets were not downloaded, prepared or
  scored.  Real-data frame conversion, GNSS position-only velocity construction,
  lever arms, sequence splits and zero-shot evaluation are verification-work.
* No Spirent/RF/pseudorange/GNSS-constellation simulation and no tight coupling.
* No paper-scale training or paper numeric reproduction; no claim of paper parity.
* MPS/float32 training equivalence was not validated here; the CPU float64 path is
  the reference.  The torch core is dtype/device-agnostic and timestamps stay on
  CPU to avoid MPS float64 use.
* No claim that the tuned baseline is globally optimal.  Tuning used two seeds per
  grid point; outage error is seed-sensitive because on/off step biases and the
  D029 constant draws are random.  Validation uses five disjoint seeds and reports
  the aggregate; the D029 re-validation required no baseline change.  D032
  pre-registered the grid, protected the incumbent within a 2% margin, and
  validated the pre-registered best challenger (P0×4): it looked 19% better on the
  two tuning seeds but failed validation (higher mean 2D/3D outage; lower on only
  2/5 seeds), so the frozen baseline was retained.  Tuning-seed noise is therefore
  material, and the validation confirmation was necessary.  The optional
  0.5×/2× step-bias amplitude sensitivity was not run (not a Gate A blocker).
* The 300 s mixed template is fixed (speed/heading/turn/sign jitter by geometry
  seed); windows can start at 0–300 s but `start_time_s + duration_s` must be
  ≤ 300 s.  Longer training sets should use more geometry seeds and/or slicing.
* At 50 Hz, ideal truth replay is limited by coning/sculling discretisation (~mm at
  60 s, ~0.27 m at 300 s), not by frame/Earth model errors.  100 Hz reduces this
  by ~4×; 50 Hz is the approved primary.
* GNSS-antenna velocity truth uses the instantaneous true `ω_eb`; the filter uses
  the current 50 Hz interval-averaged gyro sample for lever-arm conversion.  The
  mismatch is small (≤~1 mm/s for 1 m lever arms and vehicle angular
  accelerations) and is included in the finite-difference-tested H of the measurement
  function; it is not modelled as noise.
* The learned policy hidden state must be a nested tuple/list/dict of tensors with a
  leading batch dimension (e.g. LSTM `(h,c)`); stateless policies may return None.
  This matches the agreed protocol but excludes arbitrary Python state.
* Default `store_features=True` in the drivers retains detached CNN windows and
  30-D features for audits; use `store_features=False` for training memory.
* The conventional primary config's bias PSDs are tuned inflations (Section 2);
  the correct GM derivation is inconsistent under the simulator's on/off step
  assumptions and is reported as a sensitivity, not the baseline.  The on/off
  step amplitudes/durations themselves were chosen a priori (see
  `docs/nav_imu_profiles.md`) and were not selected by verification results; a
  sensitivity varying step amplitude/duration is recommended for the verification
  report.  Results should be read with that sensitivity in mind.  The D029 uniform
  bounds (±0.02 m/s² accel, ±0.0002 rad/s gyro) are likewise an a-priori stress
  assumption, not a sensor datasheet value; a D029 amplitude sensitivity
  (e.g., 0.5×/2×) is recommended.  The BNO055 secondary profile does not enable
  D029; cross-profile comparisons must state that.

## 5. Corrections and contract issues recorded

* D004 lever-arm gyro-bias H sign corrected to +R[l_b]× (orchestrator accepted;
  derivation/counterexample in `docs/nav_conventions.md`).
* D012 ADIS accelerometer bias-instability source value corrected from ≈50 mGal to
  the vendor 3.6 µg; gyro ARW 0.15 °/√h, datasheet noise-density alternative
  0.003 °/s/√Hz noted; τ_c = 100 s declared an assumption.
* Q-bias derivation corrected from 2σ²τ to 2σ²/τ; default FilterConfig and GM
  sensitivity config use the correct values; baseline inflation is tuned/labelled.
* Gating made symmetric and disabled for both primary filters.
* Simulator reference origin changed to the configured trajectory datum; tests
  prove it does not depend on truth arrays and that production init/features/measurements
  never read reference arrays.
* Lever-arm helper parameter renamed `omega_eb_b` and docstring corrected; all
  callers pass the Earth-relative rate.  Simulator truth antenna velocity, filter
  correction and H use it consistently.
* D029 addendum: the primary ADIS16465-class simulation now includes a per-trial
  constant turn-on bias draw (independent uniform per body axis, ±0.02 m/s² accel
  and ±0.0002 rad/s gyro; dedicated trial-seed streams).  It is a stress
  assumption, not a datasheet value; the frozen baseline required no retune; the
  distribution, seed determinism, geometry independence, component sums and shared
  filter realization are tested (including `test_d029_constant_turn_on_realization_is_shared_by_both_filters`).
  BNO055 secondary behavior is unchanged.
* D038: pre-registered consistency/outage-fairness regrid under the D029
  distribution.  Pre-registration `nav_d038_prereg.json` (SHA-256
  `0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9`) was approved
  before any grid run.  No candidate satisfied the stronger NIS+NEES bands at
  tuning; the validation phase was not run.  Lead confirmed fallback option (2):
  D032 remains the frozen final conventional baseline (config SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`), no config or
  Q/R/P0 change, and D032 is not superseded.  Evidence:
  `artifacts/logs/nav_d038_{prereg,tuning,result}.json`.
* D032: pre-registered baseline-fairness regrid under D029 (sweep of Q bias PSDs,
  R covariance, and P0 alternatives; tuning seeds 9001/9002, validation
  9004–9008; pre-registration created 2026-12-20T15:26:38Z, SHA-256
  `21ff8a6962c4434a2089a271f5497e019fd1065ad52c473769d0ccd866ffc854`).  The best
  eligible tuning challenger (P0×4) failed pre-registered validation; the frozen
  config is unchanged.  Final config SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`.  Evidence:
  `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json` and
  `scripts/nav_baseline_regrid_d029.py`.
* The early `np.einsum` matrix-matrix call in F was corrected to true `skew(v) @ J`
  multiplication; F finite-difference tests pass after the fix.  (The affected terms
  are small relative to gravity/Coriolis at terrestrial speeds; the FD test tolerance
  was not sensitive enough to catch them before the batch-mode failure exposed the
  bug.  A targeted high-velocity FD test now validates the v-v and psi-v
  transport-coupling blocks at ~1e-8 (`test_error_jacobian_small_transport_coupling_blocks_tight_fd`);
  the F_vp rotation/position coupling terms are dominated by gravity and remain
  only covered by the nominal FD test and derivation.)
