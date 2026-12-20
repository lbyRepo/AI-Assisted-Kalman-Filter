# IMU error profiles and sources

Status: primary = ADIS16465-class industrial; secondary = BNO055-class consumer
(never pooled with the primary).  Parameters live in
`configs/nav_imu_adis16465.yaml` and `configs/nav_imu_bno055.yaml`; the loader and
unit conversions are in `src/dlkf/nav/config.py`; noise generation is in
`src/dlkf/nav/imu.py`.

## Source-verified datasheet values

Analog Devices ADIS16465 (product page and datasheet, checked 2026-12-20):

* Gyroscope in-run bias stability 2 °/hr (ADIS16465-1).
* Gyroscope angular random walk 0.15 °/√hr (ADIS16465-1 and ADIS16465-2).
* Accelerometer in-run bias stability 3.6 µg (= 3.6·10⁻⁶ g = 3.5304·10⁻⁵ m/s²).
* Accelerometer noise density ≈23 µg/√Hz (= 2.2555·10⁻⁴ m/s²/√Hz).
* Sources: <https://www.analog.com/en/products/ADIS16465.html>,
  <https://www.analog.com/media/en/technical-documentation/data-sheets/ADIS16465.pdf>.

The frozen contract's initial accelerometer bias-instability starting value of
"≈50 mGal" came from a third-party table and is ~14× larger than the vendor value;
the vendor value 3.6 µg is used (documented discrepancy accepted by the
orchestrator, D012 corrected).

Bosch BNO055 (datasheet, checked 2026-12-20):

* Gyroscope output-noise density 0.014 °/s/√Hz (at the 47 Hz bandwidth).
* Accelerometer output-noise density 150 µg/√Hz typical (190 max).
* Gyroscope offset repeatability ±1 °/s typical; accelerometer zero-g offset
  ±80 mg typical.
* Sources: <https://www.mouser.com/datasheet/2/621/BST_BNO055_DS000_10_Release-371197.pdf>,
  <https://www.bosch-sensortec.com/products/smart-sensor-systems/bno055/>.

## Conversions used by the loader

* `rate_noise_density_deg_s_sqrtHz`: N [rad/s/√Hz] = value · π/180.  ADIS gyro
  uses 0.0025 °/s/√Hz, the conversion of the headline ARW 0.15 °/√hr
  (0.15/60).  The datasheet's alternative output-noise density 0.003 °/s/√Hz is
  noted but not used.
* `angle_random_walk_deg_sqrthr`: ARW [rad/√s] = value · π/180 / 60.
* `noise_density_ug_sqrtHz`: N [m/s²/√Hz] = value · 10⁻⁶ g₀ with g₀=9.80665;
  ADIS = 23 µg/√Hz.
* `bias_instability_ug`: σ [m/s²] = value · 10⁻⁶ g₀; ADIS = 3.6 µg.
* `bias_instability_deg_per_hr`: σ [rad/s] = value · π/180 / 3600; ADIS = 2 °/hr.
* VRW [m/s/√hr] is N_a · 60; the ADIS 23 µg/√Hz noise density corresponds to
  23e-6 · 9.80665 · 60 ≈ 0.01353 m/s/√hr.  The contract's earlier
  "0.012 m/s/√hr" corresponds to the ~20 µg/√Hz class value; the vendor
  23 µg/√Hz figure is used.
* White noise per sample at dt: σ_sample = noise_density/√dt.  This gives
  `sigma_A(τ)=N/√τ` in Allan analysis.

## What is a datasheet value, what is an assumption

| item | ADIS16465 primary | BNO055 secondary | status |
|---|---|---|---|
| white noise (gyro/accel) | derived from headline ARW/noise density above | datasheet noise densities | datasheet |
| fixed `turn_on_bias` | zero vector (plus D029 random draw below) | gyro (0.4,−0.2,0.3) °/s, accel (0.25,−0.18,0.12) m/s² | assumption; BNO055 values inside datasheet offset repeatability |
| D029 per-seed constant turn-on draw | uniform ±0.02 m/s² accel, ±0.0002 rad/s gyro per axis | **not enabled** (stays 0) | **stress assumption**, not a datasheet claim; trial-seed streams independent of GM/white/step/GNSS; recorded in metadata and `bias_*_const` |
| bias instability σ | 2 °/hr gyro, 3.6 µg accel | 36 °/hr gyro, 500 µg accel | gyro/accel ADIS datasheet; BNO055 **assumption** (Bosch does not specify BI; consumer-class literature-level value) |
| Gauss–Markov τ_c | 100 s | 50 s | assumption; datasheet gives no correlation time |
| on/off step bias | gyro ±0.0002 rad/s, accel ±0.02 m/s² | gyro ±0.001 rad/s, accel ±0.05 m/s² | assumption (distribution below) |

The simulator's BNO055-class profile is intentionally labelled secondary; it is
not pooled with the industrial profile.

## Gauss–Markov bias and the bias-instability interpretation

A stationary first-order Gauss–Markov process is generated per body axis:

```
b[0] ~ N(0, σ²)
b[k] = φ b[k−1] + σ √(1−φ²) w[k],  φ = exp(−dt/τ_c),  w~N(0,1)
```

`σ` is the **stationary one-sigma standard deviation** and is set equal to the
datasheet in-run bias stability (2 °/hr gyro, 3.6 µg accel for ADIS).  This is the
approved contract interpretation.  It is not the same quantity as the Allan
deviation minimum in a generic flicker-noise model; for this GM process the Allan
deviation peaks near τ ≈ 1.89 τ_c with value ≈ 0.664 σ, and the bias estimate here
is accordingly recovered from the white-noise-corrected Allan peak (0.664).  The
correlation time τ_c is an **assumption** (100 s ADIS, 50 s BNO055) chosen to put
the GM time scale in the 1–3 min range relevant to 60 s outages; sensitivity to τ_c
is planned with the IMU-profile sensitivity study.

The continuous-time driving-noise PSD of this process is `2σ²/τ_c` (units
(bias)²/s).  A filter bias state modelled as a random walk uses this PSD in
`Q_b=q_b dt`; the correct GM values for ADIS are `q_ba=2.4927e-11 m²/s⁵`,
`q_bg=1.8804e-12 rad²/s³` (helper `gm_driving_psd`; preserved in
`configs/nav_conventional_gm.yaml`).  The tuned conventional primary baseline may
inflate these PSDs to absorb unmodelled on/off step bias; see
`docs/nav_assumptions.md` for the values and validation evidence.  The earlier
`2σ²τ` formula was dimensionally wrong and has been removed.

## On/off step bias

Each axis is an independent two-state process.  Off and on durations are drawn
uniformly from [30,150] s and [20,90] s; the initial state is on with probability
0.25 (ADIS) / 0.30 (BNO055); an on event draws a constant amplitude uniformly from
[−A,A] with A = 0.02 m/s² (accel) / 0.0002 rad/s (gyro) for ADIS and 0.05 m/s² /
0.001 rad/s for BNO055.  Deterministic events (`mode=events`, `{t_on,t_off,
amplitude}`) are supported for unit tests.  Rationale: real MEMS IMUs show
bias-level changes beyond stationary GM noise (thermal/vibration/self-heating and
turn-on/off events); a ±0.0002 rad/s gyro step is ≈0.0115 °/s, far below the
paper's simulated constant gyro biases (0.0175–0.0296 rad/s) and the BNO055
±1 °/s offset spec, while being large enough to be observable.  These values were
chosen a priori from this rationale and were **not** selected by verification or
training performance; a planned sensitivity varies A by factors of 0.5/2 and on/off
durations, reported separately.  Step components are stored in the dataset
(`bias_*_step`) and are visible in the bias panels of the Allan evidence figures.

## D029 per-seed constant turn-on bias (stress feature)

D029 adds a per-trial random constant bias on top of the GM and on/off step
processes.  For the ADIS16465 primary profile, each body axis is independent and
uniform on ±0.02 m/s² (accelerometer) and ±0.0002 rad/s (gyroscope).  These
bounds are an explicit **stress assumption** chosen to test incomplete IMU-error
learning; they are **not** a datasheet value and were not selected from
verification or training performance.  The realized per-run bias is
`fixed turn-on bias + D029 draw + GM(t) + on/off step(t) + white noise`; the total
constant component is stored as `bias_a_const`/`bias_g_const` and the draw and
bounds are stored in `metadata["turn_on_bias"]`.  The draw uses dedicated trial
seed streams (`accel_turn_on`, `gyro_turn_on`, child indices 9/10 of
`SeedSequence([seed, 2]).spawn(11)`), independent of the GM initial state, white
noise, step-bias schedule and GNSS noise, and is independent of geometry seed.
The same trial seed gives the same draw for both filters and for any geometry;
`sample_turn_on_bias(profile, seed)` exposes it without simulation.  The feature
is generic (`AxisNoiseSpec.random_turn_on_bias_max`); the BNO055 secondary profile
does not enable it (its fixed turn-on bias behavior is unchanged).  A per-trial
sensitivity is recommended in the verification report (e.g., 0.5×/2× bounds).

## Evidence

`scripts/nav_allan.py` simulates 12 h of static error data per profile and computes
overlapping Allan deviations; figures and a JSON summary are in
`artifacts/verification/`:

* `nav_allan_adis16465.png`, `nav_allan_summary.json`
* `nav_allan_bno055.png`

Measured vs configured at the same seed (12 h, 50 Hz, white+GM, no steps/turn-on in
the Allan series): ADIS gyro ARW 4.367e-5 vs 4.363e-5 rad/s/√s, BI 8.88e-6 vs
9.70e-6 rad/s; ADIS accel ARW 2.259e-4 vs 2.256e-4 (m/s²)/√Hz, BI 3.34e-5 vs
3.53e-5 m/s²; BNO055 gyro ARW 2.447e-4 vs 2.443e-4, BI 1.59e-4 vs 1.75e-4; BNO055
accel ARW 1.51e-3 vs 1.47e-3 (2.7% high), BI 4.67e-3 vs 4.90e-3.  The estimates
are statistical (finite-record) estimates from the white-noise-corrected Allan
peak; the unit test `test_allan_recovers_configured_arw_and_bias_instability`
uses looser bounds.  The lower two panels of each figure show a 300 s bias series
with GM + on/off steps + the constant turn-on component (fixed plus, for ADIS now,
the D029 random draw), where step changes are clearly visible.  The ARW/BI Allan
series intentionally excludes steps/turn-on so the white/GM estimates are
unaffected by D029.

## Parameter-selection status

* Datasheet values used: ADIS gyro in-run bias stability 2 °/h, ARW 0.15 °/√h,
  accel in-run bias stability 3.6 µg, accel noise density ~23 µg/√Hz; BNO055
  noise densities and offset specs.
* D029 (addendum) bounds ±0.02 m/s² accel and ±0.0002 rad/s gyro per axis are an
  explicit stress assumption, not datasheet values, and were not tuned on
  verification outcomes.  D029 is a generic profile feature and is enabled only
  for the ADIS primary; BNO055 secondary behavior is unchanged.
* Assumptions chosen before any verification run: τ_c, on/off step amplitudes and
  durations, BNO055 BI/step/turn-on values, fixed ADIS turn-on bias zero.
* Not selected/tuned on verification seeds 10 000–10 004 or 20 000–20 049; the
  baseline conventional Q/R tuning uses only seeds <10 000 (tuning 9001/9002,
  validation 9004–9008; see `docs/nav_assumptions.md`).  A step-bias and D029
  amplitude sensitivity is recommended for the verification report.
