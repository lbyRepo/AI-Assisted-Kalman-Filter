# Contracts, scope, and acceptance gates (v1.0)

Status: **v1.0**, frozen 2026-12-20 by the orchestrator. Changes require an entry in
[`docs/decisions.md`](decisions.md) and notification of all five roles. Sections marked
*(pending specialist confirmation)* freeze the semantics but not the exact identifier; the owning
specialist must publish identifiers in `docs/nav_api.md` / `docs/ai_api.md` before its gate.

Paper: S. Li, M. Mikhaylov, T. Pany, R. Menghani, N. Mikhaylov, *Deep-Learning-Assisted Kalman
Filter for GNSS/MEMS IMU Integration in GNSS-Denied Environments*, NAVIGATION 73 (2026),
DOI 10.33012/navi.787. Local copy: `shuoli_2026.pdf`. Publisher HTML/PDF reviewed 2026-12-20.

Approved plan authority: the lead's approved five-agent engineering plan (scope, conventions,
industrial IMU profile, 50-trial 60 s outage experiment, data sources, honesty requirements).
This document turns that plan into testable contracts.

## 1. Roles and write ownership

| Role | Owns (write) | Must not write |
|---|---|---|
| orchestrator | `docs/contracts.md`, `docs/state.md`, `docs/decisions.md`, `README.md`, final synthesis; integration review | production code, tests, data, verification results |
| nav-engineer | `src/dlkf/nav/**`, navigation configs, navigation tests, `docs/nav_api.md`, simulation/CLI for nav smoke runs, mechanism-analysis scripts | `src/dlkf/nn/**`, training code, verification data/scripts, critic reports |
| ai-engineer | `src/dlkf/nn/**`, training configs, AI tests, `docs/ai_api.md`, checkpoints/logs under `artifacts/` | navigation core, simulator, verification data/scripts, critic reports |
| critic | `docs/critic_report*.md`, issue list, re-audit notes, `artifacts/critic/**` audit evidence (read-only audit of everything else) | production code, tests, data, checkpoints |
| verification-engineer | `verification/**`, `data/**` prep scripts/manifests, verification artifacts under `artifacts/verification/**`, verification reports | `src/dlkf/**`, simulator, DNN, checkpoints; must not tune the baseline or DNN to pass |

Only one specialist writes production files at a time. Transfer of write ownership is requested
through the orchestrator. The critic never edits production code. Verification may not change the
core or DNN to make tests pass; it reports failures to the owner and orchestrator.

## 2. Paper facts used, and known discrepancies

Paper facts (frozen as reference behaviour):

- Loosely coupled GNSS/INS; GNSS supplies PV at low rate, INS PVA at high rate.
- Conventional MBKF: 15 error states `[δp, δv, δψ, δb_a, δb_g]`, 6-D PV measurement (H = `[I6 0]`).
- DLKF: 9 error states `[δp, δv, δψ]`; DNN outputs a 9×6 gain and IMU-error estimate; no DNN call
  during GNSS outages; last correction held.
- CNN-LSTM: two 1-D conv layers (15→32→1 channels), 4×256 LSTM, FC 256→512→256, dropout 0.5,
  separate heads 256→54 (gain), 256→3 (accel error), 256→3 (gyro error), LeakyReLU.
- CNN input `M×15`: 3-D INS PVA + raw IMU per sample; `M=50` for a 1 s window at 50 Hz.
- LSTM input described as `1×30` in both the text and Figure 3; the text also says the CNN outputs
  are concatenated with four components (9+9+6+6 = 30) to form the LSTM input.
- Training: end-to-end through the filter; reference PVA only supervises the loss; smooth-L1 PVA
  loss with adaptive loss weights; trajectories truncated to 1–2 min; GNSS update frequency reduced
  to every 2–5 s; random 10–30 s simulated outage per sub-trajectory; 20-epoch warm-up (20 s
  windows, no outage, length ramps to full by epoch 40); 500 epochs; Adam lr 1e-3; weight decay
  1e-5; batch 50; cosine annealing; dropout 0.5; trained on 8 h simulated data (paper: ~2.5 h on
  RTX 2080 Ti).
- Paper results: simulated outage 30–50 s: DLKF 0.63 m / 0.13 m/s / 0.17 rad vs MBKF 1.43 m /
  0.23 m/s / 0.23 rad. Real 2 h subset (110 train / 12 test sub-trajectories, BNO055 IMU, u-blox
  F9P RTK): DLKF faster convergence/reconvergence. Real 9 h train / 2 h test, 120 s
  sub-trajectories, 60–120 s outages: ~50% 2D position accuracy improvement. Paper's real data
  total ~42 h; not public.
- Paper IMU for real data: Bosch BNO055 (50 Hz); simulated data: 100 Hz. Paper's simulation is
  Spirent RF-level (not reproduced here; we generate GNSS PV directly).

Discrepancies / adaptations (each recorded in `docs/decisions.md`):

1. **LSTM input width.** Published text and Figure 3 both say 30-D. The initial approved plan
   required a 31-D primary with a 30-D ablation. Both variants were implemented and trained under
   an identical controlled pilot; they are statistically indistinguishable (validation loss CI
   includes 0; outage/aided CIs include 0), and 31-D adds 2,593 parameters. Per D040 (lead,
   pre-verification), the **paper-consistent 30-D input is the primary verification model** and
   the 31-D `[CNN scalar, 30 features]` extension is retained/reported as an ablation/sensitivity
   with no separate 50-pair run. Both configurations are trained/evaluated and reported; D006 is
   superseded by D040.
2. **IMU profile.** The approved primary profile is **ADIS16465-class industrial**. The paper's
   real BNO055 is consumer-grade; we provide a BNO055-like profile as secondary, not primary.
3. **Sampling.** Approved default is **50 Hz IMU, 1 Hz GNSS** (paper real data 50 Hz; paper
   simulation 100 Hz). The simulator must be able to run 100 Hz for paper-parity checks, but all
   headline experiments use 50 Hz.
4. **Simulation fidelity.** No Spirent or raw GNSS simulation: GNSS PV are generated directly
   (loose coupling). No RF/pseudorange path.
5. **Training scale.** The 8 h × 500-epoch paper-scale run is GPU-class. We must deliver a valid
   end-to-end pilot, the largest feasible paper-faithful training run, and the full 50-trial
   verification. A reduced training scale must be reported explicitly; a reduced model may not be
   presented as the paper-scale result.
6. **Public data.** The official i2Nav-Robot portal was login-blocked at acquisition time (D030).
   The verified accessible pilot subset is **six sequences, ~2.6 h** (building00, building02,
   playground00, street00, street01, street02; 9,377 s) from an independent academic mirror:
   ADIS16465 200 Hz incremental IMU, OEM7 1 Hz GNSS positions with std (no velocity), reference
   PVA at the IMU centre; GPLv3 academic-only upstream terms; six of the ten upstream sequences
   are available, not the full 3.95 h set. The mirror is not the official portal; attribution,
   license, provenance, checksums, and missing official calibration (if applicable) are recorded
   in the manifest/report. UrbanNav (Xsens MTi-10, 400 Hz, SPAN-CPT truth, RINEX GNSS) is
   secondary; its RINEX needs a documented PV solution or is a limitation. The paper's 42 h /
   8 h / 9 h datasets and code are not public. Public data support a pilot, not the paper's
   headline scale.
7. **LSTM feature timing.** The paper's feature names involve the current posterior, which depends
   on the gain being predicted. We use a causal one-update-lagged definition (Section 5.4) and
   test its sensitivity.

## 3. Frozen navigation conventions

- **Navigation frame:** NED throughout positions, velocities, attitude errors, and outputs.
- **Body/IMU frame:** FRD (front-right-down). Raw gyro and accelerometer measurements are in IMU
  FRD axes. This is the documented exception to "navigation states in NED". Any dataset frame
  transform (e.g. ENU/FLU sensors) is applied during data preparation and unit-tested.
- **Earth model:** WGS-84 ellipsoid; Earth rotation rate 7.292115×10⁻⁵ rad/s; normal gravity
  (Somigliana) including Earth rotation; transport rate and Coriolis terms. A single shared
  implementation of geodetic↔ECEF↔NED, Earth rate, transport rate, and gravity is used by truth
  generation and by mechanization. No approximations are allowed to differ between them.
- **Quaternion:** Hamilton, scalar-first, `q_nb` maps body→NED (`R_nb = R(q_nb)`).
- **Euler angles:** ZYX, `(roll, pitch, yaw) = (φ, θ, ψ)` with `R_nb = R_z(ψ) R_y(θ) R_x(φ)`;
  yaw is clockwise from north, pitch positive nose-up, roll positive right-wing-down.
- **Attitude error:** `δψ ∈ R³` in NED with `R_true = Exp([δψ]×) R_hat`. All error states are
  `x = true − estimate`. Feedback:
  `p_hat ← p_hat + δp_hat`, `v_hat ← v_hat + δv_hat`, `R_hat ← Exp([δψ_hat]×) R_hat`,
  `b_hat ← b_hat + δb_hat`, then `δx ← 0`. The linearized error dynamics/F matrix and every
  measurement Jacobian must be consistent with this definition (finite-difference tested).
- **IMU error model:** `f_meas = f_true + b_a + n_a` (m/s², FRD) and
  `ω_meas = ω_true + b_g + n_g` (rad/s, FRD). The navigator subtracts its bias estimate
  (`f_used = f_meas − b_a_hat`, `ω_used = ω_meas − b_g_hat`).
- **Learned-filter correction:** the DNN returns an IMU-error vector `c = [c_a; c_g]` (FRD) that is
  subtracted from the raw measurements (`f_used = f_meas − c_a`, `ω_used = ω_meas − c_g`). It is
  updated only at GNSS-update epochs; between updates and throughout outages the last `c` is held.
- **Time scale:** one canonical time scale: GPS time, expressed as seconds since an epoch anchor
  (no leap-second jumps). Internal simulation time is seconds since trajectory start. Real data:
  i2Nav raw text uses GPS seconds of week; convert to a continuous GPS-time axis anchored per
  sequence. Any UTC-based dataset is converted with a documented constant offset; no dynamic
  retiming. All data alignment uses the declared timestamps only.
- **Lever arm:** GNSS antenna/measurement point relative to the IMU centre is `l_b` in body FRD.
  Position correction: `p_imu = p_antenna − R_nb l_b`. Velocity correction:
  `v_imu = v_antenna − R_nb (ω_eb^b × l_b)`, where the velocity is Earth-referenced and
  `ω_eb^b = ω_ib^b − R_bn ω_ie^n` is the body rate relative to Earth (from corrected gyro or truth).
  Using `ω_ib` would give a stationary body a spurious antenna velocity from Earth rotation.
  It is applied to both filters identically and truth generation uses the same relation. `l_b`
  defaults to zero unless metadata provides it; nonzero-lever-arm runs and zero-lever-arm
  sensitivity are reported. The measurement Jacobian includes the lever-arm attitude blocks when
  `l_b ≠ 0`: `H_p,δψ = −[R_hat l_b]×`, `H_v,δψ = −[R_hat (ω_hat_eb × l_b)]×`,
  `H_v,δb_g = +R_hat [l_b]×` (the last block exists only in the 15-state filter), with
  `ω_hat_eb` the bias-corrected Earth-relative body rate used in the correction. These blocks
  must be finite-difference tested. `H = [I6 0]` is the special case `l_b = 0` (the paper's
  stated case).
- **Gravity, Earth/transport, Coriolis:** included in both truth generation and mechanization.
- **Initial state:** production/training/verification runs use the data-only alignment
  `align_gnss_aided` (first valid GNSS position/velocity, static/kinematic attitude alignment,
  P0 from config); both filters receive the same initial state and covariance; conventional bias
  states start at zero. Reference PVA is used only for loss/scoring and for pure math/unit tests
  (oracle initialization explicitly labelled test-only). Reference PVA values never enter
  production initialization, features, gains, corrections, process noise, or measurements.
  This choice is logged and critically audited.

## 4. Filter contracts

### 4.1 Shared computational core

- One PyTorch filter core implements strapdown mechanization and error-state propagation used by
  both filters. Conventional mode runs under `torch.no_grad()`; learned mode is differentiable
  through the DNN outputs (gain and per-axis IMU correction). No NumPy in the filter forward path.
- A CPU **float64** path is the numerical reference for tests and verification. Float32/MPS may be
  used for training only after equivalence checks on a fixed case. Verification metrics use CPU
  float64 and the trained weights cast to float64, with a documented float32 delta.
- Requirement that both filters share navigation code avoids duplicate mechanizations. The
  conventional filter must not be implemented separately in NumPy.

### 4.2 Conventional filter

- Error state order: `[δp(3), δv(3), δψ(3), δb_a(3), δb_g(3)]`; 15×15 covariance and transition
  matrix; 6-D PV update `[p; v]` with H = `[I6 0]` when `l_b=0`, extended with lever-arm Jacobian
  blocks when `l_b≠0` (Section 3); continuous-time PSDs converted to discrete Q
  using the declared convention (state units and PSD units documented; e.g. accelerometer noise
  PSD in m²/s³, accel bias RW PSD in m²/s⁵, gyro noise PSD in rad²/s, gyro bias RW PSD in
  rad²/s³).
- Measurement noise R diagonal 6×6 (position and velocity standard deviations), configurable.
  Paper RTK example R: position σ=0.5 m, velocity σ=0.05 m/s. Paper real q_a, q_ba, q_g, q_bg
  values (Equations 10–11) are recorded as one available configuration, not silently used for the
  industrial simulation.
- Bias feedback every GNSS update; error states reset to zero. During outages only propagation
  runs. Conventional filter has no DNN call.
- It must be a fair baseline: same measurements, same initialization, same outage, same Earth
  model, independently tuned Q/R on training/validation data only. Tuning must be performed under
  the final simulator distribution (including D029) with a pre-registered candidate grid and
  selection metric, selected on tuning seeds and confirmed on separate validation seeds; the
  final frozen config/hash and tuning evidence are recorded before Gate C (D032). Q/R must not
  be tuned on verification/test seeds or influenced by the 50-run outage results. NIS/NEES alone
  is not proof of outage fairness; per-seed outage metrics are also reported. The paper's Q/R and
  the tuned Q/R are both reported if practical.

### 4.3 Learned filter (DLKF)

- Error state order: `[δp(3), δv(3), δψ(3)]`; 9-state propagation sharing the core. At each GNSS
  update, the DNN provides `K` (9×6) and `c` (6). Update:
  `δx = K (y − H x_pred)`, apply feedback to `p, v, R`, reset `δx`; the new `c` is applied to
  subsequent IMU samples. The DNN is called only when a GNSS update is actually used.
- During a GNSS outage there must be **no DNN call and no gain/correction update**; the last
  correction and the LSTM hidden state are frozen. This is checked by instrumentation/call-count
  tests and a code audit.
- The paper's DLKF outputs only a learned gain and IMU error estimates; it has no covariance
  `P` output. Internal diagnostic covariance may be propagated/updated with the DNN gain (Joseph
  form) for debugging, but it is not part of the DLKF definition and must never be presented as
  the learned filter's claimed 1σ, NEES, or consistency evidence. Features and the applied
  correction must not depend on reference data.
- The learned filter must pass the fully-aided checks in Section 7 before outage performance is
  interpreted.

### 4.4 Filter interface to AI (frozen API; see `docs/nav_api.md`)

The nav package exposes:

1. A simulation/data generator that produces, per sequence: IMU at 50 Hz (or configured rate),
   GNSS PV at 1 Hz (or configured stride), a GNSS-valid mask/timestamps, outages, reference PVA at
   IMU epochs, and truth metadata (true biases including GM and step components, trajectory
   identifiers, seed).
2. A causal window/feature provider: for each GNSS update `k`, a CNN window of shape `(M,15)` =
   last 1 s of INS PVA (NED position relative to the per-sequence origin, NED velocity, Euler
   roll/pitch/yaw) and raw IMU in FRD; and 30 engineered features (Section 5.4).
3. A differentiable sequence runner accepting a policy callable with
   `policy(cnn_window, features30, hidden) → (gain(9×6), correction(6), hidden')`, called at valid
   GNSS updates only. The runner must propagate IMU between updates, apply corrections/gains,
   hold correction and hidden during outages, and return the filtered trajectory plus innovation
   and covariance diagnostics. It must also run conventional mode (`no_grad`).
4. A dummy-policy gradient test: gradients exist with respect to the gain and correction inputs
   and flow through the runner to the policy parameters; end-to-end loss uses reference PVA only
   at the loss stage.

Frozen public API (nav-engineer publishes full signatures/tensor layouts in `docs/nav_api.md`):

- `SimConfig`, `ImuProfile`, `FilterConfig.from_yaml`; `SimConfig.from_yaml`; `ImuProfile.from_yaml`.
- `ReferenceFrame.from_geodetic(lat0_deg, lon0_deg, h0_m)`.
- `NavState(lat, lon, h, v_ned, q_nb_wxyz, b_a, b_g)` with `pva_ned()`, `euler_zyx()`, `dcm_bn()`.
- Frames functions: `geodetic_to_ecef`, `ecef_to_geodetic`, `dcm_ecef_to_ned`, `quat_to_dcm`,
  `dcm_to_quat`, `quat_from_rotvec`, `rotvec_from_quat`, `euler_zyx_to_dcm`, `dcm_to_euler_zyx`,
  `euler_rates_to_omega_nb_body`, `so3_exp`, `so3_log`, `earth_rate_ned`,
  `transport_rate_ned`, `normal_gravity`, `lever_arm_pv`.
- `NavFilterCore(cfg, ref, state, P=None, mode="conventional"|"learned")` with
  `.propagate(imu_raw[...,6], dt)` and
  `.update(gnss_pv[...,6], valid=True, gain=None, imu_correction=None)` returning a dict
  `(xpred, xpost, innovation, used, gated, nis, gate_threshold, outage)`. `ConventionalFilter`
  and `LearnedFilter` are shells over this core; conventional runs no-grad.
- High-level drivers:
  `run_conventional(imu[B,T,6], dt_imu, gnss_pv[B,Tg,6], gnss_valid[B,Tg], update_mask[B,Tg]|None, init_state, cfg, ref)` and
  `run_learned(..., policy, init_state, hidden, cfg, ref, store_features=True)`, returning
  trajectories, update diagnostics, features and CNN windows. The learned driver calls the
  policy ONLY at active (valid & scheduled) updates; hidden is not touched for skipped updates;
  no detach in the forward path.
- Policy protocol:
  `policy(cnn_window[B,M,15], features30[B,30], hidden) → (gain[B,9,6], imu_correction[B,6], hidden_new)`.
  Inputs are RAW physical units; the policy owns all normalization (training-derived buffers in
  the checkpoint). Hidden is a nested tensor structure with leading batch dim.
- `simulate(cfg, seed) → SimDataset`; `align_gnss_aided(...)` for production init;
  `align_oracle_truth(...)` test-only; `build_outage_mask`, `build_update_schedule`,
  `sample_training_outages`, `slice_subtrajectories`; `save_dataset`/`load_dataset`.
- Explicit GNSS timestamp→IMU-index mapping and update times must be returned/logged; irregular
  real-data timestamps must not be silently treated as uniform 1 Hz.

The AI package exposes a policy module with:

- CNN: input `(B,15,M)`/equivalent, two 1-D conv layers 15→32→1, LeakyReLU, a documented pooling
  to form the scalar CNN feature (default: global average over time; assumption logged).
- LSTM: 4 layers, hidden size 256, input 31 (primary) or 30 (ablation) per update; zero initial
  hidden; hidden carried across valid GNSS updates and frozen during outages.
- FC 256→512→256 with LeakyReLU and dropout 0.5 between FC layers (documented placement).
- Three linear heads: gain 54, accel 3, gyro 3. Outputs are ordered as specified in Section 5.
- A single `step()`/forward call used identically in training and inference (train/eval parity,
  dropout off at eval), with an explicit eval mode and no batch-statistics state.

## 5. Features and DNN input contract

### 5.1 CNN window (M=50, 15 channels)

Per sample: 9 INS PVA values + 6 raw IMU values, in the order
`[p_N, p_E, p_D, v_N, v_E, v_D, roll(φ), pitch(θ), yaw(ψ), f_x, f_y, f_z, ω_x, ω_y, ω_z]`.
Position is in metres relative to a per-sequence local NED origin; angles are radians; raw IMU is
FRD (gyro rad/s, accel m/s²). The window is the last 1 s ending at the current GNSS timestamp.
It contains no GNSS measurement and no reference value. The nav core passes RAW physical-unit
windows/features to the policy; DNN input normalization is owned by the AI policy with fixed
training-derived statistics stored in the checkpoint (never derived from test/reference data).

### 5.2 Outputs

- Gain vector (54) reshaped row-major to 9×6: rows `[δp, δv, δψ]`, columns `[p, v]` measurement
  components. No softmax or nonlinear transform is specified by the paper; default is linear.
- IMU correction (6): `[c_a_x, c_a_y, c_a_z, c_g_x, c_g_y, c_g_z]` in FRD, subtracted from raw
  IMU from the next IMU sample until the next DNN call.
- Unknown: whether the paper applies any gain clipping/normalization. Default: none; stability
  measures used during training must be documented and must not exist at inference.

### 5.3 LSTM feature vector (30), causal one-update-lagged

At valid GNSS update `k`:

```
[ xpost_{k-1} − xpost_{k-2}   (9)   successive posterior corrections
  xpost_{k-1} − xpred_{k-1}   (9)   update correction of previous epoch
  y_k − y_{k-1}               (6)   GNSS PV difference
  y_k − H xpred_k             (6) ] innovation at k
```

`xpost` denotes the error-state correction computed at an update **before** reset/feedback;
`xpred` denotes the propagated error-state estimate before that update. Missing history at the
first update is zero-filled. Current `xpost_k` is deliberately excluded because it depends on the
gain being predicted; the paper's symbol names appear to include it, so this timing is logged as
Decision D003 and sensitivity-tested if feasible. GNSS PV order is `[p_N,p_E,p_D,v_N,v_E,v_D]`;
after an outage, `y_k − y_{k-1}` spans the outage. No reference values are used.

### 5.4 LSTM input width

Primary (30, paper-consistent; D040): 30 features only (CNN bypassed). Ablation/sensitivity (31):
`[CNN scalar, 30 features]`, with the extra channel fixed by this contract as the CNN scalar (not
an arbitrary engineered feature). Both were trained under the identical pilot protocol; 30-D is
the frozen verification candidate, 31-D is reported as ablation/sensitivity only (no separate
50-pair run), and both results are preserved. See D040.

## 6. Simulator contract

- 3-D trajectories (NED), truth PVA, truth body angular rates/specific forces, GNSS PV,
  IMU/error models, outages. Trajectory families must include acceleration, braking, turns,
  straight driving, and figure-eight/loop/maneuvers, with speed ranges broadly compatible with
  the paper (0–80 km/h) and robot/vehicle realism. Seeds select geometry and error realizations.
- **Industrial primary profile (ADIS16465-class):** use documented values and sources. Starting
  point (nav-engineer must verify/record exact source values): gyro in-run bias instability
  2 °/h, gyro ARW 0.15 °/√h, accelerometer in-run bias stability 3.6 µg (≈3.53e-5 m/s²;
  Analog Devices ADIS16465 product page/datasheet; an earlier third-party table value of 50 mGal
  was rejected), accelerometer noise density ≈23 µg/√Hz (consistent with VRW ≈0.012 m/s/√h).
  White noise is derived from ARW/VRW at the configured sample rate. Bias
  instability is simulated as a stationary first-order Gauss–Markov process in each body axis with
  a documented stationary 1σ equal to the stated BI and a documented correlation time. An
  **on/off step bias** in body axes (independent axes, stochastic on and off durations,
  documented amplitude distribution) is added. Per D029, the primary profile also adds a
  **per-seed constant turn-on bias stress draw**: independent axes, uniform on ±0.02 m/s²
  (accelerometer) and ±0.0002 rad/s (gyroscope), **in addition to** the GM and on/off terms. It
  is an explicit stress assumption, not a datasheet claim; both filters see the same per-seed
  draw; it is deterministic from the trial seed, independent of geometry seed, recorded in the
  dataset and metadata, and reported as a separate bias component. All parameters and seed
  streams are config-driven.
- **Consumer secondary profile:** BNO055-like (paper real IMU), clearly labeled secondary; not
  pooled with industrial data in training or testing.
- GNSS PV: 1 Hz default, position/velocity noise and optional time-correlated errors/outliers,
  configurable; 6-D measurement; antenna lever arm support. GNSS outage schedule is externally
  controlled and identical for both filters.
- Truth is generated so that replaying noise-free, bias-free ideal IMU through the same
  mechanization reproduces truth to a documented, tested tolerance; the test must include Earth
  rotation, transport rate, Coriolis, and gravity. An independent Allan-deviation check must
  recover the configured ARW/VRW/BI behavior; step biases must be visible in the generated series.
- Reference PVA is stored separately from filter inputs and never enters feature generation.
- Determinism: all randomness is seeded; same seed + config reproduces data bit-for-bit on the
  same machine. No stochastic operations in the data path at test time.
- Data and truth payloads use documented file formats (e.g. NPZ/CSV with a header/manifest) and
  are written with checksums for verification runs.

## 7. Verification contract and acceptance gates

### 7.0 General

Tests are runnable by an exact command recorded in reports. All artifacts include config hash,
code commit/hash, seed, timestamps, and environment. Failure reports must include reproduction
commands. The critic audits before verification proceeds; unresolved critical findings block.

A **critical finding** is any issue that can change a reported conclusion or invalidate a
convention, including: frame/quaternion/attitude-error/timing errors, sign errors in Earth or
gravity terms, wrong lever arm, inconsistent PSD/covariance units, reference/future/test leakage,
DNN calls during outages, train/inference mismatch, unfair baseline, test-seed contamination, or
claims not supported by artifacts. Noncritical findings are tracked and fixed when feasible.

### 7.1 Gate N — navigation core (must pass before AI writes production code)

1. Frames: WGS-84/ECEF/NED and quaternion/Euler round-trips; convention tests against known
   values; finite-difference checks of all Jacobians (mechanization/error dynamics/H).
2. Truth replay: ideal IMU replay from truth init (test-only oracle) recovers truth at a documented tight tolerance;
   Earth/transport/gravity terms are demonstrably active (e.g. disabling one changes the result).
3. Conventional fully-aided simulation: tracks truth/GNSS error floor, NEES/NIS consistency
   (statistical bounds), biases converge, no secular drift; outage drift behaves as expected.
4. Shared differentiable core: learned-mode runner works with a dummy policy; gradients reach
   gain/correction; conventional mode is no-grad; no duplicate mechanization.
5. Simulator: industrial profile generated; Allan deviation matches configured parameters; on/off
   bias and GM processes present; step-bias schedule reproducible; GNSS PV and outages generated.
6. Production initialization is data-only (`align_gnss_aided`); no reference arrays are read by
   the production filter/training path (test/instrumentation).
7. Lever-arm Jacobian finite-difference test for nonzero `l_b`; `l_b=0` reduces to `[I6 0]`.
8. Tests: single documented pytest command passes; smoke CLI for simulation produces PVA and a
   filter run; `docs/nav_api.md` complete; all assumptions stated.
9. No production DNN/training/verification files touched.

### 7.2 Gate A — AI model and training

1. Architecture/shape tests for primary (31) and ablation (30); train/eval parity; dropout
   semantics; no reference input path (interface and test).
2. Gradient checks (finite differences on small inputs) and a reduced smoke training run that
   reduces loss and produces finite outputs, including a version with outages where no DNN call
   occurs during the outage.
3. Training data policy: simulator-only training data, final industrial profile including the
   D029 per-seed constant turn-on bias stress draw (after the Gate N addendum is certified),
   split seeds disjoint from validation/test; per-epoch random 10–30 s outages, reduced update
   stride, warm-up ramp, batch/optimizer/scheduler as specified; leakage audit (no reference
   features, no test seeds). Training/validation must use the same generator distribution as
   Gate V verification.
   Document the training-window initialization/length/outage protocol versus the 50-run
   verification protocol, whether the verification states/lengths are out-of-distribution for
   the trained policy, and the resulting interpretation limits (D035). Data-only alignment must
   be used throughout; reference PVA may not be substituted to make mid-trajectory training
   windows work.
4. The largest feasible paper-faithful run; checkpoints + logs + configs; report scale honestly.
5. Integration: checkpoint loads in the verification environment; policy matches nav API; CPU
   float64 (and float32 if used) reproducible; hidden-state carry and freeze tested.
6. Tests and `docs/ai_api.md`; AI must not edit nav core/simulator to fit training issues without
   orchestrator/owner agreement.

### 7.3 Gate C — critic audit

- Independent audit of frames, quaternion direction, attitude error, signs, Earth/gravity/transport
  and lever-arm math, covariance/PSD units, timestamps and interpolation, feature causality and
  train/inference parity, reference/future/test leakage, no DNN call during outages, baseline
  fairness (identical data/init/outage, Q/R tuning only on allowed data), seed policy, and paper
  claims vs implementation.
- Critical findings are sent to owners via the orchestrator; re-audit after fixes. Verification
  does not proceed to final outage claims with unresolved critical findings.

### 7.4 Gate V — verification

1. **Data sanity and frames** for public data: formats, units, time scale alignment, IMU axis
   convention, GNSS lever arm, local-frame origin; sanity plots/checks; manifest/checksums.
   Explicitly document anything unavailable (e.g. GNSS velocity, lever arm).
2. **Fully-aided playback, both filters** on simulation and real data with no simulated outages:
   both track an independent reference/GNSS error floor and show no divergence or secular drift.
   For the conventional MBKF additionally require covariance/innovation consistency (NEES/NIS
   chi-square checks). The learned filter has no covariance output; do **not** make a covariance/
   NIS/NEES consistency claim for it (user instruction 2026-12-20; see D026). The learned filter
   must pass the tracking/divergence/drift checks before outage results are interpreted. Report
   failure honestly.
   The verification report must explicitly state the training/verification distribution mismatch
   (window lengths, start/initialization protocol, outage timing, out-of-distribution states) and
   the resulting limits on interpreting the learned comparison; the pilot-scale learned model is
   not silently treated as representative (D034/D035).
3. **50 paired Monte Carlo trials, 50 unique seeds**, at least five held-out trajectories,
   industrial IMU with 1σ GM bias instability + on/off bias, disjoint training/test seeds, 60 s
   GNSS outage, identical data/init for both filters. **Ownership: the 50-run Monte Carlo
   validation belongs to verification-engineer and must not be reassigned to nav-engineer or
   ai-engineer.** Each seed must give both filters an identical sensor/GNSS/initial-state/outage
   realization, with the constant bias, white noise, and on/off step schedule redrawn per seed;
   seeds and trajectories are frozen and excluded from training. Report:
   - primary: 2D (N/E) position RMS during the outage (paper-aligned); also 3D RMS, final error
     at outage end, peak error;
   - velocity and attitude RMS (3D/geodesic) during outage;
   - reacquisition time after GNSS returns (defined below);
   - per-trial paired differences (learned − conventional), win rate, 95% confidence intervals
     (paired bootstrap; also trajectory-clustered sensitivity);
   - failures/censoring and exact command lines/configs/seeds.
   Primary endpoint and reacquisition definition are specified here before results are seen.
   Reacquisition time: time from first GNSS epoch after outage until 2D position error ≤
   `max(1.0 m, 2× pre-outage aided 2D RMS)` for 5 consecutive GNSS epochs; censored at 60 s after
   reacquisition; both filters scored the same way. Report censored cases.
   **Monte Carlo plot contract** (user instruction 2026-12-20, adapted from
   [SensorFusionDemo Lesson 4](https://lbyrepo.github.io/SensorFusionDemo/#lesson-4), source
   [04-monte-carlo-validation.md](https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md),
   MIT; see `docs/references.md`):
   - Error-vs-time components for position, velocity, and attitude: **light grey** = every
     individual run; **blue** = empirical 1σ (std of the error across the 50 runs); **red** =
     filter-claimed 1σ (`sqrt(diag(P))`, averaged over runs) **only for the conventional MBKF**.
     Mark the 60 s outage window and reacquisition on each plot.
   - For the **learned/DLKF** filter show grey + blue only and explicitly label that it has no
     covariance `P` (the paper's DLKF outputs only a learned gain and IMU errors). Do not draw a
     red claimed bound for it. If the MBKF's claimed bound is overlaid for comparison, label it
     as the conventional baseline's claim, not the DLKF's.
   - Conventional MBKF: compute/report NIS (6-D) with chi-square checks and, where the full
     error-state covariance is available, NEES (15-D) with chi-square consistency checks.
     Learned filter: no claimed-covariance consistency statement.
   - Pair the traces with outage-window/final-time boxplots or paired-difference plots and the
     win-rate/paired-CI analysis already required.
   - Record the plotting contract and reference citation in the verification report and docs.
4. **Real-data pilot** on i2Nav-Robot primary (zero-shot simulation-trained model), and UrbanNav
   secondary if accessible/processing feasible; no pooling IMUs; document position-only GNSS
   and derived-velocity handling. Both filters must consume exactly the same GNSS-derived
   measurement stream. Derived velocity must be causal (no future GNSS epochs) and from GNSS
   positions only (never reference velocity), with its noise/correlation represented in R or an
   equivalent documented model; a position-only variant is a documented sensitivity only and
   must not silently change the learned filter's 9×6 interface. If this makes a fair zero-shot
   comparison impossible, the simulated 50-trial experiment is the primary claim and i2Nav is a
   limited pilot. If real sensor-specific training is done: freeze sequence-level split, AI
   retrains, critic audits split, verification tests. Report honest limitations; paper-scale real
   training is not claimed.
5. Exact commands, configs, seeds, metrics, environment, artifact paths, and limitations in the
   verification report (`verification/reports/`). The Monte Carlo plots above are required;
   additional plots are useful.

### 7.5 Gate M — mechanism and explanation (after Gate V)

- If learned wins: `nav-engineer` investigates with interventions (freeze gain, freeze correction;
  compare learned corrections to true simulated total IMU error and learned gain to MBKF gain;
  rule out leakage/unfair tuning) and explains the mechanism. Critic reviews the explanation.
- If learned loses: diagnose (underfitting, training scale, feature timing, unhelpful IMU
  profile/on-off bias, baseline already optimal, distribution shift, etc.). Report negative
  results honestly; no post-hoc test tuning.
- Data-sufficiency conclusion: simulation supports the 50-run experiment and mechanism test;
  the accessible public data (six i2Nav sequences, ~2.6 h of the 10-sequence/3.95 h upstream set,
  plus UrbanNav if its RINEX yields a PV solution) support a pilot, not the paper's 9 h/2 h real
  headline budget; the paper's 42 h raw data and code are not public. State this in the final
  report.

## 8. Experiment constants (freeze before final runs)

- IMU 50 Hz; GNSS 1 Hz; CNN window 1 s (M=50). Sensitivity: 100 Hz and/or 2 s window if resources
  permit (reported as sensitivity, not primary).
- Outage experiment: 60 s GNSS outage; 300 s total trajectories (suggested: outage at 120–180 s,
  with ≥60 s convergence before it; at least 60 s recovery after). 50 trials = 5 held-out
  trajectory geometries × 10 trial seeds.
- Per-seed bias realization for trials: constant turn-on bias (uniform ±0.02 m/s² accel,
  ±0.0002 rad/s gyro; D029) + stationary GM draw + on/off step amplitudes/schedule + white noise.
  Each seed gives both filters the identical realization. Freeze the final generator and seed
  mapping in `verification/protocol.md`.
- Seed ranges:
  - training data/geometry: seeds `< 10_000`; training trial seeds `< 10_000`;
  - validation: `9_000–9_999` (disjoint from training, still `<10_000`);
  - held-out verification trajectories: `10_000–10_004`;
  - verification trial seeds: `20_000–20_049`;
  - any real-training split seeds: must be disjoint and frozen before training.
  All 50 trial seeds are unique; both filters consume the same per-trial data. Test seeds must
  never be used for training, validation, hyperparameter selection, or normalization.
- Training trajectories: sub-trajectories of 1–2 min; each has a random 10–30 s outage after the
  warm-up epochs; GNSS update stride randomly 2–5 s; 500 epochs if feasible, otherwise the largest
  feasible scale, reported.
- DNN loss/optimizer defaults: smooth L1 on P, V, and geodesic attitude error; adaptive weights
  proportional to inverse unweighted losses (EMA), documented; Adam lr 1e-3, weight decay 1e-5,
  batch 50, cosine annealing, dropout 0.5, 20-epoch warmup with length ramp by epoch 40.
- Real-data zero-shot uses the simulation-trained model as-is; any dataset-specific scaling
  (e.g. feature normalization) must be derived from the real inputs only and applied identically
  to both modes; document. No reference-derived normalization.
- MPS is optional for training after equivalence tests; all verification numbers use CPU float64.

## 9. Deliverables and artifact layout

```
docs/contracts.md, docs/state.md, docs/decisions.md    governance/contracts
docs/nav_api.md, docs/ai_api.md                        interfaces/assumptions
src/dlkf/nav/**                                        navigation core + simulator
src/dlkf/nn/**                                         model + training/inference
configs/**                                             frozen experiment configs
tests/**                                               unit/integration/gradient tests
scripts/**                                             runnable training/eval/playback CLIs
verification/**                                        data prep, verification scripts/reports
data/manifests/**                                      dataset provenance/checksums (raw data gitignored)
artifacts/checkpoints/**                               trained model checkpoints
artifacts/logs/**                                      training/experiment logs
artifacts/verification/**                              predictions, metrics, figure data, reports
docs/critic_report*.md                                 independent audit
docs/final_report.md (or REPORT.md)                    orchestrator synthesis
```

Final report must answer: does the implementation work (tests/gates/replay/fully aided), does the
DNN help during the 60 s outage (with paired statistics and CIs), why or why not (mechanism or
failure diagnosis), and what data is sufficient (simulation/public/paper-scale). It must state all
scales actually achieved and all limitations.

## 10. Non-goals / explicit exclusions

- No RF-level GNSS simulation, pseudorange/Doppler processing, tight coupling, or RTK engine.
- No reproduction of the paper's proprietary 42 h real dataset or 8 h simulation data.
- No claim that a reduced pilot equals the paper's headline 500-epoch / 9 h / 2 h results.
- No pooling of different IMUs (industrial ADIS vs consumer BNO055/Xsens) in one model.
- No use of reference PVA for features, gains, corrections, R/Q tuning, or model selection on
  test data.
- No promise of GPU-scale training locally; the report must quantify what was actually trained.

## 11. Open items to freeze

- [ ] Exact function identifiers/signatures and dataclasses in `docs/nav_api.md` (nav-engineer,
  before Gate N). *(API frozen in Section 4.4; full signatures pending.)*
- [ ] Industrial ADIS16465 parameter table with sources and the on/off step-bias distribution
  (nav-engineer, Gate N).
- [ ] Adaptive loss-weight update rule and gradient clipping (if any) (AI, Gate A).
- [ ] Verification report format and exact metric implementation (verification-engineer, Gate V).
- [ ] Real-data ingestion details (i2Nav position-only GNSS; derived velocity; lever arm;
  sequence selection/split) (verification-engineer, with critic audit).
- [ ] UrbanNav RINEX→PV feasibility (needs RTKLIB or equivalent); if infeasible, document as a
  limitation and still deliver i2Nav pilot.
