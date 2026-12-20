# Navigation package API (`dlkf.nav`)

Owner: nav-engineer.  Status: Gate N frozen API, 2026-12-20; D029 addendum
(per-seed constant turn-on bias for the ADIS primary simulator) 2026-12-20.
Normative conventions and the paper contract are in `docs/contracts.md`; the
mathematics behind every convention is in `docs/nav_conventions.md`, IMU
profiles in `docs/nav_imu_profiles.md`, and baseline-tuning/assumptions in
`docs/nav_assumptions.md`.

All numerics are PyTorch (`torch`, float64 CPU reference; float32 supported,
MPS optional and not required).  NumPy/SciPy are used only for simulation
trajectory construction, configuration, data I/O and Allan analysis; the filter
forward path is pure torch.  Conventional and learned filters share exactly one
mechanisation/error-dynamics/measurement implementation (`mechanization.py`,
`core.py`).

## Quick start

```python
from dlkf.nav import (SimConfig, FilterConfig, simulate, align_gnss_aided,
                      run_conventional, run_learned)

sim_cfg = SimConfig.from_yaml("configs/sim_mixed.yaml")
flt_cfg = FilterConfig.from_yaml("configs/nav_conventional.yaml")
ds = simulate(sim_cfg, seed=9501, geometry_seed=9001)          # <10k = training/validation seed
init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid,
                        ds.t_gnss, ds.reference, flt_cfg)          # data-only production init
res = run_conventional(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, None,
                       init.state, flt_cfg, ds.reference,
                       t_imu=ds.t_imu, t_gnss=ds.t_gnss,
                       P_init=init.P, store_features=False)
```

For the learned filter the AI policy is called as
`policy(cnn_window[B,M,15], features30[B,30], hidden) -> (gain[B,9,6], imu_correction[B,6], hidden_new)`;
see “Learned filter / policy protocol” below.

Command-line demonstrations:

```bash
PYTHONPATH=src python3 scripts/nav_smoke.py                 # sim + data-only init + both filter shells
PYTHONPATH=src python3 scripts/nav_allan.py                  # Allan evidence plots + summary
PYTHONPATH=src python3 -m pytest tests -q                    # full nav test suite (see report for count)
```

## Package layout and ownership

```
src/dlkf/nav/
  frames.py        WGS-84/ECEF/NED, DCM/quaternion/Euler, Earth rate, transport,
                   normal gravity, lever-arm helper
  state.py         ReferenceFrame, NavState
  config.py        StepBiasSpec, AxisNoiseSpec, ImuProfile, FilterConfig,
                   TrajectoryConfig, GnssSimConfig, SimConfig, gm_driving_psd
  mechanization.py shared strapdown propagation, error Jacobian F, Qd, injection
  core.py          gnss_measurement_model, NavFilterCore, ConventionalFilter, LearnedFilter
  features.py      CNN rows/windows, 30-D causal features, hidden-tree helpers
  alignment.py     InitialState, align_gnss_aided (production), align_oracle_truth (test-only)
  runners.py       run_conventional, run_learned, FilterRunResult
  simulator.py     simulate, noise-stream mapping
  trajectory.py    AnalyticTrajectory (300 s mixed / static truth)
  imu.py           white noise, Gauss-Markov bias, on/off step bias
  schedule.py      GNSS->IMU mapping, outage/update masks, training-outage sampling, slicing
  data.py          SimDataset, save_dataset/load_dataset, SHA-256
  allan.py         Allan deviation and ARW/BI estimation
```

Configs: `configs/nav_conventional.yaml` (tuned conventional baseline),
`configs/nav_conventional_gm.yaml` (correct GM-derivation sensitivity),
`configs/nav_learned.yaml` (9-state shell/diagnostics), `configs/sim_mixed.yaml`
(300 s ADIS simulation, 60 s outage at 120–180 s), `configs/sim_mixed_bno055.yaml`,
`configs/sim_static.yaml`, `configs/nav_imu_adis16465.yaml`, `configs/nav_imu_bno055.yaml`.

## Conventions in one place

* Nav frame NED, body/IMU frame FRD, WGS-84; geodetic `(lat [rad], lon [rad], h [m])`
  is internal nominal position, all external positions/residuals/features are NED
  relative to a `ReferenceFrame` origin.
* `q_nb` Hamilton scalar-first, maps body→NED; `R_true = Exp([dpsi]x) R_hat`
  (`dpsi` NED); error states `x = true - estimate`; feedback adds `dp,dv,db` and
  left-multiplies attitude by `Exp(dpsi)`, then resets `x=0`.
* `f_meas = f_true + b_a + noise`, `omega_meas = omega_true + b_g + noise` in FRD.
  The filter uses `f_used = f_meas - error6[:3]`, `omega_used = omega_meas - error6[3:]`.
  Conventional `error6 = [b_a_hat, b_g_hat]`; learned `error6 = held DNN correction`.
* Attitude Euler angles for features/output: ZYX `(roll,pitch,yaw)`, radians;
  `R_nb = Rz(yaw) Ry(pitch) Rx(roll)`, yaw clockwise from north.
* GNSS PV order: `[p_N,p_E,p_D,v_N,v_E,v_D]` at the antenna, NED, relative to the
  reference origin.  The GNSS valid mask is False in outages and the corresponding
  `gnss_pv` rows are NaN; never use them.
* Time: one monotonic GPS-like timescale in seconds since sequence start; no leap
  seconds.  `t_imu`, `t_gnss` are required for production; if omitted the drivers
  infer uniform grids from `dt_imu` and `cfg.gnss_nominal_rate_hz` and record
  `time_basis="inferred_*"`.  Pass timestamps explicitly for real data.

### GNSS-epoch → IMU-epoch mapping (D010)

`run_*` map each GNSS epoch to the nearest IMU state epoch (or use a supplied
`gnss_to_imu` index array) using `map_gnss_to_imu`.  There is **no interpolation**.
The mapping, mapped times and timing errors are returned in
`FilterRunResult.gnss_to_imu`, `.gnss_imu_time`, `.gnss_time_error` and
`result.updates["gnss_imu_index"]`.  If `cfg.gnss_time_tolerance_s` is set, epochs
further than that from a state epoch are rejected (`-1`).  An event is active only
if GNSS is valid, finite, scheduled, mapped and at/after the start epoch.  Multiple
GNSS epochs mapping to the same IMU epoch are processed sequentially in timestamp
order at that epoch.  The mapping is “nearest” by default (timing error ≤ dt_imu/2),
which can place a GNSS epoch up to half an IMU interval before/after the state used;
if that matters for an irregular dataset, pass an explicit mapping (e.g. ceil rule
via `map_gnss_to_imu(..., mode="ceil")`) and record it.

IMU sample timing: state epochs are `t_imu[k]`.  Sample `k>=1` is the sensor output
over `(t_{k-1}, t_k]` and is used to propagate the state from `t_{k-1}` to `t_k`;
sample `k=0` is the instantaneous value at `t_imu[0]` and only feeds the first CNN
row (it is never propagated).  This is why a driver propagates with `imu[:, i]`
for the interval ending at state epoch `i`, and why the feature windows are causal.
Every simulation and driver uses this convention.

## Configurations

`FilterConfig.from_yaml(path)` / `FilterConfig.from_dict(d)`.  Fields:

| field | meaning |
|---|---|
| `name` | label |
| `q_accel` | accelerometer white-noise one-sided PSD, (m/s²)²/Hz = m²/s³ |
| `q_accel_bias` | accelerometer bias random-walk PSD, m²/s⁵ |
| `q_gyro` | gyro white-noise one-sided PSD, (rad/s)²/Hz = rad²/s |
| `q_gyro_bias` | gyro bias random-walk PSD, rad²/s³ |
| `gnss_pos_std_m`, `gnss_vel_std_m_s` | per-axis GNSS position/velocity sigma; used when `R: null` |
| `R` | optional full 6x6 measurement covariance (overrides the sigmas) |
| `gate_enabled`, `gate_probability` | chi-square NIS gate on 6 dof (default **false**; primary comparison disables gating for both filters) |
| `lever_arm_body` | antenna from IMU in body FRD [m] (default zero) |
| `p0_diag` | 9 or 15 diagonal initial covariance entries; conventional needs 15 |
| `update_stride_s` | default learned update stride used only when `update_mask=None` |
| `window_samples` | CNN window length M (50 at 50 Hz); features default to 1 s |
| `track_covariance` | learned mode covariance tracking (diagnostics; true by default) |
| `gnss_nominal_rate_hz`, `gnss_time_tolerance_s` | timestamp inference/tolerance controls |
| `alignment_static_window_s`, `alignment_yaw_prior_rad`, `alignment_yaw_speed_threshold_m_s` | data-only alignment controls |
| `initial_imu_correction` | learned-mode initial held 6-vector correction |

Discrete process noise per IMU interval (identical for both modes; learned drops
bias blocks): `Q_pp = q_a dt³/3 I`, `Q_pv = q_a dt²/2 I`, `Q_vv = q_a dt I`,
`Q_psi = q_g dt I`, `Q_ba = q_ba dt I`, `Q_bg = q_bg dt I`, other blocks zero.
Continuous-time PSDs are converted to this discrete Q as declared here.  Gating uses
the same NIS rule for both filters when `gate_enabled=true`; a learned filter with
gating enabled requires tracked covariance (the constructor raises if P is absent).

`FilterConfig.R_matrix()`, `.P0_matrix(state_dim)`, `.gate_threshold` helpers exist.
The shipped primary configs have `gate_enabled=false`; the gate-enabled runs are a
documented sensitivity only.  `q_*_bias` in the tuned conventional baseline are
deliberately larger than the GM driving-noise PSD (see `docs/nav_assumptions.md`);
the correct-GM-derivation values are in `configs/nav_conventional_gm.yaml`.

`SimConfig.from_yaml(path)` contains `trajectory`, `gnss`, `imu` (or
`imu_profile: <path>`), `imu_rate_hz`.  `ImuProfile.from_yaml(path)` accepts
datasheet-style unit keys (documented in `docs/nav_imu_profiles.md`) and SI keys.
`AxisNoiseSpec.random_turn_on_bias_max` (0 = off; SI units) is the generic D029
optional per-trial constant turn-on bias feature; YAML keys are
`random_turn_on_bias_max_m_s2` (accel) / `random_turn_on_bias_max_rad_s` (gyro) or
the unsuffixed SI key.  It is enabled for the ADIS16465 primary profile
(±0.02 m/s² accel, ±0.0002 rad/s gyro, independent uniform per body axis, chosen
as a stress assumption) and left at 0 for the BNO055 secondary profile.
`TrajectoryConfig`: `scenario` (`mixed`|`static`), `duration_s`, `start_time_s`,
`origin_lat_deg/lon_deg/h_m`, `geometry_seed`, `initial_yaw_rad`,
`truth_rate_hz`, `speed_scale_range`, `time_jitter_s`.  Mixed template supports
`start_time_s + duration_s <= 300 s`; static supports arbitrary duration.
`GnssSimConfig`: `rate_hz`, `pos_std_m`, `vel_std_m_s`, `lever_arm_body`,
`outages` (half-open `[a,b)` in sequence time), `corr_time_s` (0=white; >0 adds a
stationary first-order GM error with the same stationary sigma), `outlier_probability`,
`outlier_scale`.

## Frames and state

`frames.py` exports (all torch, autograd-safe, batch-leading):
`skew`, `quat_normalize`, `quat_mul`, `quat_conj`, `quat_from_rotvec`,
`rotvec_from_quat`, `quat_to_dcm`, `dcm_to_quat`, `euler_zyx_to_dcm`,
`dcm_to_euler_zyx`, `euler_rates_to_omega_nb_body`, `so3_exp`, `so3_log`,
`geodetic_to_ecef`, `ecef_to_geodetic`, `dcm_ecef_to_ned`, `geodetic_to_ned`,
`ned_to_geodetic`, `radii_of_curvature`, `earth_rate_ned`, `transport_rate_ned`,
`normal_gravity`, `normal_gravity_ned`, `normal_gravity_lat_derivative`,
`normal_gravity_h_derivative`, `lever_arm_pv`.

`ReferenceFrame.from_geodetic(lat0_deg, lon0_deg, h0_m)` with `.geodetic_to_ned(lat,lon,h)`,
`.ned_to_geodetic(p_ned)`, `.to_dict()`.  A ReferenceFrame may be scalar or have a
leading batch dimension B (all fields scalar or `(B,)`).  The simulation reference
origin is the configured trajectory datum (never reference truth).  `nav_state`'s
`position_ned(ref)`/`pva_ned(ref)` return positions relative to that origin.

`NavState(lat, lon, h, v, q, b_a=None, b_g=None)` with `.position_ned(ref)`,
`.pva_ned(ref) -> (p, v, (roll,pitch,yaw))`, `.pva_vector(ref) -> 9`,
`.euler_zyx()`, `.dcm_bn()`, `.clone()`, `.detach()`, `.to()`, `.index_select()`,
`.scatter()`, `.where()`.  `lat/lon` are radians, `h`, `v` metres/(m/s), `q` unit
scalar-first quaternion, `b_a/b_g` FRD.

## Shared core

`NavFilterCore(cfg, ref, state, P=None, mode="conventional"|"learned",
imu_correction=None, track_covariance=None)`; shells `ConventionalFilter` and
`LearnedFilter` (learned requires the DNN gain when updating; `.set_imu_correction`).
Batch-leading tensors are supported.

* `.propagate(imu_raw[...,6], dt)` — shared second-order (midpoint) mechanisation
  with Earth rate, transport rate, Coriolis and normal gravity; covariance
  propagation with midpoint `F` and second-order `Phi = I + Fdt + F²dt²/2`,
  `P <- Phi P Phi^T + Qd`.
* `.measurement_info(gnss_pv_antenna[...,6], imu_raw=None) -> dict` — builds the
  GNSS→IMU corrected measurement `y`, `innovation`, `H`, `S`, `NIS` and
  `nis_within_gate` using the currently held IMU correction/bias.  With
  `lever_arm_body=0`, `H=[I6 0]`; with a nonzero lever arm,
  `H_p,psi = -[R l_b]x`, `H_v,psi = -[R (omega_eb^b x l_b)]x`, and
  `H_v,delta_bg = +R [l_b]x` (15-state only), using the Earth-relative rate
  `omega_eb^b = omega_ib^b - C_n^b omega_ie^n`.  The small attitude dependence of
  `omega_eb` through `C_n^b omega_ie^n` is neglected (order `Omega*l`).
* `.apply_update(info, gain=None, imu_correction=None, active_mask=None) -> dict` —
  conventional computes the Kalman gain from P/S when `gain=None`; learned requires
  a supplied `(...,9,6)` gain.  Joseph-form covariance update.  Feedback injects
  `dx = gain @ innovation` into nominal p/v/attitude/biases, resets the error state
  (closed loop, so xpred=0), and adopts `imu_correction` for active samples for
  *subsequent* intervals.  `xpost` is the pre-reset correction snapshot.
* `.update(gnss_pv_antenna, valid=True, gain=None, imu_correction=None, imu_raw=None)`
  — convenience predict+apply; `valid=False` returns an outage status without
  touching state/correction.  Returns keys `xpred, xpost, innovation, used, gated,
  nis, gate_threshold, outage` plus `y, H, gain, correction, active, nis_within_gate`.
  `update` accepts only a scalar valid flag; use the two-phase API or `run_*` for
  per-sample masks.
* `validate`: no-grad is used by `run_conventional`; learned mode is differentiable.

Injection: `dp` (NED chart) maps to geodetic increments
`dlat=dp_N/(R_M+h)`, `dlon=dp_E/((R_N+h) cos lat)`, `dh=-dp_D`; `dv` add; attitude
left-multiplied by `Exp(dpsi)`; biases add.  This is a first-order local mapping
around the current position; all external states remain geodetic internally and
NED externally.

Low-level helpers: `propagate_state`, `error_jacobian` (F), `error_transition`
(F at midpoint, Phi), `process_noise`, `propagate_covariance`, `inject_errors`,
`state_error`, `gnss_measurement_model`.

## High-level drivers

```python
run_conventional(imu, dt_imu, gnss_pv, gnss_valid, update_mask, init_state, cfg, ref, *,
                 t_imu=None, t_gnss=None, gnss_to_imu=None, mapping_mode="nearest",
                 P_init=None, start_imu_index=0, store_features=True,
                 store_covariance=False) -> FilterRunResult

run_learned(imu, dt_imu, gnss_pv, gnss_valid, update_mask, policy, init_state,
            hidden, cfg, ref, *, t_imu=None, t_gnss=None, gnss_to_imu=None,
            mapping_mode="nearest", P_init=None, start_imu_index=0,
            store_features=True, store_covariance=False) -> FilterRunResult
```

* `imu (B,T,6)`, `gnss_pv (B,Tg,6)`, `gnss_valid (B,Tg)`; 2-D inputs are accepted
  as `B=1`.  `update_mask` is `(Tg,)` or `(B,Tg)`; if `None`, learned mode uses
  `build_update_schedule(..., cfg.update_stride_s)` and conventional mode uses all
  valid epochs.  Mask entries are ANDed with validity, finiteness, mapping and start.
* `init_state` is a `NavState` (shared) or batched leading dimension B.
  `P_init` is `(n,n)` or `(B,n,n)`; for learned mode a 15x15 P is accepted and its
  leading 9x9 block is used.  If `P_init` is None, the configured P0 is used (or no
  covariance if learned `track_covariance=false`).
* `start_imu_index` lets the caller start at the IMU epoch returned by
  `align_gnss_aided`; earlier epochs/events are skipped and outputs start there.
* `update_mask` can be per-sample (e.g. stride/outage masks).  The learned policy is
  called **only** for active samples of an active event, via batch gather/scatter;
  its hidden state for non-active samples is untouched.  If there are no active
  samples at an event, no policy call occurs.
* `run_conventional` wraps everything in `torch.no_grad()` and accepts no policy
  (it raises otherwise).  `run_learned` must receive a policy.
* The learned timing: propagate to t_k with the held correction → build CNN window
  and features30 → call policy for active samples → apply the gain update with the
  measurement at t_k and the *held* correction (the new correction is adopted only
  for intervals after t_k) → snapshot xpost pre-injection → inject/reset → replace
  the held correction.  The 6-D correction vector is `[c_ax,c_ay,c_az,c_gx,c_gy,c_gz]`
  in FRD and is subtracted from subsequent raw measurements.
* Policy protocol:
  `policy(cnn_window[B_a,M,15], features30[B_a,30], hidden) -> (gain[B_a,9,6],
  imu_correction[B_a,6], hidden_new)` (a dict with keys `gain`, `imu_correction`,
  `hidden` is also accepted).  `hidden` is a nested tuple/list/dict of tensors with
  leading batch dimension; it may be `None` for a stateless policy.  If the initial
  hidden is None and the policy returns a hidden for active samples, a zero full-batch
  hidden tree is created for the other samples.  Inputs are raw physical units; the
  policy owns all normalization (D009).  The paper-consistent primary is the 30-D
  LSTM input (D040); the policy may internally build the 31-D CNN-scalar extension
  `[CNN scalar output, 30 features]` as a reported ablation/sensitivity (D006
  superseded).
* `FilterRunResult` fields: `mode`, `state_dim`, `t_imu` (from start), `t_gnss`,
  `start_imu_index`, `gnss_to_imu`, `gnss_imu_time`, `gnss_time_error`, trajectories
  `p_ned/v_ned/euler/q_nb/lat/lon/h` with shape `(B,T,·)`, `b_a/b_g` (conventional),
  `P_hist` (optional; the covariance after processing events at each state epoch), `P_final`, `updates` (diagnostics), `features` (if
  `store_features`), `init_state`, `hidden` (learned), `policy_call_count`,
  `policy_call_times`, `policy_calls_per_sample`, `time_basis`, `mapping_mode`,
  `gnss_to_imu_source`, `note`.
* `updates` keys (shapes B×Tg unless noted): `gnss_imu_index` (Tg,), `gnss_imu_time`,
  `gnss_time_error`, `active`, `policy_called`, `used`, `gated`, `xpred`, `xpost`,
  `innovation`, `y`, `H`, `gain_used`, `nis`, `nis_within_gate`,
  `policy_called_event` (Tg,), `gate_threshold`, and `correction` (learned; held
  correction after an active event, zeros otherwise).  Diagnostics are detached
  snapshots; the differentiable outputs are the trajectories, the returned hidden
  state and the policy's own parameters (through gain/correction).
* `features` (if requested): `cnn_windows (B,Tg,M,15)`, `features30 (B,Tg,30)`,
  `window_samples`; stored for active events only (detached), zeros elsewhere.
  Storing windows is memory-heavy for long batches; set `store_features=False`
  during training unless needed.
* All update times are mapped GNSS times relative to the sequence clock; `active`
  and `policy_called` are per-sample.  A policy call count is per event with at
  least one active sample; `policy_calls_per_sample` is the active-update count.

### Features (raw units; AI owns normalization)

CNN row order: `[p_N,p_E,p_D, v_N,v_E,v_D, roll,pitch,yaw, f_x,f_y,f_z, omega_x,omega_y,omega_z]`
with position in metres relative to the sequence ReferenceFrame, Euler angles in
radians, raw IMU FRD.  The window at an update is the last M rows ending at the
mapped update epoch inclusive (zero-padded at the start of a sequence).  At 50 Hz
M=50 rows span 0.98 s of state timestamps but carry 1.0 s of interval IMU samples.
Positions use the reference origin; no GNSS values or reference truth are inside the
window.  The last row at an update uses the pre-update INS state at that epoch.

30-D causal features at active update k (D007):
`[xpost_{k-1}-xpost_{k-2} (9), xpost_{k-1}-xpred_{k-1} (9), y_k-y_{k-1} (6),
innovation_k (6)]`.
`xpost` is the pre-reset 9-D PVA error correction; `xpred` is the predicted error
state before an update (zero in closed loop; stored for completeness); `y_k` is the
GNSS PV converted to the IMU point (same value the filter uses); `innovation_k =
y_k - h(x_pred)`.  Missing history is zero-filled term by term: at the first active
update `xpost_prev=xpost_prev2=xpred_prev=y_prev=0`, so the first group and group 2
are zero, group 3 is the absolute `y_0` and group 4 is the innovation.  `k` counts
active updates for that sample; outage/stride-skipped epochs do not advance history,
so `y_k-y_{k-1}` spans them.  Current `xpost_k` is never used (causality).  The
separate `features30` and `cnn_windows` allow the AI policy to implement the 30-D
primary (paper-consistent; D040) or the 31-D CNN-scalar extension as a reported
ablation/sensitivity (D006 superseded).

## Simulator and datasets

`simulate(cfg: SimConfig, seed: int, geometry_seed: int|None = None) -> SimDataset`.
Truth is generated analytically (smooth 3-D speed/heading/vertical-rate profiles,
C² splines, WGS-84/ECEF kinematics with Earth rate, transport, Coriolis and normal
gravity), then sampled at `truth_rate_hz` (100 Hz) and the IMU/GNSS epochs.
Ideal IMU samples are Gauss-averaged body specific force and angular rate over
each IMU interval (sample 0 is instantaneous).  The realized per-run IMU bias is
the sum of (i) a fixed profile turn-on bias, (ii) the **D029 per-trial random
constant turn-on bias draw** (ADIS primary only; independent per body axis,
uniform on ±0.02 m/s² accel and ±0.0002 rad/s gyro; a stress assumption, not a
datasheet claim), (iii) a stationary first-order Gauss-Markov bias, (iv) an on/off
step bias and (v) white noise.  Raw IMU = ideal + fixed turn-on + D029 draw + GM
+ on/off step + white noise.  GNSS PV at the antenna are truth + white + optional
correlated noise + outliers; outage rows are NaN.  Trajectories include
acceleration, braking, straight motion, turns, stops, a figure-eight, altitude
changes and a tunnel-like moving outage segment.  Seeds select geometry; trial
seeds select noise and the D029 draw.

Seed→stream mapping (metadata records `noise_streams`): geometry
`SeedSequence([geometry_seed, 1])`; noise and D029
`SeedSequence([seed, 2]).spawn(11)` in the order `accel_white, accel_gm,
accel_step, gyro_white, gyro_gm, gyro_step, gnss_white, gnss_correlated,
gnss_outlier, accel_turn_on, gyro_turn_on`.  The first nine streams are unchanged
from Gate N; the last two are dedicated D029 streams and are independent of the
GM initial state, white noise, step schedule and GNSS draws.  Same trial seed +
different geometry ⇒ identical noise/bias realizations, including the D029
constant draw (paired trials); the geometry seed controls only the trajectory.
The same trial seed, profile and duration give the same D029 draw via
`sample_turn_on_bias(profile, seed)`.  No separate initial-error draw exists: the
initial error arises from data-only alignment consuming GNSS and IMU samples.
Geometry seeds and trial seeds for training/validation/verification are a caller
policy (D016); the simulator does not enforce ranges.

`SimDataset` fields: `t_truth, t_imu, t_gnss`; truth at truth rate (geodetic, NED
p/v, Euler, q); truth at IMU epochs; truth at GNSS epochs
`truth_*_gnss` and `truth_omega_eb_gnss`; `imu_ideal (T,6)`, `imu_raw (T,6)`;
bias components `bias_a_total/gm/step/const`, `bias_g_total/gm/step/const`
(`*_const` is the total constant component = fixed turn-on bias + D029 random
draw; `*_total = gm + step + const`; the D029 draw is also recorded in
`metadata["turn_on_bias"]` with bounds, fixed/random/total vectors and stream
names); `gnss_pv` (antenna, noisy, NaN invalid), `gnss_pv_true`, `gnss_valid`,
`gnss_outlier`, `gnss_noise`; `reference`, `imu_profile`, `outage_intervals`,
`lever_arm_body`, `imu_rate_hz`, `gnss_rate_hz`, `truth_rate_hz`, `seed`,
`geometry_seed`, `scenario`, `metadata`.  `truth_state_imu(k)` returns an oracle
NavState (test-only use).  `save_dataset(ds, path)` writes NPZ and returns SHA-256;
`load_dataset(path)` restores it; `file_sha256` is a helper.  `SimDataset.to_npz`
stores metadata including reference/profile/config.

`sample_turn_on_bias(profile, seed)` returns the deterministic D029 constant
turn-on bias vectors (fixed, random draw, total) for a profile and trial seed
without generating data; it is independent of geometry seed.

`slice_subtrajectories(dataset, length_s, *, starts_s=None, n_random=None, rng=None)`
cuts window slices, rebases times to zero, clips/rebases outages, keeps the parent
ReferenceFrame and data profile and preserves the IMU interval convention.  A
slice starting inside an outage carries that outage.  Position features remain
relative to the parent reference origin.

## Initial alignment

`align_gnss_aided(imu, dt_imu, gnss_pv, gnss_valid, t_gnss, ref, cfg, *, t_imu=None,
gnss_to_imu=None, mapping="nearest") -> InitialState`.  Data-only production path:
picks the first valid/finite GNSS epoch, maps it to the nearest IMU epoch, uses its
antenna position/velocity (lever-arm corrected with a preliminary attitude), rolls/
pitches from the mean accelerometer over the preceding `alignment_static_window_s`,
yaw from GNSS velocity heading when speed > `alignment_yaw_speed_threshold_m_s`
else from `alignment_yaw_prior_rad`, sets biases to zero and P from `p0_diag`.  It
has no reference-truth argument.  If the first valid GNSS is not at IMU epoch 0,
pass `init.imu_index` as `start_imu_index` to the drivers (outputs then start there).
`align_oracle_truth(dataset, cfg, imu_index=0, P=None)` copies truth and is
**test-only**; production drivers never call it.  `InitialState(state, P, imu_index,
gnss_index, diagnostics)`; `initial_state_p(init, dim)` selects the leading block.

## Scheduling and Allan helpers

`map_gnss_to_imu(t_gnss, t_imu, tolerance_s=None, mode="nearest") ->
(index, mapped_time, time_error)`; `mode="ceil"` is the causal bracketing rule.
`build_outage_mask(t, intervals)` (half-open); `build_update_schedule(t_gnss,
gnss_valid, stride_s, t0=None, tolerance_s=1e-6)` (None/<=0 = all valid; grid
coincidence otherwise; irregular data should pass an explicit mask or stride None);
`sample_training_outages(rng, duration_s, duration_range=(10,30), count=1,
start_margin_s=10, end_margin_s=5)`; `slice_subtrajectories` as above.
`allan_deviation(x, dt, m_values=None, overlap=True)`, `estimate_arw`, `estimate_bi`,
`analyze_profile_noise`, constants `GM_PEAK_FACTOR=0.664`,
`GM_PEAK_TAU_FACTOR=1.89`.

## Assumptions, limitations and not-verified

See `docs/nav_assumptions.md` for the full list.  Key ones: the mixed trajectory
template is 300 s; GNSS is direct loose PV (no RF/pseudorange); the filter bias
state is a random walk (not a GM state), so correct-GM Q is a sensitivity, while
the tuned conventional baseline inflates bias PSDs for the unmodeled on/off step
biases; gating is disabled in primary configs and is a same-rule sensitivity; the
DNN, training and open-data verification are out of scope for Gate N.  This package
does not implement the CNN-LSTM, does not train, and does not download/score real
datasets.
