# Navigation conventions and mathematics

Status: matches `docs/contracts.md` v1.0 plus the accepted corrections (D004
lever-arm gyro-bias sign; D005 data-only init; simulator origin = configured
datum; ω_eb for Earth-referenced lever-arm velocity).  This note records the exact
math so the critic and verification can audit it.

## 1. Frames, geodesy and gravity

* WGS-84: a=6378137 m, f=1/298.257223563, e²=f(2−f); Ω=7.292115·10⁻⁵ rad/s.
* Local NED at geodetic (φ,λ); body FRD.  `q_nb` is Hamilton scalar-first and maps
  body→NED: `v^n = R(q_nb) v^b`.  `C_b^n = R(q_nb)`, `C_e^n = dcm_ecef_to_ned(φ,λ)`.
* Euler ZYX: `(roll φ, pitch θ, yaw ψ)`; `R_nb = Rz(ψ) Ry(θ) Rx(φ)`.  Yaw is
  clockwise from north, pitch nose-up, roll right-wing-down.  Euler rates give body
  rate relative to NED (FRD):
  `p = φ̇ − ψ̇ sinθ`, `q = θ̇ cosφ + ψ̇ sinφ cosθ`, `r = −θ̇ sinφ + ψ̇ cosφ cosθ`.
* Internal nominal position is geodetic (D008).  All external positions, residuals
  and features are NED relative to a `ReferenceFrame` origin.  The simulator origin
  is the configured trajectory datum (never truth at t0); slices keep the parent
  datum.
* Normal gravity magnitude is Somigliana on WGS-84 plus the free-air height
  correction `γ(φ,h)=γ0(φ)−(3.0877e-6−4.4e-9 sin²φ)h+7.2e-13 h²`, acting along
  local down.  Earth rate `ω_ie^n = Ω[cosφ, 0, −sinφ]`; transport rate
  `ω_en^n = [v_E/(R_N+h), −v_N/(R_M+h), −v_E tanφ/(R_N+h)]`; normal gravity includes
  the centrifugal effect of Earth rotation.  Truth generation and mechanisation
  call the same functions in `frames.py`.

## 2. Attitude error, injection and covariance parameterisation

`x = true − estimate`.  For attitude:

```
R_true = Exp([δψ]×) R_hat,   δψ resolved in NED
q_true = q(δψ) ⊗ q_hat
```

Feedback/injection adds `δp`, `δv`, `δb_a`, `δb_g` and left-multiplies the
quaternion by `q(δψ)`, then resets the error state to zero.  Attitude error
extraction is `δψ = rotvec(q_true ⊗ q_hat⁻¹)`.  Biases are FRD.  F and all
measurement Jacobians below use this definition; finite-difference checks in
`tests/test_nav_mechanization.py` perturb the true state and hold the same
convention.

Position injection uses the first-order geodetic mapping around the current
position:

```
δφ = δp_N/(R_M+h),  δλ = δp_E/((R_N+h) cosφ),  δh = −δp_D.
```

External `δp` is an origin-NED chart error.  The injection uses local geodetic
increments, and H treats position rows as identity in the origin-NED chart.  The
neglected frame-rotation terms are O(displacement/R): for our 300 s trajectories
(displacement ≤ ~2.5 km) the misalignment is ~4e-4 rad; a 1 m aided position error
is affected at the sub-millimetre level, a 100 m outage error at ~4 cm.  This is
small relative to the reported metre-level/outage errors but is a documented
approximation rather than an exact Sagnac-level coordinate transform.  The F and H
tests use the actual nonlinear propagation for finite-difference checks.

## 3. Mechanisation and truth generation

Nominal ODE (NED, geodetic position):

```
Ċ_b^n = C_b^n [ω_nb^b]× − [ω_in^n]× C_b^n,   ω_nb^b = ω_ib^b − C_n^b ω_in^n
ω_in^n = ω_ie^n + ω_en^n
v̇^n = C_b^n f^b − (2ω_ie^n + ω_en^n)×v^n + g^n
φ̇ = v_N/(R_M+h),  λ̇ = v_E/((R_N+h)cosφ),  ḣ = −v_D
```

`f^b, ω_ib^b` are bias/noise-corrected raw IMU FRD values.  Integration is
second-order midpoint: an Euler half-step gives the midpoint state (quaternion by
exponential half-step), midpoint terms give the full step, and attitude uses the
midpoint body rate in a right-multiplied exponential.  Bias states are constant
between GNSS updates.

Truth trajectories are analytic speed/heading/vertical-rate profiles integrated to
a NED path and attitude, fitted with C² splines, and converted through the shared
WGS-84 functions.  Specific force and body rates are obtained from the same
kinematics:

```
v_e = C_n^e q̇, a_e = C_n^e q̈, v^n = C_e^n v_e, v̇^n = C_e^n a_e − ω_en^n×v^n
f^n = v̇^n + (2ω_ie^n+ω_en^n)×v^n − g^n = C_e^n a_e + 2ω_ie^n×v^n − g^n
f^b = C_n^b f^n
ω_ib^b = C_n^b(ω_ie^n+ω_en^n) + ω_nb^b,  ω_nb^b from Euler rates
```

Ideal IMU samples: sample k≥1 is the 4-point Gauss average of `f^b, ω_ib^b` over
`(t_{k−1}, t_k]`; sample 0 is instantaneous at t0.  The realized bias is the sum
of the fixed profile turn-on bias, the optional D029 per-trial random constant
turn-on draw (ADIS primary; independent uniform per axis, dedicated trial-seed
streams), the stationary GM bias, the on/off step bias and white noise.  This
makes `imu[k]` the
interval-average used to propagate state t_{k−1}→t_k.  Sampling/coning/sculling at
50 Hz is the dominant ideal-replay floor: measured on 60 s mixed data, position
error is ~2 mm, velocity ~1e-4 m/s and attitude ~1e-6 rad; over the full 300 s it
grows to ~0.27 m (documented in `docs/nav_assumptions.md`).  Replaying with any of
Earth rate, transport rate or gravity zeroed changes the result strongly
(`test_earth_rotation_gravity_terms_are_active`).

## 4. Error-state dynamics F (continuous time, x = true − estimate)

State order `[δp(3), δv(3), δψ(3), δb_a(3), δb_g(3)]`; learned uses the leading
9.  At the nominal/midpoint state, with `C=C_b^n`, `f^n = C f_used`,
`ω2 = 2ω_ie+ω_en`, `ω_in=ω_ie+ω_en`:

```
δṗ = δv
δv̇ = −[ω2]× δv − [δω2]× v − [f^n]× δψ − C δb_a + δg
δψ̇ = −[ω_in]× δψ − C δb_g − δω_in
δḃ_a = 0, δḃ_g = 0
```

`δω_ie = (∂ω_ie/∂φ) δφ`, `δω_en = (∂ω_en/∂v)δv + (∂ω_en/∂φ)δφ +
(∂ω_en/∂h)δh`, `δφ=δp_N/(R_M+h)`, `δh=−δp_D`; `δg_D = γ_φ δφ + γ_h δh` (other
gravity components are zero in local NED); `δω2 = 2δω_ie+δω_en`.  The F matrix
assembly in `error_jacobian` includes the full `skew(v) @ J` and gravity-gradient
terms (and `g_p` only in the down row).  The model is exact to first order in the
error state at the chosen local coordinates; the only intentional approximations
are the origin-vs-local NED position-chart rotation terms noted in Section 2.

Process noise uses continuous-time one-sided PSDs.  The GM simulation
`b[k+1] = φ b[k] + σ√(1−φ²) w[k]`, `φ=exp(−dt/τ)`, is a discretisation of
`db/dt = −b/τ + w_c` with driving white-noise one-sided PSD `q = 2σ²/τ`.
For a filter bias state modelled as a random walk, the matching PSD is therefore
`q_b = 2σ²/τ`, **not** `2σ²τ` (the latter is the low-frequency PSD of the bias
process itself and has different units):

```
q_ba = 2 σ_BI,a² / τ_c = 2.4927e-11 m²/s⁵   (ADIS accel σ=3.6 µg, τ=100 s)
q_bg = 2 σ_BI,g² / τ_c = 1.8804e-12 rad²/s³  (ADIS gyro σ=2 °/h, τ=100 s)
```

Discrete Q per step: `Q_pp=q_a dt³/3 I`, `Q_pv=q_a dt²/2 I`, `Q_vv=q_a dt I`,
`Q_ψψ=q_g dt I`, `Q_ba=q_ba dt I`, `Q_bg=q_bg dt I`, other blocks zero.  `q_a`
and `q_g` are the white-noise densities squared (m²/s³ and rad²/s).  The tuned
conventional baseline inflates the bias PSDs above this GM value to absorb the
unmodelled on/off step biases and the D029 per-seed constant turn-on bias
stress draw; this is explicitly labelled and backed by
validation evidence in `docs/nav_assumptions.md`, with the GM-derivation values
preserved in `configs/nav_conventional_gm.yaml`.  `Phi = I+Fdt+F²dt²/2`; covariance
is updated in Joseph form with symmetrisation.

## 5. GNSS measurement model, lever arm and gating

The antenna is at `l_b` from the IMU in FRD.  With the Earth-relative body rate
`ω_eb^b = ω_ib^b − C_n^b ω_ie^n`, Earth-referenced antenna velocity is

```
p_ant = p_imu + C l_b
v_ant = v_imu + C (ω_eb^b × l_b)
```

(no transport-rate term is needed for Earth-referenced velocity with ω_eb).  The
filter uses the bias-corrected/held-corrected gyro to compute `ω_eb` for the
antenna→IMU conversion and for H.  With `y = [p_ant; v_ant]`:

```
y_corr = y − [C l_b; C(ω_eb^b × l_b)],  innovation = y_corr − [p_hat; v_hat]
H_p = [I, 0, −[C l_b]×, 0, 0]
H_v = [0, I, −[C(ω_eb^b × l_b)]×, 0, +C [l_b]×]
```

The gyro-bias block is **+R[l_b]×** under `x=true−estimate` and this filter's
held-mean convention.  Derivation/counterexample: stationary body, true
`ω_ib=0`, raw gyro `ε` about z, true bias ε, estimated bias 0, `l=[1,0,0]`,
`R=I`; true antenna velocity 0; the filter corrects `y_corr=0−([0,0,ε]×[1,0,0])=
[0,−ε,0]`; innovation is `[0,−ε,0]=R([l]×δb)` with `[l]×[0,0,ε]=[0,−ε,0]`.  The
frozen contract initially had minus; the orchestrator corrected it (D004).
For `l_b=0`, H reduces exactly to `[I6 0]` and the filter is the paper's scheme.
`H` is evaluated at the nominal state; the small attitude dependence of `ω_eb`
through `ω_ie` is neglected.  Finite-difference tests validate all blocks and the
`l_b=0` reduction.  A unit test verifies that a stationary body has zero antenna
velocity when ω_eb (not ω_ib) is used.

Gating: `NIS = innovationᵀ S⁻¹ innovation`, `S=HPHᵀ+R`, 6 dof.  `gate_enabled`
(default false) and `gate_probability` (0.999) set the threshold.  The same rule
applies to both filters; learned gating requires tracked covariance.  Primary
configs disable gating for both filters to avoid baseline/learned asymmetry; a
gate-enabled run is a sensitivity only.  Measurement noise R is diagonal (0.5 m
position, 0.05 m/s velocity per axis in the shipped configs) and matches the
simulated GNSS noise.

## 6. Feature and window semantics

The CNN row at IMU epoch j is `[p_NED(ref), v_NED, roll, pitch, yaw, raw f, raw ω]`.
Rows are appended at each state epoch using the pre-event state and the raw IMU
sample at that epoch; the window at an update is the last M rows ending at the
mapped epoch (zero-padded at sequence start).  The 30-D LSTM features are built
before the current gain is applied from the previous pre-reset posterior and
predicted state, the previous corrected GNSS vector and the current innovation.
Term-wise zero fill means the first active update has zero groups 1/2, `y_0` in
group 3 and the innovation in group 4; this is the literal D007 implementation
and is documented for the AI engineer (normalize inputs as needed).  No future
data is used: modifying future GNSS/IMU samples does not change earlier windows or
features (`test_causality_future_inputs_do_not_change_earlier_features`).

## 7. Initialisation, gating flags and timing

Production initialisation is data-only (`align_gnss_aided`): first valid GNSS,
accelerometer levelling over the preceding window, GNSS-velocity heading when
moving else a configured prior, zero initial biases and P0 from config.  It never
takes a truth argument.  Oracle truth initialisation is test-only.  Both filters
receive the same initial state/PVA covariance block.  GNSS epochs map explicitly
to the nearest IMU epoch (or a supplied mapping) with no interpolation; the
mapping/timing error is returned.  IMU data use the interval-ending convention
above at 50 Hz; state and truth times are 100 Hz for truth and 50 Hz for IMU.

## 8. Evidence locations

* Frames/quaternion/attitude injection: `tests/test_nav_frames.py`.
* F and H finite differences, lever-arm blocks, Earth-term activation, zero-motion
  and constant-velocity invariants, known-bias drift, PSD/Q units:
  `tests/test_nav_mechanization.py`.
* Ideal replay, outage masks, seed streams, antenna lever arm truth, trajectory
  diversity: `tests/test_nav_simulator.py`.
* Conventional fully aided/outage, data-only init, NEES/NIS, bias convergence,
  gating symmetry, GM Q mapping: `tests/test_nav_filters.py`.
* Learned features/causality/call counts/hidden freeze/gradients (incl. finite
  differences through the runner): `tests/test_nav_learned.py`.
* Alignment/data-only tests and NPZ/slicing/schedule tests:
  `tests/test_nav_alignment.py`, `tests/test_nav_data.py`.
* Allan evidence and plots: `artifacts/verification/nav_allan_*.png`,
  `artifacts/verification/nav_allan_summary.json`,
  `tests/test_nav_imu.py`.
