# Verification protocol (Gate V) — v0.5 (pre-registration draft)

**Status:** DRAFT v0.5 for orchestrator/critic review, 2026-12-20 (Asia/Singapore). v0.4 was
accepted by the orchestrator for the data gate (SHA-256
`ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a`, snapshot in
`verification/protocol_history/protocol_v0.4.md`); v0.5 extends v0.4 without changing any seed,
window or threshold.
**Owner:** verification-engineer. **Pre-registration rule:** thresholds, endpoints, seeds and
metric definitions below are fixed before any final DNN outage/full-aided result is seen; any
change after results requires a dated entry in the change log (Section 12) and orchestrator
approval. No tuning of the conventional baseline, the learned model, Q/R or thresholds on
verification seeds or real truth is permitted.
**Phase / gate status:** data-only pre-work accepted. **Gate A is not yet certified; Gate C has
not yet been created**; AI pilot training/checkpoint is in progress and not yet frozen; the D032
conventional baseline is frozen. No final DNN comparison or Gate V claim is made in this
document. Items marked **PENDING** must be frozen before the affected run.

This protocol is consistent with `AGENTS.md`, `docs/contracts.md` §7.4, `docs/decisions.md`
(D005, D006, D007, D016, D017, D018, D019, D023, D024, D026, D027, D029, D030, D031, D032, D034, D035) and
`docs/briefs/verification-engineer.md`. Where a brief and the contract conflict, the contract wins.

---

## 1. Scope and claim hierarchy

1. **Primary claim — simulation.** 50 paired Monte Carlo trials, 50 unique frozen trial seeds
   (20 000–20 049), five held-out trajectory geometries (10 000–10 004), industrial ADIS16465-class
   IMU, 50 Hz IMU / 1 Hz GNSS, 300 s trajectories, 60 s GNSS outage at 120–180 s, data-only
   initialization, both filters on identical data/initialization/outage, frozen baseline and the
   frozen **AI pilot-scale learned checkpoint** (not a paper-scale model). Primary endpoint: 2D
   (N/E) position RMS during the outage.
2. **Real pilot (secondary, limited).** Zero-shot simulation-trained learned model on six
   accessible i2Nav-Robot sequences (D030), same conventional baseline, same GNSS-derived stream,
   data-only initialization, first 300 s of moving flight per sequence. Fully-aided first; real
   outage/held-out-interval analysis only if the fully-aided gate passes. The pilot is **not**
   paper-scale real-world validation and is not pooled with BNO055 data.
3. **Mechanism analysis** (Gate M, owned by nav-engineer with critic review) interprets any
   learned-filter result. This protocol does not pre-judge the mechanism.

**Claim separation (lead decision, 2026-12-20).** The 50-pair verification uses the AI
**pilot-scale** checkpoint. The final report must separate two questions: (i) *implementation
verified* — does the end-to-end DLKF implementation work (shared filter core, learned-gain/correction
interface, causality/no-DNN-call during outages, paired data/initialization, data-only
initialization, fully-aided tracking/no-divergence/no-drift); and (ii) *the paper's learned-gain
performance claim tested* — is the achieved pilot-scale training sufficient to support any
generalization or outage-performance conclusion? The critic must audit whether the achieved
training scale is sufficient for any performance conclusion. Any multi-hour training extension
requires a lead-approved bounded proposal and is not launched by verification. No paper-scale
training, paper-scale reproduction or real-world headline claim is made.

**Primary independent evidence (lead clarification, 2026-12-20).** The primary independent
fully-aided / no-divergence / no-drift evidence is the **simulation** with independent simulated
truth (§4.6). The five qualified real sequences (Section 5.1) use the same OEM7 receiver for the
test GNSS and the reference truth; their fully-aided results are an **integration/pilot check with
an explicit correlated-reference caveat**, not independent fully-aided confidence. `building00`
has independent MM/INS truth but degraded GNSS and is a descriptive stress sequence only.

The paper's proprietary 42 h real data, 8 h simulation set and code are unavailable. The paper's
real-data sensor is a BNO055; the present simulation primary is ADIS16465-class industrial and the
public pilot is also an ADIS16465 (different IMU from the paper's real sensor, not pooled with
BNO055).

## 2. Independence, ownership and write scope

- verification-engineer owns this protocol, `verification/**`, `data/**` preparation scripts and
  manifests, `artifacts/verification/**`, and verification reports. It does not modify
  `src/dlkf/**`, simulator, DNN, checkpoints, `configs/ai_*`, nav configs, or orchestrator/critic
  docs. It does not tune the conventional baseline or learned model.
- Both filters consume the **same** measurement stream, initial state, covariance and outage.
  Conventional runs with `torch.no_grad()`; learned inference uses the frozen checkpoint in eval
  mode. Verification numbers use CPU float64 (D018); learned weights are cast to float64.
- No verification seed or trajectory is used for training, validation, Q/R tuning, model
  selection or normalization.

## 3. Data preparation — i2Nav-Robot (D030, D031)

### 3.1 Provenance, license, and what was actually obtained

- Official repository: <https://github.com/i2Nav-WHU/i2Nav-Robot> (paper: Tang et al.,
  arXiv:2508.11485; upstream data license **GPLv3, academic use only**).
- Official OneDrive folder link redirected to a Microsoft login on 2026-12-20; the Baidu Wangpan
  link requires an account/client; no dataset release assets exist on GitHub. This is documented
  as an access limitation, not hidden.
- Accessible fallback (D030 approved): independent academic mirror
  [hsuhernandez/Robust-MHE-Huber](https://github.com/hsuhernandez/Robust-MHE-Huber), commit
  `a37d9815b17c517b7acbed122339d0bb27d98dbb`, which redistributes raw i2Nav-Robot text files for
  **six of ten** sequences. The mirror's code is MIT; the raw i2Nav data retain the upstream GPLv3
  academic-only terms. Raw files are kept under gitignored `data/raw/i2nav_robot/`, are not
  redistributed, and only checksums/manifests/derived results are committed. This is an
  independent mirror, not the official portal.
- Upstream metadata inspected at official commit `2ffdca6` (2026-01-16):
  `calibration/calibration.yaml` (lever arm), `sequence_detail/i2nav_robot.json` (durations,
  ground-truth type, GNSS availability), `README.md`, `LICENSE`, `sha256sum/sha256sum.json`
  (only ROS-bag hashes are published there; no text-file hashes exist upstream), `scripts/gpstime.py`.
- Acquired subset: `building00`, `building02`, `playground00`, `street00`, `street01`, `street02`
  — **9,377 s truth (≈2.6 h)**; common IMU∩GNSS∩truth overlap **8,397 s (≈2.33 h)**.
  Not available: `building01`, `parking00` (not in mirror), `parking01`, `parking02` (upstream
  GNSS unavailable / indoor). The full upstream 10-sequence/~3.95 h set was not obtained.
- Downloaded text files only: `*_ADIS16465_IMU.txt`, `*_OEM7_GNSS.pos`, `*_groundtruth.nav`
  (no ROS bags, LiDAR, camera, radar or odometry). F9P `.pos` files are not in the mirror; the
  OEM7 RTK positions-only solution is the sole GNSS stream. All raw text timestamps are GPS
  seconds of week (SOW), per the upstream README and `gpstime.py`.
- Manifest/checksums: `data/manifests/i2nav_robot_manifest.json` (URLs, mirror commit, retrieval
  date, byte sizes, SHA-256, license/attribution, upstream metadata files, missing sequences).
- Ground-truth type: `building00` = MM/INS (LiDAR map matching + navigation-grade INS; GNSS is
  independent of truth); `building02`, `playground00`, `street00`, `street01`, `street02` =
  GNSS/INS (OEM7 + navigation-grade IMU; the test GNSS `.pos` comes from the same OEM7 receiver
  as the truth, so GNSS is **not fully independent of truth**). The independent-truth sequence is
  therefore also the one with degraded GNSS, a documented pilot limitation.

### 3.2 Data audit summary (scripts and full numbers)

Scripts: `data/scripts/fetch_i2nav_robot.py` (manifest) and
`data/scripts/audit_i2nav_robot.py` (audit JSON/CSV). Full results:
`data/manifests/i2nav_robot_audit.json`, `.csv`.

| Sequence | Truth type | Truth duration [s] | IMU rate [Hz] | GNSS rate [Hz] | GNSS std median N/E/D [m] | 5σ outlier fraction vs truth (audit only) | First-300 s p95 horizontal std norm [m] | First-300 s p95 vertical std [m] |
|---|---|---:|---:|---:|---|---:|---:|---:|
| building00 | MM/INS | 1201.0 | 200.04 | 1.0 | 0.030 / 0.028 / 0.100 | 0.349 | 0.407 | 0.732 |
| building02 | GNSS/INS | 2110.0 | 200.08 | 1.0 | 0.013 / 0.014 / 0.040 | 0.150 | 0.113 | 0.222 |
| playground00 | GNSS/INS | 1786.0 | 200.00 | 1.0 | 0.011 / 0.010 / 0.032 | 0.149 | 0.012 | 0.027 |
| street00 | GNSS/INS | 1380.0 | 200.04 | 1.0 | 0.022 / 0.024 / 0.052 | 0.0015 | 0.082 | 0.130 |
| street01 | GNSS/INS | 1520.0 | 200.04 | 1.0 | 0.012 / 0.012 / 0.035 | 0.077 | 0.083 | 0.159 |
| street02 | GNSS/INS | 1380.0 | 200.04 | 1.0 | 0.025 / 0.024 / 0.089 | 0.0022 | 0.096 | 0.211 |

Findings:

- **Timestamps/rates/gaps.** All raw text timestamps are GPS SOW. IMU is ~200 Hz with jitter
  (median dt 0.004998–0.005000 s) and **no gaps** in any sequence. OEM7 `.pos` is exactly 1 Hz
  with no gaps inside its span; its span is shorter than the truth in `building02` (1871 s vs
  2110 s), `playground00` (1325 s vs 1786 s) and `street01` (1247 s vs 1520 s), and starts at
  different offsets. Truth is 200 Hz with no gaps; `street00` and `street02` contain a duplicate
  first timestamp (a zero-origin marker row) which is removed keeping the last row. Truth
  durations match the upstream sequence table.
- **Units/axes.** IMU columns are `t, dtheta (rad), dvel (m/s)` in FRD; rates are the increments
  divided by the interval. Mean specific force is almost entirely along −Z (≈−9.78 m/s²).
  In static/low-motion samples the 1 s low-pass measured specific force matches the
  truth-predicted `R_bn^T(−g)` with residual std 0.001–0.13 m/s² (y/z ≈ 0.001–0.013; x is more
  vibration-affected), and the predicted/measured mean vectors agree to ≈0.004–0.03 m/s².
  The Z-axis gyro correlates with truth yaw rate at 0.71–0.92. With the truth yaw vs velocity
  heading agreement (median 0.18–0.36°, p10–p90 within ≈±2°), this supports the FRD/units and
  ZYX `R_nb = Rz(yaw) Ry(pitch) Rx(roll)` conventions. Dynamic 1 s low-pass specific-force
  correlations are only 0.2–0.65 because of strong vehicle vibration and truth-velocity
  differentiation; the audit does not claim a high-fidelity dynamic specific-force validation.
  Full numbers are in the audit JSON under `imu_vs_truth_audit`.
- **Truth frame and lever arm.** Truth is local NED position/velocity and roll/pitch/yaw in
  degrees, at the ADIS16465 IMU centre. The official upstream `calibration/calibration.yaml` was
  obtained from the official i2Nav-Robot repository (commit `2ffdca6`); the earlier
  missing-calibration caveat is resolved. Lever arm `gnss_lever = [0.0, -0.07, -0.365] m`
  (antenna from IMU, FRD). With the calibrated lever arm the clean median Down residual of
  GNSS-minus-truth is ~0 for the RTK sequences (e.g., building02: −0.002 m calibrated vs
  −0.368 m with zero lever vs −0.733 m with negated lever), supporting the sign/axes; without
  the lever arm a ~0.37 m Down bias appears. Only the six-sequence/mirror/license caveats
  remain.
- **GNSS quality.** `building00` ("GNSS degenerated") has 34.9 % of epochs outside 5 robust σ of
  the truth and several long degradation intervals; its first-300 s window still contains
  isolated gross outliers. `building02` has outlier intervals including a ~10 s episode inside
  its first 300 s; `playground00` and `street01` have long outlier episodes later in the
  sequence; `street00`/`street02` are clean. These are reference-based **audit** findings; they
  are not filter inputs. The constant R cannot adapt to them.
- **Reference independence.** Only `building00` has truth independent of GNSS. The other five
  use GNSS/INS truth driven by the same OEM7 receiver; their absolute real-pilot errors are
  partly circular. The paired comparison still uses identical measurements for both filters,
  and the simulation is the independent-truth claim.
- **Start-up.** The robot is stationary for 27–68 s after the first GNSS epoch, with an
  arbitrary heading. To keep the data-only initialization honest, the pilot starts at the first
  causal GNSS epoch whose backward-difference horizontal speed exceeds the 1 m/s alignment yaw
  threshold (so `align_gnss_aided` uses the GNSS velocity heading, not the arbitrary yaw prior).
  The NED origin remains the first raw GNSS epoch.

### 3.3 Measurement stream (D024/D031)

For each GNSS epoch k the stream is the OEM7 antenna position in NED (origin = first raw GNSS
epoch) and the causal backward-difference velocity

```
v_k = (p_k − p_{k−1}) / (t_k − t_{k−1}),   k ≥ 1,
```

at the same output epochs; epoch 0 has no causal velocity and is excluded. The stream is
reference-free and identical for both filters. No future GNSS epoch, no reference velocity, no
position differencing across a future epoch is used. A position-only/velocity-inflated variant
is a sensitivity only (Section 6.4), not the primary protocol and not an interface change. The
learned 9×6 gain interface and 6-D measurement stay unchanged.

Constant 6×6 R for the pilot (full covariance, D031): for per-axis reported standard deviation
σ (from `.pos` metadata; North/East/Down = lat/lon/alt std in metres) and Δt = 1 s,

```
R_pp = diag(σ²)
R_pv = R_vpᵀ = diag(σ²) / Δt          (within-epoch p–v cross-covariance)
R_vv = diag(2 σ² / Δt²)               (differencing noise)
```

`σ` is the 95th percentile of the reported per-axis std over the 300 s pilot window (a
conservative, metadata-only choice; never tuned against truth). Values used:
`building00` σ=[0.386,0.130,0.732] m; `building02` [0.076,0.084,0.222] m; `playground00`
[0.009,0.009,0.027] m; `street00` [0.061,0.055,0.130] m; `street01` [0.063,0.054,0.159] m;
`street02` [0.075,0.061,0.211] m. The full matrix is in
`artifacts/verification/i2nav_pilot_prepared_metadata.json`.
Limitations: (i) the **cross-time correlation** (v_k and p_{k−1} shared with the previous epoch,
and the consecutive-velocity moving-average correlation) cannot be represented by a static R;
(ii) the backward difference is an interval-average velocity applied at the current epoch, so a
timing error of order 0.5·a·Δt exists relative to instantaneous velocity; (iii) R is constant
when the true reported std varies epoch-to-epoch. These are documented and reported; no
truth-derived R or correlation model is used. Sensitivities: (a) diagonal R (no within-epoch
p–v cross term), (b) velocity-inflated/position-only conventional filter; the learned filter's
9×6 interface is not silently changed (a matched learned position-only variant, if run, is a
labelled intervention, not a primary result). R does not affect the learned filter's gain (the
DNN supplies the gain); it only affects the conventional filter and the learned diagnostic
covariance (which is not a DLKF output).

### 3.4 Frame origin and constant truth alignment (D023)

- NED origin for filter inputs/features: first raw GNSS epoch.
- Reference truth local NED is aligned by **one constant translation** fixed at the first common
  GNSS/truth epoch, using the calibrated lever arm and the truth attitude at that one epoch:
  `offset = p_GNSS,NED(common) − R_true(common) l_b − p_truth,local(common)`. This uses reference
  truth only for scoring/evaluation-frame orientation; it never enters `align_gnss_aided`,
  features, measurements, Q/R or the learned inputs.
- No time-varying reference alignment, no truth-derived origin, no truth in filter inputs.

### 3.5 UrbanNav (secondary)

UrbanNav (<https://github.com/IPNL-POLYU/UrbanNavDataset>, MIT) supplies GNSS RINEX but no
precomputed PV and no RTKLIB-equivalent PV processor is available in this environment. Obtaining
a documented PV solution is out of scope for this pilot; UrbanNav is therefore **not used** and
this is recorded as a limitation. It is not pooled with i2Nav/ADIS data.

### 3.6 i2Nav preparation for the filters

- 200 Hz incremental ADIS16465 data are decimated to 50 Hz by summing four consecutive increments
  and dividing by the group interval (20 ms), matching the 50 Hz primary model (`M=50` = 1 s
  window). Sample times are the last original sample of each group; sample 0 is an instantaneous
  rate estimate using the median 200 Hz interval and only feeds the first CNN row. Leftover
  samples (0–3) are dropped. The 50 Hz timestamps are used for the GNSS→IMU mapping (nearest
  epoch; mapping errors recorded); propagation uses the median 50 Hz interval as the driver's
  scalar `dt_imu`.
- Truth PVA is interpolated to the 50 Hz IMU epochs (linear position/velocity, Slerp attitude)
  for scoring only; truth is never a filter input.
- Lever arm `[0, -0.07, -0.365] m` is passed to both filters through
  `FilterConfig.lever_arm_body`; the frozen simulation configs use zero lever arm.
- Pilot start: first causal GNSS epoch with horizontal speed > 1 m/s. Pilot window length 300 s;
  scoring after a 60 s burn-in, i.e. `[t_start+60, t_start+300)` intersected with truth coverage.
- Frozen Q/P0 from the final conventional/learned configs are kept; only R and lever arm are
  overridden for the real pilot, in memory, with the override values recorded.

## 4. Simulation experiment (primary claim)

### 4.1 Frozen simulator and configuration

- Simulator: `dlkf.nav.simulate`, config `configs/sim_mixed.yaml` (300 s mixed 3-D trajectory,
  ADIS16465 primary profile, 50 Hz IMU, 1 Hz GNSS, outage `[120,180)` s, GNSS pos_std 0.5 m,
  vel_std 0.05 m/s per axis, white GNSS noise, outlier probability 0, zero lever arm).
- Conventional baseline (**D032 frozen 2026-12-20T15:36:14Z**): `configs/nav_conventional.yaml`,
  SHA-256 `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`. The pre-registered
  dev-seed-only regrid retained the incumbent `q_incumbent_a1e4_g30`; R×2/R×0.5 were
  NIS-ineligible and P0×4 failed pre-registered validation. Evidence:
  `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`. Verification does
  not modify this config; gating disabled for both filters. Do not change this hash.
- Learned shell config: `configs/nav_learned.yaml` (9-state shell, Q/R/P0 diagnostics).
- Learned checkpoint(s): the AI **pilot-scale** checkpoint being produced under
  `artifacts/checkpoints/ai/pilot_31d/` (primary 31-D; `best.pt`/`last.pt` from the Gate A run;
  the 30-D ablation is prepared at `configs/ai_pilot_30d.yaml` but **not run** as of this draft;
  Gate A not yet certified). The exact selected checkpoint path/SHA-256 and AI config hash must
  be recorded here and in the run artifacts after Gate A/freeze and before any fully-aided/outage
  run. The model is labelled **pilot-scale** — it is not the paper's 8 h/500-epoch model and
  cannot support a paper-scale performance claim. Loaded through `dlkf.nn.load_policy` in eval
  mode, CPU float64; no retraining, tuning or normalization fitted on verification data. The
  critic audits whether the achieved training is sufficient for any performance conclusion.
  Training/verification distribution mismatch is documented in §4.10 (D035).
- Data-only initialization: `align_gnss_aided` once per trial; both filters receive the same
  state and 15×15 P (learned uses its leading 9×9 block). No reference PVA in init.
- All seeds, config hashes, checkpoint hashes and code state are recorded per run.

### 4.2 D029 final generator distribution (certified 2026-12-20)

Primary ADIS16465 profile, per trial seed, independent per body axis:
- white noise derived from the datasheet ARW/VRW at 50 Hz (gyro ARW 0.15 °/√h; accel noise
  density 23 µg/√Hz);
- stationary first-order Gauss–Markov bias with stationary 1σ equal to the datasheet in-run bias
  instability (gyro 2 °/h, accel 3.6 µg) and τ_c = 100 s (engineering assumption);
- on/off body-axis step bias: amplitude uniform in ±0.02 m/s² (accel) / ±0.0002 rad/s (gyro),
  on duration U[20,90] s, off U[30,150] s, initial-on probability 0.25;
- fixed turn-on bias 0;
- **D029 per-trial constant turn-on bias stress draw**: independent uniform per axis on
  ±0.02 m/s² (accel) and ±0.0002 rad/s (gyro), added in addition to GM and on/off bias; a
  stress assumption, **not** a datasheet claim. Realized bias = fixed turn-on + D029 random
  constant + GM + on/off step, plus white noise.
- Both filters see the same per-seed draw. Seed streams: geometry from
  `SeedSequence([geometry_seed, 1])`; trial noise/D029 from `SeedSequence([trial_seed, 2]).spawn(11)`
  in the order `accel_white, accel_gm, accel_step, gyro_white, gyro_gm, gyro_step, gnss_white,
  gnss_correlated, gnss_outlier, accel_turn_on, gyro_turn_on`. Same trial seed + different
  geometry gives identical noise/bias realizations (including the D029 draw); geometry controls
  only the trajectory. The D029 draw is deterministic from the trial seed, independent of the
  geometry seed, and recorded in dataset metadata.
- The 50-trial MC must run on this final generator only. AI training/validation must have used
  the same distribution (audited at Gate A/C).

### 4.3 Seeds, pairings and geometry

- 50 trials indexed `i = 0..49`:
  - trial seed = `20000 + i` (50 unique seeds 20 000–20 049);
  - geometry seed = `10000 + (i // 10)` (10 trials per geometry; geometries 10 000–10 004).
- All 50 seeds are frozen verification seeds and are excluded from training, validation, Q/R
  tuning, model selection and normalization. Training seeds are `< 10 000`; validation seeds are
  9000–9999; none overlap the verification ranges.
- For each trial the simulator is called once; the resulting IMU, GNSS, truth, initial state and
  outage are used identically by both filters. The learned hidden state starts at zero.
- Fully-aided simulation check uses the **same 50 (geometry, trial) pairs** with the outage
  removed (GNSS valid at all epochs); this does not consume new seeds.

### 4.4 Metrics (pre-registered)

For IMU epoch t (50 Hz), reference truth at that epoch, and filter estimate:
- position error `e_p(t) = p_true(t) − p_hat(t)` (NED, m);
- velocity error `e_v(t) = v_true(t) − v_hat(t)` (NED, m/s);
- attitude error `e_ψ(t) = Log(R_true(t) R_hat(t)ᵀ)` (NED rotation vector, rad; the filter's
  error-state convention `x = true − estimate`).
Outage window `O = [120, 180)` s (IMU epochs with 120 ≤ t < 180).

Primary endpoint (per trial):
```
2D_RMS = sqrt( mean_{t in O} ( e_p,N(t)^2 + e_p,E(t)^2 ) )
```
Secondary endpoints (per trial):
- 3D position RMS: `sqrt(mean_{O}(e_N²+e_E²+e_D²))`;
- final error at outage end: 2D norm at the last IMU epoch `t < 180` (before the first
  post-outage GNSS update);
- peak 2D error: `max_{t in O} ||e_p,2D(t)||`;
- velocity RMS: `sqrt(mean_{O}(e_v,N²+e_v,E²+e_v,D²))` (m/s);
- geodesic attitude RMS: `sqrt(mean_{O}(||e_ψ(t)||²))` (rad; report also degrees);
- reacquisition time (Section 4.5);
- pre-outage aided 2D RMS: `sqrt(mean_{t in [60,120)} (e_N²+e_E²))` (used in reacquisition).
Win = lower primary endpoint on the paired trial (ties are not wins; ties reported).

### 4.5 Reacquisition definition (D017)

Threshold `h = max(1.0 m, 2 × pre-outage aided 2D RMS)` computed per filter on the same trial.
Let the post-outage GNSS epochs be t = 180, 181, …, 300 s. `k*` is the smallest k ≥ 0 such that
the 2D position error at the post-update filter state at GNSS epochs 180+k … 180+k+4 (five
consecutive epochs) is ≤ h. Reacquisition time = k* s; if no such k exists with k* ≤ 60 s,
reacquisition is right-censored at 60 s. Also report the confirmation time (k*+4 s) as a
secondary descriptive quantity. Both filters are scored identically. Censored counts are
reported.

### 4.6 Fully-aided simulation gate (before any outage interpretation)

Run both filters on all 50 pairs with no outage; score `t in [60,300)` s. Gate criteria:
- **Tracking/error floor** (aggregate over all runs and scored IMU epochs):
  - 2D position RMS ≤ **1.0 m**;
  - 3D position RMS ≤ **1.5 m**;
  - 3D velocity RMS ≤ **0.20 m/s**;
  - geodesic attitude RMS ≤ **0.03 rad** (1.72°).
- **No divergence:** every run finite; per-run max 2D position error ≤ **5.0 m** after burn-in;
  conventional covariance remains positive definite; learned internal diagnostic covariance
  (logged for debugging only, not a DLKF output) finite.
- **No secular drift**:
  - Split the scored window into `[60,180)` and `[180,300)`: aggregate 2D RMS in the second
    half ≤ **1.5 ×** the first-half aggregate 2D RMS **+ 0.1 m**.
  - Per run, fit OLS slopes of `e_p,N` and `e_p,E` on time over `[60,300)`; aggregate mean
    slope across runs must satisfy |mean slope| ≤ **0.002 m/s** per axis and the 95 % paired
    bootstrap CI of the mean slope must contain 0 (bootstrap over runs, 10 000 resamples,
    seed 20261220).
- **Per-run sanity:** per-run 2D position RMS ≤ **2.0 m** for every run. Report the per-run
  distribution, not only the aggregate.
- The conventional MBKF must additionally satisfy the NIS/NEES consistency criteria in
  Section 4.9; the learned filter has **no covariance/NIS/NEES consistency claim** (D026).
- If the learned filter fails this gate, the failure is reported and the outage result is not
  interpreted as evidence for or against the learned filter (a diagnostic run may still be
  reported but must be labelled not gate-qualified).

### 4.7 50-trial outage experiment

- Same 50 (geometry, trial) pairs with outage `[120,180)`; both filters on identical data,
  initialization, outage and update schedule.
- Both filters use the same `gnss_valid` mask (NaN rows in the outage are never used). No
  learned policy call and no gain/correction update during the outage; the last correction and
  hidden state are held (verified by instrumentation; zero policy calls with timestamps in
  `[120,180)` across all 50 runs).
- Record per trial: primary/secondary metrics, reacquisition (and censored flag), used-update
  counts, policy-call counts, NIS/NIS-tail flags (conventional), NEES (conventional simulation),
  all artefact paths/hashes.

### 4.8 Paired analysis and confidence intervals

- Per-trial paired difference `d_i = primary_learned,i − primary_conventional,i` (negative
  favors learned). Report mean, median, per-geometry means, win rate, and 95 % CIs.
- **Paired bootstrap over trials:** resample the 50 trial indices with replacement 10 000 times,
  recompute the mean difference (and win rate); 2.5th/97.5th percentiles; NumPy PCG64 with
  fixed seed **20261220**. Trials are paired by seed/geometry.
- **Trajectory-clustered sensitivity:** resample the five geometry clusters with replacement
  10 000 times; each selected cluster contributes its 10 trial pairs; recompute mean difference
  and win rate; 2.5th/97.5th percentiles; fixed seed **20261221**.
- Report the count of censored reacquisition runs and any failed runs. A failed run is one with
  non-finite filter state, energy divergence (2D error > 10^6 m), or conventional covariance
  non-positive-definite. Failed runs are reported, not silently dropped; the paired analysis
  states whether it is complete-case.

### 4.9 Conventional-MBKF NIS/NEES consistency (conventional only; D026)

For the conventional 15-state MBKF:
- **NIS** (6-D) at each used GNSS update after burn-in: mean NIS in **[4.5, 7.5]**; fraction
  above χ²₆(0.999)=22.458 ≤ **0.5 %** (expected 0.1 %); report χ²₆(0.95)=12.592 exceedance rate.
- **NEES** (15-D, full state error plus covariance) at IMU epochs after burn-in: mean NEES in
  **[11.25, 18.75]**; fraction above χ²₁₅(0.999)=37.697 ≤ **0.5 %**; report median and the
  fraction within the χ²₁₅ 95 % interval [7.261, 24.996].
- Normalized quantities are reported separately for fully-aided (simulation), outage-era
  (outage plus post-outage to 300 s), and the 50-trial aggregate. During the outage there are no
  NIS values (no updates); NEES is available throughout via the covariance propagation.
- Criteria are evaluated on the aggregate across the 50 runs and reported per run. No
  covariance, NIS or NEES consistency statement is made for the learned filter; its internal
  diagnostic covariance is not a DLKF output and is kept separate from all plots/claims.

### 4.10 Training/verification distribution mismatch (D035)

The AI pilot was trained only on 60 s windows starting at t=0 (`configs/ai_pilot_31d.yaml`:
100 windows × 60 s = 1.67 h simulated, 80 epochs, batch 50, CPU float64). Training windows use
their own geometry/trial seeds (<9000) and the production data-only `align_gnss_aided` at the
first valid GNSS epoch (t=0; GNSS PV at t=0 and instantaneous IMU sample 0), P0 from the learned
config, zero initial biases and zero hidden state. **Reference PVA was never substituted.**
Warm-up epochs 1–20 use 20 s windows, the length ramps to 60 s by epoch 40, and outages are
enabled only from epoch 40 (one U[10,30] s outage with 10 s start / 5 s end margins per window;
update stride draws {2,3,4,5} s). Validation uses 120 s t=0 windows (seeds 9601–9606 / 9701–9706)
with fixed outage [60,90) s and stride 1 s. The 50-run verification (this protocol) uses 300 s
trajectories from t=0, the same data-only `align_gnss_aided` at t=0, the same ADIS16465/D029
generator, GNSS noise model and outage application (mask + NaN), zero initial hidden, outage
[120,180) s and stride 1 s; the fully-aided check uses the same 300 s trajectories with no outage.

| Aspect | AI pilot training | Validation | 50-run verification |
|---|---|---|---|
| Window length | 60 s (warm-up 20 s, ramp by epoch 40) | 120 s | 300 s |
| Start | t=0 only (`start_mode: zero`, start0_fraction 1.0) | t=0 | t=0 |
| Initialization | data-only `align_gnss_aided` at t=0; learned P0; zero hidden | same | same |
| Outage | U[10,30] s, enabled only from epoch 40 | fixed [60,90) s | fixed [120,180) s (or none) |
| Update stride | draws {2,3,4,5} s | 1 s | 1 s |
| Scale | 100 × 60 s = 1.67 h, 80 epochs, batch 50, CPU float64 | 6 seeds | 5 geometries × 10 trial seeds |
| Reference use | none in inputs/init; loss only | scoring/loss | scoring only |
| Hidden state | zero initial | zero initial | zero initial, carried 300 s |

**Out-of-distribution risks (D035).** (i) The 300 s horizon is 5× the 60 s training windows
(2.5× validation); the feature/state distribution at t > 60 s is not represented. (ii) The 60 s
outage is 2–6× the training outages (10–30 s), and the held IMU correction must bridge 60 s of
no GNSS. (iii) The mixed template's late figure-eight / altitude / manoeuvre segments (from
~177 s) are absent from every training and validation window. (iv) Training uses update strides
{2,3,4,5} s and outages only from epoch 40; verification uses 1 Hz updates and a later, longer
outage. (v) The hidden state must extrapolate over 300 s. (vi) The D029 per-trial constant bias
draw has the same marginal distribution in training and verification, but the policy must infer
the current draw from feature/hidden history. Initialization at t=0, generator profile, GNSS
noise and outage application match; the length, outage, late-manoeuvre and update-stride
conditions do not.

**Data-only alignment throughout (D005/D035).** Every training/validation window and both smoke
and pilot runs used `align_gnss_aided`; `align_oracle_truth` was never called by training,
validation, normalization or inference. Mid-trajectory (random/mixed-start) windows were built
and diagnosed but dropped: at a start inside the figure-eight turn the 1 s accelerometer-levelling
roll was 0.29 rad vs the true 0.077 rad and the resulting feature standard deviations inflated
to ~166 m / ~314 m (vs ~3 m for t=0-start windows); reference truth was not substituted to make
them work. Details: `docs/ai_api.md` §9.

**Limits on interpreting the learned-filter outage comparison.** Because of these mismatches, the
50-pair comparison can at most test whether this pilot-scale model's learned IMU correction/gain
adaptation is useful on out-of-distribution trials. It cannot support the paper's 0.63 m / 1.43 m
or other paper-scale claims, and a negative result may reflect training scale or distribution
mismatch rather than the method. The fully-aided gate must pass before outage interpretation
(§4.6); the critic audits training sufficiency; Gate M mechanism analysis is required for any
claimed explanation. No retuning on verification seeds. The simulation remains the primary claim,
but it is **pilot-scale**.

## 5. Real-data pilot (secondary, limited)

### 5.1 Sequence qualification (metadata only)

A sequence enters the **qualified fully-aided pilot set** if, in its 300 s pilot window
(Section 3.6), the p95 of the reported horizontal std norm ≤ **0.15 m** and the p95 of the
reported vertical std ≤ **0.25 m**. From the audit: `building02`, `playground00`, `street00`,
`street01`, `street02` qualify; `building00` does not (0.407 m / 0.732 m p95). `building00` is
reported separately as an **independent-truth / degraded-GNSS stress pilot** and is not part of
the pass/fail fully-aided gate. This rule uses only GNSS quality metadata, not truth.

**Primary independence caveat (lead clarification, 2026-12-20).** The five qualified sequences
have GNSS/INS reference truth generated from the **same OEM7 receiver** as the test GNSS `.pos`
stream. They are therefore an **integration/pilot check with a correlated-reference caveat**, not
independent fully-aided/no-drift evidence. The primary independent fully-aided/no-drift evidence
remains the simulation (§4.6).

**building00 stress sequence (descriptive only; not gated).** `building00` has independent
MM/INS (LiDAR map-matching) truth, but its GNSS is degraded: the OEM7 stream covers 1,243 s at
1 Hz (1,244 epochs, no gaps in span), but 34.9 % of epochs are outside 5 robust σ of the
reference and there are several long degradation intervals (e.g., ~9456–9548, 9582–9670,
10136–10169 s); its first-300 s window has p95 horizontal std norm 0.407 m and vertical 0.732 m
and still contains isolated gross outliers. What this allows: a **descriptive** comparison of both
filters against independent truth under documented degraded-GNSS conditions, including outlier
episodes, and a data-sufficiency/stress discussion. What it does not allow: a clean fully-aided
error-floor/tracking pass/fail result, a GNSS-quality-consistent independent confidence check, or
a clean 60 s outage analysis. It is reported descriptively only and is **not** used for the
pass/fail fully-aided gate.

**Exact usable window counts (after moving-start/GNSS/truth overlap).**

| Sequence | Truth | Set | Pilot start SOW [s] | Pilot window [s] | GNSS epochs pilot (used/total) | Scored window [s] | Scored GNSS | Scored 50 Hz IMU | Truth covers scored | Full common overlap [s] |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| building00 | MM/INS | stress (not gated) | 9065.0 | 300 | 300/300 | 240 | 240 | 12003 | yes | 1201.0 |
| building02 | GNSS/INS | qualified | 181364.0 | 300 | 300/300 | 240 | 240 | 12003 | yes | 1871.0 |
| playground00 | GNSS/INS | qualified | 198899.0 | 300 | 300/300 | 240 | 240 | 12000 | yes | 1325.0 |
| street00 | GNSS/INS | qualified | 96825.0 | 300 | 300/300 | 240 | 240 | 12002 | yes | 1373.0 |
| street01 | GNSS/INS | qualified | 109747.0 | 300 | 300/300 | 240 | 240 | 12003 | yes | 1247.0 |
| street02 | GNSS/INS | qualified | 111914.0 | 300 | 300/300 | 240 | 240 | 12002 | yes | 1380.0 |

Total pilot: 6 × 300 s = **1,800 s (30 min)**, of which 1,440 s is scored after the 60 s burn-in;
qualified subset: 5 × 300 s = **1,500 s (25 min)**, 1,200 s scored; stress `building00`: 300 s,
240 s scored. Full common IMU∩GNSS∩truth overlap is 8,397 s (2.33 h); the pilot therefore uses a
limited 1,800 s (30 min) and is **not** extrapolated to the paper's 2 h/9 h real experiments. A
longer full-overlap run may be descriptive only and is not part of the gate.

### 5.2 Filters and stream

- Primary comparison: 6-D PV stream (Section 3.3) for both filters; R from Section 3.3; frozen
  Q/P0; data-only init; same stream/init/outage.
- The learned model is applied zero-shot (simulation-trained, no real-data training, no
  real-derived normalization). Sensor mismatch and domain shift are reported.
- Lever arm from the official calibration; 50 Hz decimated IMU; 1 Hz GNSS.
- Pilot window: 300 s from the first causal moving GNSS epoch (Section 3.6); score after 60 s
  burn-in. A longer full-overlap run may be reported as a supplementary descriptive analysis but
  is not part of the gate.

### 5.3 Real fully-aided checks and thresholds

For each qualified sequence (per sequence; aggregate also reported) over the scoring window:
- 2D position RMS ≤ **1.0 m**; 3D position RMS ≤ **1.5 m**; 3D velocity RMS ≤ **0.25 m/s**;
  geodesic attitude RMS ≤ **0.04 rad** (2.3°);
- no divergence: all finite; max 2D error ≤ **10 m**;
- no secular drift: second-half 2D RMS ≤ **1.5 ×** first-half 2D RMS **+ 0.2 m**; per-run OLS
  slope of e_N and e_E over [t_start+60, t_start+300) satisfies |slope| ≤ **0.01 m/s** per axis.
- Conventional MBKF NIS/NEES (conventional only): with the constant R, report NIS 6-D mean and
  tail exceedance; NEES on the 9-D PVA marginal covariance (true biases are not available on
  real data) with mean in **[6.75, 11.25]** and fraction above χ²₉(0.999)=27.877 ≤ **0.5 %**.
  The constant-R/unmodelled-correlation limitation means a failure here is reported as a
  limitation of the real-pilot measurement model, not used to retune R. Full 15-D NEES is not
  claimed for real data (bias truth unavailable).
- The learned filter has no covariance/NIS/NEES claim.
- If the learned filter fails the simulation fully-aided gate, no outage result is interpreted.
  If it passes simulation but fails the qualified real fully-aided gate, the simulation 50-run
  primary claim may stand (subject to orchestrator/critic review), but **no real-data outage
  claim** is made; the pilot is reported as limited. Any real outage/held-out analysis is run
  only after the qualified real fully-aided gate passes.

### 5.4 Real outage/held-out-interval analysis (only if the real fully-aided gate passes)

If feasible, use the same 300 s real pilot windows with a documented, pre-specified artificial
60 s GNSS outage at [t_start+120, t_start+180) s (or a natural GNSS-degraded interval documented
before running), same metrics as Section 4.4 and same reacquisition definition, plus the
pre-registered sensitivities (diagonal R, velocity-inflated/position-only conventional). No
real outage result is used for the primary claim; it is a pilot sensitivity only. If not
feasible or if the fully-aided gate fails, record that and stop.

### 5.5 Real-pilot limitations (stated in the report)

- Official i2Nav portal inaccessible; six of ten sequences (2.6 h truth, 2.33 h common overlap)
  from an independent mirror; full 3.95 h / 10-sequence set not obtained.
- Five qualified sequences have GNSS/INS truth from the same OEM7 receiver as the test GNSS
  (not independent); the only MM/INS independent-truth sequence has degraded GNSS and is a
  stress pilot only.
- Position-only OEM7 GNSS with backward-difference velocity; no F9P data in the mirror; original
  i2Nav GNSS raw observations (pseudorange/carrier) are not provided by upstream policy.
- Constant R from p95 metadata; residual cross-time correlation and velocity timing bias not
  modeled; silent GNSS degradation episodes exist even when reported std is small; no adaptive
  gating in the primary (gate disabled for both filters).
- Sensor/sample-rate mismatch: paper real sensor BNO055; public pilot ADIS16465 (200→50 Hz).
  Zero-shot OOD performance is expected to differ from simulation.
- **Limited 300 s windows with 60 s burn-in.** Six pilots × 300 s = 1,800 s (30 min); scored
  after burn-in = 1,440 s; qualified five = 1,500 s (scored 1,200 s); stress `building00` = 300 s.
  This is a limited pilot and must not be extrapolated to the paper's 2 h / 9 h real claims.
  Full common overlap is 8,397 s (2.33 h) of the 9,377 s (2.6 h) truth acquisition.
- **Correlated reference caveat:** the five qualified sequences use the same OEM7 receiver for
  test GNSS and GNSS/INS reference truth; they are an integration/pilot check and not independent
  fully-aided/no-drift evidence. The simulation is the primary independent evidence.
- **D035 training/verification mismatch:** the zero-shot learned model was trained on 60 s t=0
  simulation windows with 10–30 s outages; the 300 s real windows (60 s burn-in) and any outage
  analysis are out-of-distribution in horizon, manoeuvres, outage length and update stride. Real
  learned results are pilot-scale and cannot support paper-scale claims.
- No paper-scale real training; UrbanNav not processed (no RTKLIB-equivalent PV).
- The paper's 42 h / 8 h / 9 h datasets and code are unavailable; simulation remains primary.

## 6. Sensitivities (pre-registered, secondary)

- **S1 diagonal R** (real pilot): conventional filter with R_pv = 0, same per-axis variances;
  report primary/secondary fully-aided metrics. The learned filter's trajectory is unchanged by
  R (its gain is learned); its diagnostic covariance only, not claimed.
- **S2 position-only/velocity-inflated** (real pilot): conventional filter with velocity R
  inflated so the velocity measurement is effectively ignored (position-only). For the learned
  filter, no silent interface change; if a labelled wrapper intervention is run, it must be
  reported as an intervention on the learned gain/inputs, not a primary result.
- **S3 raw vs quality-screened real GNSS**: raw GNSS is primary; a causal, reference-free
  measurement-only screen (e.g., reported-std and/or current/previous-position jump rule,
  pre-registered before running) may be reported as a separate sensitivity. It is never used
  to tune the primary thresholds or to select sequences by truth.
- **S4 30-D ablation** (if the AI delivers it): same fully-aided and 50-trial outage metrics,
  reported separately; the primary 50-run model is the 31-D checkpoint.
- Additional sensitivities (e.g., 100 Hz, lever-arm off, gate enabled) are descriptive only and
  are not primary endpoints.

## 7. Monte Carlo plot specification (required; D027)

**Reference citation.** Sensor Fusion with Extended Kalman Filters, Lesson 4 "Monte Carlo
Validation (the Grey / Red / Blue Plots)", https://lbyrepo.github.io/SensorFusionDemo/#lesson-4,
source https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md
(MIT). Recorded in `docs/references.md`; accessed 2026-12-20.

Plot language (required for the 50-trial simulation; the same style is used for real pilot
fully-aided plots where meaningful):
- **Light grey** = every individual run's error trace (50 traces).
- **Blue** = empirical 1σ across the 50 runs, computed at each time as the sample standard
  deviation (ddof=1) of the 50 error traces.
- **Red** = filter-claimed 1σ (`sqrt(diag(P))`), averaged over the 50 runs, **only for the
  conventional MBKF**. The conventional filter's red line is labelled
  "MBKF claimed 1σ (sqrt diag P; mean over runs)".
- **Learned/DLKF filter:** show **grey + blue only** and add the explicit annotation
  "No covariance P: DLKF outputs only a learned 9×6 gain and 6-D IMU corrections; no claimed
  1σ, NEES or consistency claim is made." Never draw a red claimed bound for the learned filter.
  If the MBKF's claimed bound is overlaid for comparison, it must be labelled as the conventional
  baseline's claim, not the DLKF's; the primary learned-filter figures will not overlay it.
- Produce error-vs-time component figures for position (N/E/D), velocity (N/E/D), and attitude
  (`δψ_N`, `δψ_E`, `δψ_D` rotation-vector error, the same coordinates as the covariance P).
  Annotation/legends include the 60 s outage window `[120,180)` shaded, GNSS return at 180 s,
  and reacquisition (median plus a per-run rug/censored count). Use linear axes; y-limits are
  based on visual readability with a stated robust limit; extremes are not silently removed from
  the underlying data (boxplots and per-trial CSVs retain the full distribution).
- Pair with outage-window/final-time boxplots or paired-difference plots and the win-rate/CI
  analysis. Also produce NIS and NEES consistency figures (histograms/time series with
  chi-square reference curves/bounds) **for the conventional MBKF only**; no NIS/NEES/consistency
  figure or claim for the learned filter.
- Figure data and per-trial results are saved under `artifacts/verification/`; every figure in
  the report names its generating command, seeds, configs and artefact.

## 8. Seed and artifact traceability

Every reported number must be traceable to:
- exact command line, git commit/code state, config SHA-256s, checkpoint SHA-256, Python/torch/
  NumPy versions, CPU/device;
- trial seed, geometry seed, dataset hash/seed metadata, initialization diagnostics, outage mask;
- per-trial metrics CSV/JSON and figure data NPZ; plots (PNG + generating script);
- a run log under `artifacts/logs/` or `artifacts/verification/`.

Artifacts layout (planned): `artifacts/verification/mc/` (per-trial metrics, error traces,
claimed σ, NIS/NEES, plots), `artifacts/verification/real_pilot/` (per-sequence metrics, plots),
`artifacts/verification/data_audit/` (audit figures), and `verification/reports/`.

## 9. Order of execution and gates

**Gate V waits for:** (i) Gate A certification (not yet certified as of this draft; the Gate A
report and checkpoint must be reviewed by the orchestrator), (ii) critic creation and Gate C
acceptance with no unresolved critical findings, (iii) the frozen AI **pilot-scale** checkpoint
and documented AI API (`docs/ai_api.md` exists; the selected checkpoint hash is recorded after
Gate A), and (iv) the frozen **D032** conventional baseline (now frozen; hash in §4.1). No final
DNN comparison or Gate V claim is made before these. Pilot-window selection (first moving GNSS
epoch, 300 s window, 60 s burn-in) and all pre-registered thresholds in Section 10 are frozen
before results; any change after results requires a dated change-log entry and orchestrator
approval.

1. Data-only pre-work (this phase): downloads, manifest/checksums, audit, causal streaming,
   prep scripts/tests, protocol draft. No final DNN outage comparisons.
2. Gate C: critic acceptance of the implementation; no unresolved critical findings.
3. Freeze final configs/checkpoints and record hashes; verify seed policy and checkpoint parity
   (CPU float64).
4. Run simulation fully-aided gate (50 pairs, no outage) for both filters; conventional NIS/NEES;
   learned tracking/no-divergence/no-drift. Report pass/fail.
5. Run qualified real fully-aided pilot for both filters; conventional NIS/NEES; learned
   tracking/no-divergence/no-drift. Report pass/fail.
6. Only if the learned fully-aided gate(s) pass for the affected domain: run the 50-trial outage
   experiment (simulation) and, only if the qualified real gate passes, any real outage/held-out
   sensitivity. If a gate fails, report the failure and do not present outage results as
   evidence of learned-filter benefit.
7. Complete metrics, plots, per-trial data, NIS/NEES (conventional), report; submit to
   orchestrator and critic. Gate V claims require no unresolved critical findings.

## 10. Thresholds summary (fixed before results)

| Check | Domain | Threshold |
|---|---|---|
| 2D position RMS (aggregate) | simulation fully-aided, 60–300 s | ≤ 1.0 m |
| 3D position RMS (aggregate) | simulation fully-aided | ≤ 1.5 m |
| 3D velocity RMS (aggregate) | simulation fully-aided | ≤ 0.20 m/s |
| geodesic attitude RMS (aggregate) | simulation fully-aided | ≤ 0.03 rad |
| per-run 2D RMS | simulation fully-aided | ≤ 2.0 m every run |
| max 2D error after burn-in | simulation fully-aided | ≤ 5.0 m every run |
| half-split drift | simulation fully-aided | 2nd-half RMS ≤ 1.5×1st-half + 0.1 m |
| mean OLS N/E slope | simulation fully-aided | abs ≤ 0.002 m/s; 95% CI contains 0 |
| 2D position RMS | real qualified pilot, per sequence | ≤ 1.0 m |
| 3D position RMS | real qualified pilot, per sequence | ≤ 1.5 m |
| 3D velocity RMS | real qualified pilot, per sequence | ≤ 0.25 m/s |
| geodesic attitude RMS | real qualified pilot, per sequence | ≤ 0.04 rad |
| max 2D error after burn-in | real qualified pilot | ≤ 10 m |
| half-split drift | real qualified pilot | 2nd-half RMS ≤ 1.5×1st-half + 0.2 m |
| per-axis OLS slope | real qualified pilot | abs ≤ 0.01 m/s |
| NIS mean (6-D) | conventional MBKF only, aggregate | 4.5–7.5 |
| NIS > χ²₆(0.999)=22.458 | conventional MBKF only | ≤ 0.5 % |
| NEES mean (15-D sim / 9-D PVA real) | conventional MBKF only, aggregate | 11.25–18.75 / 6.75–11.25 |
| NEES > χ²(0.999) | conventional MBKF only | ≤ 0.5 % |

The learned filter is **not** subject to any covariance/NIS/NEES consistency threshold; its
fully-aided gate is tracking/no-divergence/no-drift only.

## 11. Open items to freeze before final runs

- [x] D032 conventional baseline frozen: `configs/nav_conventional.yaml` SHA-256
      `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; evidence
      `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`.
- [ ] Gate A certification and Gate C acceptance; record the Gate A report and checkpoint hash.
- [ ] Pilot-scale primary 31-D learned checkpoint path/SHA-256 (planned
      `artifacts/checkpoints/ai/pilot_31d/best.pt`); optional 30-D ablation (prepared, not run);
      AI config hash; eval-mode parity and CPU float64 check; critic training-sufficiency audit.
- [ ] Confirm the pilot-scale claim separation ("implementation verified" vs "paper's
      learned-gain claim tested") and the D035 distribution-mismatch statement in the final
      report.
- [ ] Real-data `FilterConfig` override values (R, lever arm) and final pilot windows recorded
      in the artifact; freeze the exact command lines.
- [ ] Decide whether the real pilot's optional outage/held-out analysis is run after the
      fully-aided gates.
- [ ] Confirm with orchestrator/critic the qualification rule and the interpretation of the
      real-pilot NIS/NEES limitation, including the correlated-reference caveat and building00
      descriptive-only status.
- [ ] Exact usable window counts are recorded in
      `artifacts/verification/i2nav_pilot_prepared_metadata.json`; freeze them with the final
      run artifacts.

## 12. Change log

| Date | Version | Change | Reason |
|---|---|---|---|
| 2026-12-20 | v0.1 | Initial data-only draft; D029 section marked pending | Gate N addendum in progress |
| 2026-12-20 | v0.2 | D029 certified: final generator distribution and seed streams recorded; D030 six-sequence mirror subset and D031 R (full within-epoch p–v cross-covariance) recorded; moved to first moving-GNSS pilot start; added qualification thresholds, real-pilot thresholds, plotting contract and NIS/NEES criteria | Orchestrator/lead confirmations (D029/D030/D031); critic review pending |
| 2026-12-20 | v0.3 | Lead decisions: use AI **pilot-scale** checkpoint and separate "implementation verified" from "paper's learned-gain claim tested" (critic audits training sufficiency); official calibration obtained (missing-calibration caveat resolved); D032 baseline regrid in progress, dev seeds only, freeze before Gate C | Orchestrator relay of lead decisions |
| 2026-12-20 | v0.4 | Orchestrator data-gate acceptance; explicit primary-independence statement (simulation is the independent fully-aided/no-drift evidence; five qualified real sequences have a correlated-reference caveat); building00 stress sequence descriptive only (not gated); exact usable window counts table (1,800 s pilot / 1,440 s scored / qualified 1,500 s / stress 300 s; no extrapolation to 2 h/9 h); D031 R and sensitivities retained; Gate V preconditions (Gate C, AI pilot-scale checkpoint/API, frozen D032) and frozen-window/threshold rule. **Accepted by orchestrator; SHA-256 ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a; snapshot verification/protocol_history/protocol_v0.4.md** | Orchestrator/lead clarifications (2026-12-20) |
| 2026-12-20 | v0.5 | D032 baseline frozen hash recorded (SHA-256 62ef439f...; incumbent retained); D035 training/verification distribution-mismatch section added (exact training vs verification init/length/outage/stride, OOD risks, interpretation limits, data-only alignment evidence); Gate A not yet certified / Gate C not yet created status; v0.4 hash history retained. No seed/window/threshold changed. | Orchestrator/lead requirements (D032 freeze, D035, gate status) |

**Version hashes.** Accepted v0.4 = `ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a`
(snapshot `verification/protocol_history/protocol_v0.4.md`). The v0.5 hash of this live file is
recorded in `verification/protocol_history/README.md` after the edit. No threshold, seed or window
changed between v0.4 and v0.5.

---

*This protocol is a pre-registration, not a results document. Results will follow only after
Gate A certification, Gate C acceptance and the frozen checkpoints/configs are recorded.*
