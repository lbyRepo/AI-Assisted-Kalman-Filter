# Verification protocol (Gate V) — v0.6 DRAFT FOR CRITIC REVIEW (not accepted; v0.5 remains live; D040 30-D primary; D038 fallback diagnostic-gate amendment; D039 separate inactive)

**Status:** DRAFT v0.6 authorized by the lead/orchestrator for critic review, 2026-12-21
(Asia/Singapore). **Not accepted and not in force.** v0.4 was accepted for the data gate
(SHA-256 `ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a`, snapshot
`verification/protocol_history/protocol_v0.4.md`); v0.5 is the current accepted protocol
(SHA-256 `66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8`, snapshot
`verification/protocol_history/protocol_v0.5.md` and live `verification/protocol.md`). The live
protocol remains v0.5 until critic review/Gate C and lead acceptance of v0.6. If accepted, the
orchestrator/lead record the accepted protocol hash, update the live protocol/version, and the
runner's v0.6 approval guard prevents silently using the diagnostic-gate rule before acceptance.

v0.6 content for critic review: (a) D036 real-pilot split-reporting rule and early zero-policy
smoke record; (b) D037 real-pilot A/B qualification; (c) the **D038 fallback diagnostic-gate
amendment** after D038's pre-registered consistency regrid failed at the tuning stage: D032
remains the final frozen baseline, the original NEES failure/thresholds and D038 evidence are
preserved, Gate V fully-aided admissibility is tracking/no-divergence/no-drift for **both**
filters, and conventional-MBKF NIS/NEES are mandatory conventional-only diagnostics reported
across seeds and window lengths (no covariance/NIS/NEES claim for the learned filter);
(d) D032 final-baseline evidence; (e) the **D039 no-drift equivalence wording as a separate,
INACTIVE §4.12** — v0.6 acceptance does not activate it, and it requires its own critic+lead
approval before the formal 50-pair data; (f) **D040 (lead, pre-verification): the 30-D
checkpoint is frozen as the primary learned verification checkpoint; the 31-D configuration is
reported as an ablation/sensitivity only**, based on the controlled pilot comparison (31-D vs 30-D
statistically indistinguishable; paper specifies 1×30; 30-D simpler by 2,593 parameters; no
verification seeds consulted). **D006's 31-D-primary arrangement is superseded by D040 for
verification; there is NO separate 31-D 50-pair run; both pilot results are preserved.** **No
seed, window, endpoint, R or baseline value was changed.**
The only proposed gate changes for critic review are the D038 fallback admissibility
reclassification and the separate inactive D039 wording.

**Owner:** verification-engineer. **Pre-registration rule:** thresholds, endpoints, seeds and
metric definitions below are fixed before any final DNN outage/full-aided result is seen; any
change after results requires a dated entry in the change log (Section 12) and orchestrator
approval. No tuning of the conventional baseline, the learned model, Q/R or thresholds on
verification seeds or real truth is permitted.
**Phase / gate status:** data-only pre-work accepted. **Gate A evidence has been delivered and
awaits orchestrator certification** (D040: the 30-D checkpoint is frozen as the primary learned
checkpoint; Gate A certification uses 30-D as primary; 31-D is a reported ablation/sensitivity
only, with no separate 50-pair run); **Gate C has not yet been created**. **D032 is the final frozen conventional baseline after D038's failed
pre-registered tuning.** Gate V waits for critic review/Gate C, v0.6 acceptance and the frozen
30-D primary checkpoint. No final DNN comparison or Gate V claim is made in this document. Items
marked **PENDING** must be frozen before the affected run.

This protocol is consistent with `AGENTS.md`, `docs/contracts.md` §7.4, `docs/decisions.md`
(D005, D006, D007, D016, D017, D018, D019, D023, D024, D026, D027, D029, D030, D031, D032, D034, D035, D036, D037, D038, D039, D040, and the lead-confirmed D038 fallback of 2026-12-21) and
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
- Conventional baseline (**D032 frozen 2026-12-20T15:36:14Z; final after D038 failure**):
  `configs/nav_conventional.yaml`, SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`. The pre-registered
  dev-seed-only regrid retained the incumbent `q_incumbent_a1e4_g30`; R×2/R×0.5 were
  NIS-ineligible and P0×4 failed pre-registered validation. Evidence:
  `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`. Verification does
  not modify this config; gating disabled for both filters. Do not change this hash.
  **D032 remains final after D038:** the D038 pre-registered consistency regrid on dev seeds
  (<10,000) failed at the tuning stage (2026-12-21T00:19:50Z); no candidate met both the NEES15
  mean 11.25–18.75 and tail ≤0.005 bands, so tuning stopped before validation and configs are
  unchanged. D038 pre-registration `artifacts/logs/nav_d038_prereg.json` SHA-256
  `0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9` (candidate grid SHA-256
  `c288bb626889e6d7c1836158e380f3956d26ab7d422fd1a75d749a991847a222`); tuning evidence
  `artifacts/logs/nav_d038_tuning.json` SHA-256
  `3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334`. Original D032 NEES
  evidence is preserved in §4.11.
- Learned shell config: `configs/nav_learned.yaml` (9-state shell, Q/R/P0 diagnostics).
- Learned checkpoint(s) (**D040**: 30-D primary, 31-D reported ablation/sensitivity):
  - **Frozen primary 30-D checkpoint (D040; Gate A certification pending):**
    `artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
    `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`; config
    `configs/ai_pilot_30d.yaml` (AI-recorded config hash
    `c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04`); CNN bypassed
    (input_mode 30; 2,152,252 parameters); trained 100 × 60 s windows, 80 epochs, batch 50,
    CPU float64; best epoch 69, best validation loss 0.828773; Gate A evidence delivered,
    awaiting certification. The checkpoint is frozen as the primary learned checkpoint per
    D040; final run metadata records this SHA-256 and refuses a final 50-pair run with any other
    checkpoint.
  - **31-D ablation/sensitivity only:** `artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
    `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`; config
    `configs/ai_pilot_31d.yaml` (AI-recorded config hash
    `7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f`); CNN scalar + 30
    features (input_mode 31; 2,154,845 parameters; +2,593); same training protocol/seeds; best
    epoch 79, best validation loss 0.828322. Reported only as an ablation/sensitivity, not the
    primary verification model; **no separate 31-D 50-pair run (D040)**. Both pilot results are
    preserved; D006's 31-D primary arrangement is superseded by D040 for verification.
  - **D040 rationale/evidence (lead, pre-verification; no verification seeds consulted):** the
    controlled pilot comparison (`artifacts/logs/ai/pilot_comparison.{md,json}`) found 31-D vs
    30-D statistically indistinguishable on primary/paired validation metrics (all primary 95 %
    paired CIs include 0; 31-D best loss 0.05 % lower, wins 3/6; 300 s aided 2D difference
    ≈ −1 mm; 300 s outage difference −0.846 m, CI includes 0); the 31-D extension adds 2,593
    parameters and the paper specifies a 1×30 LSTM input. The 30-D configuration is the frozen
    primary verification checkpoint (30-D primary; 31-D ablation/sensitivity only, no separate
    50-pair run). The primary checkpoint path/SHA-256 and config hash are recorded here and in
    run artifacts before any fully-aided/outage run. The model is labelled **pilot-scale** — it is not the paper's
    8 h/500-epoch model and cannot support a paper-scale performance claim. Loaded through
    `dlkf.nn.load_policy` in eval mode, CPU float64; no retraining, tuning or normalization
    fitted on verification data. The critic audits whether the achieved training is sufficient
    for any performance conclusion. Training/verification distribution mismatch is documented in
    §4.10 (D035).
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

### 4.6 Fully-aided simulation admissibility (before any outage interpretation)

Run both filters on all 50 pairs with no outage; score `t in [60,300)` s. **Proposed v0.6
admissibility (D038 fallback; for critic review; not in force until v0.6 acceptance):** the
fully-aided admissibility criteria for **both** filters are tracking/no-divergence/no-drift, with
conventional-MBKF NIS/NEES as mandatory diagnostics (§4.9), not admissibility gates. The accepted
v0.5 protocol still requires the conventional NIS/NEES consistency criteria in §4.9 in addition;
that original stronger-gate requirement and its D032 failure are preserved in §4.9/§4.11. Gate
criteria:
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
  - **Draft v0.6 no-drift amendment (D039; NOT in force):** §4.12 proposes replacing only the
    CI-contains-0 clause with a conservative equivalence rule. The criterion above remains in
    force until critic/lead approval before the formal 50-pair data, and the original CI result
    and magnitude are always reported alongside the equivalence result. The 6-seed analog stays
    a diagnostic. **This is separate from the D038 diagnostic-gate amendment; acceptance of v0.6
    does not activate §4.12**, which requires its own approval record and flag.
- **Per-run sanity:** per-run 2D position RMS ≤ **2.0 m** for every run. Report the per-run
  distribution, not only the aggregate.
- **Conventional NIS/NEES diagnostics (D038 fallback; §4.9):** the conventional MBKF's NIS and
  NEES are **mandatory conventional-only diagnostics**, reported across seeds and window lengths
  and against the preserved original v0.5 criteria, but they are **not admissibility criteria**
  under the v0.6 draft. The learned filter has **no covariance/NIS/NEES consistency claim**
  (D026); its internal diagnostic covariance is not a DLKF output.
- **Current accepted rule:** v0.5 (live) still requires the conventional NIS/NEES consistency
  criteria for the stronger gate. v0.6's diagnostic-gate amendment is not in force until critic
  review/Gate C and lead acceptance; the runner's v0.6 approval guard prevents using it before
  acceptance. D032 is the final baseline either way.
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

### 4.9 Conventional-MBKF NIS/NEES: mandatory diagnostics and preserved original gate (conventional only; D026/D038 fallback)

**Original pre-registered v0.5 consistency criteria (preserved, not erased).** For the
conventional 15-state MBKF:
- **NIS** (6-D) at each used GNSS update after burn-in: mean NIS in **[4.5, 7.5]**; fraction
  above χ²₆(0.999)=22.458 ≤ **0.5 %** (expected 0.1 %); report χ²₆(0.95)=12.592 exceedance rate.
- **NEES** (15-D, full state error plus covariance) at IMU epochs after burn-in: mean NEES in
  **[11.25, 18.75]**; fraction above χ²₁₅(0.999)=37.697 ≤ **0.5 %**; report median and the
  fraction within the χ²₁₅ 95 % interval [7.261, 24.996].
- Real-pilot 9-D PVA marginal NEES: mean in **[6.75, 11.25]** and fraction above
  χ²₉(0.999)=27.877 ≤ **0.5 %**; full 15-D NEES is not claimed on real data (true biases
  unavailable).
These original criteria and their observed D032 failures (§4.11) are preserved. The original
stronger-gate result must always be reported alongside the v0.6 diagnostics.

**Proposed v0.6 rule (D038 fallback; for critic review; not in force until v0.6 acceptance).**
Conventional-MBKF NIS/NEES are **mandatory conventional-only diagnostics**, not admissibility
gates for the simulation fully-aided or outage comparison. Under the v0.6 draft, admissibility
for both filters is tracking/no-divergence/no-drift (§4.6). NIS/NEES must be reported:
- across seeds/trials and window lengths, including at least `[60,120)`, `[120,180)`,
  `[180,300)`, `[60,180)`, `[120,300)` and the original `[60,300)` s, for fully-aided and outage
  runs, per-trial and aggregate; during the outage there are no NIS values (no updates); NEES is
  available throughout via covariance propagation;
- for the real qualified pilot: 9-D PVA marginal NIS/NEES per sequence and aggregate (full 15-D
  not claimed; true biases unavailable), with the correlated-reference caveat;
- against the original criteria and thresholds above, so the original pass/fail result is visible
  alongside the diagnostics. A diagnostic failure does not block the outage run under the v0.6
  draft, but must be reported prominently; **no baseline covariance-consistency claim is made**.
- The learned filter has **no covariance, NIS or NEES consistency statement**; its internal
  diagnostic covariance is not a DLKF output and is kept separate from all plots/claims.

**Rationale for critic review.** The conventional 15-state MBKF is the paper's baseline with the
known model deficiency (bias random walk absorbing GM/on/off errors). D038 could not meet the
original bands without degrading outage fairness (D032 remains final; §4.11). The comparison
must not become "only a consistent MBKF may be tested"; the learned filter has no covariance.
The original NEES failure and thresholds stay prominent, and D032 is the final baseline.

### 4.10 Training/verification distribution mismatch (D035)

The primary 30-D pilot and 31-D sensitivity were trained only on 60 s windows starting at t=0
(`configs/ai_pilot_30d.yaml` primary, AI-recorded config hash
`c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04`; `configs/ai_pilot_31d.yaml`
sensitivity, `7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f`; both
100 windows × 60 s = 1.67 h simulated, 80 epochs, batch 50, CPU float64; the 30-D configuration
bypasses the CNN). Training windows use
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
| Model (D040) | 30-D primary: CNN bypass, 30 features, 2,152,252 params; 31-D sensitivity: CNN scalar + 30, 2,154,845 params (+2,593) | both checkpoints | 30-D primary; 31-D reported ablation/sensitivity |
| Start | t=0 only (`start_mode: zero`, start0_fraction 1.0) | t=0 | t=0 |
| Initialization | data-only `align_gnss_aided` at t=0; learned P0; zero hidden | same | same |
| Outage | U[10,30] s, enabled only from epoch 40 | fixed [60,90) s | fixed [120,180) s (or none) |
| Update stride | draws {2,3,4,5} s | 1 s | 1 s |
| Scale | 100 × 60 s = 1.67 h, 80 epochs, batch 50, CPU float64 | 6 seeds | 5 geometries × 10 trial seeds |
| Reference use | none in inputs/init; loss only | scoring/loss | scoring only |
| Hidden state | zero initial | zero initial | zero initial, carried 300 s |

**D040 primary-model decision (lead, pre-verification; no verification seeds consulted).** The
30-D configuration is the frozen primary verification checkpoint; the 31-D configuration is
reported only as an ablation/sensitivity, with **no separate 31-D 50-pair run**; both pilot
results are preserved and D006's 31-D-primary arrangement is superseded by D040 for verification.
The controlled pilot comparison
(`artifacts/logs/ai/pilot_comparison.{md,json}`) found the two statistically indistinguishable on
the pre-registered validation metrics (all primary paired 95 % CIs include zero; 31-D best
validation loss 0.05 % lower, wins 3/6 seeds; 300 s aided 2D difference ≈ −1 mm; 300 s outage
difference −0.846 m, CI includes 0); 31-D adds 2,593 parameters and the paper specifies a 1×30
LSTM input. Both were trained on the same 60 s t=0 protocol/data seeds and selected on validation
seeds 9601–9606/9701–9706; no verification seeds were used. The 6-seed analog E-axis slope-CI
condition fails for both checkpoints (same marginal no-drift warning); the formal 50-pair gate is
verification's and the D039 equivalence draft remains separate/inactive. D035 mismatch risks
(60 s t=0 training vs 300 s trajectories/60 s outage/late manoeuvres) apply to both the primary
30-D model and the 31-D sensitivity. The primary 30-D checkpoint is
`artifacts/checkpoints/ai/pilot_30d/best.pt` SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`; the 31-D reference is
`artifacts/checkpoints/ai/pilot_31d/best.pt` SHA-256
`1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`. Both pilot results and the
controlled comparison remain preserved as D040 evidence; no separate 31-D 50-pair run.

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

### 4.11 D032 NEES failure, D038 regrid failure, and preserved evidence (D038 fallback)

**Status:** diagnostic/evidence record; no verification tuning; D032 is the final frozen baseline
after D038's failed pre-registered consistency tuning. The original pre-registered NEES criteria
and failure are preserved, not erased.

**Verification method validation.** A 120 s fully-aided simulation with the frozen D032 baseline,
seed 9601/geometry 9601, gives 15-D NEES over 30–110 s at 0.5 s sampling: mean 15.67, median
11.72, NIS mean 5.688 — matching `artifacts/logs/nav_nees_nis_evidence.json` (SHA-256
`91a576d34be28c04e2b1d55a3b17312df39ea8d9b0b8aec7bf6f62c3fe212bc8`; 15.50 / 11.68 / 5.688); the
9-D PVA marginal NEES is 7.48. The verification NEES/9-D extraction is not the explanation for
the baseline's longer-window NEES (nav-engineer's D038 component ablation also found no
implementation/extraction defect).

**Dev-seed 300 s fully-aided diagnostic (D032 baseline).** Validation seeds 9004/9304, 9005/9305
and 9601/9601; no verification seeds; no learned filter:
- 15-D NEES means **41.40 / 62.21 / 31.44** (expected 15); 9-D PVA marginal NEES **17.23 /
  28.60 / 14.02** (expected 9); NIS means **6.34 / 7.26 / 6.51** inside the pre-registered
  4.5–7.5 band. Even at 120 s, 9004/9304 and 9005/9305 give 15-D NEES (60 s+) 38.06 / 30.31.
- The inconsistency is seed-dependent and grows with window length while NIS stays in band; the
  likely cause is unmodelled on/off step + GM bias versus the bias random-walk covariance over
  longer windows (D032 selected on NIS/outage 2D RMS), not a verification extraction bug.
- Artifacts: `artifacts/verification/diagnostics/dev_seed_consistency_control.json` (SHA-256
  `c1817c72175a215a1c198c4c002893514b2555b3d99a1cc2fa693f5a7400aef3`),
  `nees_window_seed_control.json` (SHA-256
  `aacb95c5a0b6b7359c0ed7c97375e2ad34c4e6f15555b80f79f6ada69826a544`).

**D038 pre-registered consistency regrid (dev seeds only; failed at tuning).**
- D038 was authorized by the lead and pre-registered before any grid run:
  `artifacts/logs/nav_d038_prereg.json` SHA-256
  `0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9`; candidate-grid SHA-256
  `c288bb626889e6d7c1836158e380f3956d26ab7d422fd1a75d749a991847a222`. The 12 candidates kept
  the 15-state architecture (Q/R/P0 changes only), tuning seeds 9001/9002 + 9301/9302,
  validation seeds 9004–9008 + 9304–9308, 300 s fully-aided 60–300 s scoring, pooled NIS/NEES
  bands/tails and outage-fairness tolerance; fallback to option (2) if consistency and fairness
  could not both be met.
- **Tuning failure (2026-12-21T00:19:50Z):** no candidate met both NEES15 mean 11.25–18.75 and
  tail ≤0.005; per pre-registration tuning stopped **before validation**; configs unchanged;
  **D032 remains the final frozen baseline (not superseded)**. Evidence:
  `artifacts/logs/nav_d038_tuning.json` SHA-256
  `3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334`.
- **D038 closed (2026-12-21T00:22Z):** final result record
  `artifacts/logs/nav_d038_result.json` SHA-256
  `2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab`; no validation JSON
  exists; D038 did not change code/config (nav tests 71 passed); D032 config hash unchanged.
  Tuning outage degradation (mean): incumbent 14.693 m; q_bias_a15_g3 16.447 m (1.119×);
  q_bias_a10_g3 15.895 m (1.082×); q_bias_x10_both 21.529 m (1.465×); q_bias_x30_both
  27.559 m (1.876×). The 15-D NEES tail ≤0.5 % was the binding constraint; no candidate passed.
- Representative pooled 60–300 s values (NEES15 mean / tail): incumbent **41.574 / 0.3920**
  (NIS 6.417); q_bias_a15_g3 **11.259 / 0.0079**; q_bias_a10_g3 **12.592 / 0.0171**;
  q_bias_a10_g3_pva2 **12.368 / 0.0165**; q_bias_a6_g3 **14.896 / 0.0389**; q_bias_x10_both
  **10.587 / 0.0133**; q_bias_x30_both **7.719 / 0.0000**; q_bias_x3_both **19.593 / 0.0961**;
  p0_x4 **42.969 / 0.4047**; r_cov2 NEES15 37.143 / NIS 3.395 (NIS out); q_bias_a10_g3_r2 NIS
  3.017. NIS tails passed; the 15-D NEES mean/tail is the blocker. Conservative Q also degrades
  outage (q_bias_x10_both tuning outage mean 21.53 m vs incumbent 14.69 m), so consistency and
  outage fairness could not both be met.
- Component ablation (seed 9601, 300 s): full 41.397; step-only 41.105; no-step 7.151;
  model-matched white 16.543 / 9-D 7.192 / NIS 5.701; no implementation/extraction defect found.
  Evidence: `artifacts/logs/nav_nees_diagnostic_frozen.json` (SHA-256
  `e9e5c128a66f17df3dc5e329832ffb15521228ee380fa4a129ff79e44253080e`),
  `nav_nees_diagnostic_ablation.json` (`f74535c9...`),
  `nav_nees_diagnostic_white_matched.json` (`187fb8f7...`). Early diagnostic flag: no simple
  scaling on non-selection dev seed 9601 met both the NEES mean lower bound and ≤0.5 % tail.
- No verification seeds, real-pilot data or DNN results were used in D038; no validation run was
  made; D032 config SHA-256 remains
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`.

**D038 fallback.** Because consistency was not achieved without degrading outage fairness, the
lead confirmed the fallback: D032 stays final, the original NEES failure/thresholds and D038
evidence are preserved prominently, and the **diagnostic-gate amendment** (§4.13) is proposed for
critic review: tracking/no-divergence/no-drift admissibility for both filters; conventional-MBKF
NIS/NEES as mandatory conventional-only diagnostics across seeds and window lengths; no
covariance/NIS/NEES claim for the learned filter; no baseline covariance-consistency claim. The
v0.6 draft is not in force; the live v0.5 protocol remains until critic review/Gate C and lead
acceptance, and the original stronger-gate evidence is reported alongside. D039 (§4.12) is
separate and inactive.

### 4.12 Proposed no-drift equivalence amendment (DRAFT; D039; pending critic and lead approval before the formal 50-pair run)

**Status.** Proposed pre-data amendment; **NOT in force**. The accepted v0.5 criterion
(§4.6/§10: |mean slope| ≤ 0.002 m/s on N/E and the trial-level 95 % bootstrap CI of the mean slope
contains 0) remains the gate until the critic and lead approve this amendment before the formal
50-pair verification data are run. It changes no seed, window, endpoint, R, baseline or other
threshold. The 6-seed AI analog recorded in `docs/decisions.md` D039 remains a diagnostic, not a
formal gate result. Approval late (after formal data) would not retroactively change any outcome.

**Separate/inactive.** This D039 amendment is separate from the D038 diagnostic-gate amendment
(§4.13). Acceptance of v0.6 does **not** activate §4.12; it requires its own approval record
against the archived reviewed draft (SHA-256
`ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46`; exact archive
`verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md`) and the accepted protocol
hash, plus the explicit flag and `--no-drift-rule equivalence` on both runs. Until then the v0.5
no-drift criterion remains the gate inside v0.6 as well.

**Axes and scope.** The check applies to the horizontal NED position-error axes **N and E**,
separately for each filter (conventional MBKF and learned DLKF) in the simulation fully-aided
gate. The D-axis slope is reported descriptively but is not part of the no-drift gate. No other
axes/states are added.

**Per-run slope.** For each filter and each of the 50 paired trials, fit by ordinary least squares
(with intercept) `e_{p,axis}(t) = α + β_axis·t` over all 50 Hz IMU epochs with
`t ∈ [60,300)` s (`t` = time since trial start in seconds; `e = true − estimate` in NED; equal
weight per sample; no other detrending). `β_axis` is in m/s. The scored window, IMU rate, error
convention and initialization are unchanged.

**Seed aggregation and point estimate.** The 50 trials are 5 geometry seeds × 10 trial seeds. The
point estimate `θ̂` is the arithmetic mean of the 50 per-run slopes, separately per filter and
axis, with equal weight per trial.

**Bootstrap 95 % CIs (both reported; both required for the equivalence decision).**
1. *Trial-level:* resample the 50 trial indices with replacement 10,000 times (NumPy PCG64, seed
   **20261220**; the same resampled indices are used for both filters and both axes to preserve
   pairing); compute the mean slope per resample; percentile 2.5 %/97.5 % CI.
2. *Trajectory-clustered:* resample the 5 geometry clusters with replacement 10,000 times (NumPy
   PCG64, seed **20261221**); each selected cluster contributes all 10 of its trial slopes;
   compute the mean slope per resample; percentile 2.5 %/97.5 % CI. This is the conservative
   aggregation for shared trajectories.

**Equivalence rule (only if approved).** For each filter and each axis N and E:
- `|θ̂| ≤ 0.002 m/s` (the pre-registered magnitude limit remains); and
- **both** the trial-level and trajectory-clustered 95 % CIs lie entirely within
  `[−0.002, +0.002] m/s` (i.e., CI_low > −0.002 and CI_high < +0.002 for both).

This is equivalent to two one-sided bootstrap tests (TOST) at one-sided α = 0.025 per side:
H0: θ ≤ −0.002 vs H1: θ > −0.002, and H0: θ ≥ +0.002 vs H1: θ < +0.002; equivalence requires
both rejections for both bootstrap schemes. The 95 % CI containment is more conservative than a
conventional TOST at α = 0.05 (which would use a 90 % CI). Report the one-sided bootstrap
p-values `p_low = (1 + #{θ*_b ≤ −0.002})/(B+1)` and
`p_high = (1 + #{θ*_b ≥ +0.002})/(B+1)` for both schemes (B = 10,000) alongside the CIs.

**Reporting and original criterion.** The no-drift check passes only if the rule holds for both
filters and both axes; the half-split drift criterion (§4.6) is unchanged. The original v0.5
result is **always reported alongside** the equivalence result: the trial-level 95 % CI
(seed 20261220) and whether it contains 0, and the magnitude `|θ̂| ≤ 0.002`. The earlier criterion
is not erased. If this amendment is not approved, the v0.5 criterion is the gate and the result is
reported honestly. If approved, the equivalence rule is the gate; the original result is still
reported. The critic audits the procedure and the final report states both results.

### 4.13 D038 fallback diagnostic-gate amendment and v0.6 acceptance (proposed; for critic review; NOT in force)

**Status.** Proposed pre-data amendment; the v0.6 draft is authorized for critic review but is
**not accepted and not in force**; v0.5 remains the live accepted protocol. Gate V waits for
critic review/Gate C, lead acceptance of v0.6, and the frozen primary 30-D AI checkpoint (D040). No final 50-pair or
DNN runs are made before these. **D032 remains the final frozen baseline** after D038's failed
pre-registered tuning; no retune.

**Proposed rule.** (i) Fully-aided admissibility for **both** filters is the
tracking/no-divergence/no-drift criteria of §4.6, with no threshold value changed; (ii)
conventional-MBKF NIS/NEES are **mandatory conventional-only diagnostics** across seeds and
window lengths (§4.9), not admissibility gates; (iii) the learned filter has no covariance/NIS/NEES
claim; (iv) the original pre-registered NIS/NEES criteria and their failures (real-pilot smoke and
D032 dev-seed/D038 evidence, §4.11) are preserved and must be reported prominently, and **no
baseline covariance-consistency claim is made**; (v) all seeds, windows, endpoints, R, baseline
values and other thresholds are unchanged (D032 SHA-256
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; D031 R unchanged); D037
real-pilot A/B is unchanged; the real-pilot consistency failure is not waived and no
gate-qualified real-pilot outage is created.

**Rationale.** The conventional 15-state MBKF is the paper's baseline with the known model
deficiency (bias random walk absorbing GM/on/off errors). D038 could not satisfy the original
bands without materially degrading outage fairness; D032 remains final. The comparison must not
become "only a consistent MBKF may be tested"; the learned filter has no covariance anyway. The
original NEES failure/thresholds and D038 evidence stay prominent; this is a documented
limitation, not a claim that the baseline is consistent.

**Pre-data timing / fairness.** No verification seeds (10 000–10 004 / 20 000–20 049), real-pilot
data or final DNN results were used to define this amendment; D038 used dev seeds only; D032 is
final; no thresholds/windows ended. The critic reviews this amendment and the D032→D038 evidence
before Gate V; lead acceptance of v0.6 is required.

**Activation and approval guard (analogous to D039).** The runner defaults to the accepted v0.5
admissibility rule, under which the conventional NIS/NEES consistency result must pass before the
outage experiment. Using the v0.6 diagnostic-gate rule requires **all** of:
1. critic review/Gate C acceptance and lead acceptance of v0.6 before the formal 50-pair data;
2. the live accepted protocol version/hash to be v0.6 containing this §4.13 amendment;
3. a complete v0.6 acceptance record in `verification/protocol_approvals/` with
   `approved`, `critic_approved`, `lead_approved` true, named critic/lead, approval date, accepted
   `protocol_version`/`protocol_sha256`, and the archived reviewed v0.6 draft hash;
4. `protocol_constants.V06_PROTOCOL_APPROVED = True` set only after the above;
5. both the fully-aided and outage runs invoked with `--admissibility-rule v0.6`, with the same
   acceptance record; and
6. the D039 equivalence rule activated separately only if its own record/flag and
   `--no-drift-rule equivalence` are also present.
Setting a flag alone is insufficient; the guard rejects missing/mismatched records and the runner
refuses. Run metadata records the accepted protocol version/hash, admissibility rule, v0.6
acceptance record hash/fields, no-drift rule, v0.5/D039 reviewed draft hashes, and the original
consistency diagnostics. The final report states both the original v0.5 stronger-gate result and
the v0.6 diagnostic results; D032 is final.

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
- **Split reporting (D036):** report the real fully-aided result in two parts: (i)
  tracking/no-divergence/no-drift for both filters against the thresholds above, and (ii)
  covariance consistency (NIS/NEES) for the conventional MBKF only. A tracking pass is **not** a
  full consistent-filter pass. The early labelled zero-policy smoke on street00 (D036; not a Gate
  V result; no AI checkpoint) showed tracking-pass (2D 0.119 m, 3D 0.203 m, velocity 0.043 m/s,
  attitude 0.0325 rad) but pre-registered consistency-fail (NIS mean 2.94, expected 4.5–7.5; 9-D
  PVA NEES mean 112.8, expected 6.75–11.25; 86 % above the χ²₉ 99.9 % bound). These numbers and
  failed checks are preserved in protocol history; they were not used to select sequences,
  thresholds, R or windows. Real data cannot support a covariance-validation claim.
- The learned filter has no covariance/NIS/NEES claim.
- The learned filter must pass its real **tracking-only** fully-aided thresholds on the qualified
  sequences before any exploratory outage comparison; the conventional consistency failure does
  not waive that (D037).
- If the learned filter fails the simulation fully-aided gate, no outage result is interpreted.
  If it passes simulation but fails the qualified real tracking gate, the simulation 50-run
  primary claim may stand subject to orchestrator/critic review; no real-data outage claim is
  made and the pilot is reported as limited/partial.

### 5.4 Real outage/held-out-interval analysis (D037)

- **Gate-qualified status (A):** under the current protocol there is **no gate-qualified
  real-pilot outage analysis**. The pre-registered real-pilot consistency check failed in the
  early zero-policy smoke (D036) and the real fully-aided result is recorded as tracking-pass +
  consistency-fail. A tracking pass is not a consistent-filter pass. The simulation 50-pair
  experiment remains the primary claim.
- **Exploratory status (B):** a pre-declared, explicitly **non-gate-qualified exploratory**
  secondary analysis is authorized only after Gate C with critic approval, using the frozen D032
  baseline, D031 R/stream and the frozen primary 30-D AI pilot-scale checkpoint (D040), with no tuning and no
  threshold/seed/window changes. Its exact pre-declared scope and gating are in Section 5.6. It
  is not part of the primary claim and must not be titled Gate V-qualified.
- **D038 fallback scope:** the v0.6 diagnostic-gate amendment applies to simulation
  admissibility only. It does not create a gate-qualified real-pilot outage, does not waive the
  real-pilot consistency failure, and does not change D037 A/B or the learned real tracking-only
  precondition for exploratory B.
- If the preconditions are not met, no real-pilot outage analysis is run.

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
- **D036/D037 real-pilot outcome:** the real fully-aided result is partial: tracking passes
  while the pre-registered covariance consistency checks fail (early zero-policy smoke: NIS 2.94,
  9-D PVA NEES 112.8). There is no gate-qualified real-pilot outage analysis under the current
  protocol; real data cannot support a covariance-validation claim. Any real-pilot outage analysis
  is exploratory (D037 B), non-gate-qualified, after Gate C + critic approval, and kept out of
  the primary claim. The v0.6 diagnostic-gate amendment does not waive this real-pilot
  consistency failure or create a gate-qualified real-pilot outage.
- **Probable causes (documented, not tuned):** shared OEM7 reference correlation; conservative
  constant R from p95 metadata (low NIS); residual cross-time/timing correlation of
  backward-differenced velocity; lever-arm/time alignment; data-only initialization/60 s burn-in
  transient; and 9-D PVA marginal covariance extraction (validated at 120 s against the Gate N
  evidence). Investigation: `verification/reports/real_pilot_consistency_investigation.md`. Any
  suspected implementation defect is routed to nav-engineer/critic, not patched in verification.
- **Simulation baseline NEES / D038 outcome:** D038 failed its pre-registered tuning stage; D032
  remains the final baseline; the original NEES failure/thresholds and D038 evidence are preserved
  (§4.11). The v0.6 draft proposes conventional NIS/NEES as mandatory diagnostics (§4.9/§4.13);
  it is not in force until critic review/Gate C and v0.6 acceptance. No baseline
  covariance-consistency claim is made.
- No paper-scale real training; UrbanNav not processed (no RTKLIB-equivalent PV).
- The paper's 42 h / 8 h / 9 h datasets and code are unavailable; simulation remains primary.

### 5.6 D037 pre-declared exploratory real-pilot outage analysis (non-gate-qualified)

**Status:** pre-declared design; **not yet run**. It requires Gate C acceptance and explicit
critic approval before running; the orchestrator/lead record the approval. No tuning and no
threshold/seed/window changes.

**Preconditions.**
- Gate C acceptance with no unresolved critical findings and critic approval of this amendment.
- Frozen D032 baseline (SHA-256 in §4.1), D031 R/stream and frozen primary 30-D AI pilot-scale checkpoint
  (SHA-256 recorded before the run); no R/Q/model tuning.
- The learned filter must first pass its real **tracking-only** fully-aided thresholds on the
  qualified five sequences; the conventional consistency failure does not waive this. If the
  learned tracking gate fails, no exploratory outage run is made.
- All selections below are frozen before the run; any change requires a new amendment and critic
  approval.

**Pre-declared selection.**
- Sequences: the qualified five (`building02`, `playground00`, `street00`, `street01`,
  `street02`); `building00` is excluded (descriptive stress only).
- Windows: the first 300 s from the first causal moving GNSS epoch, 60 s burn-in, as in §3.6/§5.1.
- Outage: the pre-declared artificial 60 s GNSS outage `[t_start+120, t_start+180)` s, with GNSS
  invalid/NaN and no learned-policy call during the outage, identical for both filters. No
  natural-outage selection or re-selection.
- Stream/R/initialization: D031 measurement stream and constant full 6×6 R from the p95 metadata;
  officially calibrated lever arm; same data-only init for both filters; CPU float64; learned
  diagnostic covariance disabled.

**Analysis (descriptive only).**
- Use the same metric formulas as §4.4 and the §4.5 reacquisition definition; report per-sequence
  and descriptive paired differences. Because n = 5 non-independent sequences, make no formal
  win-rate/CI claim and no primary claim; no covariance/NIS/NEES claim for the learned filter.
- Label every table, figure and sentence: **"Exploratory — not gate-qualified (D037 B);
  correlated OEM7 reference; pilot-scale learned model; not part of the primary claim."**
- Report in a separate section of the final report, not in the primary claim, with the
  conventional consistency failure and all limitations prominent.
- If the preconditions are not met, do not run; record the stop reason.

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
- **S4 31-D sensitivity/ablation (D040; reported only, NO separate 50-pair run):** the 31-D
  configuration (CNN scalar + 30 features) is reported from the already-completed controlled
  pilot comparison and 6-seed validation-seed analog evidence only; the 50-pair primary runs use
  the frozen 30-D checkpoint. No separate 31-D 50-trial outage run is made. The 31-D sensitivity
  does not change primary claims; both pilot results are preserved and D006 is superseded by
  D040 for verification.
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

**Gate V waits for:** (i) Gate A certification (evidence delivered; awaiting certification;
D040: the frozen 30-D checkpoint is primary and Gate A certification uses it; 31-D is a reported
ablation/sensitivity with no separate 50-pair run), (ii) critic creation and Gate C acceptance
with no unresolved critical findings, (iii) the frozen primary 30-D AI **pilot-scale**
checkpoint (SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`, D040) and documented AI API
(`docs/ai_api.md`), (iv) the frozen **D032** conventional baseline (final
after D038's failed pre-registered tuning; hash in §4.1), and (v) critic review and lead
acceptance of v0.6 including the D038 fallback diagnostic-gate amendment (§4.13). **The live
accepted protocol remains v0.5 until then.** No final DNN comparison or Gate V claim is made
before these. Pilot-window selection (first moving GNSS epoch, 300 s window, 60 s burn-in) and all
pre-registered thresholds in Section 10 are frozen before results; any change after results
requires a dated change-log entry and orchestrator approval. Per D036/D037, Gate V may proceed for
the **simulation primary** once Gate A/C and v0.6 acceptance are complete, with the real-pilot
consistency failure and partial status stated in the final report; there is no gate-qualified
real-pilot outage analysis, and the D037 B exploratory real-pilot outage run needs Gate C +
critic approval and the learned real tracking-only gate pass.

**D038 outcome and v0.6 diagnostic-gate amendment:** D038 failed at the pre-registered tuning
stage (no candidate met the NIS+NEES bands; no validation run); D032 remains the final baseline.
The original NEES failure/thresholds and D038 evidence are preserved (§4.11). The v0.6 draft
proposes tracking/no-divergence/no-drift admissibility for both filters with NIS/NEES as mandatory
conventional-only diagnostics (§4.6/§4.9/§4.13). **This is for critic review and is NOT in
force**; the accepted v0.5 stronger gate remains live until v0.6 acceptance. The runner defaults
to v0.5 and its v0.6 approval guard prevents using the diagnostic-gate rule without the accepted
protocol hash, reviewed draft hash and critic+lead acceptance record. D039 (§4.12) is separate
and inactive; it needs its own approval and flag. No verification seeds, real data or DNN
results were used for D038 or these amendments.

1. Data-only pre-work (this phase): downloads, manifest/checksums, audit, causal streaming,
   prep scripts/tests, protocol draft. No final DNN outage comparisons.
2. Gate C: critic acceptance of the implementation; no unresolved critical findings.
3. Freeze final configs/checkpoints and record hashes; verify seed policy and checkpoint parity
   (CPU float64).
4. Run simulation fully-aided gate (50 pairs, no outage) for both filters under the accepted
   admissibility rule: tracking/no-divergence/no-drift for both; conventional NIS/NEES mandatory
   diagnostics reported across seeds/window lengths against the preserved original criteria.
   Under the accepted v0.5 rule the conventional consistency must also pass; under the approved
   v0.6 diagnostic-gate rule it is reported but not an admissibility gate. Report pass/fail and
   the original stronger-gate result; no learned-filter covariance claim.
5. Run qualified real fully-aided pilot for both filters; report (i) tracking/no-divergence/no-
   drift and (ii) conventional NIS/NEES consistency separately (D036). Record the expected
   real-pilot consistency failure and partial status honestly; do not retune.
6. Run the 50-trial simulation outage experiment only after the fully-aided admissibility gate
   for the accepted rule passes for both filters (under v0.5 this includes conventional NIS/NEES
   consistency; under an accepted v0.6 diagnostic-gate rule the NIS/NEES are mandatory diagnostics
   and must be reported alongside the outage results). Real-pilot outage analysis is not
   gate-qualified; it is run only as the D037 B exploratory analysis after Gate C + critic
   approval and after the learned real tracking-only gate passes, and is kept out of the primary
   claim. If a gate fails, report the failure and do not present outage results as evidence of
   learned-filter benefit.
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
| NIS mean (6-D) | conventional MBKF only — mandatory diagnostics; original v0.5 gate criterion preserved (simulation aggregate) | 4.5–7.5 |
| NIS > χ²₆(0.999)=22.458 | conventional MBKF only — mandatory diagnostics (simulation) | ≤ 0.5 % |
| NEES mean (15-D sim / 9-D PVA real) | conventional MBKF only — mandatory diagnostics; original v0.5 gate criteria preserved (simulation) / real consistency record | 11.25–18.75 / 6.75–11.25 |
| NEES > χ²(0.999) | conventional MBKF only — mandatory diagnostics | ≤ 0.5 % |

**v0.6 D038 fallback note (for critic review; NOT in force):** under the proposed v0.6 rule,
the tracking/no-divergence/no-drift rows are the fully-aided admissibility criteria for **both**
filters; the NIS/NEES rows are mandatory conventional-only diagnostics across seeds and window
lengths, not admissibility gates. The original v0.5 NIS/NEES gate criteria and D032 failure are
preserved and always reported; no baseline covariance-consistency claim is made. The accepted
v0.5 protocol still applies the stronger NIS/NEES gate until v0.6 acceptance. D032 is final.

The learned filter is **not** subject to any covariance/NIS/NEES consistency threshold; its
fully-aided admissibility is tracking/no-divergence/no-drift only (both filters under v0.6).

**D039 draft note (separate and INACTIVE; not in force):** §4.12 proposes replacing only the N/E
slope row's "95% CI contains 0" clause with the equivalence rule; the |mean slope| ≤ 0.002 m/s
magnitude limit and every other threshold are unchanged. The original CI result must always be
reported alongside the equivalence result. v0.6 acceptance does not activate §4.12.

## 11. Open items to freeze before final runs

- [x] D032 conventional baseline frozen and **final after D038 failure**:
      `configs/nav_conventional.yaml` SHA-256
      `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; evidence
      `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`.
- [x] D038 pre-registered consistency regrid ran on dev seeds and failed at the tuning stage (no
      candidate met NIS+NEES bands; tuning stopped before validation); D032 remains final.
      Evidence: `artifacts/logs/nav_d038_prereg.json` (SHA-256 0ca9f2e3…),
      `nav_d038_tuning.json` (SHA-256 3b864407…); original NEES failure/thresholds and component
      ablation evidence preserved (§4.11).
- [ ] Gate A certification and Gate C acceptance; record the Gate A report. Gate A evidence has
      been delivered and awaits certification; the frozen primary 30-D checkpoint is
      `artifacts/checkpoints/ai/pilot_30d/best.pt` SHA-256
      `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779` (config hash
      c220cb95…; D040); the 31-D checkpoint (1042e59d…; config hash 7e6d3717…) is a reported
      ablation/sensitivity only, with **no separate 31-D 50-pair run**; both pilot results are
      preserved and D006 is superseded by D040.
- [ ] Primary 30-D eval-mode parity and CPU float64 check; AI config hash; critic
      training-sufficiency audit; 31-D sensitivity evidence (controlled pilot comparison,
      validation-seed analog) included in the final report.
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
- [x] D036 real-pilot consistency failure and early smoke record (NIS 2.94, 9-D PVA NEES 112.8,
      tracking-pass/consistency-fail split) preserved; no tuning. Investigation note:
      `verification/reports/real_pilot_consistency_investigation.md`.
- [ ] D037 A/B amendment ready for critic audit; no gate-qualified real-pilot outage analysis;
      exploratory B only after Gate C + critic approval and learned real tracking-only gate pass;
      sequence/window/outage selection frozen in §5.6.
- [ ] **D039 no-drift amendment (§4.12):** separate and INACTIVE; requires its own critic+lead
      approval before the formal 50-pair data, with reviewed draft archive SHA-256
      ae26d1df… and approval record/flag (`--no-drift-rule equivalence` on both runs). v0.6
      acceptance does not activate it. Original v0.5 criterion remains the gate; original
      CI/magnitude and equivalence results both reported; 6-seed analog diagnostic.
- [ ] **v0.6 critic review/Gate C and lead acceptance:** approval record/flag
      (`V06_PROTOCOL_APPROVED=False` until then); reviewed v0.6 draft archive hash recorded;
      live protocol remains v0.5 until acceptance. The runner defaults to v0.5 and its v0.6
      approval guard prevents using the diagnostic-gate rule prematurely.
- [ ] **D038 fallback diagnostic-gate amendment (§4.13):** tracking/no-divergence/no-drift
      admissibility for both filters; NIS/NEES mandatory conventional-only diagnostics; original
      NEES failure/D038 evidence preserved; NOT in force until v0.6 acceptance; no baseline
      covariance-consistency claim; D032 final.
- [ ] Preserve v0.4/v0.5 snapshots and hashes in `verification/protocol_history/` (done); record
      the v0.6 critic-review draft and final accepted hash there; v0.5 remains current accepted
      until acceptance.

## 12. Change log

| Date | Version | Change | Reason |
|---|---|---|---|
| 2026-12-20 | v0.1 | Initial data-only draft; D029 section marked pending | Gate N addendum in progress |
| 2026-12-20 | v0.2 | D029 certified: final generator distribution and seed streams recorded; D030 six-sequence mirror subset and D031 R (full within-epoch p–v cross-covariance) recorded; moved to first moving-GNSS pilot start; added qualification thresholds, real-pilot thresholds, plotting contract and NIS/NEES criteria | Orchestrator/lead confirmations (D029/D030/D031); critic review pending |
| 2026-12-20 | v0.3 | Lead decisions: use AI **pilot-scale** checkpoint and separate "implementation verified" from "paper's learned-gain claim tested" (critic audits training sufficiency); official calibration obtained (missing-calibration caveat resolved); D032 baseline regrid in progress, dev seeds only, freeze before Gate C | Orchestrator relay of lead decisions |
| 2026-12-20 | v0.4 | Orchestrator data-gate acceptance; explicit primary-independence statement (simulation is the independent fully-aided/no-drift evidence; five qualified real sequences have a correlated-reference caveat); building00 stress sequence descriptive only (not gated); exact usable window counts table (1,800 s pilot / 1,440 s scored / qualified 1,500 s / stress 300 s; no extrapolation to 2 h/9 h); D031 R and sensitivities retained; Gate V preconditions (Gate C, AI pilot-scale checkpoint/API, frozen D032) and frozen-window/threshold rule. **Accepted by orchestrator; SHA-256 ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a; snapshot verification/protocol_history/protocol_v0.4.md** | Orchestrator/lead clarifications (2026-12-20) |
| 2026-12-20 | v0.5 | D032 baseline frozen hash recorded (SHA-256 62ef439f...; incumbent retained); D035 training/verification distribution-mismatch section added (exact training vs verification init/length/outage/stride, OOD risks, interpretation limits, data-only alignment evidence); Gate A not yet certified / Gate C not yet created status; v0.4 hash history retained. No seed/window/threshold changed. **Accepted by orchestrator; SHA-256 66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8; snapshot verification/protocol_history/protocol_v0.5.md.** | Orchestrator/lead requirements (D032 freeze, D035, gate status) |
| 2026-12-20 | v0.6 (DRAFT, held pending D038) | D036 split reporting and preserved early zero-policy smoke numbers (tracking-pass + NIS 2.94 / 9-D PVA NEES 112.8 consistency-fail); D037 gate qualification (A: no gate-qualified real-pilot outage; B: pre-declared non-gate-qualified exploratory real-pilot outage only after Gate C + critic approval, frozen inputs, learned real tracking-only gate first); §5.6 exploratory selection frozen; §4.11 pre-final conventional 300 s NEES diagnostic and D038 pending; §4.12 D039 no-drift equivalence wording (draft, not in force, original criterion/result retained); the original pre-registered fully-aided conventional NIS/NEES gate remains in force; the diagnostic-only NEES amendment is HELD and not included; no seed/window/threshold/R/baseline change. Not accepted; v0.5 remains current. | Lead/orchestrator D036/D037/D038/D039 decisions and pre-final diagnostic |
| 2026-12-21 | v0.6 (DRAFT, held pending D038/D039) | D039 no-drift equivalence amendment wording added as §4.12 (trial-level + trajectory-clustered 95% CIs, TOST, magnitude limit retained, original v0.5 result retained, NOT in force; critic/lead approval required before formal 50-pair data); no seed/window/threshold/R/baseline change. | Lead/orchestrator D039 ruling |
| 2026-12-21 | v0.6 (DRAFT FOR CRITIC REVIEW; not in force) | D038 failed at pre-registered tuning (no candidate met NIS+NEES; no validation); D032 remains final baseline; original NEES failure/thresholds and D038 evidence preserved; D038 fallback diagnostic-gate amendment added (§4.6/§4.9/§4.13): tracking/no-divergence/no-drift admissibility for both filters, conventional-MBKF NIS/NEES mandatory conventional-only diagnostics across seeds/window lengths, no baseline covariance-consistency claim; D032 final-baseline evidence; D037 A/B and D036 split reporting retained; D039 §4.12 separate/inactive; v0.6 approval guard/metadata; no seed/window/endpoint/R/baseline change. Authorized for critic review; live protocol remains v0.5. | Lead/orchestrator D038 fallback and v0.6 critic-review authorization |

| 2026-12-21 | v0.6 (DRAFT FOR CRITIC REVIEW; not in force) | D040: the 30-D checkpoint (SHA-256 611d1e98…; config hash c220cb95…) is frozen as the primary learned checkpoint; 31-D (SHA-256 1042e59d…; config hash 7e6d3717…) is reported only as an ablation/sensitivity, with **no separate 31-D 50-pair run**; both pilot results preserved; D006 31-D-primary superseded by D040 for verification; Gate A certification uses 30-D as primary; no verification seeds consulted; no seed/window/endpoint/R/baseline/threshold change. | Lead/orchestrator D040 |

**Version hashes.** Accepted v0.4 = `ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a`
(snapshot `verification/protocol_history/protocol_v0.4.md`). Accepted v0.5 =
`66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8` (current live
`verification/protocol.md`; snapshot `verification/protocol_history/protocol_v0.5.md`). This v0.6
draft is authorized for critic review and is **not accepted**; its hash and reviewed archive are
recorded in `verification/protocol_history/README.md`. v0.6 is pending critic review/Gate C and
lead acceptance; the live protocol remains v0.5. D040 freezes 30-D as the primary learned
checkpoint and reports 31-D only as an ablation/sensitivity (no separate 31-D 50-pair run; D006
superseded) without changing seeds/windows/endpoints/R/baseline/thresholds. D039 §4.12
remains separate and inactive; its reviewed draft archive `ae26d1df…` is preserved separately. No
seed, window, endpoint, R or baseline value changed between v0.5 and this draft; the only proposed
gate changes are the D038 fallback admissibility reclassification (§4.13) and the separate
inactive D039 wording (§4.12).

---

*This protocol is a pre-registration, not a results document. Results will follow only after
Gate A certification, Gate C acceptance and the frozen checkpoints/configs are recorded.*
