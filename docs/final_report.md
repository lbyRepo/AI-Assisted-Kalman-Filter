# Deep-Learning-Assisted Kalman Filter for GNSS/MEMS IMU Integration — reproduction testbed and verification report

**Status: DRAFT (Gate C accepted 2026-12-21; Gate V results pending). Not a final result.** This report is owned by
the orchestrator and will be completed after Gate V/Gate M. Frozen contracts:
[`contracts.md`](contracts.md), decisions [`decisions.md`](decisions.md), live state
[`state.md`](state.md), role map [`../AGENTS.md`](../AGENTS.md).

Paper: S. Li, M. Mikhaylov, T. Pany, R. Menghani, N. Mikhaylov (2026), *Deep-Learning-Assisted
Kalman Filter for GNSS/MEMS IMU Integration in GNSS-Denied Environments*, NAVIGATION 73,
DOI 10.33012/navi.787 (local `shuoli_2026.pdf`).

## 0. Answers to the four required questions (to be finalized after Gate V)

1. **Does the implementation work?** Gate C accepted 2026-12-21 (critic report SHA-256 `591bdb55…` + activation addendum `6ed8e622…`); Gate V results pending. Evidence already in
   place: 114 navigation+AI tests pass, 66 verification tests pass, frame/mechanism/Jacobian
   finite-difference checks, ideal-replay tests, data-only initialization tests, no-policy-call
   and hidden-freeze tests, deterministic training/resume, checkpoint API/parity, and accepted
   data gate (i2Nav mirror subset).
2. **Does the learned filter help during the 60 s GNSS outage?** PENDING the pre-registered
   50-paired-trial primary experiment (30-D checkpoint, final D032 conventional baseline).
3. **Why or why not?** PENDING Gate M mechanism investigation (freeze-gain/freeze-correction
   interventions, learned-vs-true IMU error, learned gain vs MBKF gain, or failure diagnosis).
4. **What data is sufficient?** Simulation supports the 50-pair experiment and mechanism test.
   Accessible public real data are six i2Nav-Robot sequences (~2.6 h of the upstream 10-sequence/
   3.95 h set) via the approved independent mirror (D030), not the official portal; these support
   a limited pilot only. UrbanNav was not processed (RINEX→PV requires an external GNSS
   processor). The paper's 42 h real data, 8 h simulated training set and code are not public;
   the paper's 9 h/2 h real headline budget is not reproducible with open data.

## 1. Scope and provenance

This testbed implements the DLKF mechanism of the paper and an independent verification suite:

- shared differentiable PyTorch navigation core and a conventional 15-state loose GNSS/INS
  error-state Kalman filter;
- the learned 9-state DLKF shell with a 9×6 learned gain and 6-D body-axis IMU correction from a
  CNN-LSTM, trained end-to-end through the filter;
- a 3-D trajectory/IMU/GNSS simulator with an ADIS16465-class industrial primary IMU profile
  (Allan-derived ARW/VRW, stationary 1σ Gauss–Markov bias instability, on/off step bias, and the
  D029 per-seed constant turn-on bias stress draw) and a BNO055-like secondary profile;
- independent verification: data sanity and frame audits, fully-aided gates, a 50-paired-trial
  60 s outage experiment on held-out trajectories, grey/red/blue Monte Carlo plots, and a limited
  i2Nav pilot.

Provenance: navigation code/configs/docs `src/dlkf/nav/**`, `configs/nav_*.yaml`, `docs/nav_*.md`;
AI code `src/dlkf/nn/**`, `configs/ai_*.yaml`, `docs/ai_api.md`; verification
`verification/**`, `data/scripts`, `data/manifests`, `artifacts/verification/**`. Gate records:
[Gate A certification](reports/gate_a_certification.md), `docs/critic_report*.md` (Gate C),
`verification/reports/**` (Gate V). Raw i2Nav data stay under gitignored `data/raw` and are not
redistributed; only derived results, checksums and manifests are retained.

## 2. Implemented system and frozen conventions

- Navigation states/measurements are NED; raw IMU and bias states are FRD; WGS-84; Hamilton
  scalar-first `q_nb` (body→NED); ZYX Euler angles. Attitude error is NED with
  `R_true = Exp([δψ]×) R_hat`; all error states are `x = true − estimate`; corrections are
  injected and reset. One shared mechanization/error-state core serves both filters.
- Conventional filter: 15 states `[δp, δv, δψ, δb_a, δb_g]`, 6-D PV update, Joseph/standard
  covariance updates, gate disabled in primary. Q PSDs and units are documented in
  `docs/nav_conventions.md`; the GM driving-noise PSD is `q = 2σ²/τ_c`. The primary bias PSDs
  were tuned (D032) on development seeds only; the D038 consistency regrid failed and D032
  remains final.
- Learned filter: 9 states `[δp, δv, δψ]`; at each active GNSS update the DNN outputs a 9×6 gain
  and a 6-D IMU correction (FRD). No DNN call or gain/correction update during outages; the last
  correction and LSTM hidden state are held. Learned covariance is not part of the paper's DLKF
  (the policy outputs gain and IMU errors only); **no learned covariance/NIS/NEES consistency
  claim is made** (D026).
- Features: CNN window `(M=50,15)` (INS PVA + raw IMU, raw units); 30-D causal LSTM features
  (one-update-lagged posterior/prediction differences, GNSS differences, innovation). The
  current posterior that depends on the gain being predicted is excluded (D007).
- LSTM input: **30-D primary** (paper text and Figure 3 state 1×30; D040) and the 31-D
  `[CNN scalar, 30 features]` extension as a reported ablation/sensitivity only. D006 is
  superseded by D040.
- Initialization is data-only `align_gnss_aided` throughout production/training/validation;
  reference PVA is used only in the loss/scoring and labelled test-only oracles (D005).
- Simulator: 300 s 3-D mixed trajectories, 50 Hz IMU / 1 Hz GNSS, direct loose GNSS PV (no RF
  chain), industrial ADIS16465-class profile. D029 constant turn-on bias per trial seed is
  uniform ±0.02 m/s² (accel) and ±0.0002 rad/s (gyro), in addition to GM and on/off steps; it is
  an explicit stress assumption, not a datasheet claim.
- Data stream for the real pilot (D024/D031): OEM7 positions only; causal backward-difference
  velocity; full 6×6 R including within-epoch position–velocity covariance; residual cross-time
  correlation and timing bias documented. Six-sequence access fallback, upstream GPLv3
  academic-only terms and raw-data non-redistribution are recorded in D030.

## 3. Training and selected model (Gate A)

Gate A was certified on 2026-12-21; see [Gate A certification](reports/gate_a_certification.md).

- Model: CNN two 1-D conv layers (15→32→1), 4×256 LSTM, FC 256→512→256, dropout 0.5,
  LeakyReLU, separate linear gain/accel/gyro heads. Gain-head bias is initialized to a one-step
  MBKF-like gain; all head weights start at zero (documented engineering choice; the paper is
  silent). Only the 30-D model has no CNN parameters.
- Both pilot variants: 100 × 60 s zero-start training windows (1.667 h simulated), 80 epochs,
  160 optimizer steps, batch 50, CPU float64, Adam 1e-3 / weight decay 1e-5, cosine annealing,
  gradient clipping 1.0. The paper-scale 8 h × 500-epoch run was not executed
  (`paper_scale=false`).
- D040 selected the 30-D model as the frozen verification primary
  (`artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`). The 31-D pilot
  (`pilot_31d/best.pt`, SHA-256 `1042e59d...`) is an ablation/sensitivity only (no separate
  50-pair run). The controlled pilot comparison found the variants statistically
  indistinguishable; 31-D adds 2,593 parameters.
- K_init-only (initial) validation loss was 2.3709; trained 30-D 0.8288. On the 6-seed
  120 s validation analog, learned tracking improved the outage 2D RMS from 29.27 m (K_init) to
  9.43 m (30-D). Formal 50-pair gates belong to Gate V.

Documented pilot deviations/limits: 60 s windows starting at t=0 (mid-trajectory starts were
dropped after data-only alignment failed badly; reference truth was not substituted), outage
augmentation from epoch 40, verification 300 s/60 s outage and late manoeuvres out of
distribution, no paper-scale model, no learned covariance claim. The 6-seed 300 s analog passes
tracking magnitude but its E-axis slope CI excludes zero (tiny slope; frozen-convention 30-D E
mean −3.97e-4 m/s, CI [−7.70e-4, −7.13e-5]; the original AI positive values were estimate−truth,
M-1 errata D042); D039 equivalence wording is separate and inactive pending critic/lead review.

## 4. Verification design (pre-registered; subject to Gate C)

- **Ownership:** the 50-pair Monte Carlo validation is owned by verification-engineer. 50 unique
  frozen seeds (trials 20 000–20 049) on five held-out geometries (10 000–10 004), one common
  sensor/GNSS/initial-state/outage realization per trial for both filters; per-seed bias/noise/
  on-off draws; no verification seeds in training/validation.
- **Primary endpoint:** 2D position RMS over the 60 s GNSS outage ([120,180) s of 300 s
  trajectories), paired learned − conventional; 3D RMS, final/peak error, velocity, geodesic
  attitude, reacquisition time, paired bootstrap CIs, trajectory-clustered sensitivity, win rate.
- **Fully-aided gate:** tracking/no-divergence/no-secular-drift for both filters; conventional
  NIS/NEES remain mandatory conventional-MBKF diagnostics (the original stronger NIS/NEES gate
  failed on D032 due to the unmodelled on/off steps; D038 could not fix it without degrading
  outage fairness, so the v0.6 fallback records them as mandatory diagnostics — pending
  critic/lead acceptance). The learned
  filter has no covariance claim.
- **Plots:** grey individual runs, blue empirical 1σ across 50 runs, red claimed 1σ
  `sqrt(diag(P))` only for the conventional MBKF; learned filter grey+blue only and explicitly
  labelled no-covariance. Source: SensorFusionDemo Lesson 4 (MIT; `docs/references.md`).
- **Real pilot:** limited, correlated-reference i2Nav integration check. Tracking passes but
  pre-registered NIS/NEES fail; no gate-qualified real-pilot outage analysis; an exploratory
  (D037-B) path requires Gate C/critic approval and a frozen protocol. building00 is a
  descriptive independent-truth/degraded-GNSS stress sequence; five other sequences share the
  OEM7 receiver with their GNSS/INS truth. The primary independent fully-aided evidence is the
  simulation. D031 sensitivities: S1 diagonal-R and S2 conventional-only position-only/
  velocity-inflated are scheduled; S3 quality-screened GNSS is omitted with lead-approved
  rationale (D044; raw GNSS primary; new causal screening rule out of scope).
- **Protocols:** live v0.5 (`verification/protocol.md`, SHA-256 `66a56262...`); v0.6 diagnostic-gate
  fallback and D037/D039 proposals await critic/lead acceptance; the v0.6 target is frozen at
  SHA-256 1c4f8064… (D041). D039 (no-drift equivalence test) is inactive.
- **Baseline:** D032 frozen config `configs/nav_conventional.yaml`, SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; D038 was a failed
  pre-registered tuning attempt (no validation, no candidate met NIS+NEES; preserved as
  evidence; no further regrids).

## 5. Results

### 5.1 Gate evidence

- Gate N: 67 tests; D029 addendum: 71 tests; Gate A: 114 tests (independent rerun).
- Data gate: 18 verification tests at data acceptance; final verification suite: 66 passed
  (protocol/guards/M-2/M-3/plot/activation suites); six-sequence mirror manifest/audit.
- Gate C: **ACCEPTED 2026-12-21** (D049). Critic report `docs/critic_report.md` SHA-256
  `591bdb55…` plus activation re-audit addendum `docs/critic_report_activation_addendum.md`
  SHA-256 `6ed8e622…`; no Critical findings; no open Major (M-1/M-2/M-3 closed); activation
  re-audit 55/55; 67 passed + 1 state-aware skip; 114 nav+AI tests. The first-activation/rollback
  ordering event (01:02:22–01:04:00) is audited as a documented process deviation with no final
  or verification-seed runs/data in the interval; records are preserved. v0.6 and D039 are
  activated (live protocol = frozen target `1c4f8064…`; approval/activation records in
  `verification/protocol_approvals/`).
- Gate V: PENDING (50-pair fully aided + outage; real pilot).

### 5.2 50-paired-trial outage experiment

PENDING. Will report primary 2D outage RMS (30-D learned vs D032 MBKF), paired differences,
win rate, confidence intervals, velocity/attitude, peak/final errors, reacquisition, grey/red/
blue plots, NIS/NEES diagnostics, and full commands/seeds/configs.

### 5.3 Real pilot

PENDING/limited. Will report fully-aided tracking and consistency findings, any critic-approved
exploratory outage result clearly labelled non-gate-qualified, and all data limitations.

### 5.4 Mechanism

PENDING Gate M.

## 6. Data sufficiency

- Simulation can support the 50-run paired outage experiment and the mechanism test, at the
  stated pilot training scale; it cannot support a paper-scale (8 h × 500 epoch) learned-gain
  claim.
- Accessible real data: six of ten i2Nav-Robot sequences via the approved independent mirror
  (≈2.6 h truth, ≈2.33 h common overlap; OEM7 positions only; ADIS16465), plus six-sequence
  calibration. Five have GNSS/INS truth derived from the same OEM7 receiver (correlated
  reference); building00 has independent MM/INS truth but degraded GNSS. UrbanNav (~1.7 h) was
  not processed because its RINEX GNSS needs a documented PV solution. The paper's 42 h real
  dataset, its 8 h simulation set, and its code are not public. Public data support a pilot, not
  the paper's headline 9 h/2 h real claims.

## 7. Limitations and threats to validity

- Pilot-scale learned model (1.667 h, 80 epochs, 100×60 s t=0 windows); not paper scale.
- Out-of-distribution verification states/lengths/outages (D035); no representative claim.
- 30-D vs 31-D selection on validation data only; 31-D sensitivity must not be read as a
  50-pair result.
- Learned filter has no covariance; no NIS/NEES/claimed-1σ claim for it.
- Conventional baseline NEES inconsistency over 300 s due to the unmodelled on/off step bias;
  D038 failed; D032 remains final and its NIS/NEES must be reported as diagnostics. Protocol v0.6
  fallback requires critic/lead approval.
- Real-pilot truth correlation, conservative 6×6 R, unmodelled cross-time correlation; NIS/NEES
  fail; no real-data covariance validation. Real conclusions are partial.
- D039 no-drift equivalence wording is not in force; the original CI result and tiny-slope
  diagnostic must be reported.
- The i2Nav official portal was inaccessible; mirror/license caveats (D030). Raw data are not
  redistributed.
- Any negative or inconclusive outage result will be reported as such; no test-set tuning.

## 8. Reproducibility and traceability

- Contract/decisions/state: [`contracts.md`](contracts.md), [`decisions.md`](decisions.md),
  [`state.md`](state.md), [`../AGENTS.md`](../AGENTS.md).
- Navigation: `docs/nav_api.md`, `docs/nav_conventions.md`, `docs/nav_assumptions.md`,
  `docs/nav_imu_profiles.md`; tests `tests/test_nav_*.py`.
- AI: `docs/ai_api.md`, `artifacts/logs/ai/gate_a_report.md`, `artifacts/logs/ai/pilot_comparison.*`,
  checkpoints/logs under `artifacts/checkpoints/ai/**` and `artifacts/logs/ai/**`; tests
  `tests/test_nn_*.py`.
- Verification: `verification/protocol.md`, `verification/reports/**`,
  `artifacts/verification/**`; data manifests under `data/manifests/**`.
- Gate C/V reports and exact commands/seeds/config hashes will be linked here when final.

## 9. Gate C acceptance and protocol activation (2026-12-21)

Gate C was accepted by the orchestrator after the independent critic audit and lead approvals
(D046 v0.6 acceptance; D047 D039 pre-data equivalence; D048 D037-B conditional; D049 final Gate C
acceptance). The critic report (`docs/critic_report.md`, SHA-256 `591bdb55…`) and activation
re-audit addendum (`docs/critic_report_activation_addendum.md`, SHA-256 `6ed8e622…`) found no
Critical findings and no open Major findings; M-1 (AI diagnostic sign convention), M-2
(`--mode both` gate bypass and seed-guard hardening) and M-3 (real-pilot S1/S2 sensitivities)
were closed and re-audited. The activation-ordering event (a first activation at 01:02:22 before
the lead's safeguard hold, rollback, and clean activation at 01:04:00) is a documented process
deviation: no final-like or verification-seed runs/data occurred in the interval, the rollback
restored v0.5/flags false before the clean attempt, both attempts are preserved in
`verification/protocol_history/`, and the frozen target was not edited. The activated live
protocol is byte-identical to the frozen v0.6 target (`1c4f8064…`); approval/activation records
are under `verification/protocol_approvals/`. Gate V was authorized to start under the activated
v0.6 protocol and D039 equivalence rule after task-4 closure.

**DRAFT END — Gate V results and Gate M mechanism must be inserted before release.**
