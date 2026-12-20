# Deep-Learning-Assisted Kalman Filter for GNSS/MEMS IMU Integration — reproduction testbed and verification report

**Status: DRAFT (Gate C and Gate V accepted; Gate M mechanism finalization pending). Not a final result.** This report is owned by
the orchestrator and will be completed after Gate V/Gate M. Frozen contracts:
[`contracts.md`](contracts.md), decisions [`decisions.md`](decisions.md), live state
[`state.md`](state.md), role map [`../AGENTS.md`](../AGENTS.md).

Paper: S. Li, M. Mikhaylov, T. Pany, R. Menghani, N. Mikhaylov (2026), *Deep-Learning-Assisted
Kalman Filter for GNSS/MEMS IMU Integration in GNSS-Denied Environments*, NAVIGATION 73,
DOI 10.33012/navi.787 (local `shuoli_2026.pdf`).

## 0. Answers to the four required questions

1. **Does the implementation work?** **Yes**, at the implemented and independently audited
   scope. Gate N and its D029 addendum, Gate A and Gate C were certified; Gate C was accepted on
   2026-12-21 (critic report SHA-256 `591bdb55…` + activation addendum `6ed8e622…`). The 116
   navigation+AI tests (114 at Gate V plus 2 Gate M default-off hook tests) and the verification
   suite (69 collected: 68 passed + 1 state-aware skip after activation) pass; frame/mechanism/Jacobian finite-difference checks, ideal-replay tests,
   data-only initialization tests, no-policy-call and hidden-freeze tests, deterministic
   training/resume and checkpoint API/parity pass. Both filters pass the pre-registered 50-pair
   fully-aided admissibility gate under v0.6. The implementation reproduces the paper's DLKF
   mechanism, but the trained pilot model does not outperform the conventional baseline (below).
2. **Does the learned filter help during the 60 s GNSS outage?** **No — it is significantly
   worse in the gate-qualified primary experiment.** Across 50 paired trials on held-out
   trajectories, mean 2D outage RMS was **19.96 m** for the conventional D032 MBKF and
   **36.14 m** for the frozen 30-D learned pilot; paired mean difference learned − conventional
   **+16.19 m** (trial-bootstrap 95% CI **[10.56, 21.87] m**; trajectory-cluster CI
   **[9.64, 22.97] m**); the learned filter won **13/50** trials. The learned filter was already
   worse before the outage (aided 2D 0.635 m vs 0.217 m; fully-aided 2D 0.638 m vs 0.223 m;
   attitude 0.0280 vs 0.0046 rad), and secondary outage metrics (3D, velocity, attitude, peak/
   final error, reacquisition) all favour the conventional filter. This is an honest negative
   result for **this pilot-scale 30-D model under the OOD 60 s-outage/300 s-horizon protocol**
   (80 epochs, t=0-only 60 s training, D035), not a refutation of the paper's paper-scale claim.
3. **Why or why not?** The final mechanism is Gate M (section 5.4). Preliminary frozen-evidence
   analysis shows the learned filter's error is already larger before the outage (its attitude
   error grows over the 300 s horizon while the conventional filter's stays flat); the leading
   diagnosis is pilot-scale training inadequacy plus D035 distribution shift (1.667 h, 60 s
   t=0 windows, 10–30 s training outages vs 300 s/60 s verification), compounded by the learned
   filter having no bias states and a held 6-D correction through the outage. Training,
   implementation/leakage, baseline and structural contributors are being quantified under Gate
   M; no implementation or leakage defect has been found in the frozen evidence.
4. **What data is sufficient?** Simulation is sufficient to run the pre-registered 50-pair
   outage experiment and the mechanism test, at the stated pilot training scale; it cannot
   support a paper-scale (8 h × 500 epoch) learned-gain claim. Accessible public real data are
   six i2Nav-Robot sequences (~2.6 h of the upstream 10-sequence/3.95 h set) via the approved
   independent mirror (D030), not the official portal; these support a limited pilot only. In
   that pilot the learned filter fails its fully-aided tracking gate on all five qualified
   sequences (attitude > 0.04 rad), the conventional consistency diagnostics fail, and no
   gate-qualified real-pilot outage is available (D037-B not run). UrbanNav was not processed
   (RINEX→PV requires an external GNSS processor). The paper's 42 h real data, 8 h simulated
   training set and code are not public; the paper's 9 h/2 h real headline budget is not
   reproducible with open data.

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
M-1 errata D042). D039 was approved pre-data and activated for Gate V (D047/D049); both the
original v0.5 CI/magnitude result and the equivalence result were pre-registered to be reported,
and the formal 50-pair fully-aided run passed both for both filters.

## 4. Verification design (pre-registered; subject to Gate C)

- **Ownership:** the 50-pair Monte Carlo validation is owned by verification-engineer. 50 unique
  frozen seeds (trials 20 000–20 049) on five held-out geometries (10 000–10 004), one common
  sensor/GNSS/initial-state/outage realization per trial for both filters; per-seed bias/noise/
  on-off draws; no verification seeds in training/validation.
- **Primary endpoint:** 2D position RMS over the 60 s GNSS outage ([120,180) s of 300 s
  trajectories), paired learned − conventional; 3D RMS, final/peak error, velocity, geodesic
  attitude, reacquisition time, paired bootstrap CIs, trajectory-clustered sensitivity, win rate.
- **Fully-aided gate (accepted v0.6 + D039):** tracking/no-divergence/no-secular-drift for both
  filters; conventional NIS/NEES remain mandatory conventional-MBKF diagnostics (the original
  stronger NIS/NEES gate failed on D032 due to the unmodelled on/off steps; D038 could not fix it
  without degrading outage fairness, so accepted v0.6 records them as mandatory diagnostics and
  makes no baseline covariance-consistency claim). The learned filter has no covariance claim.
  D039 equivalence was activated before the formal 50-pair data; the original v0.5 CI/magnitude
  result is always reported alongside it.
- **Plots:** grey individual runs, blue empirical 1σ across 50 runs, red claimed 1σ
  `sqrt(diag(P))` only for the conventional MBKF; learned filter grey+blue only and explicitly
  labelled no-covariance. Source: SensorFusionDemo Lesson 4 (MIT; `docs/references.md`).
- **Real pilot:** limited, correlated-reference i2Nav integration check. Results: the learned
  filter fails its real-pilot fully-aided tracking gate on all five qualified sequences
  (attitude > 0.04 rad), the conventional gate fails on playground00 only (explained by the S2
  velocity-R sensitivity, not a retune), and the conventional NIS/NEES diagnostics fail badly;
  no gate-qualified real-pilot outage analysis exists and D037-B was not run because its
  preconditions were not met. building00 is a descriptive independent-truth/degraded-GNSS stress
  sequence; the five qualified sequences share the OEM7 receiver with their GNSS/INS truth. The
  primary independent fully-aided evidence is the simulation. D031 S1 diagonal-R and S2
  conventional-only position-only/velocity-inflated sensitivities were run; S3 quality-screened
  GNSS is omitted with lead-approved rationale (D044; raw GNSS primary; new causal screening
  rule out of scope).
- **Protocols:** live protocol is the accepted v0.6 target (`verification/protocol.md` SHA-256
  `1c4f8064…`; frozen target unchanged), with D046 v0.6 acceptance, D047 D039 pre-data
  equivalence, D048 D037-B conditional, D049 final Gate C acceptance, and activation records in
  `verification/protocol_approvals/`. The original v0.5 protocol and each analysis result are
  preserved and reported.
- **Baseline:** D032 frozen config `configs/nav_conventional.yaml`, SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; D038 was a failed
  pre-registered tuning attempt (no validation, no candidate met NIS+NEES; preserved as
  evidence; no further regrids).

## 5. Results

### 5.1 Gate evidence

- Gate N: 67 tests; D029 addendum: 71 tests; Gate A: 114 tests (independent rerun); Gate M
  default-off hook: +2 tests -> current navigation+AI suite 116 passed.
- Data gate: 18 verification tests at data acceptance; 66 tests at Gate C acceptance; final
  Gate V suite: 69 collected (68 passed + 1 state-aware skip) covering
  protocol/guards/M-2/M-3/plot/activation suites; six-sequence mirror manifest/audit.
- Gate C: **ACCEPTED 2026-12-21** (D049). Critic report `docs/critic_report.md` SHA-256
  `591bdb55…` plus activation re-audit addendum `docs/critic_report_activation_addendum.md`
  SHA-256 `6ed8e622…`; no Critical findings; no open Major (M-1/M-2/M-3 closed); activation
  re-audit 55/55; at activation 68 collected (67 passed + 1 state-aware skip), 69 after Gate V
  additions; 114 nav+AI tests at activation, 116 after Gate M hook tests. The first-activation/rollback
  ordering event (01:02:22–01:04:00) is audited as a documented process deviation with no final
  or verification-seed runs/data in the interval; records are preserved. v0.6 and D039 are
  activated (live protocol = frozen target `1c4f8064…`; approval/activation records in
  `verification/protocol_approvals/`).
- Gate V: **ACCEPTED 2026-12-21** (D053; task-5 completed, verification commit 93bee84, m-14
  corrections commit 62c5358). Report `verification/reports/verification_report.md` SHA-256
  `727975f1…`; summary `artifacts/verification/gate_v_summary.json` SHA-256 `355a67a4…`; critic
  consolidated Gate V audit `docs/critic_report_gate_v.md` SHA-256 `c9f5607c…` (93/93 checks;
  m-14 closed; no Critical/Major); 69 collected (68 passed + 1 state-aware skip); 116 nav+AI
  tests (114 at Gate V + 2 Gate M hook tests).
  Simulation 50-pair fully-aided + outage, consistency windows, plots, real-pilot primary and
  S1/S2 are complete and audited; D037-B not run; Gate M mechanism finalization pending. The first
  activation/rollback ordering event is documented in section 9.

### 5.2 50-paired-trial outage experiment (gate-qualified primary)

Design: 50 unique paired trials (geometry seeds 10000–10004, trial seeds 20000–20049; 5 held-out
geometries × 10), 300 s trajectories, GNSS outage [120,180) s, frozen 30-D primary checkpoint
`611d1e98…`, D032 final conventional baseline `62ef439f…`, activated v0.6 admissibility + D039
equivalence. Both filters passed the 50-pair fully-aided gate first (two-step `--mode
fully_aided` → `--mode outage --confirm-aided-gate`; same pairs/config/checkpoint/outdir); no
tuning and no 31-D 50-pair run.

**Primary endpoint: 2D position RMS over the 60 s outage.**

| quantity | conventional D032 | learned 30-D |
|---|---:|---:|
| mean 2D RMS | **19.96 m** | **36.14 m** |
| mean 3D RMS | 21.31 m | 38.18 m |
| mean velocity 3D RMS | 1.126 m/s | 1.935 m/s |
| mean attitude RMS | 0.00784 rad | 0.02031 rad |
| mean pre-outage aided 2D [60,120) | 0.217 m | 0.635 m |
| mean outage-end 2D (179–180 s) | 48.48 m | 86.31 m |
| mean peak 2D error | 49.64 m | 88.32 m |
| mean reacquisition time | 0.18 s | 1.60 s |
| trial wins | 37 | 13 |

Paired learned − conventional mean difference: **+16.19 m** (trial-bootstrap 95% CI [10.56,
21.87] m; trajectory-clustered 95% CI [9.64, 22.97] m); win rate **0.26** (13/50, trial CI
[0.14, 0.38]). The learned filter was worse in all five geometry clusters. Reacquisition median
was 1.0 s later for learned (0 censored). Zero policy calls occurred inside any outage; the
primary endpoint and secondary metrics all favour the conventional filter.

**Fully-aided 50-pair:** conventional vs learned 2D 0.223 vs 0.638 m; 3D 0.281 vs 0.782 m;
velocity 0.0544 vs 0.0905 m/s; attitude 0.00456 vs 0.0280 rad. Both pass v0.6 admissibility;
the original v0.5 no-drift check and D039 equivalence both pass for both filters. Conventional
NIS mean 6.55 is in band, but 15-D NEES mean 43.67/tail fraction 0.412 fails — reported as the
pre-registered mandatory diagnostic, not hidden (D032 remains the final baseline; D038 failed to
find a consistent fair replacement). The learned filter has no covariance or NEES claim.

**Consistency windows / plots:** conventional per-window NIS/NEES diagnostics are in
`artifacts/verification/mc/consistency_windows_*.json`; full-run conventional NEES and
outage-window NEES (65.16) are reported. Plots use grey individual runs, blue empirical 1σ and
red claimed 1σ only for the conventional MBKF; learned plots show grey+blue only with an explicit
no-covariance label. Artifacts: `artifacts/verification/mc/{fully_aided_sim_summary.json,
mc_outage_summary.json,run_info_fully_aided.json,run_info_outage.json,outage_trials.csv,
mc_paired_trials.csv,consistency_windows_*.json,plots/}`; commands/seeds/config hashes are in the
verification run_info files and Gate V report.

### 5.3 Real pilot (limited, correlated-reference i2Nav check)

Six sequences were run with the frozen 30-D checkpoint and no tuning; building00 is a
descriptive independent-truth/degraded-GNSS stress sequence and the five qualified sequences
(building02, playground00, street00, street01, street02) share an OEM7-derived reference.

- **Learned fully-aided tracking gate: FAIL on all five qualified sequences** because
  `attitude_rms_rad > 0.04` (building02 0.0763, playground00 0.0977, street00 0.0620, street01
  0.1549, street02 0.0541); learned 2D RMS passes (0.166, 0.070, 0.111, 0.189, 0.139 m vs
  conventional 0.140, 0.127, 0.119, 0.156, 0.141 m). building00 fails most checks for both
  (conv 2.042 m, learned 3.651 m).
- **Conventional fully-aided gate: 4/5 pass**; playground00 fails on attitude (0.8289 rad). The
  S2 velocity-R sensitivity (R_vv ×1e6, conventional only) makes all five conventional
  sequences pass (playground00 attitude 0.0159 rad), showing the primary failure is a
  velocity-R sensitivity/limitation, not a retunable defect.
- **Consistency (conventional, D024/D031 stream): FAIL** — NIS mean 61.60 (band 4.5–7.5),
  9-D PVA NEES mean 4394.77 (band 6.75–11.25), NEES tail 0.877; correlated OEM7 reference and
  unmodelled cross-time correlation caveats apply. No real-data covariance-consistency claim is
  made.
- **S1 diagonal-R** (conventional only, R_pv=0): NIS 36.42, NEES 2640.76/tail 0.773.
  **S2 position-only/velocity-inflated** (conventional only): all five qualified conventional
  gates pass, NIS 0.487, NEES 188.64/tail 0.766 (consistency still fails); learned filter not run
  and its 9×6 interface unchanged. **S3 omitted** per lead-approved D044.
- **No gate-qualified real-pilot outage** exists; **D037-B exploratory path was not run** because
  its preconditions (Gate C accepted + active protocol + learned real tracking-only gate pass)
  were not met. No real-pilot outage results are claimed.

Artifacts: `artifacts/verification/real_pilot/` and
`artifacts/verification/real_pilot_s{1_diag_r,2_pos_only}/`; `run_info_*` files record commands,
R modes, checkpoints/config hashes and labels.

### 5.4 Mechanism (Gate M — preliminary; final report pending)

Gate M is the nav-engineer's read-only mechanism investigation on the frozen Gate V evidence,
with critic pre-execution review and post-execution audit; it will quantify training adequacy/OOD,
learned-vs-true IMU errors, learned gain vs MBKF/K_init, baseline/known limitations and rule out
implementation/leakage, and explain why the fully-aided learned error is also worse. Preliminary
frozen-analysis findings (not yet the final Gate M conclusion):

- The learned filter is already worse before the outage: aided 2D 0.635 vs 0.217 m; outage-start
  attitude 0.0159 vs 0.0043 rad; its attitude error grows across the 300 s horizon (0.0126 →
  0.0221 → 0.0317 rad in 60–120/120–240/240–300 s) while the conventional filter stays flat.
- Training adequacy / D035 OOD is the leading working diagnosis: 1.667 h, 60 s t=0 windows,
  80 epochs, training outages 10–30 s vs verification 300 s with a 60 s outage and late
  manoeuvres. The learned 300 s/60 s validation analog (40.85 m; K_init 186.21 m) and 120 s/30 s
  analog (9.43 m) bracket the Gate V 36.14 m, so the result is consistent with distribution shift
  rather than a verification-seed anomaly.
- Structural contributors: the learned filter has no bias states and its 6-D IMU correction is
  held during the outage; checkpoint diagnostics show small correction-head biases, gains below
  K_init, and training selection dominated by unweighted position loss with attitude
  underweighted. D032's NIS is consistent but its NEES fails; D038 failed; this is a known
  baseline-model limitation.

The final Gate M evidence will report the confirmed intervention matrix (learned_normal, K_init,
freeze_gain, zero_correction, outage-only zero-held-correction, zero_policy, conventional; 6
dev/validation seed pairs, optional 5; same-seed 120 s/30 s contrast) and the hypotheses
supported/refuted. No retraining is part of Gate M; a longer retrain would require a separate
lead-approved pre-registered follow-up.

## 6. Data sufficiency

- Simulation can support the 50-run paired outage experiment and the mechanism test, at the
  stated pilot training scale; it cannot support a paper-scale (8 h × 500 epoch) learned-gain
  claim.
- Simulation supports the pre-registered 50-pair primary result (gate-qualified) and the Gate M
  mechanism test; the result is negative for the pilot model, so simulation does not support the
  paper's positive learned-gain claim at this scale.
- Accessible real data: six of ten i2Nav-Robot sequences via the approved independent mirror
  (≈2.6 h truth, ≈2.33 h common overlap; OEM7 positions only; ADIS16465), plus six-sequence
  calibration. Five have GNSS/INS truth derived from the same OEM7 receiver (correlated
  reference); building00 has independent MM/INS truth but degraded GNSS. UrbanNav (~1.7 h) was
  not processed because its RINEX GNSS needs a documented PV solution. The paper's 42 h real
  dataset, its 8 h simulation set, and its code are not public. Public data support a pilot, not
  the paper's headline 9 h/2 h real claims.
- The real pilot did **not** validate the learned filter: the learned fully-aided tracking gate
  fails on all five qualified sequences (attitude), conventional consistency fails, and D037-B
  was not run (no gate-qualified real outage). Real data therefore provide only a limited
  integration/consistency check, not a learned-outage validation.

## 7. Limitations and threats to validity

- Pilot-scale learned model (1.667 h, 80 epochs, 100×60 s t=0 windows); not paper scale.
- Out-of-distribution verification states/lengths/outages (D035); no representative claim. The
  learned filter is already worse before the outage (aided and fully-aided error), so an
  implementation/leakage defect is not the explanation; mechanism analysis is quantifying
  training adequacy, no bias states, held correction, gain/selection/loss-weighting and baseline
  contributors.
- 30-D vs 31-D selection on validation data only; 31-D sensitivity must not be read as a
  50-pair result.
- Learned filter has no covariance; no NIS/NEES/claimed-1σ claim for it.
- Conventional baseline NEES inconsistency over 300 s due to the unmodelled on/off step bias;
  D038 failed; D032 remains final and its NIS/NEES are reported as mandatory diagnostics under
  accepted v0.6; no baseline covariance-consistency claim.
- Real-pilot truth correlation, conservative 6×6 R, unmodelled cross-time correlation; NIS/NEES
  fail; no real-data covariance validation. The conventional gate fails playground00 under the
  primary R; S2 velocity-inflation makes all five pass, identifying the primary failure as a
  velocity-R sensitivity/limitation, not a retune. Learned real tracking fails attitude on all
  five; no gate-qualified real outage; D037-B not run.
- D039 no-drift equivalence was pre-registered and approved for activation before the 50-pair
  data; the original v0.5 CI/magnitude result is always reported alongside it; no post-hoc
  activation or threshold change.
- The i2Nav official portal was inaccessible; mirror/license caveats (D030). Raw data are not
  redistributed.
- The primary result is an honest negative for this pilot-scale 30-D model under the OOD 60 s
  outage / 300 s horizon; it is not a refutation of the paper's paper-scale claim. No retraining,
  architecture swap, threshold change or 31-D 50-pair run was performed. A longer retrain would
  require a separate lead-approved, pre-registered follow-up after Gate M.
- A first activation at 01:02:22 preceded the lead's safeguard hold; it was rolled back and
  re-activated cleanly with preserved records. The critic audited the interval (no final or
  verification-seed runs/data) and classified it as a documented process deviation (section 9).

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
- Gate V evidence: `artifacts/verification/mc/**` (fully-aided + outage + consistency windows +
  plots), `artifacts/verification/real_pilot*`, `verification/reports/gate_c_batch2_fix_report.md`,
  Gate V report and run_info files (exact commands, seeds, config/checkpoint/approval hashes).
- Gate C: `docs/critic_report.md`, `docs/critic_report_activation_addendum.md`; Gate V:
  `docs/critic_report_gate_v.md`; `artifacts/critic/**` (independent critic probes/reports).
- Gate M: `docs/nav_gate_m_plan.md`, `artifacts/logs/nav_gate_m_*`, final mechanism report (to be
  added after task-6), and critic review.
- Protocol approvals/activation: `verification/protocol_approvals/**`,
  `verification/protocol_history/**` (first attempt, rollback, clean activation, pre-activation
  snapshots).
- Gate V report and Gate M mechanism evidence/links will be added when finalized.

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

**DRAFT END — Gate V final report link, critic consolidated audit, and Gate M mechanism final
evidence must be inserted before release.**
