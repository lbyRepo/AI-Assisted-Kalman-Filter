# Data-preparation status — verification-engineer

Date: 2026-12-21 (Asia/Singapore), late update. Phase: data-only pre-work after Gate N and the
certified D029 addendum; **Gate A CERTIFIED (2026-12-21; 30-D primary per D040; evidence
`docs/reports/gate_a_certification.md`)** and Gate C active (**final Gate C acceptance PENDING the
critic's activation re-audit + orchestrator closure; no final runs**). **Protocol v0.6 is ACTIVE**
after clean activation at 2026-12-21T01:04:00+08:00: live `verification/protocol.md` is
byte-identical to the frozen target `V06_critic_review_1c4f8064.md` (SHA-256 `1c4f8064…`);
`V06_PROTOCOL_APPROVED=True`, `D039_NO_DRIFT_EQUIVALENCE_APPROVED=True`; approval records/activation
record authoritative (D041; temporary-gate_c safeguards; see
`verification/reports/gate_c_ordering_event_evidence.md`). v0.5 snapshot/hash preserved. **D038 failed at its pre-registered tuning stage and is closed; D032
remains the final frozen baseline** (SHA-256 `62ef439f…`; configs unchanged; no validation run).
**D040 freezes the 30-D checkpoint (SHA-256 `611d1e98…`) as the primary learned verification
checkpoint; 31-D (`1042e59d…`) is reported only as an ablation/sensitivity, with no separate
31-D 50-pair run; D006 is superseded for verification.** The v0.6 acceptance target is
**frozen for critic review (D041; `V06_critic_review_1c4f8064.md`, SHA-256 `1c4f8064…`) but not
accepted/in force**; it includes D036 split reporting/early smoke, D037
A/B, D038 failure/D032 final and the fallback diagnostic-gate amendment (tracking/no-divergence/
no-drift admissibility for both filters; conventional-MBKF NIS/NEES mandatory diagnostics;
original NEES failure/thresholds and D038 evidence preserved), D040 30-D primary, and the D039
no-drift equivalence wording as a **separate, inactive** §4.12. D039 is active under its own approval record; S3 is omitted per D044; D037-B is conditionally
approved (pending Gate C closure + learned real tracking-only gate) and has not been run. No final
DNN or real-pilot outage runs. This report
covers data acquisition, audit, choice of i2Nav measurement stream/R, the data-side protocol
status, and the D038 failure record; it does **not** contain final learned-filter results.

## 1. Files delivered

| Path | Purpose |
|---|---|
| `data/scripts/fetch_i2nav_robot.py` | Reproducible download from the approved mirror; writes `data/raw/...` (gitignored) and the manifest. |
| `data/manifests/i2nav_robot_manifest.json` | 24 files: URLs, mirror commit, retrieval timestamps, bytes, SHA-256, license/attribution, upstream metadata, unavailable sequences. |
| `data/scripts/audit_i2nav_robot.py` | Timestamp/rate/gap, unit/axis, lever-arm, truth-frame and GNSS-quality audit. |
| `data/manifests/i2nav_robot_audit.json` / `.csv` | Full audit results. |
| `verification/scripts/i2nav_prep.py` | Real-pilot preparation: 200→50 Hz decimation, causal GNSS velocity, 6×6 R, constant truth alignment, pilot windows. |
| `artifacts/verification/i2nav_pilot_prepared_metadata.json` | Per-sequence windows, alignment offsets, R matrices, noise parameters. |
| `verification/scripts/protocol_constants.py` | Frozen seed mapping, outage window, bootstrap seeds and thresholds. |
| `verification/scripts/mc_metrics.py` | Error/metric definitions, reacquisition, NIS/NEES, paired/cluster bootstrap, fully-aided gate. |
| `verification/scripts/run_sim_verification.py` | Simulation runner for the 50-trial fully-aided and outage experiments; supports batched groups (default 10) and a single-trial reference path; final outage runs require a passing fully-aided summary matching config/checkpoint hashes and the D040 frozen primary 30-D checkpoint (prepared; final runs pending Gate A/Gate C, v0.6 acceptance and the frozen inputs). |
| `verification/scripts/plot_mc.py` | Grey/blue/red Monte Carlo component plots, NIS/NEES diagnostic plots, boxplots and paired-difference plots; refuses a claimed sigma for the learned filter. |
| `verification/scripts/consistency_windows.py` | Windowed conventional-MBKF NIS/NEES diagnostics across seeds/windows from figdata. |
| `verification/scripts/plot_data_audit.py` | Data-audit sanity figures (truth/GNSS trajectory, GNSS−truth residuals, reported std) per sequence. |
| `verification/scripts/check_batch_equivalence.py` | Compares batched vs single-trial per-trial metrics/figure data. |
| `verification/reports/batch_runner_crosscheck.md` | Dev-seed batched-vs-single equivalence evidence. |
| `verification/tests/test_i2nav_prep.py`, `test_protocol.py` | Causal-velocity, R, decimation, frame-alignment, seed-mapping and protocol-contract tests. |
| `verification/protocol.md` (v0.5, current accepted; v0.4 snapshot in `verification/protocol_history/`) | Gate V pre-registration: D029 distribution, plotting contract, no-covariance DLKF label, claim separation, primary-independence/building00/window counts, D032 baseline freeze, D035 training/verification mismatch and thresholds. |
| `verification/protocol_drafts/protocol_v0.6_draft.md` (acceptance-target archive `V06_critic_review_1c4f8064.md`; SHA-256 `1c4f8064…`) | DRAFT FOR CRITIC REVIEW, not accepted: D036 split reporting/early smoke, D037 A/B, D038 failure/D032 final and diagnostic-gate amendment §4.13, D040 frozen 30-D primary / 31-D sensitivity (no separate 31-D 50-pair run), D039 §4.12 separate/inactive; v0.5 remains live. |
| `verification/protocol_history/d038_failure_evidence.md` | D038 pre-registration/tuning failure, D032 final, original NEES failure, evidence hashes. |
| `verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md` | Exact reviewed D039 draft archive (SHA-256 ae26d1df…); preserved separately for later D038 merges. |
| `verification/protocol_approvals/` | D039 and v0.6 approval templates/README only; no approval records; both flags false; `approval_guard` validates flags, accepted protocol/reviewed-draft hashes and approval records before v0.6 or D039 can be used. |
| `verification/protocol_history/` | Accepted v0.4/v0.5 snapshots and hashes, D036 smoke evidence, D038 NEES evidence. |
| `verification/reports/real_pilot_consistency_investigation.md` | Probable-cause record for the real-pilot conventional consistency failure (no tuning). |
| `verification/reports/final_run_plan.md` | Exact post-Gate A/C/v0.6 commands, v0.6 admissibility and D039 conditional guards. |
| `verification/reports/v06_gate_and_d039_guard.md` | Implementation note for critic review: v0.6/D039 approval guards, runner flags, gate behavior, metadata fields, tests. |
| `verification/reports/s3_quality_screen_omission.md` | D044 lead-approved S3 omission rationale and recording locations. |
| `verification/protocol_drafts/M3_real_pilot_sensitivities_worknote.md` | M-3 S1/S2 exact R constructions, flags, schedule, S3 omission, tests. |
| `verification/protocol_drafts/activation_procedure.md` + `verification/scripts/activate_protocol.py` | Prepared state-aware v0.6/D039 activation procedure/script (not activated; no data consumed). |
| `verification/protocol_history/pre_activation_snapshot_20261221/` | Pre-activation snapshot (live v0.5, constants, target/archives, approval state, key tests; no data). |
| `verification/reports/d039_sign_convention_note.md` | M-1 frozen-convention sign confirmation and critic evidence paths; target unchanged. |
| `verification/scripts/dev_seed_consistency_control.py` | Dev-seed conventional-MBKF NIS/NEES control (no learned filter, no verification seeds). |
| `artifacts/verification/smoke_sim/` | Labelled pipeline smoke test only (dev seeds 9001/9301, **zero dummy policy**, not a learned result, not verification seeds). |
| `verification/reports/real_pilot_consistency_investigation.md` | Real-pilot conventional consistency investigation and probable causes (no tuning). |

## 2. Acquisition status (D030)

- **Official portal blocked.** The official OneDrive folder link redirects to a Microsoft login
  page for anonymous access; Baidu Wangpan requires an account/client; the GitHub release has no
  dataset assets. Exact URLs and status are recorded in the manifest.
- **Approved mirror.** [hsuhernandez/Robust-MHE-Huber](https://github.com/hsuhernandez/Robust-MHE-Huber),
  commit `a37d9815b17c517b7acbed122339d0bb27d98dbb`: an independent academic repository that
  redistributes raw i2Nav-Robot text files. Mirror code is MIT; raw data retain the upstream
  **GPLv3 academic-only** terms. Raw files are gitignored and not redistributed.
- **Six of ten sequences obtained** (9,377 s truth ≈ 2.6 h; common IMU∩GNSS∩truth overlap
  8,397 s ≈ 2.33 h): `building00`, `building02`, `playground00`, `street00`, `street01`,
  `street02`. Missing: `building01`, `parking00` (not in mirror); `parking01`, `parking02`
  (upstream GNSS unavailable). The full 10-sequence/3.95 h set was not obtained.
- **Files:** ADIS16465 incremental IMU, OEM7 `.pos` (positions + std only), `groundtruth.nav`.
  No bags, LiDAR, camera, radar, odometry; F9P `.pos` is not in the mirror. 24 files,
  347.6 MB total; all SHA-256 verified (`data/manifests/i2nav_robot_manifest.json`).
- **Calibration:** official upstream `calibration/calibration.yaml` obtained from the official
  i2Nav repository (commit `2ffdca6`); lever arm `[0, -0.07, -0.365] m` FRD. The missing-
  calibration caveat is resolved. Only the six-sequence/mirror/license caveats remain.
- **No upstream text-file checksums exist** (`sha256sum.json` covers ROS bags only); our own
  SHA-256s and the sequence durations cross-check against the official sequence table.

## 3. Audit findings

Full numbers: `data/manifests/i2nav_robot_audit.json`.

- **Truth type:** `building00` MM/INS (independent of GNSS); the other five GNSS/INS (same OEM7
  receiver as the test GNSS → not fully independent of truth).
- **Timing:** all timestamps GPS SOW; IMU ≈200 Hz, no gaps; GNSS exactly 1 Hz, no gaps in span;
  truth 200 Hz, no gaps; `street00`/`street02` have one duplicate first truth timestamp (removed,
  keep last). GNSS spans are shorter than truth for `building02`, `playground00`, `street01`.
- **Units/axes:** IMU increments (rad, m/s) in FRD; gravity along −Z (≈−9.78 m/s²); static
  low-pass specific force matches truth-predicted `R_bn^T(−g)` with residual std
  0.001–0.13 m/s²; Z gyro vs truth yaw rate correlation 0.71–0.92; truth yaw vs velocity
  heading median 0.18–0.36°. Dynamic low-pass specific-force correlations are only 0.2–0.65
  (vehicle vibration/truth differentiation); no high-fidelity dynamic specific-force claim.
- **Lever arm:** calibrated lever arm reduces clean median Down GNSS-minus-truth residual from
  ≈−0.37 m (zero) to ≈0 for RTK sequences (building02: −0.002 m calibrated, −0.368 m zero,
  −0.733 m negated), supporting sign/axes.
- **GNSS quality:** `building00` is degraded (34.9 % of epochs outside 5 robust σ; long outlier
  intervals). `building02`, `playground00`, `street01` have later silent-degradation episodes;
  `street00`/`street02` are clean. These are reference-based audit findings, not inputs.
- **Start-up:** the robot is stationary 27–68 s after the first GNSS with arbitrary heading;
  hence the pilot starts at the first causal GNSS epoch with speed >1 m/s so `align_gnss_aided`
  uses the GNSS velocity heading instead of the yaw prior. NED origin remains the first raw GNSS
  epoch.

## 4. i2Nav measurement stream and R (D024/D031)

- GNSS is OEM7 positions + std only; velocity is the causal backward difference
  `v_k = (p_k − p_{k−1})/(t_k − t_{k−1})`, epoch 0 invalid, no future GNSS, no reference
  velocity, identical for both filters. Verified causal by test.
- 200 Hz incremental IMU is decimated to 50 Hz by summing four increments and dividing by the
  20 ms group interval (matches the 50 Hz model/feature configuration; leftover samples dropped).
- Lever arm is applied by the common filter core via `FilterConfig.lever_arm_body`.
- Constant 6×6 R uses p95 reported per-axis std over the 300 s window and includes the
  within-epoch p–v cross-covariance `R_pv = diag(σ²)/Δt`, `R_vv = 2 diag(σ²)/Δt²`. Residual
  cross-time correlation and velocity timing bias are documented limitations. Diagonal-R and
  position-only/velocity-inflated sensitivities are pre-registered; the learned 9×6 interface is
  unchanged. R does not affect the learned gain.
- Evaluation-frame alignment: one constant translation fixed at the first common GNSS/truth
  epoch using the lever arm and truth attitude at that epoch; reference truth is otherwise only
  for scoring, never for filter inputs/initialization.

## 5. Real-pilot pre-registration

- Qualified fully-aided set (metadata-only rule: first-300 s p95 horizontal std norm ≤ 0.15 m
  and vertical ≤ 0.25 m): `building02`, `playground00`, `street00`, `street01`, `street02`.
  `building00` (0.407 m / 0.732 m p95) is a separate independent-truth/degraded-GNSS stress
  pilot, not part of the pass/fail gate.
- Pilot window: 300 s from the moving start; score after 60 s burn-in; 6-D PV stream primary.
- **Primary independent evidence:** the simulation (independent simulated truth), not the real
  sequences. The five qualified real sequences use the same OEM7 receiver for test GNSS and
  GNSS/INS reference truth; treat them as an **integration/pilot check with a correlated-reference
  caveat**, not independent fully-aided confidence.
- **building00 stress sequence (descriptive only):** independent MM/INS truth but degraded GNSS
  (1,244 GNSS epochs / 1,243 s reachable at 1 Hz with no gaps, but 34.9 % of epochs outside
  5 robust σ of truth and long degradation intervals; first-300 s p95 horizontal std norm
  0.407 m, vertical 0.732 m). It permits a descriptive filter comparison against independent
  truth under documented degraded-GNSS conditions, including outliers; it does not permit a clean
  fully-aided error-floor/tracking pass/fail result or clean outage analysis, and is **not** used
  for the pass/fail gate.
- **Exact usable windows:** all six pilots have 300 s windows with 300/300 GNSS epochs used and
  full truth coverage of the 240 s scored window. Scored 50 Hz IMU epochs: building00 12,003;
  building02 12,003; playground00 12,000; street00 12,002; street01 12,003; street02 12,002.
  Totals: pilot 1,800 s (30 min), scored 1,440 s; qualified five 1,500 s / scored 1,200 s; stress
  building00 300 s / scored 240 s. Full common IMU∩GNSS∩truth overlap is 8,397 s. This is a
  limited pilot and must not be extrapolated to the paper's 2 h/9 h real claims.
- **Frozen treatment:** constant full 6×6 R with within-epoch p–v covariance, residual cross-time
  and velocity timing correlations documented, diagonal-R and position-only sensitivities
  retained. Gate V waits for Gate C, the frozen AI pilot-scale checkpoint/API, the final D032
  baseline, and critic/lead acceptance of v0.6; pilot-window selection and thresholds are frozen
  before results (changes logged and orchestrator-approved).
- Planned checks/sensitivities and thresholds are in `verification/protocol.md` §4–6.
- Real-pilot runner implemented; dry-run passes on all six sequences; D037 labels/guards added. D038 failed and D032 is final; the final real-pilot run waits for Gate A/Gate C, the frozen checkpoint and v0.6 acceptance; no final real-pilot outage run.

## 6. Protocol and claim separation (lead decisions; orchestrator data gate accepted 2026-12-20)

- Orchestrator accepted the data-only pre-work (data gate, 2026-12-20; verification tests now 68 collected, activated 67 passed + 1 state-aware skip). Protocol v0.4 SHA-256 ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a is preserved in `verification/protocol_history/protocol_v0.4.md`; v0.5 (SHA-256 66a56262…) remains preserved in `protocol_history/protocol_v0.5.md` and was the live accepted protocol before clean v0.6 activation (2026-12-21T01:04:00+08:00). v0.6 is now active (live byte-identical frozen target 1c4f8064…).
- `verification/protocol.md` v0.5 records the D029 certified distribution and seed streams,
  D030 subset, D031 R construction, the grey/red/blue Monte Carlo plot contract
  (SensorFusionDemo Lesson 4, MIT; see `docs/references.md`), the **no-covariance learned-filter
  label**, D017 reacquisition definition, NIS/NEES criteria for the conventional MBKF only, and
  the pre-registered thresholds.
- Claim separation: the 50-pair result uses the **AI pilot-scale** checkpoint and is labelled
  pilot-scale. The report must separate "implementation verified" from "the paper's
  learned-gain claim tested"; the critic audits training sufficiency. No multi-hour training
  extension is launched.
- **D032 baseline frozen** (orchestrator, 2026-12-20T15:36:14Z): `configs/nav_conventional.yaml`
  SHA-256 `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; incumbent
  `q_incumbent_a1e4_g30` retained; evidence
  `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`. Verification will
  not change this hash. **D038 failed at the pre-registered tuning stage, so D032 remains final**
  (no validation run; evidence `artifacts/logs/nav_d038_{prereg,tuning}.json`;
  `verification/protocol_history/d038_failure_evidence.md`). The v0.6 draft (for critic review,
  not accepted) proposes the D038 fallback diagnostic-gate amendment and preserves the original
  stronger-gate NEES failure/thresholds; D039 is separate/inactive.
- v0.5 adds the D032 baseline freeze hash, the D035 training/verification distribution mismatch,
  and the Gate A/Gate C status; no seed, window or threshold changed from v0.4.

## 7. Commands run

```bash
python3 data/scripts/fetch_i2nav_robot.py
python3 data/scripts/audit_i2nav_robot.py
python3 verification/scripts/i2nav_prep.py
python3 -m pytest verification/tests -q                      # 47 passed (protocol, no-drift, D-axis, v0.6/D039 approval guards)
python3 verification/scripts/plot_data_audit.py              # six data-audit sanity figures
python3 verification/scripts/consistency_windows.py ...      # windowed conventional NIS/NEES diagnostics
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py ... --dev-pairs ... --batch-size ...
python3 verification/scripts/check_batch_equivalence.py --dir-a ... --dir-b ... --out ...   # dev-seed equivalence
# labelled pipeline smoke test only (dev seeds, zero dummy policy):
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy zero --dev-pair 9001:9301 \
  --outdir artifacts/verification/smoke_sim
```

Environment: Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, torch 2.10.0, CPU float64. Verification tests now 68 collected (activated state: 67 passed, 1 state-aware skip; pre-acceptance refusal test not applicable once v0.6+D039 are active), including no-drift equivalence diagnostics, D-axis diagnostic, v0.6/D039 approval guards, D040 frozen-primary/no-31-D-50-pair, M-2 runner guards, M-3 S1/S2, m-5 covariance PD, m-6 caption, temporary-gate_c safeguards and activation-procedure tests.

## 8. Open items / blockers

- **Gate A certified 2026-12-21** (30-D primary checkpoint; 31-D ablation; evidence
  `docs/reports/gate_a_certification.md`); **Gate C active** (critic audit in progress); no final
  DNN/outage comparison has been run.
- D040 freezes the primary 30-D checkpoint: `artifacts/checkpoints/ai/pilot_30d/best.pt` SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779` (config hash `c220cb95…`;
  CNN bypass; 2,152,252 params). The 31-D checkpoint (`pilot_31d/best.pt` SHA-256
  `1042e59d…`; config hash `7e6d3717…`; 2,154,845 params) is reported only as an
  ablation/sensitivity, with no separate 31-D 50-pair run; both pilot results preserved and D006
  superseded by D040 for verification.
- D032 conventional baseline is final after D038's failed tuning; D038 is closed (result record
  SHA-256 `2a673a62…`; no validation run). Final numbers wait for Gate A, Gate C and
  critic/lead acceptance of v0.6. The v0.6 draft is for critic review; live protocol remains
  v0.5; v0.6/D039 approval flags are false with guarded records; D040 freezes primary 30-D.
- `run_sim_verification.py` now supports batched groups (default batch size 10) and a
  single-trial reference path. Dev-seed cross-checks (`verification/reports/batch_runner_crosscheck.md`)
  show bit-identical outputs for the zero policy and floating-point-equivalent outputs
  (max metric difference ~3.7e-14) with the in-progress 31-D pilot checkpoint (historical; D040
  primary is now 30-D); final equivalence will be repeated with the frozen primary 30-D
  checkpoint. No verification seeds were used for these checks.
- Real-pilot runner is implemented and dry-run-tested; the final real-pilot run waits for Gate
  A/C, the frozen checkpoint and v0.6 acceptance; D037 A/B labels/guards are in place.
- UrbanNav not processed (no RTK/RTKLIB-equivalent PV; documented limitation).
- The real-pilot fully-aided gate and NIS/NEES limitation interpretation are subject to
  orchestrator/critic confirmation (protocol §11).


## 9. Late updates (2026-12-20): D032 freeze, D035 mismatch, gate status

- **D032 frozen:** `configs/nav_conventional.yaml` SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb` (incumbent retained;
  R×2/R×0.5 NIS-ineligible; P0×4 failed validation). Evidence under `artifacts/logs/` and
  `docs/nav_assumptions.md`. This baseline is used unchanged for verification.
- **D035 training/verification distribution mismatch (explicit):**
  - AI pilot training: 100 windows × 60 s (1.67 h simulated), start at t=0 only
    (`start_mode: zero`, `start0_fraction: 1.0`), per-window geometry/trial seeds <9000,
    data-only `align_gnss_aided` at t=0, learned P0, zero initial biases/hidden; warm-up 20 s
    epochs 1–20, length ramp to 60 s by epoch 40; outages only from epoch 40 (U[10,30] s, 10 s
    start/5 s end margins); update stride {2,3,4,5} s; 80 epochs, batch 50, CPU float64.
    Validation: 120 s t=0 windows, seeds 9601–9606/9701–9706, fixed outage [60,90) s, stride 1 s.
  - 50-run verification: 300 s trajectories from t=0, same data-only alignment, D029 generator,
    GNSS noise/outage application, zero initial hidden; outage [120,180) s, stride 1 s;
    fully-aided check uses the same 300 s trajectories with no outage.
  - OOD risks: 300 s horizon 5× training; 60 s outage 2–6× training; late mixed-template
    manoeuvres from ~177 s unseen; update stride mismatch; hidden state must extrapolate 300 s;
    feature/state distribution after t>60 s is not represented. Data-only alignment was used
    throughout; mid-trajectory windows were dropped due to alignment-transient inflation
    (~166 m / ~314 m feature std vs ~3 m), not rescued with reference truth (see `docs/ai_api.md`
    §9).
  - Interpretation limit: the 50-pair comparison can only test whether this pilot-scale model's
    learned IMU correction/gain adaptation helps on out-of-distribution trials; it cannot support
    the paper's claims or paper-scale conclusions. Simulation remains the primary claim but is
    pilot-scale; the critic audits training sufficiency.
- **Batch runner:** batched and single-trial dev-seed paths agree to floating-point precision for both filters and modes. Frozen primary 30-D cross-check (dev pairs 9001:9301, 9002:9302; B=2 vs B=1): fully-aided max numeric diff 1.19e-15 / figdata 7.11e-15; outage max numeric 2.58e-14 / figdata 1.07e-14; comparison `artifacts/verification/batch_crosscheck/primary30d_b2_vs_b1.json` (pass=true). Historical 31-D in-progress check retained. Final 50-pair runs still wait for Gate C acceptance and protocol/approval activation.
- **Protocol v0.5** (live `verification/protocol.md`, SHA-256 `66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8`) was accepted by the orchestrator; v0.4 snapshot/hash preserved. No seed/window/threshold changed.
- **Gate status:** **Gate A certified 2026-12-21** (30-D primary per D040); **Gate C active**
  (critic audit in progress). **D038 failed and is closed; D032 is final.**
  No final DNN comparisons until Gate A certification, Gate C acceptance, v0.6 acceptance and
  the frozen primary 30-D checkpoint. v0.6 is authorized for critic review, not accepted; live
  protocol was v0.5 before clean activation; v0.6 is now active (live byte-identical target 1c4f8064…), D039 active, final Gate C acceptance pending critic activation re-audit.


## 10. D038 failure, D032 final, and v0.6 critic-review state

- **D038 failure/closure:** pre-registered consistency regrid on dev seeds (<10,000) failed at
  tuning; no candidate met NEES15 mean 11.25–18.75 and tail ≤0.005; tuning stopped before
  validation; **D038 closed 2026-12-21T00:22Z**; D032 remains final (SHA-256 `62ef439f…`; configs
  unchanged). Evidence: `artifacts/logs/nav_d038_prereg.json` (0ca9f2e3…),
  `nav_d038_tuning.json` (3b864407…), `nav_d038_result.json` (2a673a62…); original NEES
  failure/thresholds and component-ablation/no-defect evidence preserved in
  `verification/protocol_history/d038_failure_evidence.md` and §4.11.
- **Original stronger-gate evidence preserved:** D032 fails the original v0.5 conventional
  NIS/NEES gate (dev-seed 300 s 15-D NEES 41.40/62.21/31.44; real-pilot smoke NIS 2.94 / 9-D
  PVA NEES 112.8). No baseline covariance-consistency claim is made.
- **v0.6 active after clean activation (2026-12-21T01:04:00+08:00):** live protocol is byte-identical
  to `verification/protocol_drafts/V06_critic_review_1c4f8064.md` (target never edited); V06/D039
  approval records and activation record present; temporary-gate_c safeguards recorded; final Gate C
  acceptance pending critic activation re-audit + orchestrator closure. Archive: `V06_critic_review_1c4f8064.md`
  (SHA-256 `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`; recorded in
  `verification/protocol_history/README.md` and the approval template); it includes D036/D037, the D038 fallback diagnostic-gate amendment
  (§4.6/§4.9/§4.13: tracking/no-divergence/no-drift admissibility for both filters; conventional
  NIS/NEES mandatory diagnostics across seeds/window lengths; no learned covariance claim), D032
  final baseline, D040 frozen 30-D primary (31-D sensitivity only, no separate 31-D 50-pair
  run), and D039 §4.12 separate/inactive.
- **v0.6 approval guard:** `V06_PROTOCOL_APPROVED` default false; no v0.6 acceptance record;
  template in `verification/protocol_approvals/`. `approval_guard.load_v06_acceptance` requires
  critic review/Gate C + lead acceptance record, accepted live protocol v0.6 containing §4.13,
  reviewed-draft archive hash, matching accepted protocol hash and explicit
  `--admissibility-rule v0.6` on both runs. Run metadata records protocol version/hash,
  admissibility rule, v0.6 acceptance record, reviewed draft hashes and diagnostics.
- **D039/M-1 sign-convention note (critic MAJOR M-1):** the frozen target
  `V06_critic_review_1c4f8064.md` (hash unchanged) contains no positive-sign numeric slope claim;
  its §4.12 defines `e = true − estimate`. The AI 6-seed diagnostic's positive E value (+3.96e-4)
  was estimate−truth; the critic's independent 30-D frozen-convention run gives learned E mean
  −3.966e-4 m/s, CI [−7.70e-4, −7.13e-5] (N +8.72e-5); magnitudes/CI/TOST/equivalence unchanged,
  and the live v0.5 learned E-axis gate still fails. Evidence:
  `artifacts/critic/d039_analog_30d/` and `verification/reports/d039_sign_convention_note.md`;
  non-frozen working note updated; no target edits.
- **D039 separate/inactive:** exact reviewed draft archive
  `verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md` (ae26d1df…); flag false; no
  approval record; requires its own critic+lead approval before the formal 50-pair data, even if
  v0.6 is accepted. `--no-drift-rule equivalence` is guarded; default v0.5 criterion; original
  CI/magnitude always reported alongside; 6-seed analog diagnostic; D-axis diagnostic only.
- **Activation (2026-12-21):** clean activation at 01:04:00+08:00 after transparent rollback of a
  01:02:22 first attempt that completed before the lead HOLD; target 1c4f8064… never edited. V06
  approval/activation record carry the temporary-gate_c safeguard: `gate_c_accepted=true` is a
  TEMPORARY activation-authorization value; final Gate C acceptance remains contingent on the
  critic's activation re-audit and is recorded separately by the orchestrator; flag alone must not
  be cited as Gate C acceptance. First attempt/rollback evidence:
  `verification/protocol_history/activation_attempt_20261221T010222/`; clean attempt:
  `verification/protocol_history/activation_clean_20261221T010400/`; ordering evidence:
  `verification/reports/gate_c_ordering_event_evidence.md`.
- **Pending work:** final Gate C acceptance after critic activation re-audit. **No final
  50-pair/DNN or real-pilot outage runs until then**; D037-B conditional approval recorded in
  `verification/protocol_approvals/D037B_exploratory_approval.json` and not yet run. The labelled
  zero-policy smoke is preserved as D036 evidence and is not a Gate V result.


## 11. Gate C batch-2 findings closure (non-frozen; frozen v0.6 target 1c4f8064… unchanged)

No final 50-pair/real-pilot runs; no activation; target untouched.

- **M-2 (closed, awaiting critic re-audit):** `run_sim_verification.py` refuses final-like
  `--mode both` (two-step `--mode fully_aided` then `--mode outage --confirm-aided-gate`
  preserved); `is_final_like = not dev_specs`; every dev-pair geometry/trial seed must be
  <10000 (rejects 10000–10004/20000–20049 and any ≥10000); `--policy zero` without dev pairs is
  refused. Tests: `verification/tests/test_runner_guards.py` (4 tests) plus existing D040/outage
  guard tests.
- **M-3 (closed, awaiting critic re-audit):** `run_real_pilot.py` flags
  `--sensitivity {none,s1_diag_r,s2_pos_only}`. S1 = `R_metadata_diagonal` (R_pv=0, same
  variances); S2 = primary full R with R_vv ×1e6 (R_pp/R_pv retained; position-only/velocity-
  inflated). Both conventional-only; learned 9×6 unchanged and learned filter not run; outage+
  sensitivity refused; sensitivity outputs separate files/outdirs; scheduled in
  `final_run_plan.md` (S1/S2) with S3 omitted per lead-approved D044
  (`s3_quality_screen_omission.md`; approval metadata/run_info/summary). Tests:
  `test_real_pilot_sensitivities.py` (5 tests). Dry-runs on street00 pass; actual results Gate V.
- **m-1 (closed):** D038-pending metadata removed from `protocol_constants.py`,
  `consistency_windows.py`, `run_real_pilot.py`; D038 failed/closed, D032 final, NIS/NEES
  mandatory diagnostics/no baseline consistency claim.
- **m-5 (closed):** `mc_metrics.covariance_diagnostics` + gate `covariance_check` (conventional
  15×15 P_hist PD/min eigenvalue over full run and scored window; fails gate on non-PD/non-finite;
  learned required=False/no covariance claim). Dev smoke 30-D: min eigenvalue 4.26e-10 >0,
  covariance_pd pass. Tests: `test_covariance_pd.py` (2 tests).
- **m-6 (closed):** `plot_mc.plot_reacquisition` caption uses actual run counts (n/n_trials);
  dev-smoke caption test `test_reacquisition_caption_uses_run_count_not_hardcoded_50`.
- **m-2 config trace:** `ai_config_hash_trace` records run-recorded (30-D c220cb95…; 31-D
  7e6d3717…) and current-file (30-D fe054418…; 31-D 9f66056c…) hashes with comment-only note;
  checkpoint SHA-256 (611d1e98… primary) authoritative; no run refusal on file-hash difference.
- **Activation (prepared, not run):** target stays byte-identical 1c4f8064…; acceptance relies on
  approval records, activation record and run metadata; live copy would be byte-identical target.
  `activate_protocol.py --check/--snapshot/--activate`; pre-activation snapshot at
  `verification/protocol_history/pre_activation_snapshot_20261221/`; state-aware tests updated
  (`test_protocol.py`, `test_d039_approval.py`) without weakening guards; temp-root activation
  tests in `test_activation_protocol.py`. No approval records/flags true; no data consumed.
- **Evidence for critic re-audit:** `verification/reports/gate_c_batch2_fix_report.md` (mapping),
  `verification/reports/final_run_plan.md`, `verification/scripts/`, `verification/tests/`,
  dev-only artifacts `artifacts/verification/dev_check_m5/`, `artifacts/verification/real_sens_dry_s1/`,
  `..._s2/`, batch 30-D cross-check artifacts/comparison JSON.
