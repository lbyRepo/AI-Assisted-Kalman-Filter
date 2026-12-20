# Data-preparation status — verification-engineer

Date: 2026-12-20 (Asia/Singapore). Phase: data-only pre-work after Gate N and the
certified D029 addendum; no Gate C acceptance yet. This report covers data acquisition, audit,
choice of i2Nav measurement stream/R, and the draft pre-registration protocol. It does **not**
contain final learned-filter results.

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
| `verification/scripts/run_sim_verification.py` | Simulation runner for the 50-trial fully-aided and outage experiments (prepared; final runs pending Gate C and frozen checkpoint/config). |
| `verification/tests/test_i2nav_prep.py`, `test_protocol.py` | Causal-velocity, R, decimation, frame-alignment, seed-mapping and protocol-contract tests. |
| `verification/protocol.md` (v0.4) | Gate V pre-registration: D029 distribution, plotting contract, no-covariance DLKF label, claim separation, primary-independence/building00/window-count clarifications and thresholds. |
| `artifacts/verification/smoke_sim/` | Labelled pipeline smoke test only (dev seeds 9001/9301, **zero dummy policy**, not a learned result, not verification seeds). |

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
  retained. Gate V waits for Gate C, the AI pilot-scale checkpoint/API, and the frozen D032
  baseline; pilot-window selection and thresholds are frozen before results (changes logged and
  orchestrator-approved).
- Planned checks/sensitivities and thresholds are in `verification/protocol.md` §4–6.
- Real-pilot runner pending the AI API/checkpoint; the prep module and tests are ready.

## 6. Protocol and claim separation (lead decisions; orchestrator data gate accepted 2026-12-20)

- Orchestrator accepted the data-only pre-work (data gate, 2026-12-20; verification tests 18 passed).
- `verification/protocol.md` v0.4 records the D029 certified distribution and seed streams,
  D030 subset, D031 R construction, the grey/red/blue Monte Carlo plot contract
  (SensorFusionDemo Lesson 4, MIT; see `docs/references.md`), the **no-covariance learned-filter
  label**, D017 reacquisition definition, NIS/NEES criteria for the conventional MBKF only, and
  the pre-registered thresholds.
- Claim separation: the 50-pair result uses the **AI pilot-scale** checkpoint and is labelled
  pilot-scale. The report must separate "implementation verified" from "the paper's
  learned-gain claim tested"; the critic audits training sufficiency. No multi-hour training
  extension is launched.
- D032 baseline regrid is in progress on dev seeds <10 000 and must be frozen before Gate C;
  final Q/R/P0 values and SHA-256 are not hard-coded in the protocol.
- v0.4 adds the primary-independence statement, building00 descriptive-only stress status, exact
  window counts, and the Gate V preconditions (Gate C + AI pilot-scale checkpoint/API + frozen
  D032 baseline); pilot windows and thresholds are frozen before results.

## 7. Commands run

```bash
python3 data/scripts/fetch_i2nav_robot.py
python3 data/scripts/audit_i2nav_robot.py
python3 verification/scripts/i2nav_prep.py
python3 -m pytest verification/tests -q                      # 18 passed
# labelled pipeline smoke test only (dev seeds, zero dummy policy):
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy zero --dev-pair 9001:9301 \
  --outdir artifacts/verification/smoke_sim
```

Environment: Python 3.13.9, NumPy 2.3.5, SciPy 1.16.3, torch 2.10.0, CPU float64.

## 8. Open items / blockers

- Gate C has not occurred; no final DNN outage comparison has been run.
- AI pilot-scale checkpoint and `docs/ai_api.md` are not yet available; exact checkpoint path,
  SHA-256 and AI config hash must be recorded before final runs. The checkpoint loader path
  (`dlkf.nn.checkpoints.load_policy`) is present; the verification runner imports it.
- D032 conventional baseline regrid not yet frozen; final numbers wait for the freeze.
- `run_sim_verification.py` currently runs one trial per call (the per-trial code path is smoke
  tested); a batched 10-trial-per-geometry path is being prepared to reduce final runtime.
- Real-pilot runner not yet written; it will use the tested prep module and the AI checkpoint.
- UrbanNav not processed (no RTK/RTKLIB-equivalent PV; documented limitation).
- The real-pilot fully-aided gate and NIS/NEES limitation interpretation are subject to
  orchestrator/critic confirmation (protocol §11).
