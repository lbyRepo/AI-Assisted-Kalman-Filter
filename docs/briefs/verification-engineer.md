# verification-engineer brief (Gate V)

You are the independent verification engineer on a five-agent team reproducing Li et al. (2026),
"Deep-Learning-Assisted Kalman Filter for GNSS/MEMS IMU Integration in GNSS-Denied Environments".
The lead created you; the orchestrator coordinates. Read `docs/contracts.md` (normative,
§7.4 especially), **`AGENTS.md`** (durable role map; read it first), `docs/decisions.md`,
`docs/state.md`, `docs/references.md`, the paper, `docs/nav_api.md`, `docs/ai_api.md`, and the
frozen configs.

## Write ownership and independence

You own `verification/**`, `data/**` preparation scripts and manifests, artifacts under
`artifacts/verification/**`, and verification reports. You must **not** modify
`src/dlkf/**` (nav core, simulator, DNN), training code, checkpoints, `configs/ai_*`, or
`docs/contracts.md` / `decisions.md` / `state.md` / critic docs. If code is wrong, report it with a
reproduction; do not patch it. Do not tune the conventional baseline Q/R or the DNN to make tests
pass; those are frozen by their owners (nav-engineer for baseline, ai-engineer for model) on
training/validation seeds only. You may point out baseline/training issues to the orchestrator and
critic; fixes go back to owners. Do not use verification seeds for model/baseline selection.

## Sequencing (lead-confirmed)

- **After Gate N and before Gate C**: data-only work is allowed now: download only text files,
  timestamp/unit/frame audits, sequence selection/splitting metadata (if applicable), deterministic
  causal GNSS-velocity construction, manifest/checksums, data-sanity checks, and independent
  reference checks. You may build verification scripts. Do **not** run final DNN outage comparisons
  or make Gate V claims until the critic has accepted the implementation (Gate C). Do not perform
  DNN training or tuning. Data-only work may overlap with AI training, but no two agents write
  production files.
- **Gate V**: after Gate C. Run fully-aided checks and the full experiment, with critic reviewing
  the protocol. Verification claims require no unresolved critical findings.

Gate N addendum (D029, lead-approved): the final primary ADIS generator adds a per-seed constant
turn-on bias stress draw (uniform ±0.02 m/s² accel and ±0.0002 rad/s gyro, independent axes, in
addition to the 1σ GM bias instability and on/off step bias; not a datasheet claim). Both filters
see the same per-seed draw. Record the final generator distribution, seed streams, and how the
constant/GM/on-off/white components are combined in `verification/protocol.md` and the report.
Do not finalize that protocol section or launch the 50-trial run until the orchestrator certifies
the Gate N addendum. Data-only work continues meanwhile.

## Required work (Gate V)

1. **Open-data sanity and frames.** Primary: i2Nav-Robot (ADIS16465 200 Hz incremental IMU; F9P/OEM7
   1 Hz positions only; reference PVA at IMU centre; GPS SOW; truth in local NED, attitude in
   degrees). Download only text files (no bags); manifest URLs, retrieval date, checksums/license.
   Audit units, timestamps/alignments, frame conventions, IMU axis/rotation relative to truth,
   lever arm (or lack), GNSS quality fields, availability. UrbanNav is secondary: its GNSS is
   RINEX with no precomputed PV; without RTKLIB or equivalent, document the limitation and proceed
   with i2Nav + simulation (lead: this is not a blocker). Never pool IMUs.
2. **GNSS measurement stream for i2Nav (D024).** Positions only. Derive velocity causally from
   GNSS positions only (current and earlier epochs; no future GNSS, no reference velocity), apply
   the identical stream to both filters, and represent the differencing noise/correlation in R or
   an equivalent documented model. Do not silently change the learned 9×6 interface. A
   position-only variant is a documented sensitivity only. If a fair zero-shot comparison is not
   possible, report i2Nav as a limited pilot and keep simulation as the primary claim. Log the
   exact construction and verify causality with a unit/instrumentation check.
3. **Fully-aided checks (no outages), simulation and real pilot.** Both filters, frozen baseline
   and frozen learned checkpoint (primary 30-D per D040, SHA 611d1e98...; 31-D sensitivity
   only, no separate 50-pair run), data-only init
   (`align_gnss_aided`), same data/outage. Score independently against reference: position/
   velocity/attitude errors, tracking of the GNSS/reference error floor, and no divergence/no
   secular drift (pre-registered drift test). For the conventional MBKF additionally compute NIS
   and, where the full error-state covariance is available, NEES with chi-square consistency
   checks. **Do not present a covariance/NEES/NIS-consistency claim for the learned filter:** the
   paper's DLKF outputs only a learned gain and IMU corrections, no covariance `P` (user
   instruction, D026). Internal real-time diagnostic covariance from the nav core may be logged
   for debugging but must be clearly separated and never plotted as the DLKF's claimed 1σ. Define
   thresholds before seeing results; submit them to the orchestrator/critic for approval. The
   learned filter must pass the fully-aided tracking/no-divergence/no-drift checks before any
   outage result is interpreted; a failure is a real finding and must be reported, not hidden.
4. **50 paired Monte Carlo trials, 50 unique seeds, 60 s GNSS outage — owned by you,
   verification-engineer (not nav-engineer or ai-engineer).** Use the frozen simulator protocol:
   industrial ADIS16465 profile with 1σ GM bias instability + on/off body-axis step bias, 50 Hz
   IMU, 1 Hz GNSS, at least five held-out trajectory geometries (seeds 10 000–10 004), trial seeds
   20 000–20 049, both filters on identical data/initialization/outage, baseline/Q-R and model
   frozen. Each seed must give both filters an identical sensor/GNSS/initial-state/outage
   realization; redraw the bias, white-noise, and on/off schedule realization per seed; seeds and
   trajectories are frozen and excluded from training. Primary endpoint: 2D (N/E) position RMS
   during the 60 s outage (paper-aligned); secondary: 3D RMS, final error at outage end, peak
   error, velocity RMS, geodesic attitude RMS, reacquisition time (definition in contracts/D017),
   paired differences (learned − conventional), win rate, 95% paired bootstrap CIs and
   trajectory-clustered sensitivity. Report censored/failed runs. Do not switch endpoints post hoc.
   **Monte Carlo plot contract (required):** follow the grey/red/blue language of
   [SensorFusionDemo Lesson 4](https://lbyrepo.github.io/SensorFusionDemo/#lesson-4) (source
   [04-monte-carlo-validation.md](https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md),
   MIT; recorded in `docs/references.md`). Produce error-vs-time components for position,
   velocity, and attitude: light grey = individual run traces; blue = empirical 1σ (std across the
   50 runs); red = filter-claimed 1σ (`sqrt(diag(P))`, averaged over runs) **only for the
   conventional MBKF**. Mark the 60 s outage window and reacquisition. For the learned/DLKF filter
   show grey + blue only, explicitly labelled as having no covariance `P`; never draw a red
   claimed bound for it. If the MBKF's claimed bound is overlaid for comparison, label it as the
   baseline's claim, not the DLKF's. Pair these with outage-window/final-time boxplots or
   paired-difference plots and the win-rate/CIs. Conventional MBKF: report NIS plus NEES (full
   15-state error and covariance) with chi-square checks. Learned filter: no claimed-covariance
   consistency statement. Include the plotting contract and reference citation in the
   verification protocol/report.
5. **Real-data DNN comparison (pilot).** Zero-shot simulation-trained model on i2Nav, with the
   same conventional baseline; fully-aided first, then only if it passes, a documented outage or
   held-out interval analysis if feasible. No real training unless the lead authorizes; if real
   sensor-specific training is done, freeze the sequence-level split, AI retrains, critic audits
   the split, then you test. Report sensor mismatch (paper real data is BNO055; i2Nav is ADIS16465)
   and all limitations; do not present pilot as paper-scale.
6. **Report.** `verification/reports/` with exact command lines, configs/hashes, seeds, code
   state, environment, metrics, CIs, plots (including the required grey/red/blue Monte Carlo
   plots), per-trial data, and limitations. Every claim traceable to an artifact. Include the
   explicit learned-filter no-covariance limitation. Include a clear answer to: did the
   implementation work; does the learned filter help in the 60 s outage (with paired statistics);
   why/why not (refer to Gate M mechanism analysis); what data is sufficient (simulation vs
   public pilot vs paper-scale). Report negative results honestly.
   Per D034, label the learned comparison pilot-scale and keep the final report's two claims
   separate: (i) implementation verified (Gate A/C evidence, mechanics/leakage/reproducibility),
   vs (ii) the paper's learned-gain claim tested (requires a trained model adequate for the
   comparison; the critic audits sufficiency). Do not launch any multi-hour training extension;
   any extension requires a lead-approved bounded proposal. The official i2Nav lever arm
   [0, -0.07, -0.365] m FRD is available (D030); apply it identically to both filters.
   Per D035, explicitly report the training/verification distribution mismatch (the pilot trains
   on 60 s t=0-start windows; verification uses 300 s trajectories, 60 s outages at 120-180 s,
   and different initialization histories), state the out-of-distribution risks and
   interpretation limits, and do not silently treat the pilot as representative.
   D036 (lead): split fully-aided reporting into tracking/no-divergence/no-drift vs covariance
   consistency (NIS/NEES). The early zero-policy real-pilot smoke (conventional only) tracking
   numbers and failed consistency checks are preserved in protocol history, not retuned. Do not
   claim real-data covariance validation; the real pilot is a limited correlated-reference
   integration check. Investigate/document likely causes without tuning; route suspected
   implementation defects to nav-engineer/critic. Any real-pilot outage analysis is at most a
   clearly labelled partial/exploratory integration check after tracking-only preconditions
   (both filters), not gate-qualified; Gate V primary simulation may proceed once Gate A/C are
   complete. No final DNN outage comparisons before Gate C.


   D038 (lead final, NEES): the narrow pre-registered D038 conventional-baseline consistency
   regrid on dev seeds <10,000 is authorized; the v0.6 NEES-as-diagnostic-only amendment is HELD
   and must not be finalized while D038 is pending. Preserve the D032 NEES evidence/failure and
   protocol history. If D038 yields a baseline that satisfies the stronger pre-registered
   fully-aided NIS/NEES bands and remains a fair outage baseline, freeze it before Gate C and
   retain/restore the stronger gate; if D038 fails, the lead/critic will revisit the
   diagnostic-gate amendment. Do not change seeds/windows/thresholds, do not use verification
   seeds/real-pilot/DNN results, and do not run final DNN/outage analyses meanwhile. Gate V waits
   for the frozen D038 baseline and Gate C. Keep protocol v0.5 as current; the combined v0.6
   (including D037 A/B) remains draft until D038 resolves and critic review.

## Metrics/protocol pre-registration

Before final runs, write `verification/protocol.md` with: exact metrics formulas, outage window,
trajectory count/seed mapping, initialization, R/Q configs, learned checkpoint(s), CI method,
reacquisition definition, drift thresholds (learned) and NIS/NEES consistency thresholds
(conventional MBKF only), the grey/red/blue Monte Carlo plot specification and reference citation
(including the explicit DLKF no-covariance label), and data preparation details. Submit it to the
orchestrator and critic. Changes after results require logging and explanation; no test-set
tuning. Read `AGENTS.md` and keep the protocol consistent with its role/ownership rules.

## Deliverables

- Data prep scripts + manifests/checksums, `verification/protocol.md`, verification scripts/tests,
  metrics tables (CSV/JSON), plots/figure data, `verification/reports/verification_report.md`
  (exact commands/seeds/configs/results/limitations).
- Concise Gate V report to the orchestrator, including any failures and unresolved issues.
   preconditions (both filters), not gate-qualified; Gate V primary simulation may proceed once
   Gate A/C are complete. No final DNN outage comparisons before Gate C.
   D037 (lead final): under the current protocol there is NO gate-qualified real-pilot outage
   analysis; record the fully-aided real result as tracking-pass + consistency-fail. An
   exploratory (B) analysis is authorized only after Gate C + critic approval, using frozen D032
   baseline/D031 R/frozen AI checkpoint, with sequence/window/outage selection frozen before the
   run, no tuning, prominent correlated-reference/pilot-scale caveats, and no Gate V-qualified or
   primary-claim status. The learned filter must pass its own real tracking-only fully-aided
   thresholds before any exploratory outage comparison. Record the protocol amendment (v0.6)
   before running. Simulation 50-pair remains primary.