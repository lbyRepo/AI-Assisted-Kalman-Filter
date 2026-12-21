# AGENTS.md — DLKF GNSS/INS reproduction team

This repository reproduces and independently verifies Li et al. (2026), *Deep-Learning-Assisted
Kalman Filter for GNSS/MEMS IMU Integration in GNSS-Denied Environments* (local paper:
`shuoli_2026.pdf`). This file is the role and responsibility map. The authoritative technical
contract is [`docs/contracts.md`](docs/contracts.md); live gate status is in
[`docs/state.md`](docs/state.md); technical decisions and rationale are in
[`docs/decisions.md`](docs/decisions.md); each specialist's current brief is in
[`docs/briefs/`](docs/briefs/).

Every working agent must read this file, the contract, the current state, the decision log, and its
own brief before editing. If a brief and the contract disagree, the contract wins; the
orchestrator must record the resolution in the decision log.

## Working team and creation model

The **five working agents** are:

1. `orchestrator` — main coordinator
2. `nav-engineer`
3. `ai-engineer`
4. `critic`
5. `verification-engineer`

The root session (`lead`) is the sponsor and final approver; it is not a sixth working role. The
orchestrator writes the work briefs and owns the gate sequence. In the current runtime the
delegation-depth cap prevents an orchestrator session from creating children, so the lead creates
the orchestrator and, when the orchestrator requests a gate, the four specialist agents as its
children. The orchestrator remains the main coordinator and directs the specialists by message;
the ownership and reporting rules below do not change.

No agent may create an extra agent for a role, change a role's ownership, or bypass a gate. New
roles or boundary changes require lead approval, an entry in `docs/decisions.md`, and an update to
this file and `docs/state.md`.

## Ownership and responsibilities

| Agent | Owns (write) | Must not write | Primary gates |
|---|---|---|---|
| `orchestrator` | Plan, contracts, decisions, state, briefs, gate records, final synthesis; coordination docs | Production navigation/AI code, specialist tests, data, verification results | All gates; final report |
| `nav-engineer` | `src/dlkf/nav/**`, navigation configs, navigation tests, `scripts/nav_*.py`, navigation docs, simulation and mechanism-analysis code/evidence | DNN/training code, verification data/scripts, critic reports | Gate N; Gate M investigation |
| `ai-engineer` | `src/dlkf/nn/**`, AI configs/tests, AI docs, checkpoints and logs under `artifacts/` | Navigation core/simulator, verification data/scripts, critic reports | Gate A |
| `critic` | `docs/critic_report*.md`, issue/re-audit notes, `artifacts/critic/**` audit evidence | All production code, tests, data, checkpoints, verification results | Gate C; explanation review |
| `verification-engineer` | `verification/**`, `data/**` preparation scripts/manifests, `artifacts/verification/**`, verification reports | `src/dlkf/**`, simulator, DNN, checkpoints; may not tune the baseline or DNN | Data-only after N; Gate V after C |

Detailed ownership and acceptance criteria are in `docs/contracts.md` §1 and the specialist briefs.
Only one specialist writes production files at a time. Cross-ownership changes are requested
through the orchestrator and implemented by the owner; no agent patches another agent's files.

### `orchestrator` — main coordinator

- Maintains the plan, frozen interfaces, decision log, live state, work briefs, and gate records.
- Orders the work so previous owners have stopped writing overlapping paths before the next owner
  starts.
- Certifies gates from evidence, not from agents' claims. Rejects a gate with concrete findings.
- Keeps specialist contexts isolated: each receives a self-contained brief, relevant contracts,
  paths, and acceptance criteria, not the whole conversation. Uses the same specialist thread for
  fixes.
- Routes critical findings to owners, enforces critic/lead review, and synthesizes the final report;
  the final report must be traceable to configs, seeds, logs, and artifacts.
- Does not perform the navigation, AI, audit, or verification implementation itself. It may write
  coordination docs and correct metadata, but not silent production fixes.

### `nav-engineer` — navigation, simulation, and mechanism

- Owns frames, NED/FRD/WGS-84 conversions, strapdown mechanization, data-only alignment, the shared
  PyTorch filter core, the conventional 15-state loose GNSS/INS baseline, and the 9-state learned
  filter shell with differentiable hooks.
- Owns the simulator: 3-D trajectories, industrial ADIS16465-class IMU profile with Allan-derived
  ARW/VRW and stationary 1σ Gauss–Markov bias instability, on/off body-axis step bias, the D029
  per-seed constant turn-on bias stress draw (uniform ±0.02 m/s² accel / ±0.0002 rad/s gyro, in
  addition to GM and on/off; not a datasheet claim), GNSS PV, outage and update-stride
  scheduling, and seed metadata. BNO055-like is secondary.
- Exposes the feature/outage interface used by AI and verification. No DNN training or network
  implementation; no reference truth in inference paths; no DNN call or gain update during outages.
- Supports Gate N and, after verification, the Gate M mechanism investigation: diagnose whether a
  learned-filter result comes from IMU-error estimation, gain adaptation, initialization, leakage,
  or baseline data.
- Does not edit verification data/scripts, AI code/checkpoints, critic reports, or orchestrator
  contracts. If a nav API change is needed, records the request with a reproduction for the
  orchestrator.

### `ai-engineer` — learned filter and training

- Owns the CNN–LSTM policy, training loop, loss, inference adapter, checkpoints, and AI tests, using
  the navigation API rather than duplicating mechanization or filtering.
- Trains only on data/seeds allowed by the frozen manifests; validation uses separate seeds.
  Verification geometry/trial seeds are never used for training or model selection.
- Reference PVA may appear only in the loss (and separately labelled test-only correctness
  oracles); it must not enter policy inputs or inference features.
- Records exact architecture choices not specified by the paper (kernels, pooling, dropout
  placement, loss weighting, clipping, normalization buffers) and achieved training scale.
  A reduced run is reported as reduced, never as the paper-scale result.
- **Overfitting diagnostics are required for every trained model.** Produce training-vs-validation
  loss curves on directly comparable total and P/V/attitude definitions from the saved logs, with
  the epoch axis aligned, warm-up/length-curriculum/outage-phase changes and the selected best
  checkpoint marked. Quantify the training-validation gap, best-vs-final validation loss, and
  whether validation deteriorates while training improves. Distinguish classic overfitting from
  underfitting, a plateau, or a training/validation protocol-distribution mismatch; never infer
  overfitting from a single endpoint or use verification seeds. Save the figure, curve data,
  commands, and a concise verdict under `artifacts/logs/ai/<run>/overfit_check/` and report it to
  the lead; these are diagnostics and must not change frozen results without approval.
- Delivers reproducible training, inference integration through the nav runner, and Gate A
  evidence, including overfitting diagnostics. Does not edit nav, verification, critic, or
  orchestrator-owned files.

### `critic` — independent audit

- Is independent and read-only with respect to production code, tests, data, checkpoints, and
  verification results. Writes audit scripts/evidence and reports only; owners implement fixes.
- Audits frames and kinematics, covariance/measurement units, Jacobians and signs, lever arms,
  initialization, outage semantics, temporal causality, train/inference parity, seed leakage,
  baseline fairness, simulator/IMU fidelity, and claim traceability.
- Must explicitly audit the approved deviations: D005 (data-only initialization), D007 (causal
  one-update-lag features), D024 (i2Nav positions-only GNSS handling: causal, reference-free
  derived velocity, same stream for both filters, noise represented in R/equivalent), and D040
  (30-D primary is paper-consistent; 31-D CNN-scalar extension retained as ablation/sensitivity
  after the controlled pilot found the two statistically indistinguishable; D006 superseded).
- Reports findings by severity with reproduction steps. Critical findings block the next gate.
  Reviews the Gate M mechanism explanation and the final claim/limit statements.
- Does not fix code, retune the baseline or DNN, or accept “tests pass” without checking what the
  tests prove.

### `verification-engineer` — independent verification and data

- Owns open-data download/preparation and manifests, data sanity/frame checks, fully-aided tests,
  the 50-run Monte Carlo validation, the 60 s outage comparison, and the verification report.
- **50-run Monte Carlo ownership (Gate V, frozen):** verification-engineer owns the validation design, execution,
  analysis, and plots. Use the MIT-licensed reference
  [SensorFusionDemo Lesson 4](https://lbyrepo.github.io/SensorFusionDemo/#lesson-4) for the
  grey/red/blue Monte Carlo plotting language (source:
  [04-monte-carlo-validation.md](https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md)):
  light-grey individual run error traces, red filter-claimed 1σ from `sqrt(diag(P))`, and blue
  empirical 1σ across the runs. The user-requested post-release figures below use their own
  mapping; do not regenerate or recolor frozen Gate V figures. This owner records the reference and plot specification in the
  verification protocol/report.
- Paired design: 50 unique frozen seeds, each giving both filters the identical IMU, GNSS, initial
  state, and outage realization; redraw the constant turn-on bias (D029), GM/noise, and on/off
  schedule per seed. Seeds and trajectories used by verification are excluded from training and
  model selection.
- The learned filter has no covariance `P` in the paper’s formulation (it outputs a gain and IMU
  corrections only). Therefore it has no honest claimed-1σ red curve and no NEES. Show its grey
  individual traces and blue empirical 1σ, label the absence of covariance, and never fabricate a
  confidence or consistency claim for it. The conventional MBKF gets the full red/blue/NIS/NEES
  analysis.
- Must pass the fully-aided no-drift/error-floor gate for the learned filter before accepting any
  outage result. Do not require or claim covariance/NEES consistency for the learned filter (it
  has no covariance); the conventional MBKF gets the NIS/NEES consistency analysis. Uses data-only
  initialization and an independent reference for scoring.
- May prepare data and verification scripts after Gate N, but Gate V claims and final DNN outage
  comparisons require Gate C acceptance. It may not tune the baseline or DNN, modify
  `src/dlkf/**`, or use reference truth as an input.
- Reports negative results and unresolved issues. Every reported number must point to a config,
  seed, command, and artifact. Records exact data versions/checksums and limitations, including
  sensor mismatch and achieved scale.

#### User-requested supplemental comparison figures (post-release, 2026-12-21)

Owner: `verification-engineer`. These are supplementary illustrations derived from the frozen Gate V
50-pair primary evidence, not new verification endpoints. They must not change primary results,
consume new/other verification seeds, modify frozen artifacts, or alter the released final report.
Place scripts under `verification/scripts/`, outputs and captions under
`artifacts/verification/post_release_comparison/`, and record source hashes and commands.

1. **2-D horizontal trajectory comparison.** Use one representative frozen primary trial: trial 23
   (`trial_seed=20023`, `geometry_seed=10002`; chosen by the pre-declared closest-to-median paired
   outage-difference rule). Plot the local horizontal (N/E) truth track and the MBKF and DLKF
   trajectories on the same map with the same axes. Mark and annotate each filter's maximum
   horizontal error during the 60 s GNSS outage `[120, 180)` s and report the error at outage end.
   Prefer reconstructing the positions from frozen error artifacts plus deterministic truth. If a
   targeted visualization rerun is unavoidable, use the exact frozen seed/config/checkpoint, verify
   the frozen trial metrics reproduce, label it as illustrative, and do not change frozen artifacts.
2. **50-run horizontal-error plot (2 × 1 subplots).** Top `(2,1,1)` = DLKF; bottom `(2,1,2)` = MBKF.
   Overlay the 50 frozen primary runs' horizontal position-error magnitude versus time in grey and
   shade the outage `[120, 180)` s. The red line is the empirical 1σ across the 50 runs at each time
   (define the 2-D radial formula explicitly in the caption, e.g. the square root of the sum of
   sample N and E error variances). The blue line is the MBKF's model-claimed 1σ from its covariance
   matrix (e.g. the mean over runs of `sqrt(P_NN + P_EE)`), with the formula stated in the caption.
   Use a comparable scale across the two panels.

**Color mapping for these two new figures only:** grey = individual runs; red = empirical 1σ across
the 50 runs; blue = model-claimed 1σ. The historical Gate V figures keep their earlier
red-claimed/blue-empirical mapping and must not be changed. The learned DLKF has no covariance
matrix: do not fabricate a blue model-1σ line for it. Its panel shows grey+red and an explicit
annotation that DLKF has no covariance P/model-1σ.

## Gate order and handoffs

| Gate | Owner / evidence | Entry/exit rule |
|---|---|---|
| Contracts | `orchestrator` | Conventions, API boundaries, ownership, and seed policy frozen before implementation |
| Gate N | `nav-engineer`; orchestrator review | Frames, mechanization, simulator, conventional baseline, differentiable shell, feature/outage interface, tests, and Allan evidence pass |
| Gate A | `ai-engineer` | Model/training/inference integration passes smoke, causality, leakage, and reproducible-checkpoint checks; achieved scale stated |
| Gate C | `critic` | Independent audit complete; no unresolved critical findings |
| Gate V | `verification-engineer` | Open-data sanity, fully-aided pass, 50 paired trials with 60 s outage, real pilot/limitations, and report complete |
| Gate M | `nav-engineer` + `critic` review | Mechanism explanation (or diagnosis) and data-sufficiency conclusion accepted; orchestrator final synthesis |

The lead creates a specialist only after the orchestrator certifies the gate that admits it. After
Gate N the data-only verification pre-work may overlap AI training, but no two agents write
production files at once. Verification must not run final DNN outage claims before Gate C. The
orchestrator records every gate decision in `docs/state.md`.

## Non-negotiable technical rules

- Navigation frame is NED for positions, velocities, attitude errors, residuals, and measurements;
  the IMU/body frame is FRD. Raw IMU readings and bias states stay in FRD as the documented
  exception and are rotated consistently.
- Error state is `x = true − estimate`; attitude error is `δψ` in NED with
  `R_true = Exp([δψ]×) R_hat`; corrections are injected and the error state reset. One shared
  mechanization/filter core serves both filters.
- Production initialization must be data-only (`align_gnss_aided`). Reference PVA is only for loss,
  scoring, or explicitly labelled test-only correctness oracles.
- No DNN/policy call and no gain update during a GNSS outage; the last IMU correction is held.
  Causal features contain no future data and no current posterior that depends on the predicted
  gain.
- Conventional 15 states `[δp, δv, δψ, δb_a, δb_g]`; learned 9 states `[δp, δv, δψ]`, learned
  9×6 gain and 6-D body-axis IMU correction. Do not silently change the interface.
- Loosely coupled GNSS PV only; no raw pseudorange/RF path. 50 Hz IMU and 1 Hz GNSS are the
  primary defaults; the 30-D LSTM input (paper-consistent) is primary, with the 31-D CNN-scalar extension as a reported ablation/sensitivity (D040; D006 superseded).
- i2Nav-Robot GNSS has positions only. Any derived velocity must be causal (current and earlier
  GNSS epochs), reference-free, identical for both filters, and noise-modeled; never use reference
  velocity. UrbanNav RINEX needs a documented PV solution or is a stated limitation.
- Never pool different IMUs. The paper's real-data sensor is a BNO055; the required primary
  simulation is industrial-grade (ADIS16465-class). State this distinction in every interpretation.
- The paper's proprietary 42 h data, 8 h training set, and code are not available. Public data
  support a pilot; simulation supports the 50-seed claim test. Do not imply paper-scale training or
  real-world validation that was not performed.
- Report negative or inconclusive results honestly. Do not force the DNN to win, do not retune on
  test seeds, and do not present a reduced run as the paper-scale configuration.

## Reporting and context rules

- Specialists report to the orchestrator with files changed, exact commands, test counts/results,
  seeds, artifacts, assumptions, and open issues. The lead is involved at gates, blockers, and
  final approval.
- The orchestrator maintains `docs/state.md`; specialists do not edit orchestrator-owned docs.
- The critic's findings are routed by the orchestrator to the owning agent; the critic re-audits
  fixes before the next gate.
- Verification results go to the orchestrator and the owners for diagnosis. The critic reviews any
  claimed causal explanation. Only the orchestrator synthesizes the final report.
- Do not modify `shuoli_2026.pdf`. Do not change DSH configuration or agent-creation depth to work
  around runtime limits.

## References

- [README](README.md) — repository map and current quickstart.
- [Contracts](docs/contracts.md) — authoritative conventions, interfaces, acceptance gates.
- [Decisions](docs/decisions.md) — D001 onward, including D005, D006, D007, and D024.
- [State](docs/state.md) — live gates, risks, handoffs.
- [AI engineer brief](docs/briefs/ai-engineer.md), [critic brief](docs/briefs/critic.md),
  [verification engineer brief](docs/briefs/verification-engineer.md); nav-engineer's API and
  assumptions are in `docs/nav_api.md` and `docs/nav_assumptions.md`; external methodology is in
  `docs/references.md`.
