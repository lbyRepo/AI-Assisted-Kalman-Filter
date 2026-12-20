# Project state (live)

Last updated: 2026-12-20 (evening, Asia/Singapore). Owner: orchestrator. This file is the live
coordination snapshot; `docs/contracts.md` is normative, `docs/decisions.md` records rationale.
Update this file at each gate and before handovers; do not remove history — append dated updates.

## Current phase

**Phase 1 — Navigation core and simulator.** nav-engineer is writing `src/dlkf/nav/**`, nav tests,
nav configs, `docs/nav_api.md`, and nav smoke/Allan CLIs. Contract v1.0 and API shape are frozen
(Sections 3, 4.4, 5 of contracts). AI-engineer, critic and verification-engineer are not yet
writing; the lead creates them at the gates.

Lead decisions received 2026-12-20 (recorded in D005/D006/D007/D024 and contracts):
- ai-engineer is created only after the orchestrator certifies Gate N.
- verification-engineer may be created immediately after Gate N for **data-only** work (download,
  timestamp/unit/frame audits, splitting metadata, deterministic causal GNSS-velocity construction,
  independent-reference checks). It must not touch `src/dlkf`, train/tune the DNN, or run final
  DNN outage comparisons before critic acceptance (Gate C).
- critic audits D005, D006, D007, D024 explicitly; paper text + Figure 3 both say (1,30), and our
  31-D choice is labelled an implementation extension, not a paper contradiction.
- D024: both filters consume the same GNSS-derived stream; derived velocity must be causal and
  reference-free, with noise/correlation represented in R or equivalent; position-only is a
  sensitivity only; no silent change to the learned 9×6 interface. If a fair zero-shot comparison
  is impossible, simulation remains the primary claim and i2Nav is a limited pilot.
- UrbanNav lacking RTKLIB is a documented limitation; i2Nav + simulation is sufficient for the
  first complete verification.

## Team / roles

| Role | Agent name | Status | Current assignment |
|---|---|---|---|
| Orchestrator | orchestrator | running | contracts, decisions, state, gate reviews, final synthesis |
| Navigation | nav-engineer | running | Gate N: shared torch core, frames, simulator, features, tests |
| AI | ai-engineer | not created | Gate A after Gate N |
| Critic | critic | not created | Gate C after Gate A |
| Verification | verification-engineer | not created | Gate V after Gate C |

Sibling-to-sibling messaging works (orchestrator ↔ nav-engineer verified).

## Gate status

| Gate | Requirement | Status | Evidence |
|---|---|---|---|
| Contracts v1 | frames/interfaces/scope frozen | **done** | `docs/contracts.md`, `docs/decisions.md` |
| Gate N | nav core + simulator + tests + API | in progress | pending nav-engineer report |
| Gate A | DNN + training + integration | blocked on N and agent creation | — |
| Gate C | independent audit, no critical findings | not started | — |
| Gate V | open data, fully-aided, 50-trial 60 s outage, real pilot | not started | — |
| Gate M | mechanism/explanation, data sufficiency, final report | not started | — |

## Repository scaffold (created 2026-12-20)

```
docs/contracts.md          frozen contract v1.0
docs/decisions.md          decision log D001–D025
docs/state.md              this file
src/dlkf/nav/**            nav-engineer (Gate N)
src/dlkf/nn/**             ai-engineer (Gate A)
configs/**                 nav/ai/verification configs
tests/**                   nav tests now; ai tests later; verification owns its own tests
scripts/**                 runnable CLIs
verification/**            verification-engineer
data/**                    raw downloads (gitignored) + manifests
artifacts/checkpoints/     trained checkpoints
artifacts/logs/            training/experiment logs
artifacts/verification/    verification predictions/metrics/figures
```

## Frozen decisions that affect current work

- NED nav / FRD IMU; `q_nb` Hamilton scalar-first; `δψ` NED with `R_true=Exp(δψ)R_hat`;
  `x=true−estimate`; feedback adds and resets.
- H = `[I6 0]` only when lever arm zero; nonzero lever arm uses exact Jacobian blocks (D004).
  Velocity lever arm uses Earth-relative body rate `ω_eb=ω_ib−R_bn ω_ie^n`; corrected
  `H_v,δb_g=+R_hat[l_b]×` after nav-engineer's derivation (docs updated 2026-12-20).
- Production init is data-only `align_gnss_aided`; reference only for loss/scoring and labelled
  test-only oracles (D005).
- 31-D LSTM primary = CNN scalar + 30-D causal features; 30-D ablation bypasses CNN (D006).
- Features are one-update-lagged/causal; `xpost` is pre-reset (D007).
- Raw windows/features to policy; AI owns normalization buffers (D009).
- 50 Hz primary, 1 s windows, direct GNSS PV (no RF), industrial ADIS16465 primary profile (D011–
  D013).
  Official ADIS16465 values: gyro BI 2°/h, gyro ARW 0.15°/√h, accel in-run bias stability
  3.6 µg, accel noise density ≈23 µg/√Hz; GM τ_c=100 s is an assumption; on/off step-bias
  parameters are nav-engineer choices to be documented/sensitivity-tested.
- Seed ranges: training <10 000, validation 9000–9999, verification 10 000–10 004 geometry /
  20 000–20 049 trial seeds (D016).
- Primary outage endpoint = 2D position RMS over the 60 s outage; reacquisition definition in
  contracts/D017.
- Learned filter must pass fully-aided before outage interpretation (D019).
- Paper's 8 h × 500-epoch and 9 h/2 h real-scale runs are not assumed feasible locally; report
  actual scale (D015, D020).

## Open coordination items

1. nav-engineer to deliver `docs/nav_api.md` exact signatures + gate report; orchestrator runs the
   gate and reviews. Then ask lead to create ai-engineer.
2. Decide and log on/off step-bias amplitudes/durations once nav-engineer proposes IMU profiles.
3. ai-engineer: adaptive loss weighting rule, dropout placement, CNN kernel/pooling, gradient
   clipping (if any) must be documented and frozen before the large run; 31- vs 30-D ablation.
4. verification-engineer: confirm i2Nav download path/OneDrive access; UrbanNav RTKLIB feasibility;
   GNSS position-only handling (D024); local-frame origin alignment (D023).
5. critic must audit D005/D006/D007 explicitly; these are deviations from the paper's apparent
   presentation and from an earlier init proposal.
6. Role briefs are written at `docs/briefs/{ai-engineer,critic,verification-engineer}.md`; send
   them with the agent creation messages. Verification data-only work starts after Gate N.

## Known risks / blockers

- Local compute: 8 h × 500-epoch training is GPU-class; Apple M4/24 GB, MPS lacks float64. Likely
  pilot-scale only; report honestly.
- i2Nav download is via OneDrive/Baidu (~large); only text files should be fetched. If access is
  blocked, verification must document and use whatever subset is obtainable.
- UrbanNav GNSS is RINEX without precomputed PV; obtaining PV needs RTKLIB or equivalent. If not
  feasible, UrbanNav is a documented limitation; i2Nav remains the pilot.
- i2Nav F9P positions have no velocity; derived velocity or position-only adaptation needed (D024).
- Paper's code and 42 h data are not public; no paper-scale real claim is possible.

## Handover protocol

- Before starting a new owner's write phase, orchestrator confirms the previous owner has stopped
  writing overlapping paths and has committed/left a clean gate report.
- Each specialist reports: files written, exact test commands, pass/fail counts, assumptions,
  open issues, and artifact paths. Orchestrator records results here and messages the lead at each
  gate.
- Critical findings are routed to the owning specialist with reproduction steps; critic re-audits.
