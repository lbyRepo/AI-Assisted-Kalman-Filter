# Project state (live)

Last updated: 2026-12-20 (late evening, Asia/Singapore). Owner: orchestrator. This file is the live
coordination snapshot; `docs/contracts.md` is normative, `docs/decisions.md` records rationale.
Update this file at each gate and before handovers; do not remove history — append dated updates.

## Current phase

**Phase 2 — Gate N core certified; D029 Gate N addendum in progress; AI code started; verification
data-only work started.** The lead created `ai-engineer` and `verification-engineer` after the
orchestrator certified Gate N. `critic` is not yet created. Gate A production work (AI model/
training code) may proceed, but AI must **not launch its main training run** until the
orchestrator certifies the Gate N addendum (D029: per-seed constant turn-on bias stress draw).
Verification is restricted to data-only work until Gate C (critic acceptance); final DNN outage
claims wait for critic acceptance. Gate A remains the next production gate; Gates C, V, M follow.

**Gate N certification record (2026-12-20).** Orchestrator reviewed the nav-engineer report and
independently ran `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` → **67 passed in 54.95 s**.
Reviewed frames/mechanization/core/features/runners/simulator, finite-difference and outage/
no-call/hidden-freeze tests, baseline tuning/validation evidence, NEES/NIS evidence, and Allan
evidence. Gate N is **certified** (nav core, simulator, conventional baseline, differentiable
shell, features/outage interface). Recorded caveats/decisions: data-only init; GM driving-noise
PSD 2σ²/τ; primary conventional baseline bias PSDs deliberately tuned (1e4/30×GM), labelled
TUNED, tuned/validated only on seeds <10,000 with GM sensitivity preserved; gating disabled for
both; configured-origin ReferenceFrame; Earth-relative lever-arm rate; H gyro-bias sign
`+R[l_b]×`; F-matrix transport-coupling bug found and fixed; learned covariance is not a DLKF
output (D026).

**New user/lead requirements (2026-12-20):**
- D026: the paper's DLKF has no covariance P; verification makes no claimed-1σ/NEES/consistency
  claim for the learned filter. It must pass fully-aided tracking/no-divergence/no-drift only.
  Conventional MBKF gets NIS/NEES chi-square consistency. Internal learned diagnostic covariance
  is not a DLKF output.
- D027: the 50-run Monte Carlo validation ownership/plots belong to verification-engineer; use the
  grey/red/blue contract from SensorFusionDemo Lesson 4 (docs/references.md); 50 paired unique
  seeds, identical realization for both filters, per-seed redraw; recorded in the verification
  protocol/report; AGENTS.md is the durable role map.
- D029: per-seed constant turn-on bias stress draw approved (uniform ±0.02 m/s² accel,
  ±0.0002 rad/s gyro, in addition to GM + on/off; not a datasheet claim). nav-engineer is
  implementing, adding distribution/seed-determinism tests, updating docs, and re-running the
  conventional baseline validation on seeds <10,000. Gate N addendum must be certified by the
  orchestrator before AI's main training run; AI trains/validates on the same final distribution;
  verification records the final generator distribution. Verification seeds 10,000–10,004 /
  20,000–20,049 remain untouched.
- D028: AGENTS.md no-covariance sentence corrected; residual verification-brief covariance wording
  removed; AGENTS.md and docs/references.md linked from README/briefs and included in the
  coordination commit.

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
| Navigation | nav-engineer | running | Gate N addendum D029: per-seed constant bias, tests, baseline validation |
| AI | ai-engineer | running | Gate A code/smoke; main training blocked on Gate N addendum certification |
| Critic | critic | not created | Gate C after Gate A (lead creates) |
| Verification | verification-engineer | running | data-only pre-work; Gate V after Gate C |

Sibling-to-sibling messaging works (orchestrator ↔ nav-engineer verified).

## Gate status

| Gate | Requirement | Status | Evidence |
|---|---|---|---|
| Contracts v1 | frames/interfaces/scope frozen | **done (updated through D029)** | `docs/contracts.md`, `docs/decisions.md` |
| Gate N | nav core + simulator + tests + API | **certified**; addendum (D029) in progress | 67 tests passed; orchestrator review 2026-12-20 |
| Gate N addendum | per-seed constant bias distribution/tests/baseline revalidation | in progress | pending nav-engineer report; required before AI main run |
| Gate A | DNN + training + integration | in progress (code); main training blocked | — |
| Gate C | independent audit, no critical findings | not started | — |
| Gate V | open data, fully-aided, 50-trial 60 s outage, real pilot | data-only work in progress; final after Gate C | — |
| Gate M | mechanism/explanation, data sufficiency, final report | not started | — |

## Repository scaffold (created 2026-12-20)

```
docs/contracts.md          frozen contract (updated through D029)
docs/decisions.md          decision log D001–D029
docs/state.md              this file
AGENTS.md                  lead-owned durable five-role map (aligned per D028)
docs/references.md         external references incl. SensorFusionDemo Lesson 4 MC plotting contract
docs/briefs/**             role briefs (ai-engineer, critic, verification-engineer)
docs/nav_*.md              nav-engineer API/conventions/assumptions/IMU profiles
src/dlkf/nav/**            nav-engineer (Gate N) — implemented/tested
src/dlkf/nn/**             ai-engineer (Gate A) — in progress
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
- Learned filter must pass fully-aided tracking/no-divergence/no-drift before outage
  interpretation (D019 as revised by D026); no covariance/NEES consistency claim for it.
- 50-run Monte Carlo ownership and grey/red/blue plots: verification-engineer (D027); no
  covariance claim for the DLKF (D026).
- Per-seed constant turn-on bias stress draw in the final primary generator: uniform ±0.02 m/s²
  accel, ±0.0002 rad/s gyro (D029); both filters see the same draw; AI training must match.
- Paper's 8 h × 500-epoch and 9 h/2 h real-scale runs are not assumed feasible locally; report
  actual scale (D015, D020).

## Open coordination items

1. nav-engineer: implement D029 per-seed constant bias draw, distribution/seed tests, docs, and
   re-run baseline validation on seeds <10,000; report so orchestrator can certify the Gate N
   addendum before AI's main training run.
2. ai-engineer: build model/training code and smoke tests; wait for addendum certification
   before final data generation/main training; document loss weighting, CNN kernel/pooling,
   dropout placement, gain-head init/clipping, normalization buffers, 31- vs 30-D ablation.
3. verification-engineer: data-only work (i2Nav mirror subset download/manifests, timestamp/unit/
   frame audits, causal reference-free GNSS-velocity construction with within-epoch R
   cross-covariance, protocol draft). Do not run final DNN outage comparisons before Gate C.
   Record final generator distribution (D029) and grey/red/blue plot contract in protocol.
4. critic (not yet created by lead): after Gate A, audit D005/D006/D007/D024/D026/D027/D029 and
   the AI/verification evidence; critical findings block Gate V.
5. AGENTS.md is the durable role map; role/ownership changes require lead approval, a decision
   entry, and updates to AGENTS.md/state. Orchestrator corrects metadata only.

## Known risks / blockers

- Local compute: 8 h × 500-epoch training is GPU-class; Apple M4/24 GB, MPS lacks float64. Likely
  pilot-scale only; report honestly.
- The D029 addendum changes the simulation distribution; baseline Q tuning and AI training must
  be revalidated on the final distribution before main runs. There is a risk of schedule pressure;
  do not skip the addendum validation or claim paper-scale results.
- Official i2Nav access (OneDrive/Baidu) is login-blocked. The approved fallback (D030) is an
  independent mirror's six-sequence/~2.6 h subset (OEM7 positions only; upstream GPLv3
  academic-only terms; raw data stays gitignored and is not redistributed). The official
  calibration file may be missing; the lever arm then defaults to zero and is reported.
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
