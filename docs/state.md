# Project state (live)

Last updated: 2026-12-20 (late evening, Asia/Singapore). Owner: orchestrator. This file is the live
coordination snapshot; `docs/contracts.md` is normative, `docs/decisions.md` records rationale.
Update this file at each gate and before handovers; do not remove history — append dated updates.

## Current phase

**Phase 3 — Gate N core and D029 addendum certified; AI Gate A tests green + pilot training in
progress; verification data gate accepted (protocol v0.4); D032 baseline fairness regrid frozen.**
The lead created `ai-engineer` and `verification-engineer` after the
orchestrator certified Gate N. `critic` is not yet created. Gate A production work is under way;
AI main training is unblocked after the orchestrator certified the Gate N addendum (D029), but
the lead compute decision (D034) is: proceed with Gate A tests + the reduced pilot checkpoint,
do NOT start the 8 h × 500-epoch run; run the 50-pair verification with the pilot checkpoint and
label it pilot-scale. Verification is restricted to data-only work until Gate C (critic acceptance); final DNN outage
claims wait for critic acceptance. Gate A remains the next production gate; Gates C, V, M follow.
nav-engineer has completed the D032 conventional-baseline fairness regrid under D029 on
development seeds <10,000 (pre-registered grid/metric, select on tuning, confirm on disjoint
validation, incumbent retained and frozen; see the D032 freeze section). Gate A certifies mechanics, reproducibility, causality/leakage, and
integration; it is not a paper-scale training result (D034). After Gate A I must send the lead
pilot learning diagnostics and, only if needed, a bounded extension proposal (wall-clock cap +
expected value); no automatic multi-hour extension.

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
- D029: per-seed constant turn-on bias stress draw (uniform ±0.02 m/s² accel, ±0.0002 rad/s
  gyro, in addition to GM + on/off; not a datasheet claim). **Gate N addendum certified
  2026-12-20**: orchestrator independently ran 71 passed in 54.21 s; ADIS profile values confirmed;
  nonzero constant bias in the dataset; distribution/determinism/geometry-independence/stream-
  independence/shared-realization tests; D029 validation on 5 dev seeds (<10,000), verification
  seeds untouched; frozen baseline unchanged. AI pilot training is approved on this final
  distribution (D034: the 8 h/500-epoch run is not started). Verification records the distribution. Verification seeds 10,000–10,004 /
  20,000–20,049 remain untouched.
- D028: AGENTS.md no-covariance sentence corrected; residual verification-brief covariance wording
  removed; AGENTS.md and docs/references.md linked from README/briefs and included in the
  coordination commit.
- D030: official i2Nav portal login-blocked; approved six-sequence mirror subset (~2.6 h, OEM7
  positions only, ADIS16465) with academic-only/mirror/license/checksum conditions; raw data
  gitignored, not redistributed. Every reference updated to six sequences/~2.6 h. Official
  calibration file obtained via the mirror (upstream attribution): lever arm
  [0,-0.07,-0.365] m FRD; sign supported by the audit.
- D031: i2Nav pilot uses causal backward-difference velocity and a constant 6x6 R; must include
  the within-epoch p–v cross-covariance (or justify omission with error-bound evidence), report
  diagonal-R/position-only sensitivities, reference-free, identical for both filters; zero lever
  arm fallback not needed (calibration obtained, D030).
- D032: conventional-baseline fairness under D029 — lead-approved option (b): pre-registered
  candidate grid/metric, tuning seeds 9001/9002/9301/9302, disjoint validation 9004–9008/9304–9308,
  final config/hash frozen before Gate C, no verification seeds or 50-run outcomes; critic
  explicit audit. **Frozen**: incumbent retained; config SHA-256 `62ef439f...ddee2bb`; evidence
  in artifacts/logs and docs/nav_assumptions.md; see D032 baseline freeze section.
- D033: float32 training is not equivalent to the float64 reference (zero-policy 20 s: ~2 m vs
  ~30 m final position error; loss ~1.3 vs ~51.6). CPU float64 only for training/validation and
  verification; document for critic; no precision-optimization detour.
- D034 (lead compute decision): Gate A tests + pilot checkpoint now; do NOT start the 8 h/500-epoch
  run (~11.5 h at measured speed); 50-pair verification uses the pilot checkpoint, labelled
  pilot-scale. Gate A certifies mechanics/reproducibility/leakage/integration, not paper-scale
  learned-gain performance. After Gate A send pilot diagnostics + bounded extension proposal
  (wall-clock cap/value) for lead decision; no automatic extension. Critic must audit training
  sufficiency; final report separates implementation-verified from paper-claim-tested.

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
| Navigation | nav-engineer | idle at D032 freeze | available for Gate M mechanism analysis; D032 evidence frozen |
| AI | ai-engineer | running | Gate A tests + 80-epoch pilot on final D029 distribution; 8 h/500 run not started (D034) |
| Critic | critic | not created | Gate C after Gate A (lead creates) |
| Verification | verification-engineer | running | data-only pre-work; Gate V after Gate C |

Sibling-to-sibling messaging works (orchestrator ↔ nav-engineer verified).

## Gate status

| Gate | Requirement | Status | Evidence |
|---|---|---|---|
| Contracts v1 | frames/interfaces/scope frozen | **done (updated through D032)** | `docs/contracts.md`, `docs/decisions.md` |
| Gate N | nav core + simulator + tests + API | **certified**; addendum (D029) certified | 67 tests passed; orchestrator review 2026-12-20 |
| Gate N addendum | per-seed constant bias distribution/tests/baseline revalidation | **certified** 2026-12-20 | 71 tests passed; constant-bias dataset/tests/validation evidence; AI main training unblocked |
| Gate A | DNN + training + integration | **certified** 2026-12-21 (30-D primary; 31-D ablation/sensitivity; pilot-scale only) | docs/reports/gate_a_certification.md; 114 tests; 30-D checkpoint SHA 611d1e98...; 31-D SHA 1042e59d... |
| Data gate (data-only pre-work) | i2Nav mirror subset, audit/manifest/checksums/license, causal GNSS stream + full 6x6 R, calibration/lever arm, protocol v0.3, 18 verification tests | **accepted** 2026-12-20 | verification/reports/data_preparation_status.md; data/manifests/i2nav_robot_manifest.json; protocol v0.4; 18 passed (orchestrator re-run); v0.4 clarifications complete (SHA-256 ca084b6d...fba72a) |
| Gate C | independent audit, no critical findings; includes D032 baseline fairness audit | not started (critic not yet created) | — |
| Gate V | open data, fully-aided, 50-trial 60 s outage, real pilot | data gate accepted; D032 baseline frozen; waits for Gate C + AI checkpoint | — |
| Gate M | mechanism/explanation, data sufficiency, final report | not started | — |

## Repository scaffold (created 2026-12-20)

```
docs/contracts.md          frozen contract (updated through D032)
docs/decisions.md          decision log D001–D032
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
- **D040 supersedes D006**: 30-D LSTM input (paper-consistent 1×30) is primary; 31-D CNN-scalar extension is reported ablation/sensitivity only (no separate 50-pair). Earlier historical entries mentioning "31-D primary" are superseded.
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

1. nav-engineer: D032 done and frozen (config/hash in state and decisions); remain available for
   Gate M mechanism analysis and any nav-owned fixes requested by critic/verification.
2. ai-engineer: Gate A model/training; main training unblocked on the certified D029
   distribution. Deliver a verification-usable checkpoint; document loss weighting, CNN
   kernel/pooling, dropout placement, gain-head init/clipping, normalization buffers, achieved
   scale, and 31- vs 30-D ablation.
3. verification-engineer: data-only work (i2Nav mirror subset download/manifests, timestamp/unit/
   frame audits, causal reference-free GNSS-velocity construction with within-epoch R
   cross-covariance, protocol draft). Do not run final DNN outage comparisons before Gate C.
   Record final generator distribution (D029) and grey/red/blue plot contract in protocol.
4. critic (not yet created by lead): after Gate A, audit D005/D006/D007/D024/D026/D027/D029/D032
   and the AI/verification evidence; critical findings block Gate V. D032 baseline is frozen:
   config SHA-256 62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb,
   incumbent retained after pre-registered tuning/validation; evidence in artifacts/logs.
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
  calibration file was obtained via the mirror; lever arm [0,-0.07,-0.365] m FRD.
- UrbanNav GNSS is RINEX without precomputed PV; obtaining PV needs RTKLIB or equivalent. If not
  feasible, UrbanNav is a documented limitation; i2Nav remains the pilot.
- i2Nav OEM7 positions have no velocity; causal backward-difference velocity (with within-epoch
  R cross-covariance) is used (D031), plus sensitivity only variants.
- Paper's code and 42 h data are not public; no paper-scale real claim is possible.

## Handover protocol

- Before starting a new owner's write phase, orchestrator confirms the previous owner has stopped
  writing overlapping paths and has committed/left a clean gate report.
- Each specialist reports: files written, exact test commands, pass/fail counts, assumptions,
  open issues, and artifact paths. Orchestrator records results here and messages the lead at each
  gate.
- Critical findings are routed to the owning specialist with reproduction steps; critic re-audits.


## Data-gate acceptance (2026-12-20)

The orchestrator reviewed the verification-engineer's data-only pre-work and accepted the data
gate: 18 verification tests pass (`python3 -m pytest verification/tests -q`), six-sequence mirror
manifest (24 files, 347.6 MB SHA-256), upstream license/attribution, official calibration lever
arm, reference-frame/GNSS-quality audit, causal backward-difference velocity with full 6x6 R
(within-epoch p-v cross-covariance), and protocol v0.3. Conditions before Gate V (to be added as
protocol/report v0.4):
- The primary independent fully-aided/no-drift evidence remains the simulation. The five
  GNSS/INS truth sequences share the OEM7 receiver with the test GNSS (not fully independent);
  treat as integration/pilot with the correlated-reference caveat.
- building00 (independent MM/INS truth, degraded GNSS) is the stress sequence, not in the
  pass/fail gate; state what its GNSS availability allows.
- Keep the full 6x6 R with within-epoch p-v covariance and document residual cross-time/timing
  correlations; retain diagonal-R/position-only sensitivities.
- State exact usable window counts per sequence and that 300 s/60 s burn-in is a limited pilot,
  not extrapolated to the paper's 2 h/9 h claims.
- Gate V waits for Gate C, AI pilot-scale checkpoint/API, and the frozen D032 baseline; no
  post-result changes to window selection or thresholds.
Raw data remain under gitignored data/raw and are not redistributed; only derived
results/checksums/manifests are committed.

Protocol v0.4 update (2026-12-20): the verification-engineer added the required clarifications
(simulation primary independent evidence; correlated-reference caveat for five real sequences;
building00 descriptive stress sequence not gated; full 6x6 R + sensitivities; exact usable window
counts: 1,800 s pilot / 1,440 s scored, qualified five 1,500 s / 1,200 s, stress building00 300 s /
240 s; no extrapolation to 2 h/9 h; Gate V preconditions). Protocol SHA-256
`ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a`. Accepted; route to critic.


## D032 baseline freeze (2026-12-20T15:36:14Z)

D032 is complete and the conventional baseline is frozen: the pre-registered 11-candidate grid
on dev seeds selected P0×4 as tuning finalist, which failed the pre-registered validation
confirmation; the incumbent `q_incumbent_a1e4_g30` is retained. `configs/nav_conventional.yaml`
SHA-256 `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb` (unchanged from
the pre-registered base). R×2/R×0.5 were NIS-ineligible; all Q alternatives were within the 2%
protection margin or worse. Evidence: `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`
and docs/nav_assumptions.md. No verification seed, 50-run outage result or DNN result was used.
The 0.5×/2× step-bias sensitivity was not run. The critic must audit D032 explicitly.


## Gate A / D035 interpretation limits (2026-12-20)

Lead accepted the 60 s windows and t=0-only training starts **only as documented pilot
deviations**, not paper-faithful. Gate A report/docs/ai_api.md must state the training-window
initialization protocol vs the 50-run verification initialization, whether verification
states/lengths are OOD for the t=0-only 60 s training, evidence that data-only alignment was used
throughout (no reference PVA substitution to make mid-trajectory windows work), and the resulting
limits on interpreting the learned outage comparison. Verification must explicitly report the
training/verification distribution mismatch. 30-D ablation not launched; AI to send a bounded plan
after Gate A. Gate A certification requires an independent orchestrator test rerun and pilot
checkpoint/report review; then the lead creates the critic. D032 baseline SHA
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb` and decision are Gate C evidence.


## Protocol v0.5 and batch runner (2026-12-20)

Verification protocol v0.5 accepted (SHA-256
`66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8`; v0.4 snapshot preserved
under verification/protocol_history). No seed, window or threshold changed. v0.5 records the
D032 frozen baseline hash/evidence, a D035 training/verification distribution-mismatch section
(pilot trains on 100×60 s t=0 windows, 1.67 h, 80 epochs; verification uses 300 s trajectories
with a 60 s outage at 120-180 s; 5× horizon, 2-6× outage duration, unseen later manoeuvres, hidden
extrapolation, stride/timing mismatch; data-only alignment throughout and mid-trajectory windows
dropped with failed-alignment evidence, not rescued with truth), and Gate A/C preconditions.
Verification tests: 22 passed. A batch runner (per-geometry B=10) was cross-checked against the
single-trial path on dev seeds (<10,000) with a labelled in-progress pilot snapshot; equivalence
at machine precision, no performance interpretation. Final equivalence must be repeated with the
frozen Gate A checkpoint. No final DNN runs yet.


## D036 real-pilot consistency early warning (2026-12-20)

A zero-policy smoke on street00 (conventional filter only; no AI checkpoint; not a Gate V result)
passed real tracking thresholds (2D 0.119 m, 3D 0.203 m, velocity 0.043 m/s, attitude 0.0325 rad)
but failed pre-registered NIS (2.94 vs 4.5–7.5) and 9-D PVA NEES (112.8 vs 6.75–11.25) checks.
Lead guidance recorded in D036: documented limitation, no R/Q/baseline/threshold retuning;
split fully-aided reporting into tracking vs consistency; never call a tracking pass a fully
consistent pass; no real-data covariance validation claim; simulation remains the primary
independent consistency evidence; real pilot is a limited integration check with correlated
reference and conservative R. Verification to investigate likely causes without tuning and route
suspected implementation defects to nav-engineer/critic. Gate V primary simulation may proceed
once Gate A/C are complete; real-data conclusions are partial. Any real-pilot outage analysis is
at most a clearly labelled partial/exploratory integration check after tracking-only preconditions
(both filters), not gate-qualified; critic audits. No final DNN outage comparisons before Gate C.


## D037 real-pilot exploratory path (lead, 2026-12-20)

Gate-qualified status: NO real-pilot outage analysis under the current protocol. The real
fully-aided result is recorded as tracking pass + pre-registered consistency failure (NIS 2.94;
9-D PVA NEES 112.8; tracking 2D 0.119 m / 3D 0.203 m / velocity 0.043 m/s / attitude 0.0325 rad on
the labelled zero-policy smoke; to be re-reported with the frozen checkpoint and learned filter).
(A) is the gate-qualified status. (B) is authorized only as an explicitly non-gate-qualified
exploratory secondary analysis after Gate C + critic approval, using frozen D032 baseline, D031
R and frozen AI checkpoint, with frozen sequence/window/outage selection, no tuning, and
correlated-reference/pilot-scale caveats; it is not primary or Gate V-qualified. The learned
filter must pass the real tracking-only fully-aided thresholds before any exploratory outage
comparison; the conventional consistency failure does not waive that. Protocol amendment must be
recorded before running (v0.6). Simulation 50-pair remains primary.


## D038 NEES handling (lead, 2026-12-20; final: regrid authorized)

The frozen D032 conventional baseline passes NIS but fails 300 s fully-aided NEES on dev seeds
(15-D means 41.4/62.2/31.4; 9-D PVA 17.2/28.6/14.0; NIS 6.34/7.26/6.51); extraction matches
nav-engineer's 120 s evidence. Initial lead direction was to hold a diagnostic-only v0.6
amendment; the **final lead decision is option (1): authorize the narrow pre-registered D038
baseline consistency regrid on dev seeds <10,000**. Conditions: 15-state architecture unchanged;
Q/R/P0/(approved covariance) tuning only; pre-register grid, selection/tie-break, tuning seeds
9001/9002+9301/9302, validation seeds 9004–9008+9304–9308, 300 s fully-aided 60–300 s scoring,
NIS+NEES bands (NIS 4.5–7.5, 15-D NEES 11.25–18.75, 9-D 6.75–11.25, tail criteria) and
outage-fairness metrics/tolerance; no verification seeds (10,000–10004/20,000–20049), real-pilot
or DNN data; preserve D032 as history and supersede only if D038 validates both consistency and
outage fairness; stop and return option (2) if it cannot; freeze before Gate C. The diagnostic-only
v0.6 NEES amendment is HELD/not finalized while D038 is pending; if D038 succeeds, retain/restore
the stronger pre-registered NIS/NEES gate. Critic audits the full D032→D038 process. Gate A is
unaffected; Gate V waits for the frozen baseline and Gate C.


## AI pilot completion and Gate A evidence (2026-12-20)

AI pilot completed: 100×60 s training windows (1.67 h simulated), 80 epochs, 160 global steps,
batch 50, CPU float64, ~1171 s wall; final/best epoch 79; validation total unweighted loss
2.3709 at initial K_init-only epoch 0 -> 0.8283 at epoch 79. Final validation (120 s windows, seeds
9601-9606/9701-9706, 30 s outage [60,90)): aided 2D 0.673 m, aided 3D 0.809 m, velocity
0.0985 m/s, geodesic attitude 0.00954 rad; outage 2D 9.114 m, 3D 9.527 m, attitude 0.00909 rad.
Best checkpoint artifacts/checkpoints/ai/pilot_31d/best.pt SHA-256
1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757. Orchestrator independently
ran `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` -> 114 passed in 66.20 s. docs/ai_api.md
exists (pilot-results placeholder to be finalized by AI). 30-D ablation not run; bounded plan
(~20 min pilot config) to go to lead after Gate A; no launch authorized. No verification seeds
used in AI training/validation; D035 distribution mismatch documented in AI docs and verification
protocol v0.5. D038 baseline consistency regrid is pending and the final baseline will freeze
before Gate C; AI training is independent of baseline Q.


## Gate A review status (2026-12-21, awaiting 30-D ablation task-7)

Independent orchestrator rerun after task-2 completion: `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` -> 114 passed in 100.97 s (concurrent load; earlier 66.20 s); verification tests 34 passed in 3.66 s. Final best checkpoint loaded via `dlkf.nn.checkpoints.load_policy`: CNNLSTMPolicy eval/CPU float64, input_mode 31, params 2,154,845, forward shapes gain (2,9,6)/corr (2,6)/hidden (2,4,256), all finite; SHA-256 1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757. Seed audit: training geometry 2000–2099/trial 4000–4099, validation 9601–9606/9701–9706; only the `forbidden_verification_seeds` metadata list (not used) contains 10000–10004/20000–20049; data_manifest has no forbidden tokens. Gate A report/docs placeholder filled; D035 coverage and D038-pending baseline framing are present. Lead authorized the 30-D ablation (task-7, configs/ai_pilot_30d.yaml, same protocol/dev seeds, ≤25 min) and made task-3 certification blocked by task-7; Gate A is NOT yet certified and critic is not yet requested. Documented pilot limits remain: 60 s t=0-only windows, 60 s OOD verification, unseen late manoeuvres, 31-D extension vs paper's 30-D, 30-D ablation pending, no covariance/NIS/NEES claim for learned filter. Formal 50-pair fully-aided gate is verification's; the 6-seed analog's E-axis slope CI excludes zero (magnitude 3.96e-4 m/s vs 2e-3 m/s limit) and is a Gate V risk for the pre-registered no-drift criterion.


## D039 no-drift diagnostic (lead, 2026-12-21)

The 6-seed 300 s fully-aided analog showed the learned pilot's E-axis slope mean +3.96e-4 m/s, CI
[6.95e-5, 7.69e-4], excluding zero though magnitude << 2e-3 m/s and half-split drift passes. Lead:
do not change the criterion/protocol now; preserve as a diagnostic (not a formal 50-run gate
result), keep slope-CI/effect-size numbers, and flag the statistical-vs-practical significance
question for critic (Gate C task-4). Any clarification must be a documented pre-registered
amendment before the 50-run verification with critic/lead review. Gate A certification waits for
task-7 (30-D ablation) and, per the lead's latest instruction, D038 delivery before critic
creation. No computation changes.


## D039 update (lead, 2026-12-21)

Lead approved in principle a pre-data v0.6 equivalence-test amendment: the no-drift criterion
would be "95% CI of the mean OLS slope lies entirely within ±0.002 m/s per axis" while retaining
the |mean slope| ≤ 0.002 m/s magnitude limit; the original "CI contains 0" result and the
magnitude must always be reported. The 6-seed analog remains diagnostic. Verification may prepare
the draft; it must be reviewed by the critic and lead before the formal 50-run, recorded in v0.6,
and must not change any outcome if approved late. No criterion change is in force yet. Gate C
critic audit (task-4) includes this question.


## D039 draft review (lead, 2026-12-21)

Lead reviewed verification's v0.6 D039 §4.12 draft (protocol_drafts hash
ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46): equivalence test for N/E
mean OLS slopes over [60,300) s, equal-weight 50-trial mean, trial-level + trajectory-clustered
bootstrap CIs, |mean| ≤0.002 m/s and both CIs inside ±0.002 m/s; D descriptive only; original
"CI contains 0" result/magnitude always reported; 6-seed analog diagnostic. Approved in principle
with no changes beyond explicit approval flag after critic+lead review, draft hash/approval in
run metadata, and preserving v0.5; inactive until critic review/pre-50-run approval. Added to
Gate C task-4 and critic brief. Current gates unchanged.


## D038 pre-registration approved (2026-12-21)

Pre-reg approved before any grid run: `artifacts/logs/nav_d038_prereg.json` SHA-256
0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9; candidate-grid SHA
c288bb626889e6d7c1836158e380f3956d26ab7d422fd1a75d749a991847a222. 12 Q/R/P0 candidates,
15-state architecture, dev seeds tuning 9001/9002+9301/9302 and validation 9004–9008+9304–9308,
300 s fully-aided 60–300 s scoring, pooled NIS/NEES gates and tails, outage-fairness tolerance
(≤1.10× mean, ≤1.50× per-seed), 2% incumbent protection, tie-breaks, confirmatory validation,
fallback to option (2). Early diagnostic flag: no simple scaling tested on non-selection seed 9601
met both the NEES mean lower bound and ≤0.5% tail; the formal grid may fail. nav-engineer is
running tuning/validation; nav_conventional.yaml remains unchanged until a winning candidate is
validated. Gate A still awaits 30-D ablation (task-7); critic not yet created. The semantic
ablation (step-only 41.105 / no-step 7.151; no implementation defect found) is accepted as D038
evidence. D032 remains preserved.


## D038 result: failed tuning; fallback pending (2026-12-21 00:20)

Pre-registered D038 tuning completed on dev seeds 9001/9301, 9002/9302: no candidate satisfied
the NIS+NEES bands (NEES15 mean 11.25–18.75 and tail ≤0.005), so tuning stopped before
validation per pre-registration. D032 remains frozen and configs unchanged. Representative
pooled values: incumbent NEES15 41.574/tail 0.392/NIS 6.417; a15g3 11.259/0.0079; a10g3
12.592/0.0171; a10g3_pva2 12.368/0.0165; a6g3 14.896/0.0389; ×10 10.587/0.0133; ×30
7.719/0.0000; ×3 19.593/0.0961; p0×4 42.969/0.4047; R×2 NIS 3.395 (out); a10g3_r2 NIS 3.017.
Conservative Q also degrades outage (×10 mean 21.53 m vs incumbent 14.69 m). No implementation
defect (step-only 41.105/no-step 7.151). Evidence artifacts/logs/nav_d038_tuning.json. Option (2)
fallback (D032 frozen, NEES failure preserved, diagnostic-gate v0.6 amendment for critic/lead
review) is pending lead confirmation. No final DNN runs; 30-D ablation still running.


## D038 fallback confirmed (lead, 2026-12-21)

D032 is the frozen final conventional baseline (SHA 62ef439f...); no further regrids. D038 remains
a failed pre-registered tuning attempt (no validation) with evidence and no-defect/step-bias
finding preserved. Protocol v0.6 authorized for critic review: Gate V admissibility by
tracking/no-divergence/no-drift for both filters; NIS/NEES as mandatory conventional-MBKF
diagnostics across seeds/window lengths (no learned covariance claim; original NEES failure and
D038 evidence prominent). D039 equivalence wording remains separate/inactive until critic+lead
approval before the formal 50-run. Live protocol v0.5 remains; Gate V waits critic review and
Gate C. Gate A certification still follows task-7 only; 30-D ablation still running at last check.


## D038 closed (2026-12-21 00:22)

D038 finalized as failed tuning (no validation), task-1 completed; no navigation code/config
changed. D032 remains final at SHA 62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb.
Final hashes: pre-reg 0ca9f2e3...; tuning JSON 3b864407...; result record 2a673a62...; nav tests
71 passed. Tuning outage degradation: incumbent 14.693 m; a15g3 16.447 m; a10g3 15.895 m;
x10 21.529 m; x30 27.559 m. 15-D NEES tail was binding; no candidate passed. Fallback option (2)
confirmed; v0.6 diagnostic-gate protocol authorized for critic review; D039 equivalence inactive.
No validation artifacts. Standby for task-7/30-D, Gate A certification and critic.


## D040 architecture selection (lead, pre-verification, 2026-12-21)

30-D (paper-consistent 1×30) is now the PRIMARY verification candidate; 31-D (CNN-scalar extension)
is retained only as reported ablation/sensitivity with no separate 50-pair run. Rationale: paper
text+Figure 3 state 30-D; controlled identical-protocol pilots (100×60 s, 80 epochs, batch 50, CPU
float64, same dev seeds) are statistically indistinguishable on validation loss (31-D−30-D mean
−4.5e-4, 95% CI [−0.0783, 0.0604]) and all primary aided/outage CIs include 0; 31-D adds 2,593
params. Both results/checkpoints preserved. 30-D checkpoint primary:
artifacts/checkpoints/ai/pilot_30d/best.pt SHA 611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779;
31-D ablation SHA 1042e59d... . Selection used dev/validation only; no verification seeds.
D006 superseded. AGENTS/contracts/README/briefs updated; AI docs/gate report/pilot comparison and
verification v0.6 protocol/final_run_plan must be updated by owners (messages sent). The primary
50-run will use 30-D; 31-D sensitivity only.


## Gate A CERTIFIED (2026-12-21)

Gate A is certified by the orchestrator using the 30-D model as the frozen primary verification
candidate (D040; checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt SHA-256
611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779) and 31-D as reported
ablation/sensitivity (SHA 1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757; no
separate 50-pair run). Evidence: independent full tests 114 passed in 63.57 s; verification tests
47 passed; 30-D checkpoint loaded via API (input_mode 30, no CNN, 2,152,252 params, eval/CPU
float64, finite forward); 31-D loaded (input_mode 31, CNN present, 2,154,845 params); seed audit
clean (training 2000–2099/4000–4099; validation 9601–9606/9701–9706; no verification seed used;
forbidden ranges only in metadata); no reference-in-policy-inputs (truth-mutation test); no
policy call during outages/hidden freeze; deterministic/resume parity. Both pilots: 100×60 s
zero-start windows (1.667 h sim), 80 epochs, 160 steps, batch 50, CPU float64; 30-D wall 1355.5 s,
31-D 1171.4 s; paper-scale 8 h/500-epoch unexecuted. D040 selection on dev/validation data only;
D006 superseded. Certification record: docs/reports/gate_a_certification.md. Accepted limitations
persist: pilot scale, 60 s t=0 windows and OOD 300 s/60 s-outage verification, late manoeuvres
unseen, outage augmentation from epoch 40, no learned covariance/NIS/NEES claim, 6-seed E-slope
CI diagnostic, D032 final baseline/D038 failed, D039 inactive. Gate V waits for Gate C/critic
review; no final 50-pair/real-pilot outage runs before Gate C. Requested critic creation from the
lead; task-3 to be completed.


## Gate C active (2026-12-21)

Gate A certified and task-3 completed. `critic` exists and has claimed task-4 (Gate C,
in_progress); the lead assigned it. Orchestrator sent the full brief/path list to critic. Gate C
is the active gate; no final 50-pair or real-pilot outage runs until critic reports and critical
findings are closed. Current frozen facts: D040 30-D primary (SHA 611d1e98...) + 31-D ablation
(SHA 1042e59d...); D038 closed/failed and D032 final baseline (SHA 62ef439f...); D039 equivalence
inactive; protocol v0.6 draft for critic review (V06_critic_review_738b7f97.md, SHA 738b7f97...),
live v0.5 (SHA 66a56262...). Outstanding housekeeping: ai-engineer D040 relabeling of ai_api/gate
report/pilot comparison is still in progress (notified; critic to verify complete before final
Gate C report). Nav-engineer idle/available for fixes; verification-engineer holding final runs.


## Gate C critic plan and doc-relabel findings (2026-12-21 ~00:40)

Critic oriented and claimed task-4; ETA for full audit ~90–120 min, findings sent as found.
Findings so far:
- D040 relabeling incomplete: docs/ai_api.md (still "31-D remains approved primary", "31-D input is approved D006 extension", "31-D primary", "pilot 31-D (primary)" at L33/L128/L154/L420/L600/L611/L708), artifacts/logs/ai/gate_a_report.md L11, docs/nav_api.md L326, docs/nav_assumptions.md L19, verification/reports/data_preparation_status.md L196, docs/state.md L152 (fixed here). AI-engineer, nav-engineer and verification-engineer notified to relabel; orchestrator fixed state/AGENTS/contracts/README/briefs.
- Protocol v0.6 draft drift: current draft SHA ec2d812a... (D040 relabel + frozen-primary wording) vs archived critic-review 738b7f97...; verification asked to freeze an acceptance-target draft after all edits and report its hash; D040 supersedes the earlier target. No v0.6 acceptance until critic + lead review.
- Critic probes planned: independent frames/Earth/gravity/lever-arm/Jacobian finite-difference checks; PSD/Q units; truth replay; D005 reference instrumentation/mutation; D007 causality; outage no-call/hidden-freeze; D024 velocity causality/R cross-cov; D029 draws/stream independence/training seed audit; checkpoint loads/parity; D032/D038 pre-reg integrity/hashes; D039 math/approval guards; grey/red/blue/no-covariance plots; 50-pair design/admissibility. No production/test/data edits; only docs/critic_report*.md + artifacts/critic/**.
Gate C remains active; no final 50-pair or real-pilot outage runs until critic reports and critical findings are closed. Gate A certified; task-3 complete; D038 closed; D032 final; D039 inactive; D040 30-D primary.


## Protocol v0.6 acceptance target frozen (2026-12-21, D041)

Frozen target: verification/protocol_drafts/V06_critic_review_1c4f8064.md SHA-256
1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c (protocol_v0.6_draft.md
byte-identical); 50 verification tests pass. Contents: D040 30-D primary/31-D ablation; D038
closed/D032 final/fallback diagnostic gate; D036/D037; D039 separate/inactive. Guard flags false;
runner defaults v0.5, refuses unapproved v0.6/equivalence; final 50-pair runs require frozen 30-D
primary. Sent to critic for Gate C; no target edits after freeze without documented decision +
critic recheck. D040 relabel complete across AI/nav/verification/state (historical/initial-plan
mentions retained). Gate A certified; task-3 complete; Gate C active; no final runs.


## Dev-only 30-D batch cross-check (verification, 2026-12-21)

Frozen 30-D primary checkpoint cross-checked B=2 vs B=1 on dev pairs 9001:9301 and 9002:9302
(both fully-aided and outage modes, no verification seeds): numeric max diff ≤2.6e-14;
figdata max diff ≤7.1e-15. Evidence: artifacts/verification/batch_primary30d_b{2,1}/,
artifacts/verification/batch_crosscheck/primary30d_b2_vs_b1.json,
verification/reports/batch_runner_crosscheck.md. No final 50-pair/real-pilot outage runs.
Frozen v0.6 target untouched; live v0.5; flags false; 50 verification tests pass. Gate C
active; critic auditing. data_preparation_status now records Gate A certified and D041.


## Critic finding M-1 and D039 sign errata (2026-12-21)

Critic M-1 (Major, reporting-only): AI 6-seed analog computed estimate−truth instead of frozen
true−estimate. Frozen-convention slopes: 30-D E −3.9658e-4 m/s CI [−7.700e-4, −7.125e-5], N
+8.717e-5 CI [−1.963e-4, 3.568e-4]; 31-D E −3.9585e-4 CI [−7.696e-4, −6.954e-5], N +8.812e-5 CI
[−1.959e-4, 3.573e-4]. Critic independent 30-D: E −3.966e-4 trial CI [−7.70e-4, −7.13e-5],
cluster CI [−7.73e-4, −6.85e-5], N +8.72e-5; D039 equivalence would pass both axes (TOST
~1e-4), live v0.5 fails E. Magnitudes/TOST/equivalence/v0.5 result unchanged. AI is correcting
scripts/summaries/plots/docs and preserving originals; critic re-audits all AI error artifacts.
Frozen v0.6 target 1c4f8064… confirmed correct/no numeric sign and unchanged; D039 archive
unchanged. Other critic probes so far green. Critic dev-smoke 300 s outage (pair 9001:9301, not
Gate V): conv 2D 3.980 m vs learned 41.45 m, 0 policy calls inside outage; report as OOD/dev-smoke
context only. See D042.


## Gate C findings batch 2 (2026-12-21, routed; open)

Major (routed to verification-engineer; non-frozen scripts, no target edit):
- M-2 `--mode both` bypasses the fully-aided gate guard for final-like runs in
  `run_sim_verification.py` (only `--mode outage` checks `--confirm-aided-gate` + passing gate
  JSON). Fix: refuse `--mode both` for final-like runs or run the gate check between phases; add
  test; critic re-audit. Low effort; close before Gate V (and preferably before Gate C acceptance).
- M-3 D031/protocol §6 real-pilot sensitivities S1 (diagonal R), S2 (velocity-inflated/position-
  only conventional; learned interface unchanged), S3 (optional quality-screened) are not
  implemented/scheduled in `run_real_pilot.py`/`final_run_plan.md`. Routing: implement S1/S2 and
  schedule; S3 if feasible or lead-approved not-run rationale. Not a Gate C blocker per critic if
  fixed/recorded before Gate V; lead confirmation requested.
Minor (routed): m-1 stale D038-pending metadata in verification non-frozen code; m-5 add explicit
conventional-P PD/min-eigenvalue check to simulation gate; m-6 hardcoded `/50` caption; m-2 stale
D040 comments in AI configs and ai-engineer brief (brief fixed); m-3 final report counts/target
wording (fixed); m-4 frozen target historical status lines (D041/acceptance metadata; no target
edit); m-7 nav IMU doc arithmetic (nav-engineer); m-8 AI signed-error audit (M-1 scope).
M-1 scope expanded: `float32_vs_float64_check.py` signed error vectors also estimate−truth; AI to
correct/relabel, preserve originals, update hashes/docs. Internal `losses.py` estimate−truth is
sign-invariant squared/SmoothL1 loss only; no production/training change.



## D043 lead decisions on Gate C findings (2026-12-21)

Gate C acceptance bar: zero unresolved Critical **and** zero unresolved Major. M-1, M-2, M-3 must
be closed and critic-re-audited before Gate C acceptance. Minors affecting interpretation,
reproducibility or report accuracy must be closed; cosmetic minors may be carried only with named
owner + deadline before Gate V. M-2: fix `--mode both` guard bypass before Gate C. M-3: implement
S1 diagonal-R and S2 conventional position-only/velocity-inflated (learned 9×6 unchanged) with
tests/schedule before Gate C; S3 optional or lead-approved omission; results at Gate V. Frozen
v0.6 target 1c4f8064… unchanged. No final runs until Gate C acceptance and M-3 approved.
Status: m-7 nav doc arithmetic fixed (nav-engineer; committed); m-2 brief/final-report m-3 fixed
(orchestrator); M-1 fix/errata (AI, incl. float32 signed vectors and full AI error audit),
M-2/M-3/m-1/m-5/m-6 (verification), m-2 config comments/m-8 (AI) in progress. Critic full report
and re-audits pending.


## Gate C fixes in progress (2026-12-21 ~00:52)

Verification-engineer disposition/ETA (~40–50 min; non-frozen, target unchanged, no final runs):
M-2 refuse final-like `--mode both` + guard test (~10 min); M-3 add `--sensitivity
{none,s1_diag_r,s2_pos_only}` + `--conventional-r-mode` (S1 = R_metadata_diagonal; S2 = primary
full R with velocity block inflated, conventional-only, learned 9×6 unchanged; separate
outdirs/labels; tests/dry-run; schedule in final_run_plan) (~25 min); m-1 stale D038 metadata
(~5 min); m-5 conventional-P PD/min-eigenvalue check in simulation aided gate (~15 min); m-6
caption (~5 min). S3 optional; orchestrator recommends omission with documented rationale; lead
confirmation pending. AI M-1: analyze_pilot/compare_pilots now use truth−estimate; burnin
summaries regenerated in frozen convention (30-D N +8.717e-5/E −3.9658e-4; 31-D N +8.812e-5/E
−3.9585e-4); float32 signed vectors flipped; originals archived in
artifacts/logs/ai/errata_M1_estimate_minus_truth/originals; docs/hashes/errata finishing. m-7
closed. Critic full report/re-audits pending. D043 bar: zero unresolved Critical+Major.


## S3 omission approved (lead, 2026-12-21; D044)

S3 quality-screened real GNSS sensitivity omitted with lead-approved rationale: D031 requires
S1 diagonal-R and S2 conventional-only position-only/velocity-inflated; S3 optional and would add
a new causal quality-screening rule/scope. Raw GNSS remains primary. Verification to record the
omission explicitly in non-frozen final_run_plan/working/approval docs and Gate V report; frozen
v0.6 target unchanged; critic to confirm explicit. S1/S2 implementation/tests still required
before Gate C acceptance; no final runs.


## Critic classification/status (2026-12-21)

No Critical findings identified. M-1, M-2, M-3 are Major (gate/reporting integrity), and per D043
must be closed and re-audited before Gate C acceptance. Critic re-audit expectations: M-1 all AI
signed error/slope artifacts (frozen target unchanged); M-2 final-like `--mode both` refused or
gate check enforced + test, two-step `--confirm-aided-gate` path still works; M-3 S1 diagonal-R +
S2 conventional-only position-only/velocity-inflated flags, learned 9×6 untouched/not run,
scheduled, tests; S3 omission explicit. D032/D038/NEES independent probe: 44/45 pass (one probe
endpoint convention reconciled); independent NEES 15-D 41.397/62.209/31.445, 9-D
17.225/28.598/14.020, NIS 6.336/7.261/6.513; D038 pre-reg hashes/grid/12 candidates/dev-only/0
eligible/PD+finite/ablation/no validation/D032 preserved verified; D032 p0_x4 and incumbent
verified. Green: 114 nav+AI tests, 50 verification tests, 39/39 nav/Jacobian/replay, 33/33
D005/D007/outage/fairness, 70/70 AI/D040/checkpoints/seeds/relabel, 38/38 sim/D029/Allan,
38/38 D024/D030/D031/D036 data+smoke, 41/42 protocol/guards/no-drift/plots (1 = m-1 being fixed).
Full critic report follows closure/minor re-audit. No final runs observed.


## M-2 hardening and protocol-activation checklist (critic, routed 2026-12-21)

M-2 scope expanded (verification, non-frozen): validate all `--dev-pair/--dev-pairs` geometry/trial
seeds <10,000 (reject verification seeds); close the no-dev `--policy zero --trial-indices 0-49`
exemption (refuse zero-policy without dev pairs or treat any no-dev run as final-like/gate-
relevant); tests; critic re-runs guard probes.
Activation: current verification tests assert pre-acceptance state (v0.5 live; D039/v0.6 flags
false; no approval records). When v0.6/D039 are approved and activated, tests must be updated in a
state-aware/history-preserving way; keep frozen target byte-identical 1c4f8064… and rely on
approval records/run metadata as authoritative (or documented status edits + hash updates in
records/tests). Verification to prepare an activation procedure/script; no activation until lead
approves v0.6/D039. Proposed sequence: owner fixes → critic re-audit/Gate C report + v0.6/D039
recommendation → lead approvals → verification activation → critic activation re-audit → Gate C
acceptance → Gate V. Lead confirmation requested. S3 omission explicit in
protocol_constants (status omitted_per_D044); docs/final plan pending. No final runs.


## Lead approval workflow/conditions for v0.6/D039 (2026-12-21, D045)

Fixes → critic re-audit + full Gate C report with v0.6/D039 recommendation → lead approvals →
verification activation → critic activation re-audit → Gate C acceptance → Gate V. No blanket
pre-approval; approval only after full report verifies fixes, M-2 seed guard, S1/S2, explicit S3
omission, activation procedure. Conditions: target 1c4f8064… accurately records D040, D038
fallback/D032 final, D036/D037, S1/S2, D039 separate/inactive; S3 omission recorded explicitly in
decisions/state/protocol_constants/final_run_plan/approval metadata/Gate V report (target §6 treats
S3 as optional; no target edit); original v0.5 drift results mandatory; records/hashes explicit;
activation must not consume test data; pre-acceptance tests updated state-aware without weakening
guards; no final runs until Gate C acceptance. Target historical status lines recorded as
historical in approval metadata (D041). M-2 hardening included. Verification to provide
condition-by-condition mapping; critic verifies.


## Critic m-1 extension and config-hash traceability (2026-12-21)

Stale D038-pending wording routed to AI: docs/ai_api.md L614/L795/L852; gate_a_report.md
L273-274/L331/L354 (D038 failed/closed, D032 final, training unaffected); verification brief
stale D038 paragraph updated by orchestrator. Config comments under m-2 changed current AI config
file hashes: `configs/ai_pilot_30d.yaml` current fe054418… vs run-recorded/checkpoint run_config
c220cb95…; `configs/ai_pilot_31d.yaml` current 9f66056c… vs run-recorded 7e6d3717…; YAML values
equal (verified). Frozen target's run-recorded hashes are accurate; no target edit. Verification to
record both run-recorded and current-file hashes (comment-only note) in Gate V run_info/final
report; checkpoint 611d1e98 remains authoritative. `final_artifact_hashes.txt` has corrected burnin
and updated doc hashes; AI to refresh after final D038-wording edits; critic to verify.


## AI M-1/m-2/m-8 delivered pending critic re-audit (2026-12-21 ~00:56)

AI reports complete (committed ae0c53e): scripts/regenerated summaries/float32 vectors in frozen
`e=true−estimate` convention; errata archive
`artifacts/logs/ai/errata_M1_estimate_minus_truth/` (manifest SHA 980eefc7…); refreshed
`final_artifact_hashes.txt` SHA 0eef6526… (all shasum -c OK); 114 tests passed; no
training/checkpoint/src/frozen-target change. Corrected slopes 30-D N +8.717e-5/E −3.966e-4,
31-D N +8.812e-5/E −3.959e-4. Stale D038 wording and D040 config comments fixed; run-recorded vs
current config hashes documented. m-8 audit complete. Sent to critic for M-1 closure. Verification
M-2/M-3/m-1/m-5/m-6/activation still finishing; no final runs.


## Critic M-1/m-2/m-8 re-audit PASS; m-12 open (2026-12-21)

M-1/m-2/m-8 PASS on substance (85/86 checks): scripts truth−estimate; corrected slopes match
independent 30-D; float32 vectors/MSE; errata 19-entry manifest/hashes; old positive values only
labelled history; m-2 YAML equal/hashes documented; D038 wording clean. New minor m-12:
docs/ai_api.md quickstart uses verification seeds 20000/10000 — AI replacing with dev pair and
refreshing final_artifact_hashes; critic re-audit then M-1 closed. Verification M-2/M-3/minors
implemented in working tree; awaiting completion/docs/tests for critic final re-audit. No final
runs; target unchanged.


## Verification batch-2 fixes complete pending critic re-audit (2026-12-21 ~01:00)

Verification commit 71b74ce; independent rerun 66 verification tests passed (21.86 s); target
unchanged (V06 1c4f8064…, draft identical, live v0.5 66a56262…; flags false; no approval/
activation/final runs). Fix report verification/reports/gate_c_batch2_fix_report.md. Delivered:
M-2 (final-like `--mode both` refused; two-step preserved; dev-pair seeds <10000; no-dev
zero-policy refused; tests), M-3 S1/S2 (conventional-only; S1 R_metadata_diagonal; S2 R_vv×1e6
with R_pp/R_pv retained; learned 9×6 unchanged/not run; separate outputs; scheduled in
final_run_plan; tests/dry-runs), S3 omission explicit D044 (omission note/final plan/approval
template/run_info planned), m-1 D038 metadata, m-5 conventional-P PD/min-eigenvalue check
(dev smoke min eig 4.26e-10 >0), m-6 caption, config hash trace (run-recorded c220…/7e6d… vs
current fe054…/9f66…; checkpoint authoritative), activation_procedure.md +
activate_protocol.py (--check/--snapshot/--activate --confirm-lead-approval; not run) +
pre-activation snapshot + state-aware tests. AI m-12 fixed/committed 253a541. Sent to critic for
final re-audit/full Gate C report/v0.6-D039 recommendations. No final runs.


## Critic Gate C report delivered (2026-12-21)

`docs/critic_report.md` (903 lines, SHA-256 591bdb555c8ee4cdeab2ad33a1b290e3aef4116deedaa701bc78959ad3716c7f;
evidence artifacts/critic/, 46 files) delivered on committed tree verification 71b74ce, AI 253a541,
target 1c4f8064… unchanged, live v0.5, flags false, no approvals/activation/final runs.
Status: NO Critical findings; NO Major findings remain open (M-1/M-2/M-3 CLOSED after re-audit);
Gate C recommended for ACCEPT subject only to (a) m-3 draft test-count line in docs/final_report.md
(fixed: 66 verification tests) and (b) activation re-audit if v0.6/D039 activated before Gate C
acceptance. Re-audit results: M-1 closed (errata 19 entries, hashes; 87/87 probe; 114 tests);
M-2 closed (61/61 probe; 66 tests; guards); M-3 closed (S1/S2 conventional-only, learned 9×6
untouched; independent dry-runs; S3 omission explicit; 66 tests). Probe totals: nav 39/39,
filters 33/33, sim/D029 38/38, AI/D040/M-1 87/87, D032/D038/NEES 45/45, D024/D030/D031/D036 38/38,
protocol/guards/M-2/M-3/plot 61/61, D033/D039 stats 6/6; 114 nav+AI + 66 verification tests; no
final-like seed use. Recommendations for lead: APPROVE v0.6 (incl. §4.13 D038 fallback), APPROVE
D039 §4.12 equivalence for pre-data activation (conditions: records/flags before formal data;
original v0.5 result/magnitude always reported; D-axis descriptive; frozen sign convention; no
post-hoc activation), APPROVE D037 exploratory (B) conditionally. m-3 fixed; awaiting lead
approvals, then verification activation, critic activation re-audit, Gate C acceptance, Gate V.
No final runs.


## Lead formal approvals for v0.6/D039/D037-B (2026-12-21; D046-D048)

v0.6 accepted at 1c4f8064… incl. §4.13 (D046); D039 §4.12 equivalence approved for pre-data
activation (D047); D037 exploratory B conditionally approved (D048); D040/D005/D007/D024/D026/
D027/D030/D031/D036 endorsed; S3 omission D044 accepted; m-3 accepted. Activation authorized
with no test data; verification activating now per activation_procedure.md. Guard nuance:
V06 approval record requires gate_c_accepted=true; it will carry notes that Gate C was recommended
by critic report SHA 591bdb55…, lead approved v0.6/activation on 2026-12-21, and final Gate C
closure follows the critic activation re-audit. Critic standing by for activation re-audit; Gate V
and final runs remain blocked until Gate C acceptance.


## Lead safeguard on guard representation (2026-12-21, pre-activation)

Before activation, lead accepts `gate_c_accepted=true` ONLY as a temporary activation-authorization
value, explicitly recorded in the V06 approval record and ACTIVATION_RECORD/activation metadata:
critic report SHA 591bdb55… recommends acceptance; lead approval of v0.6/D039 recorded; final Gate C
acceptance remains contingent on critic activation re-audit; no final-like/verification-seed runs
between activation and final closure; flag alone not cited as Gate C acceptance. Verification
notified; critic to audit wording + no runs; final Gate C acceptance recorded separately after
re-audit. No final runs.


## Activation ordering transparency (2026-12-21 01:02)

Verification's first activation completed at 01:02:22 before the lead's safeguard HOLD arrived
(live v0.6 target copy, flags true, V06/D039 records present). No final-like/verification-seed runs
occurred. Verification is rolling back to pre-activation state (v0.5 live, flags false), preserving
the first attempt + rollback in protocol_history, adding the exact temporary `gate_c_accepted`
safeguards to the V06 approval record notes, ACTIVATION_RECORD/activation metadata, activation
script/validation and tests, then re-activating cleanly and rerunning tests. Target 1c4f8064… was
never edited. Critic to audit the first attempt/rollback/re-activation and confirm no runs between
initial activation and final closure. No Gate V/final runs. This interval will be documented in
the final report.


## Activation-ordering explicit Gate C audit item (lead, 2026-12-21)

Lead requires critic activation re-audit to verify: (a) no final-like or verification-seed runs
during first activation/rollback; (b) rollback restored v0.5/flags false before clean attempt;
(c) first attempt + rollback preserved in protocol_history/records; (d) clean activation carries
exact temporary-activation-authorization wording; (e) frozen target unchanged. Current rollback
state: live v0.5, flags false, first-attempt approval JSONs present, protocol_history/
activation_attempt_20261221T010222 + pre_activation_20261221T010222+0800 preserved, no
ACTIVATION_RECORD.json. If confirmed: documented process deviation, not data/technical defect.
No final runs until final Gate C acceptance.


## Clean activation complete — critic activation re-audit (2026-12-21 ~01:05)

Commit a13db95. Independently verified: live verification/protocol.md byte-identical target
1c4f8064…; target unchanged; PROTOCOL_VERSION="v0.6"; V06_PROTOCOL_APPROVED=True;
D039_NO_DRIFT_EQUIVALENCE_APPROVED=True. Records: ACTIVATION_RECORD SHA 3b15510c…; V06 acceptance
2a92858a…; D039 approval 671960ef…; D037B approval 5e2322d1…. Temporary gate_c safeguard wording in
V06 notes + ACTIVATION_RECORD.gate_c_acceptance_status (temporary activation-authorization; final
Gate C contingent on critic re-audit; flag alone not acceptance). Ordering evidence:
verification/reports/gate_c_ordering_event_evidence.md; first attempt/rollback in
protocol_history/activation_attempt_20261221T010222/ (+pre_activation_20261221T010222+0800); clean
in activation_clean_20261221T010400/ (+pre_activation_20261221T010400+0800). Tests 67 passed + 1
state-aware skip (68 collected). No final runs/artifacts. Critic performing activation re-audit
(lead items a-e; no runs between activation/closure); final Gate C acceptance pending PASS +
separate D049 closure; Gate V blocked until then.


## FINAL GATE C ACCEPTED (2026-12-21, D049)

Gate C accepted based on critic report SHA 591bdb55… + activation addendum SHA 6ed8e622…;
activation commit a13db95; probe 55/55; no Critical findings, no open Major (M-1/M-2/M-3 closed,
m-9 closed). Ordering event audited and classified as documented process deviation (no
final-like/verification-seed runs or data in the interval; rollback to v0.5/flags false before
clean attempt; first attempt/rollback preserved; temporary gate_c safeguards in records; target
1c4f8064… never edited). Activated state: live protocol target 1c4f8064…; flags v0.6/D039 true;
records ACTIVATION_RECORD 3b15510c…, V06 2a92858a…, D039 671960ef…, D037B 5e2322d1…; tests 67
passed + 1 state-aware skip; 114 nav+AI tests. Gate V/task-5 authorized; verification may
claim/start task-5 once task-4 is completed by critic. No final runs occurred before this record.
Gate V follows final_run_plan.md under activated v0.6 + D039 equivalence; no tuning.


## Lead final Gate C acceptance and Gate V authorization (2026-12-21 ~01:10)

Lead final Gate C acceptance recorded with D049 (commit 11999f0): critic report SHA 591bdb55… +
activation addendum SHA 6ed8e622…; all Critical/Major closed; m-3/m-9 closed; activation re-audit
55/55; live v0.6 byte-identical target 1c4f8064…; D039 active; ordering event documented process
deviation. Task-4 completion requested from critic; once completed, verification claims/starts
task-5 immediately under Gate V conditions (30-D primary + D032 final; v0.6+D039; two-step gate;
50 pairs; S1/S2; S3 omitted D044; no tuning/31-D 50-pair/post-hoc changes; D037-B only conditional
after Gate V primary; original v0.5 results and NIS/NEES diagnostics reported; config/approval
hashes recorded). No final-like runs occurred before D049 (critic confirmed). No further lead
approval needed for Gate V execution.


## Task-4 completed; Gate V started (2026-12-21 ~01:10)

Critic marked task-4 COMPLETED (rev 7); task-5 unblocked. Verification instructed to claim task-5
and start Gate V immediately under activated v0.6+D039, frozen 30-D primary/D032 final baseline,
two-step fully-aided→outage gate, 50 paired trials, S1/S2 sensitivities (S3 omitted D044), D037-B
only conditionally after primary, no tuning/31-D 50-pair/post-hoc changes, original v0.5 no-drift
result reported, NIS/NEES diagnostics/baseline failure prominent, no learned covariance claim.
Critic standing by to review Gate V results and Gate M mechanism; no further lead approval needed
for Gate V execution. Awaiting verification start/completion report.


## Gate V started (2026-12-21 ~01:12)

Verification claimed task-5 in_progress; preconditions verified: live v0.6 byte-identical target
1c4f8064…; flags true; D032 62ef439f…; frozen 30-D 611d1e98…; approval/activation records; fresh
artifacts/verification/mc. Step 1: 50-pair fully-aided simulation in 10-pair batches under v0.6
diagnostic gate + active D039 equivalence; outage only if fully-aided admissibility gates pass.
No tuning; no 31-D 50-pair; S1/S2 after real primary; S3 omitted D044; D037-B only under
conditions after primary. Awaiting gate summary.


## Gate V fully-aided milestone (2026-12-21)

50-pair fully-aided COMPLETE; both filters PASS v0.6 admissibility. Conventional: 2D 0.223 m,
3D 0.281 m, vel 0.054 m/s, att 0.00456 rad, PD min eig 4.21e-10. Learned (frozen 30-D): 2D
0.638 m, 3D 0.782 m, vel 0.0905 m/s, att 0.0280 rad. No-drift: original v0.5 and D039
equivalence both pass for both filters. Conventional NIS 6.55 in band; NEES 43.67/tail 0.412
fails (mandatory diagnostic; under v0.6 gate requirement=false; D032 NEES failure preserved/
prominent). Outage 50-pair launched with --confirm-aided-gate, same flags/checkpoint/outdir; no
tuning; no 31-D. Awaiting outage completion/plots/diagnostics and real pilot/S1/S2.


## Critic Gate V in-progress audit (2026-12-21)

Critic independently verified the 50-pair fully-aided PASS: aggregates/half-split/per-run/pair
dataset+init hashes/PD/no-covariance match; independent no-drift recompute matches CIs and both
original v0.5 and D039 equivalence pass flags; outage run_info compliant with
--confirm-aided-gate, gate summary SHA match, same pairs/30-D/v0.6/D039. Outage in progress. Minor
m-13 (non-blocking; verification, no rerun/result edits): stale pre-activation wording in
run_real_pilot.py analysis_status (update before real-pilot primary), consistency_windows.py note,
mc_metrics.py no_drift_diagnostics note embedded in already-written fully-aided JSON (do not edit
post-run; update code note for future and document D039 supersession via active records + original
v0.5 result), and final_run_plan/data_preparation_status headers (update at Gate V finalization).
Critic will report all Gate V findings together after outage/consistency/plots/real-pilot audit.


## GATE V PRIMARY OUTAGE RESULT (2026-12-21 ~01:19; gate-qualified, negative)

50 paired verification trials under activated v0.6 + D039 equivalence, frozen 30-D primary vs D032
final baseline; fully-aided 50-pair passed both filters' v0.6 admissibility. PRIMARY ENDPOINT:
conventional mean 2D RMS 19.96 m vs learned 36.14 m; paired mean diff learned−conv +16.19 m
(trial 95% CI [10.56, 21.87]; trajectory-cluster [9.64, 22.97]); win rate 0.26 (13/50); learned
WORSE. 0 policy calls inside outage; 0 censored; reacquisition median +1.0 s later for learned;
secondary metrics favor conventional. Conventional NIS 6.55 in band; NEES 43.67/tail 0.412 fails
(outage-window NEES 65.16) — mandatory diagnostic; baseline NEES failure prominent; no learned
covariance claim. Artifacts artifacts/verification/mc/{mc_outage_summary.json,run_info_outage.json,
outage_trials.csv,mc_paired_trials.csv,consistency_windows_*.json,plots/}. m-13 closed. Real-pilot
primary running (30-D), S1/S2 next; D037-B only if conditions. Gate M mechanism prep initiated with
nav-engineer; official task-6 after Gate V report. Honest negative answer to "does DNN help?"


## Lead framing/scope decision for negative result and Gate M (2026-12-21, D050)

Primary negative preserved exactly; no rerun/retune/architecture swap/post-hoc change; no longer
retrain without separate lead-approved pre-registered follow-up after Gate M. Framing: negative
for this pilot-scale 30-D model under OOD 60 s outage/300 s horizon (80 epochs, t=0-only 60 s
training, D035), not a refutation of paper's paper-scale claim. Gate M must quantify training
adequacy/OOD, learned-vs-true IMU errors, gain vs MBKF/K_init, baseline/known limitations (D032
NEES failure, high bias Q, no learned bias states), rule out implementation/leakage, and explain
fully-aided 0.638 vs 0.223 m. Requirements relayed to nav-engineer, verification, critic.
Verification finishing real pilot/S1/S2/report + task-5; critic audits; lead assigns task-6.
No 31-D 50-pair; D037-B conditional.


## Gate V real-pilot primary result (2026-12-21 ~01:2x; honest limited/negative)

Six sequences, frozen 30-D, no tuning. Qualified five (building02/playground00/street00/street01/
street02; building00 descriptive stress only): LEARNED fully-aided gate FAILS all five due to
attitude_rms > 0.04 rad (0.0763, 0.0977, 0.0620, 0.1549, 0.0541); learned 2D passes
(0.166/0.070/0.111/0.189/0.139 m). Conventional gate FAILS playground00 only (att 0.8289 rad);
other four pass. Conventional consistency FAILS: NIS 61.60 (band 4.5–7.5), NEES 4394.77 (band
6.75–11.25), NEES tail 0.877; per-sequence reported; correlated OEM7 reference caveat prominent; no
baseline covariance-validation claim. building00 stress fails most checks (conv 2D 2.042 m, learned
3.651 m). NO gate-qualified real-pilot outage; D037-B conditions NOT met -> not run; no real-pilot
outage results. Artifacts real_fully_aided_summary SHA 602b1581…, metrics 7c15add2…, run_info
bb7bbda9…; analysis_status Gate C accepted D049. S1/S2 conventional-only running; final Gate V
report pending. Implication: simulation primary is the only gate-qualified learned-outage evidence
and is negative; real pilot does not validate the learned filter.


## Gate M preparation ready; intervention matrix confirmed (2026-12-21, D051)

Plan docs/nav_gate_m_plan.md SHA fb1c3150…; frozen analysis artifacts/logs/
nav_gate_m_frozen_analysis.json SHA d9ab16c6…; task-6 not claimed. Preliminary: learned worse
before outage (aided 2D 0.635 vs 0.217 m; outage-start attitude 0.0159 vs 0.0043 rad; attitude
growth 0.0126→0.0221→0.0317 vs flat; fully-aided 0.638 vs 0.223 m); 300 s/60 s analog 40.85 m vs
120 s/30 s 9.43 m; no implementation/leakage defect found; leading diagnosis training
adequacy/D035 OOD + structural (no learned bias states, unweighted selection/correction limits);
baseline D032 NEES failure known. For execution once task-6 assigned: learned_normal, K_init,
freeze_gain (K_init gain + learned correction), zero_correction (learned gain + c=0), zero_policy,
conventional; primary seeds 9601–9606/9701–9706, optional 9004–9008/9304–9308; no verification
seeds; same-seed 120 s/30 s contrast; reproduce 40.85 m; no retrain/tuning/production edits;
critic review; D050 framing. Verification S1/S2/final Gate V report pending.


## Critic Gate V audit / Gate M plan review (2026-12-21 ~01:25)

Gate V simulation MC 54/54 independent checks pass; real-pilot primary independently audited:
conv tracking 4/5 (playground00 fails attitude; S2 velocity-R inflation makes all five conv pass,
att 0.0159 vs 0.8289 — velocity-R sensitivity limitation, not retune); learned 0/5 attitude;
conventional consistency fail; D037-B not run (precondition unmet); S1/S2 conventional-only,
S3 omitted, no learned covariance claim; no findings on primary results, no post-hoc changes.
Pending verification final Gate V report + m-13/status headers; then critic consolidated Gate V
audit report; task-5 completion; lead task-6 assignment. Gate M plan approved in principle with
additions (D052): outage-only zero-held-correction diagnostic hook+test, same-seed conventional
control, 15→9 gain caveat, pre-declared optional seeds, 120 s/30 s contrast + analog
reproductions, full quantifications, labels/limits; nav-engineer updating plan/addendum; no
execution/claim before task-6.


## GATE V COMPLETE (2026-12-21 ~01:28; task-5 completed)

Verification commit 93bee84; task-5 completed (rev 5); no further runs. Report
verification/reports/verification_report.md SHA e09504173579775ea9b17100952d9543c4d0cb46f22d0f11f29fa97224301e6c;
summary artifacts/verification/gate_v_summary.json SHA
355a67a435b63adf6c1dfcc30a48daf10ec5ca5d5fb42483b7a5676a729b5c44. Final: 50-pair outage primary
conv 19.96 m vs learned 36.14 m; paired +16.19 m (trial CI [10.56,21.87], cluster [9.64,22.97]);
13/50 wins; negative preserved, no retune. Conventional NEES 43.67 full/65.16 outage window
fails (diagnostic; original v0.5 retained; no baseline consistency claim). Real pilot: learned
qualified 0/5 attitude; conv 4/5 (playground00 R limitation); consistency fail (NIS 61.60/NEES
4394.77/tail 0.877); no gate-qualified real outage; D037-B not run. S1 gate fail (playground00
0.790)/consistency fail; S2 gate pass all five/consistency fail; S3 omitted D044. Tests 69
collected (68 passed + 1 state-aware skip); nav+AI 114. Critic consolidated Gate V audit pending;
lead asked to assign task-6 to nav-engineer for Gate M. Final-report draft updated with results.


## Task-6 assigned (Gate M) and Gate V acceptance pending critic consolidation (2026-12-21)

Lead assigned task-6 (Gate M) to nav-engineer (in_progress); nav to update plan/addendum with
critic's pre-task-6 additions (outage-only zero-held-correction diagnostic hook+test; same-seed
conventional control; 15→9 gain caveat; pre-declared optional seeds; 120 s/30 s contrast + analog
reproductions; full quantifications; separate labels), send to critic/me for pre-execution review,
then execute under dev/validation seeds only; preserve primary negative and real-pilot results; no
retraining/tuning/architecture swap/31-D/50-pair/primary reruns. Critic to deliver consolidated
Gate V audit/recommendation, review Gate M plan/evidence and final claims; verification on standby;
final report to lead after Gate M + critic review. Tests 69 collected (68 pass + 1 skip); 114
nav+AI.


## Gate M execution authorized (lead, 2026-12-21)

Lead confirms task-6 (Gate M) is in_progress and execution is authorized under D051 plan +
critic additions, dev/validation seeds only; primary negative and real-pilot results frozen; no
retraining/tuning/architecture swap/31-D/50-pair/primary reruns/verification seeds. Nav-engineer
to finalize updated plan/addendum + default-unchanged diagnostic hook/test and send to critic for
pre-execution review, then execute promptly. Critic to complete consolidated Gate V audit, review
Gate M plan/execution/final claims. Final report to be synthesized after Gate M + critic review
and routed to lead.


## Critic Gate V audit PASS / recommend acceptance; m-14 report-only (2026-12-21 ~01:31)

Critic probe artifacts/critic/probe_gate_v_audit.py: 85/85 checks pass on commit 93bee84; report
SHA e0950417…, gate_v_summary SHA 355a67a4…; all summary hashes match; no post-hoc/tuning;
D049-ordered runs; primary preserved. Verified: MC metadata/two-step gate/50 pairs/30-D/D032/
v0.6/D039; fully-aided gates + independent aggregate/no-drift; pair fairness; 0 calls in outage;
241 aided updates; n_outage_samples=3000; no failed/censored; paired+cluster bootstrap exact
(+16.189; [10.564,21.873]/[9.637,22.972]; 13/50); secondary CIs; figdata recompute; all-50
consistency windows; 18 plots/contract/no learned covariance; real primary gates (conv 4/5,
learned 0/5 attitude), consistency 9-D NEES/NIS; D037-B not run; S1/S2 structures; m-13.
Report-only m-14 routed to verification (no result/JSON/plot changes): PNG count 18; S2
playground00 0.0159; §6 NIS mean/tail split + v0.5 outage NIS-tail note; qualified-five real
consistency aggregate; optional historical labels. Critic to deliver consolidated Gate V audit
and close m-14; Gate M pre-review next. Task-5 frozen.


## Gate M task-6 addendum; diagnostic hook authorized (2026-12-21 ~01:30)

Nav task-6 protocol addendum: docs/nav_gate_m_task6_protocol_addendum.md SHA 3cd18bb3… (plan
fb1c3150… and frozen analysis d9ab16c6… unchanged); incorporates critic additions: primary
9601–9606/9701–9706 + pre-declared optional 9004–9008; same-seed conventional control; 300 s
fully-aided + 60 s outage; same-seed 120 s/30 s contrast; analog reproduction gate (40.85/9.43/
186.21/29.27/0.6397/0.6919; 2% tolerance); matrix learned_normal/K_init/freeze_gain/
zero_correction/zero_policy/conventional + new zero_held_correction_at_outage; diagnostic-only
default-off hook + tests (no-hook bit-identical; hook zeroes held correction only in known outage;
no policy calls/hidden frozen), no config/checkpoint/default changes. Lead's Gate M execution
authorization covers this hook/test; no extra approval. Nav to update claim status, send final
addendum/hook hashes to critic/me, execute after critic pre-review. Verification m-14 report
corrections in progress (report hash 727975f1…; awaiting commit), critic to close m-14 and deliver
consolidated Gate V audit. Primary negative/real results frozen.


## m-14 report-only corrections committed (2026-12-21 ~01:33)

Verification commit 62c5358; new Gate V report SHA
727975f1dea0ef3957bf170fdefe7a63100cd6d62884a95206e408b13891f33a; gate_v_summary unchanged
355a67a4…; only report/status-doc labels changed; no result JSON/CSV/figdata/NPZ/plot changes
or reruns. All critic m-14 items addressed (18 PNGs; S2 0.0159; NIS mean/tail split + original
v0.5 outage NIS-tail failure; NEES wording; qualified-five real consistency scope; historical
labels). Sent to critic for m-14 closure/consolidated Gate V audit. Task-5 complete; no further
verification runs. Gate M awaits critic pre-review of task-6 addendum.


## GATE V ACCEPTED (2026-12-21, D053)

Critic m-14 CLOSED; consolidated Gate V audit docs/critic_report_gate_v.md SHA c9f5607c… (93/93
checks) recommends ACCEPT; no Critical/Major. Verification report SHA 727975f1…, gate_v_summary
SHA 355a67a4…; no result data changed for m-14. Gate V ACCEPTED: primary negative preserved
(conv 19.955 vs learned 36.145 m; +16.189 m, trial CI [10.564,21.873], cluster [9.637,22.972];
13/50 wins); both fully-aided gates passed v0.6+D039; conventional NEES failure prominent;
real-pilot learned 0/5 attitude, conv 4/5 R sensitivity, consistency fail; D037-B not run; S3
omitted; no learned covariance claim; no tuning/post-hoc/31-D 50-pair/primary reruns. Tests 69
collected (68 pass + 1 skip); 114 nav+AI. Gate M task-6 next; critic pre-review of task-6
addendum/hook underway; final report synthesis after Gate M + critic review.


## Lead formal Gate V acceptance (2026-12-21)

Lead formally ACCEPTED Gate V, citing critic consolidated audit SHA c9f5607c…, Gate V report SHA
727975f1…, summary 355a67a4…; no Critical/Major; m-13/m-14 closed; task-5 complete. D050 framing
and frozen primary results preserved; real pilot secondary/limited/negative; no learned
covariance/baseline-consistency claim; no further primary/31-D/retuning runs. Gate M may execute
once critic approves task-6 addendum, dev/validation only, frozen primary + default-off hook.
Critic reviews Gate M evidence + final claims; final report routed to lead. Awaiting critic
addendum approval and nav execution.


## Gate M task-6 pre-execution approval and D054 scope (2026-12-21 ~01:34)

Critic approved matrix + default-off hook/tests (addendum v1 SHA 3cd18bb3… cited; hook reviewed;
initial.pt K_init confirmed; hook tests 2/2; full tests 116 passed; no regression). Addendum
updated to v2 SHA e82f17c4… (status + implemented-hook record) and frozen for critic re-check;
nav instructed not to execute until critic confirms v2. D054 records authorized code scope:
runners.py default-off hook, tests/test_nav_learned.py, scripts/nav_gate_m_*, addendum,
artifacts/logs/nav_gate_m/ DIAGNOSTIC only; no configs/checkpoints/default/verification/AI; no
edits after first run. Nav to commit + send exact code-scope hashes; then execute confirmed
matrix/seed set (reproduction gate first; 300 s (120,180)/120 s (60,90); counts 3000/1500; same-
seed conventional; optional 9004–9008; D050 framing; no verification seeds/50-pair/31-D/tuning/
retraining/primary reruns). Critic audits Gate M evidence/mechanism + final report. Gate V accepted
(D053).


## Critic final Gate M pre-execution approval; execution authorized (2026-12-21 ~01:35)

Critic re-verified addendum v2 e82f17c4… (substantive protocol unchanged from v1), hook runners.py
39adf1c1…, tests 78fa1401…, nav log 73 passed, full pytest 116 passed; plan/frozen-analysis/
initial.pt unchanged; no config/checkpoint/verification/AI edits. Nav-engineer instructed to
commit addendum/hash/hook/tests/task-6 runner and execute Gate M now under confirmed conditions
(reproduction gate first; no-hook dev replay; 300 s (120,180)/120 s (60,90); zeroed counts
3000/1500; 0 outage calls; hidden freeze/correction resumption; learned_normal/K_init/
freeze_gain/zero_correction/zero_held_correction_at_outage/zero_policy/conventional; same-seed
conventional 9601–9606; 120/30 contrast; optional 9004–9008; full quantifications; outputs
artifacts/logs/nav_gate_m/ DIAGNOSTIC + manifest; no verification seeds/primary/50-pair/31-D/
retraining/tuning/edits after first run; D050 framing). Critic to audit Gate M evidence/mechanism
and final report claims; final report nav+AI test count to be updated to 116; Gate V accepted.


## Critic confirms v2 approved (2026-12-21 ~01:36)

Critic diff/re-check: addendum v2 e82f17c4… keeps identical substantive protocol from v1
3cd18bb3…; updates status, records default-off hook/keyword diagnostic_zero_correction_interval_s
and two regression tests; hook/test/log hashes match (runners 39adf1c1…, tests 78fa1401…, log
ef4ac124…); full pytest 116 passed; plan/frozen-analysis unchanged. Approved for execution at
e82f17c4…; D054 scope matches. Nav to freeze v2/hashes before first run, execute, record zeroed
counts 3000/1500 + interval bounds, manifest, D050 framing; no edits after first run. Critic audit
of Gate M evidence/mechanism and final report review follow. No primary reruns.


## Gate M code scope committed and execution started (2026-12-21 ~01:41)

Nav commit fae7ccc: default-off learned-only outage correction hook + tests + protocol addendum v2
+ diagnostic runner/selftest. Code-scope hashes: runners.py 39adf1c1…; tests/test_nav_learned.py
78fa1401…; addendum e82f17c4…; scripts nav_gate_m_policies 3eb09468…, nav_gate_m_metrics b9f46ab6…,
nav_gate_m_run f8ac10ce…, nav_gate_m_selftest 6f192091…; pre_execution_manifest b90f2f75…; selftest
20f4bbc9… (all checks pass); nav tests 73 passed; full suite 116 passed (73 nav incl. 2 hook tests
+ 43 AI); plan/frozen-analysis/initial.pt unchanged. Execution started in order: reproduction
gate on six primary pairs (learned_normal + K_init 300 s outage/aided, 120 s/30 s; >2% mismatch
stop), then full matrix + same-seed conventional + zero_held hook (intervals (120,180)/(60,90),
zeroed counts 3000/1500), analysis and mechanism report under artifacts/logs/nav_gate_m/
(DIAGNOSTIC only). No verification seeds/primary/50-pair/31-D/retraining/tuning; no edits after
first run. Final report nav+AI count updated to 116. Gate V accepted (D053).


## Gate M reproduction gate PASSED (2026-12-21 ~01:43)

Nav commit fae7ccc; no code edits after first run. Reproduction (same six primary pairs):
learned 300 s/60 s 40.8480 m exact; K_init 300 s/60 s 186.2098 exact; learned 120 s/30 s 9.43244
exact; K_init 120 s/30 s 29.27343 exact; fully-aided learned 0.639667 vs 0.639659 (+0.0012%),
K_init 0.691940 vs 0.691931 (+0.0013%). Default no-hook path reproduced; ordering checks pass.
Non-material per-seed convention note: AI's per-run pos2d is per-axis RMS (1/√2 of total 2D RMS);
after normalization, 300 s outage per-seed matches to ~1e-16. No anomaly. Matrix running on
primary dev pairs only; outputs artifacts/logs/nav_gate_m/ labelled DIAGNOSTIC not Gate V. Next:
mechanism analysis/report for critic audit and final synthesis.


## Gate M task-6 delivery complete; critic audit pending (2026-12-21 ~01:50)

Nav code commit fae7ccc; evidence commit 235cec7; manifest refresh ed20a45. Deliverables:
docs/nav_gate_m_mechanism.md SHA 5a81489e…; mechanism_evidence.json 53dab75b…;
mechanism_verdicts.json 9c3275ec…; final_manifest.json 88d7ee10…. Full pytest 116 passed; nav 73;
selftest pass; no edits after first run; optional 9004–9008 not run; no verification seeds/
primary 50-pair/31-D/retraining/tuning. Headline: reproduction exact; 300 s outage learned_normal
39.76 m mean (agg 40.85) vs same-seed conv 26.29 m (agg 27.25), conv wins 4/6; fully aided learned
0.6395 m/0.01617 rad vs conv 0.2147 m/0.00417 rad, conv 6/6; 120/30 learned 8.72 vs conv 6.13 m.
Mechanism: no bias states; static/weak gain+correction; residual/true learned 1.025/1.066 vs conv
0.639/0.804; attitude growth; K_init 0.692 m vs conv 0.215 m; held outage correction not primary
(+0.3 m); gain helps over K_init; OOD amplifies in-distribution gap; implementation/leakage
excluded. D050 framing. Final report updated with Gate M mechanism; critic auditing mechanism/
claims; task-6 not marked complete pending audit/acceptance.


## Critic Gate M audit PASS; m-15/m-16 report-only (2026-12-21 ~01:53)

Critic Gate M audit PASS (no Critical/Major): mechanism report 5a81489e…, evidence 53dab75b…,
verdicts 9c3275ec…, final_manifest 88d7ee10… (80/80 files match); code fae7ccc, evidence 235cec7,
manifest ed20a45; no edits after first run; frozen Gate V/checkpoint/config unchanged; primary seeds
only; reproduction exact/1.3e-5; hook 3000/1500/0 calls; 116 tests; independent raw-NPZ recompute
matches aggregates/residuals/gain staticity/early windows; H1–H7 supported; D050 framing approved
in substance. m-15 nav report/evidence metadata only (run_manifest matrix_stdout entry; freeze_gain
wording "no material improvement"; mean-vs-aggregate footnote; optional t=120 boundary note;
refresh manifest/hashes); m-16 final-report edits (early conventional 0–60 s attitude transient
outside 60–300 s scoring; "overdetermined"→multi-cause; "due to"→"consistent with" NEES; zero_held
table footnote; add scripts/nav_gate_m_analyze.py; then update pending→audited after nav fixes,
cite critic Gate M report/D055). No reruns/code/primary changes. Awaiting nav revised hashes,
critic re-check, then Gate M acceptance (D055), task-6 complete, final report to lead.


## GATE M ACCEPTED (2026-12-21, D055); final report RC awaiting lead approval

Lead formally accepted Gate M; critic Gate M audit final docs/critic_report_gate_m.md SHA
dcfdc075… (m-15/m-16 closed; no Critical/Major; 81/81 manifest files; metadata-only hash
reconciliation; conclusions unchanged). Accepted nav hashes: mechanism report f8741b11…; evidence
53dab75b…; verdicts 3fb603e5…; final_manifest f17412e2…; run_manifest 3d4c7d3d…; m15_erratum
fff28728…; analyze script 4cbfa8f4…; code scope fae7ccc. D055 recorded. Final report RC
docs/final_report.md SHA e5dab9fc…; status RELEASE CANDIDATE (NOT FINAL); awaiting lead final
approval (D056). Nav to mark task-6 complete. Critic to verify final report SHA/claims; after lead
approval mark FINAL, update README/final links, and release. Gate V accepted/frozen; primary
negative preserved; no retraining/tuning/primary reruns.


## FINAL REPORT RELEASED (2026-12-21; D056)

Lead final approval recorded (D056). Final report: docs/final_report.md SHA-256
b8b0f9a825c2d3b62aaf127629ed6876d7408d0aa99f178ed4c21cd0c43fba38 (FINAL; metadata-only status/D056 edit from verified RC e5dab9fc…). Critic verified RC
(all 14 cited hashes, claims/limits, D055 consistency, gate framing); m-15/m-16 closed; task-6
completed; all tasks complete. Gate C/V/M accepted (D049/D053/D055); D050 framing, frozen primary
negative, real-pilot/no-outage limits and data-sufficiency limits preserved; no result changes/
reruns after D055. 116 nav+AI tests passed; verification 68 passed + 1 state-aware skip. README
updated with final links and headline. Release headline: 50-pair primary conventional mean 2D
outage RMS 19.96 m vs learned 36.14 m; paired +16.19 m (trial CI [10.56,21.87], cluster
[9.64,22.97]); 13/50 wins; negative for pilot-scale 30-D under OOD 60 s outage/300 s, not a
paper-scale refutation; real pilot limited/negative, no real outage, D037-B not run.


## Post-release task-9 interim: blue/red consistency independent check (2026-12-21 ~10:42)

Verification-engineer independent check delivered (commit a3566ee; report
verification/reports/blue_red_consistency_check.md SHA f3e74aa9…; evidence
artifacts/verification/consistency_investigation/ JSON 3ad0f823…, CSV 8a3c0611…, PNG 3283a13d…;
script d822464d…). Verdict: no plotting/definitional bug; blue = genuine MBKF
mean_i sqrt(P_NN+P_EE); peak blue 31.5539 m vs red 56.1616 m (ratio 1.7799; red²/blue² 3.1679);
~99.0% of variance gap genuine D032 outage covariance inflation (ρ_centered 3.1024 peak), ~1.0%
ddof/Jensen; aided 60–120 s red/blue 0.988, post 1.001, outage mean 1.585/peak 1.780; NEES aided
43.67, outage window 65.16; NIS mean in band but tail fails outage/post; 78% runs exceed model
1σ; 5 geometry ratios 1.28–2.65; per-run error weakly correlated with P (r=0.181). A properly
tuned consistent filter would show red≈blue within ~1–2%. Frozen artifacts/final report
unchanged; no reruns. nav-engineer root-cause (dev-only full-P/component ablations, D032
Q/R/P0/bias/D038) still running; task-9 in_progress; verification will cross-check nav aggregate.
Answer to user's question to be synthesized after nav completes.


## Task-9 nav root-cause status/ETA (2026-12-21 ~10:44)

nav-engineer frozen blue/red reconstruction/decomposition done and matches verification
independently (blue 31.5539, red 56.1616, ratio 1.7799; ddof+Jensen ~1% of variance; aided/post
2D position consistent ~0.99–1.00; outage 2.5–3.1× centered variance; geometry between-share ~5%;
78% runs exceed model 1σ). Running dev/validation outage component-ablation + full-P/NEES group
decomposition (11 dev/validation pairs; frozen D032; modes full/white-only/GM-only/step-only/
constant-only/no-step/no-constant/no-GM; no verification seeds); ETA ~10–15 min for
docs/nav_consistency_investigation.md + artifacts/logs/nav_consistency_investigation/. Then
verification cross-check and user-facing synthesis. No tuning/retraining/primary reruns/frozen
edits.


## Task-9 precision correction (verification, commit bcab30e; 2026-12-21 ~10:46)

Corrected ddof/consistency decomposition per nav-engineer: ddof=1 is the unbiased sample-variance
convention; consistent zero-mean filter E[red²] = mean_i(P_NN+P_EE) = 31.5647², so expected red
≈31.5–31.6 m (not 31.885 m). Superseding evidence: report SHA 0176fc51…; JSON 8faeb95d…; CSV
97bec54e…; PNG 3edf5e57…; script bd05fbe3…. Corrected split: ρ_red = red²/meanP = 3.1657 at
peak; variance gap 99.97% covariance / 0.032% Jensen; windows ρ_red aided 0.980, outage 2.562
(max 3.166), post 1.008; ddof=0 still 1.76×. Verdict unchanged: no plotting bug; genuine D032
outage covariance inflation; NIS/NEES/78%-tail evidence unchanged. Awaiting nav dev aggregate for
independent cross-check; no new runs/seeds/frozen edits.


## Task-9 nav root-cause interim: on/off step bias dominates (2026-12-21 ~10:55)

Frozen mismatch outage-specific 2D position covariance underestimation ~3.10–3.17× variance
(99.97% genuine vs Jensen 0.03%; ddof unbiased; geometry between-share ~5%; P CV 2.6%). Dev (11
validation/dev pairs, frozen D032, full P): full outage peak red 69.09 / blue 31.58 (blue matches
frozen 31.55), NEESout 53.67. Component ablation: step_only 68.12/53.43; no_step 18.79/5.70;
white_only 18.88/5.64; constant_only 18.86/5.63; no_constant 69.22/53.71; no_gm 67.98/53.39.
Removing steps removes ~93% of full peak variance; step-only explains ~97% of excess over white;
D029 constant/GM negligible; P_blue ~31.58 unchanged across modes. Aided position group NEES
3.17 (≈3 expected) vs outage 9.51; velocity/attitude/bias inconsistent even aided. Matches D038
fully-aided step/no-step evidence. Evidence under artifacts/logs/nav_consistency_investigation/
(frozen_fig2_decomposition.json, dev_outage_ablation.json, dev_outage_mode_*.json, npz,
fig2_consistency_diagnostic.png); script scripts/nav_consistency_fig2.py. Nav drafting
docs/nav_consistency_investigation.md; verification cross-check requested. No verification
seeds/tuning/retraining/primary reruns/frozen edits. Task-9 in_progress.


## Task-9 verification cross-check of nav dev aggregate (2026-12-21 ~10:58)

Verification cross-check complete (commit 536117e; evidence
artifacts/verification/consistency_investigation/nav_dev_crosscheck.json SHA 954d4792…;
script verification/scripts/check_nav_dev_crosscheck.py; report updated SHA 89ca125a…).
Independently verified from delivered NPZs: full-P symmetric/PD, Pdiag=diag(P), min eig
4.213e-10; blue 31.5808 / red 69.0936 / NEESout 53.6693; group NEES pos 9.5149, vel 12.7996,
att 10.1358, pva 29.9459; all 8 modes match to 1e-9; step-only 96.96% of excess over white;
removing steps 92.61% of full peak variance; blue invariant 31.581–31.583; no verification
seeds; no discrepancy. D038 fully-aided numbers await nav report. Nav final report
(docs/nav_consistency_investigation.md) still pending; task-9 in_progress. No frozen artifacts/
reruns/tuning.


## Task-9 verification FINAL cross-check; citation update pending (2026-12-21 ~10:54)

Verification final commit 94b417d; report SHA f323f68e…; evidence JSON 8faeb95d…, CSV 97bec54e…,
diagnostic PNG 3edf5e57…, nav_dev_crosscheck 65f734ae…; scripts bd05fbe3…/9f039ba5…. Nav
evidence hashes verified (doc c3ef92f6…, frozen 82027fc4…, dev aggregate 166ad127…, script
848f1331…, PNG b5877685…; D038 2a673a62…/3b864407…/35c0c183…/f74535c9…/187fb8f7…). All nav dev
aggregate numbers independently reproduce (full-P identity; group NEES; 8 modes; 96.96%
step-only excess; 92.61% variance removed by no-step; blue invariant); D038/white-matched/closure
verified (fully-aided full 41.397/step_only 41.105/no_step 7.151/white 6.890; white-matched NEES
16.543/NIS 5.701/pos 2.697; D038 failed at tuning, no validation; D032 final); no verification
seeds; no discrepancies. Nav updating report citations to f323f68e/65f734ae/9f039ba5 and marking
task-9 complete; then user-facing synthesis. Frozen final artifacts unchanged.


## Task-9 COMPLETE: blue/red consistency investigation delivered (2026-12-21 ~10:58)

Nav deliverable committed (382135b, 27f44f1; final report after verification-citation update
06197be: docs/nav_consistency_investigation.md SHA fd1fdfcb…, manifest d2e0662c…; evidence
frozen_fig2_decomposition 82027fc4…, dev_outage_ablation
166ad127…, mode JSON/NPZ, diagnostic PNG b5877685…, scripts 848f1331…/920977ce…). Verification
final report f323f68e… and cross-check (commit 94b417d; nav_dev_crosscheck 65f734ae…) reproduced
all nav dev/D038/white-matched numbers; no discrepancy. Root cause: Figure 2 blue/red gap is
genuine D032 outage position-covariance underestimation (~3.17× variance; red²/meanP=3.166;
consistent expected red ≈31.56 m; 99.97% covariance / 0.032% Jensen; ddof=1 unbiased; geometry
between-share 5.04%; P CV 2.65%; no plotting/unit bug), outage-specific (aided/post 0.988/1.001).
Dev full-P n=11: full red 69.09/blue 31.58/NEESout 53.67; step_only 68.12/53.43; no_step
18.79/5.70; white_only 18.88/5.64; constant_only 18.86/5.63; no_constant 69.22/53.71; no_gm
67.98/53.39; removing steps removes 92.6% of full peak variance; step-only 96.96% of excess over
white; D029 constant/GM negligible; P_blue invariant ~31.58. D038 no eligible replacement;
white-matched NEES 16.54/NIS 5.70. Correctly specified/consistent filter would show blue≈red;
D032 cannot via simple Q/R/P0 (D038). No tuning/fix/reruns; frozen artifacts/final report
unchanged. Task-9 complete; verification cross-check complete.
