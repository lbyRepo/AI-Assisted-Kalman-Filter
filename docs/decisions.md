# Decision log

Owner: orchestrator. Each entry is an engineering decision that future work may rely on. Statuses:
Accepted / Superseded. Decisions are numbered in order; append-only. `docs/contracts.md` is the
normative summary; this log records why.

## D001 — Five-role governance; root spawns specialists
2026-12-20. Status: Accepted.
Context: approved five-agent structure (orchestrator, nav-engineer, ai-engineer, critic,
verification-engineer). The orchestrator's runtime is at delegation depth 1 with no remaining
levels, so it cannot create child agents. The lead creates the four specialists as its own
children and relays names; the orchestrator directs them by sibling messaging, freezes contracts,
reviews outputs and synthesises the report. The orchestrator does not implement the specialist
workstreams. The root retains responsibility for agent creation and any resource/config decision.

## D002 — Use a git repository for milestones
2026-12-20. Status: Accepted.
`git init` in the workspace; raw data and caches are gitignored. Commits are optional checkpoints
for code and docs; the deliverable is the workspace content, not a git history. Artifacts
(checkpoints, logs, verification outputs) remain in the workspace; only raw downloads are ignored.

## D003 — Error-state sign and attitude convention
2026-12-20. Status: Accepted.
`x = true − estimate`; `δp`, `δv` NED; attitude `δψ` NED with `R_true = Exp([δψ]×) R_hat`;
feedback adds `δp`, `δv`, `δb` and left-multiplies `R_hat` by `Exp([δψ]×)`, then resets `x=0`.
Bias errors are body FRD. Rationale: unambiguous with quaternion `q_nb` (body→NED), consistent
with finite-difference-checkable Jacobians; all filters share it. Supersedes any opposite
convention found in imported code; critic audits.

## D004 — Exact lever-arm treatment; H=[I6 0] only when l_b=0
2026-12-20. Status: Accepted.
The simulator generates GNSS at the antenna; filters convert antenna PV to the IMU point using
the filter's current attitude and bias-corrected Earth-relative body rate
`ω_eb = ω_ib − R_bn ω_ie^n` (a stationary body must have zero Earth-referenced antenna velocity;
truth uses the same relation). The measurement Jacobian includes
`H_p,δψ = −[R_hat l_b]×`, `H_v,δψ = −[R_hat (ω_hat_eb×l_b)]×`, and (15-state only)
`H_v,δb_g = +R_hat [l_b]×`. The bias sign was corrected on 2026-12-20 after nav-engineer's
derivation/finite-difference counterexample: with `y_corr=y_ant−R_hat(ω_hat×l_b)`,
`ω_hat=raw−b_hat`, and `ω_true=ω_hat−δb_g`, the residual contribution is
`+R_hat(l_b×δb_g)=+R_hat[l_b]×δb_g`. When `l_b=0`, this reduces to the paper's `H=[I6 0]`. The paper's
loose-coupling equations show `H=[I6 0]`; the lever-arm extension is required by the approved
plan and documented. Nav-engineer finite-difference tests all blocks and reports nonzero-lever-arm
sensitivity.

## D005 — Data-only initialization in production; reference only for loss/scoring
2026-12-20. Status: Accepted. (Changes the orchestrator's initial suggestion of truth-at-t0.)
All production/training/verification filter runs initialize from `align_gnss_aided`: first valid
GNSS position/velocity, accelerometer static/kinematic roll/pitch, velocity-heading yaw with a
prior when stationary, P0 from config; both filters receive identical estimates and covariance.
Reference PVA is used only in the loss (training) and scoring (evaluation), and for explicitly
labelled oracle tests (ideal replay/math tests). This avoids reference leakage into inference and
is stricter than the paper, which is silent on initialization. Rationale: approved plan forbids
reference PVA in inference/features; a truth-at-t0 initializer would weaken that guarantee and
flatter both filters. Verified by instrumentation/test that production init never reads reference.

## D006 — LSTM input width: 31 primary / 30 ablation, and what the 31st channel is
2026-12-20. Status: **Superseded by D040 (2026-12-21)** (see D040; historical text retained).
The approved plan requires a 31-D primary LSTM input with a 30-D ablation. However, the
publisher text and Figure 3 both state/display a `1×30` LSTM input, while the text also says the
CNN outputs are concatenated with four 30-D components. We implement primary 31 = `[CNN scalar,
30 engineered features]` and ablation 30 = 30 features with the CNN bypassed. Both must be
trained/evaluated under the same protocol and reported; no claim of paper parity for 31 without
this caveat. This resolves the ambiguity by treating the CNN output as the 31st channel rather
than inventing an unrelated engineered feature.

## D007 — Causal one-update-lagged LSTM features
2026-12-20. Status: Accepted.
At update k, features are
`[xpost_{k-1} − xpost_{k-2}, xpost_{k-1} − xpred_{k-1}, y_k − y_{k-1}, y_k − H xpred_k]`;
`xpost` is the pre-reset correction at an update. The paper's named first block uses the current
posterior, which is a function of the gain the DNN is about to output; including it would be
circular. We therefore use the previous update's posterior/prediction. Because feedback resets the
error state to zero, in closed loop `xpred=0`, so groups 2 and 4 reduce to `xpost_{k-1}` and the
current innovation; this is documented in `docs/nav_api.md` and audited. Sensitivity to feature
timing is a possible follow-up; it may not be tuned on test seeds.

## D008 — Geodetic internal state, NED external interface
2026-12-20. Status: Accepted.
Internal `NavState` stores WGS-84 geodetic latitude/longitude/height plus NED velocity and `q_nb`;
all external positions/residuals/features/metrics are NED relative to a per-sequence origin.
Provides exact Earth/transport/gravity kinematics and one unambiguous external convention.
Requires careful origin mapping for public data; verification owns and documents it.

## D009 — DNN input normalization is owned by the AI policy
2026-12-20. Status: Accepted.
The nav core passes raw physical-unit CNN windows `(M,15)` and 30-D features to the policy. The AI
policy normalizes with buffers computed from training data only and persisted in the checkpoint;
normalization statistics never use reference values or test data. The nav core may expose a helper
but must not silently normalize. This keeps train/inference parity and leakage control in one
place. Rationale: input channels differ by orders of magnitude; training would otherwise be
unstable, but data-derived statistics must be versioned with the model.

## D010 — GNSS update timing and irregular real-data epochs
2026-12-20. Status: Accepted.
Every GNSS epoch maps explicitly to the nearest IMU sample (or a documented bracketing rule) and
the mapping/used update times are returned. Real-data gaps/irregular epochs are handled by the
same explicit mapping, not by assuming uniform 1 Hz. Interpolation may not use reference data.
Features use the GNSS values at the mapped epochs and their actual intervals; the LSTM hidden is
frozen across updates that are skipped. Verification documents all mappings.

## D011 — Sampling defaults: 50 Hz primary, 100 Hz for paper-parity checks
2026-12-20. Status: Accepted.
Approved defaults are 50 Hz IMU and 1 s windows; the paper's simulation used 100 Hz but its real
data used 50 Hz. All headline experiments use 50 Hz. The simulator/configs keep a 100 Hz mode for
sensitivity/paper-parity checks only if resources allow; scale is reported. `M=50` is fixed for
50 Hz 1 s windows.

## D012 — Industrial primary IMU profile; BNO055 secondary
2026-12-20. Status: Accepted.
Primary = ADIS16465-class industrial (paper's own real sensor was BNO055; public i2Nav-Robot uses
ADIS16465). Starting datasheet values (to be source-verified in `docs/nav_imu_profiles.md`): gyro
in-run bias instability 2 °/h, gyro ARW 0.15 °/√h; accelerometer in-run bias stability 3.6 µg
(≈3.53e-5 m/s²; Analog Devices ADIS16465 product page/datasheet; the 50 mGal third-party-table
value in the initial draft was rejected), accelerometer noise density ≈23 µg/√Hz (≈VRW
0.012 m/s/√h). Datasheet ARW/VRW are converted to white noise at 50 Hz; the
stationary 1σ bias instability is modelled as a first-order Gauss–Markov process with a documented
correlation time, plus optional constant turn-on bias and an on/off body-axis step bias. The
BNO055-like profile is secondary and never pooled with industrial data. Rationale: approved plan;
also avoids the paper's consumer/industrial mismatch being hidden.

## D013 — Direct GNSS PV simulation, no RF chain
2026-12-20. Status: Accepted.
GNSS PV are generated directly with configurable noise/outliers, lever arm, and outages; no
pseudorange/Doppler/RF simulation and no tight coupling. Matches the approved scope and the paper's
loose-coupling mechanism. Real-data GNSS ingestion must document how PV were obtained.

## D014 — Open data: i2Nav-Robot primary, UrbanNav secondary, no IMU pooling
2026-12-20. Status: Accepted.
Upstream i2Nav-Robot is 10 sequences/3.95 h, but the official portal was login-blocked at
acquisition time. The accessible verification subset (D030) is six sequences, ~2.6 h
(9,377 s), ADIS16465 at 200 Hz, OEM7 1 Hz positions, reference PVA at IMU centre, GPS SOW
timestamps. Only text files (IMU, GNSS, truth, odometry, calibration) are downloaded; no bags.
OEM7 `.pos` files provide position and std only, no velocity: verification must document the
velocity construction (causal backward differencing, with noise accounting) and apply it
identically to both filters; reference velocity must not be used. UrbanNav (Xsens 400 Hz,
SPAN-CPT 1 Hz truth, GNSS RINEX 1 Hz) is secondary; obtaining PV requires a GNSS processor
(e.g. RTKLIB), and feasibility is pending. Different IMUs are never pooled in one model;
sensor-specific retraining requires a frozen sequence-level split audited by the critic. Public
data support a pilot; the paper's 42 h/9 h/2 h real budget is not available.

## D015 — Honest training scale; pilot + largest feasible run
2026-12-20. Status: Accepted.
The paper's 8 h × 500-epoch training on an RTX 2080 Ti is GPU-class; local compute may not finish
it. Deliver a valid end-to-end pilot and the largest feasible paper-faithful run, and the full
50-trial outage verification. Never silently present a reduced model/scale as the paper-scale
comparison. All achieved scales (simulation hours, epochs, wall time, device) go in the logs and
final report. The same applies to real data: zero-shot pilot results are not paper-scale headline
results.

## D016 — Seed policy and paired trials
2026-12-20. Status: Accepted.
Training/validation seeds < 10 000 (validation 9000–9999); verification geometry seeds 10 000–10 004
and trial seeds 20 000–20 049. Both filters in a trial consume identical generated data, outage
and initialization. 50 unique trial seeds; training/validation seeds disjoint. If real-data
retraining is attempted, sequence-level split is frozen by verification before AI retrains and
audited by critic. No tuning on verification seeds. Each run records a config hash, code state,
device, seed, and command.

## D017 — Primary endpoint and reacquisition metric for the 60 s outage
2026-12-20. Status: Accepted.
Primary endpoint: 2D (N/E) position RMS over the 60 s outage relative to reference (paper uses 2D
RMS). Secondary: 3D RMS, final error at outage end, peak error, velocity RMS, attitude geodesic
RMS, reacquisition time. Win = lower primary endpoint on the paired trial. Paired analysis:
per-trial differences (learned − conventional), mean/median, win rate, 95% paired bootstrap CI
(10 000 resamples, fixed bootstrap seed) and trajectory-clustered bootstrap sensitivity. 50 trials
= 5 held-out trajectory geometries × 10 trial seeds. Reacquisition time = time from first GNSS
epoch after outage until 2D error ≤ max(1.0 m, 2× pre-outage aided 2D RMS) for 5 consecutive GNSS
epochs, censored at 60 s after reacquisition; both filters scored identically. Outage window is
pre-registered (suggested t=120–180 s of a 300 s trajectory); changes must be logged before
results. No post-hoc endpoint switching.

## D018 — CPU float64 reference vs MPS/float32 training
2026-12-20. Status: Accepted.
All tests and verification numbers use CPU float64 and trained weights cast to float64; a
documented float32 delta check is required. MPS/float32 may be used for training only after
equivalence/numerical checks. Performance runs and final CIs must run in the same precision regime
for both filters.

## D019 — Gate order: fully-aided before outage interpretation
2026-12-20. Status: Accepted as revised (user clarification 2026-12-20; see D026).
The learned filter must pass fully-aided playback (tracks the reference/GNSS error floor, no
divergence, no secular drift) before its outage performance is interpreted. Covariance/innovation
consistency (NIS/NEES chi-square) is required for the conventional MBKF but is **not** a claim
for the learned filter, which has no covariance output in the paper's DLKF. If the learned filter
fails fully-aided tracking, report failure and fix or document; outage wins cannot be claimed
from a broken estimator. No unresolved critical critic findings may precede verification.

## D020 — Data sufficiency conclusion (pre-registered)
2026-12-20. Status: Accepted.
Simulation supports the 50-run experiment and mechanism tests. The accessible public data (six
i2Nav sequences, ~2.6 h of the upstream 10-sequence/3.95 h set; D030) and UrbanNav (`~1.7 h` if
its RINEX yields a PV solution) support a pilot, not the paper's 9 h training / 2 h test headline
budget. The paper's 42 h of real data and its code are not public. The final report must state
this and all achieved scales. This conclusion may not be weakened to fit results.

## D021 — Learned correction timing and freeze semantics
2026-12-20. Status: Accepted.
At a scheduled valid GNSS epoch k: propagate to t_k with the held correction; build CNN window and
features; call policy; apply gain update with measurement y_k; snapshot pre-injection xpost; apply
feedback; replace the held correction with the new 6-vector for intervals after t_k. During
outages/stride skips there is no policy call; correction and LSTM hidden are unchanged. The policy
is called only for active samples; batch gather/scatter must leave skipped hidden intact.

## D022 — Learned-filter covariance diagnostics
2026-12-20. Status: Superseded by D026 (user clarification, 2026-12-20).
The learned filter's 9×9 covariance is propagated with the shared core and updated in Joseph form
using the DNN gain and the lever-arm-aware H; it is used for consistency diagnostics, not to
compute the gain. Report innovation/NIS consistency for both filters. If the DNN gain makes the
learned covariance inconsistent, that is a gate/reporting concern, not something to hide by
retuning on test data.

## D023 — Public-data frame origin and constant alignment
2026-12-20. Status: Pending verification.
The i2Nav truth is local NED relative to an unknown origin, while F9P positions are geodetic. A
constant origin/frame alignment may be needed. If so, it may use only the first valid GNSS epoch
and a constant offset (no time-varying reference use), applied identically to both filters and
documented/manifested. If this is impossible without leaking reference beyond t0, the pilot must
be labelled as requiring that alignment and the limitation reported. Verification proposes; critic
audits.

## D024 — Real-data GNSS velocity construction
2026-12-20. Status: Accepted (lead-confirmed conditions).
i2Nav F9P `.pos` provides no velocity. Both filters must consume exactly the same GNSS-derived
measurement stream. If velocity is needed, derive it **causally** from GNSS positions only using
current and earlier (and, if causal backward differencing, no future) epochs; never use reference
velocity. The derivative is applied to both filters, and its noise/correlation is propagated or
recorded in R (or an equivalent documented measurement-noise model). A position-only variant is
only a documented sensitivity and must not silently change the learned filter's 9×6 gain
interface. If this makes a fair zero-shot DNN comparison on i2Nav impossible, the simulated
50-trial experiment remains the primary claim and i2Nav is reported as a limited pilot. The
verification engineer decides and logs the construction; the critic audits. Future-GNSS central
differences are disallowed for causal inference.

## D025 — Paper's published tables/equations are reference only
2026-12-20. Status: Accepted.
Paper Q/R PSD values (Eqs. 10–11), IMU bias/noise tables, and reported RMS numbers are recorded as
reference values for sensitivity and discussion, not silently used for the industrial profile or
for verification tests. The paper's code/data are unavailable; no attempt to obtain proprietary
data.

## D026 — The learned DLKF has no covariance claim (user instruction)
2026-12-20. Status: Accepted. Supersedes D022 and narrows D019.
The paper's DLKF outputs only a learned 9×6 gain and 6-D IMU errors; it does not output a
covariance `P`. Verification must not present a claimed 1σ, NEES, NIS-consistency, or other
stated-uncertainty consistency claim for the learned filter. In Monte Carlo plots the learned
filter gets grey individual runs + blue empirical 1σ only, explicitly labelled as lacking a
covariance; if the conventional MBKF's claimed bound is overlaid, it must be labelled as the
baseline's claim, not the DLKF's. The nav core's internal learned-mode covariance is a diagnostic
implementation extra; it is not a DLKF output and must not be used as evidence of consistency.
The conventional MBKF still gets NIS and (where the full error-state covariance is available)
NEES chi-square checks. This limitation goes in the verification report and the final
data-sufficiency/critique. The verification-engineer may log internal diagnostic covariance for
debugging but must keep it clearly separate.

## D027 — Monte Carlo validation ownership and grey/red/blue plot contract
2026-12-20. Status: Accepted (user instruction).
The 50-run Monte Carlo validation is owned by verification-engineer and must not be reassigned to
nav-engineer or ai-engineer. Required adaptation of
Sensor Fusion with Extended Kalman Filters (lbyrepo), Lesson 4 "Monte Carlo Validation"
(https://lbyrepo.github.io/SensorFusionDemo/#lesson-4; source
https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md; MIT):
* 50 paired runs; each seed gives an identical sensor/GNSS/initial-state/outage realization to
  both filters; constant bias, white noise, and on/off step schedule are redrawn per seed;
  seeds and trajectories are frozen and excluded from training.
* Error-vs-time plots for position, velocity, and attitude components: light-grey individual
  runs, red filter-claimed 1σ (`sqrt(diag(P))`, averaged over runs) **only for the conventional
  MBKF**, blue empirical 1σ (std across the 50 runs). Mark the 60 s outage window and
  reacquisition. For the learned filter: grey + blue only with an explicit "no covariance"
  label; never draw its red bound; if the MBKF bound is overlaid, label it as the baseline's.
* Pair with outage-window/final-time boxplots or paired-difference plots and the required
  win-rate/paired-CI analysis.
* Conventional MBKF: NIS and, where the full error-state covariance is available, NEES with
  chi-square checks. Learned filter: no consistency claim.
* Record the plotting contract and reference URL/citation in the verification report and docs
  (`docs/references.md`). The primary 60 s-outage comparison remains simulation; i2Nav is the
  limited real pilot.

## D028 — AGENTS.md alignment and removal of residual learned-covariance wording
2026-12-20. Status: Accepted (lead-approved).
AGENTS.md was initialized by the lead at the repository root as the durable five-role map (the
lead is sponsor, not a sixth working role; the five working roles remain orchestrator,
nav-engineer, ai-engineer, critic, verification-engineer). The orchestrator corrected the one
leftover sentence in the verification-engineer section that required a "covariance-consistency
gate" for the learned filter; it now states the no-covariance gate exactly as D026. The
verification brief was checked and its residual "learned 9-state covariance from the
Joseph/diagnostic path" wording was removed: the learned filter is gated on tracking/no-
divergence/no-drift only, and the conventional MBKF carries NIS/NEES chi-square checks. README
and the specialist briefs link to AGENTS.md and docs/references.md. AGENTS.md is included in the
next coordination commit. No role or ownership boundary changed, so no lead approval of a role
change was needed beyond the explicit approval of this correction; the lead approved the edit.

## D029 — Per-seed constant turn-on bias addendum (Gate N addendum)
2026-12-20. Status: Accepted (lead-approved, user instruction).
The user's Monte Carlo adaptation requires the constant bias (as well as white noise and the
on/off schedule) to be redrawn per seed. The primary ADIS profile previously had a zero constant
turn-on bias, with per-seed variation only from the GM initial state and on/off events. The lead
approved adding, in addition to the 1σ GM bias instability and on/off bias, an independent
per-axis **constant turn-on bias stress draw**: uniform on ±0.02 m/s² for the accelerometer and
±0.0002 rad/s for the gyroscope. This is an explicit stress assumption, **not** a datasheet
claim. The draw is deterministic from the trial seed, independent of the geometry seed, recorded
in the dataset/metadata, and identical for both filters. nav-engineer implements it with
distribution/seed-determinism tests, updates the profile/API/assumption docs, and re-runs the
conventional baseline validation on seeds < 10 000 (retuning Q/R only if needed and only on those
seeds). Verification seeds 10 000–10 004 and 20 000–20 049 remain untouched and excluded from
training/tuning. AI must train and validate on the same final distribution after the Gate N
addendum is certified; the orchestrator certifies the addendum before AI launches its main
training run. Verification records the final generator distribution and seed mapping in its
protocol. The earlier Gate N certification covers the nav core; this addendum is a profile-level
extension, not a re-opening of the accepted conventions.

## D030 — i2Nav-Robot access fallback and pilot subset
2026-12-20. Status: Accepted (orchestrator; lead approved with conditions).
Lead conditions (2026-12-20) recorded: use the six-sequence mirror subset only for
non-commercial academic verification; retain the upstream attribution and GPLv3 academic-only
terms; state plainly that this is an independent mirror, not the official portal; prefer the
official data and document any switch if access becomes available; keep raw downloaded data under
gitignored `data/raw` and do not redistribute it in the repo or deliverables — publish only
derived results, checksums, and manifests; update every reference from the full 10-sequence/
3.95 h set to this six-sequence/~2.6 h subset; and note the missing official calibration if it is
not obtained.
Calibration update (2026-12-20): the upstream calibration file was obtained via the mirror
(`_upstream/calibration.yaml`, upstream attribution) and gives the antenna lever arm in the IMU
FRD frame: `gnss_lever = [0, -0.07, -0.365] m`. The verification audit supports its sign/axes
(clean median GNSS-minus-truth Down residual with the lever arm vs a ~0.37 m bias without it).
The missing-calibration caveat is therefore resolved for the six sequences; the official portal
itself remains inaccessible and this file is sourced with the mirror/upstream provenance.
The official i2Nav-Robot OneDrive folder link now redirects to a Microsoft login (anonymous
access denied) and the Baidu link requires login/client; there is no GitHub dataset release or
official mirror. verification-engineer found an independent academic mirror,
`hsuhernandez/Robust-MHE-Huber` at commit `a37d981`, which redistributes raw text files for six
of the ten sequences: building00, building02, playground00, street00, street01, street02
(9,377 s total, ≈2.6 h). Each has ADIS16465 200 Hz incremental IMU, OEM7 1 Hz GNSS positions
with std (not F9P; no velocity), RANGER odometry, and `groundtruth.nav`. The upstream dataset
data carry GPLv3 academic-only terms; the mirror's code is MIT. The pilot uses these six
sequences, never pools the ADIS16465 with another IMU, and documents the official-portal access
limitation, mirror URL/commit, upstream license, acquisition date, our own SHA-256 checksums,
and the ground-truth type per sequence (building00 is MM/INS; building02, playground00, street00,
street01, street02 are GNSS/INS per the upstream README). Raw data stays under gitignored
`data/` and is not redistributed. Mirror files are cross-checked against the upstream
sequence_detail/sha256sum where feasible. The accessible subset is ~2.6 h, not the full
~3.95 h; this further limits the real data claim (with D020). Opportunistic attempts for more
sequences continue without blocking. The 50-trial simulation remains the primary claim.

## D031 — i2Nav pilot GNSS measurement stream and R treatment
2026-12-20. Status: Accepted (orchestrator; lead notified).
i2Nav GNSS is positions-only (OEM7 `.pos` with std). Use a causal backward difference of GNSS
positions for velocity (current and previous GNSS epochs only; no future GNSS; never reference
velocity), applied to both filters. For the pilot use one constant conservative 6×6 R: position
sigma from the GNSS `.pos` std metadata, velocity sigma = sqrt(2)·sigma_p/dt from the differencing,
identical for both filters; do not derive R from reference errors or tune it against reference.
Lead conditions recorded: the R must document whether the 6×6 includes the within-epoch
position–velocity cross-covariance created by backward differencing; if it omits that cross term,
either include the full covariance or explicitly justify the constant conservative choice with an
error-bound argument and report diagonal-R and position-only sensitivities. The stream, causal
construction, and R must be reference-free and identical for both filters; the learned 9×6
interface may not be changed. Include the within-epoch p_k–v_k cross-covariance in the 6×6 R for
the primary pilot if the implementation allows (nav `FilterConfig.R` accepts a full 6×6 matrix);
document the residual cross-time correlation between v_k and v_{k+1}/p_{k-1} that a static R cannot
capture, and report diagonal-R and position-only sensitivities. Keep the 6-D update / 9×6
learned interface as primary; a velocity-inflated/position-only variant is a sensitivity only.
The frozen simulation baseline R/Q config is used unchanged for the 50-trial simulation; the
i2Nav pilot's R comes from GNSS quality metadata because its measurement construction differs,
and is applied identically to both filters. The simulation-trained learned model is zero-shot and
out-of-distribution on i2Nav; label it accordingly. For the local frame origin (D023), use only
the first valid GNSS epoch for a constant evaluation-frame alignment; reference truth must not
enter production initialization or features. The official i2Nav calibration was obtained
(see D030): antenna lever arm `[0, -0.07, -0.365] m` in ADIS16465 FRD, passed identically to
both filters; the zero-lever-arm fallback is not used.

## D032 — Conventional-baseline fairness under the D029 distribution
2026-12-20. Status: Accepted (lead instruction and approval).
The D029 constant turn-on bias addendum changed the primary simulation distribution after the
original conventional Q/R tuning. NIS/NEES consistency alone is not accepted as proof that the
conventional baseline is a fair/adequate outage baseline under the wider bias distribution.
Chosen option (b): nav-engineer re-runs the baseline tuning under the final D029 generator using
only development seeds <10,000, with a **pre-registered** candidate grid and selection metric
before running; candidates are selected on tuning seeds (9001/9002 with 9301/9302) and confirmed
on separate validation seeds (9004–9008 with 9304–9308). The resulting conventional config is
frozen (with hash) before Gate C. Verification seeds 10,000–10,004 and 20,000–20,049, and any
outage results from the 50-run verification set, may not influence the choice. Evidence includes
per-seed outage metrics, not just NIS/NEES. The critic explicitly audits this decision's order,
seeds, pre-registration, selection, validation, and frozen baseline. D029 amplitudes remain an
a-priori stress assumption; the 0.5x/2x step-bias sensitivity is useful if cheap but does not
block Gate A. D032 does not block AI training.


## D033 — CPU float64 required for training; float32 divergence evidence
2026-12-20. Status: Accepted.
The AI engineer's zero-policy 20 s comparison on the geodetic mechanization showed that CPU
float32 training is not numerically equivalent to the float64 CPU reference: final position
error ~2 m (float64) vs ~30 m (float32); loss ~1.3 vs ~51.6. This is a numerical-integration/
precision effect in the shared core, not a tuning issue. Per D018 and this evidence, all AI
training, validation, checkpoint selection, and verification comparisons use CPU float64; no
precision-optimization detour is taken now. The exact reproduction commands/logs and the
comparison details are to be recorded by ai-engineer in docs/ai_api.md/artifacts and audited by
the critic. MPS/float32 is not used for reported results.


## D034 — Pilot-scale learned model and separation of implementation vs paper-claim claims
2026-12-20. Status: Accepted (lead compute decision).
Given the measured CPU float64 training cost (~8.6 s/optimizer step; the 8 h/500-epoch config
would take ~11.5 h), the lead directed: proceed with Gate A tests and the reduced pilot
checkpoint, do not start the 8 h × 500-epoch run, and run the 50-pair verification with the pilot
checkpoint. The learned comparison must be labelled pilot-scale; Gate A certifies mechanics,
reproducibility, causality/leakage, and integration, not a paper-scale learned-gain result. The
critic must audit whether the achieved training is sufficient to support any performance
conclusion, and the final report must separate "implementation verified" from "the paper's
learned-gain claim tested." No automatic multi-hour extension: after Gate A the orchestrator
must send the lead the pilot learning diagnostics and, if warranted, a bounded proposal with a
wall-clock cap and expected value; the lead decides. The D032 baseline regrid continues on
development seeds only and must be frozen before Gate C.

**D032 completion/freeze (2026-12-20T15:36:14Z).** The pre-registered regrid was run on dev
seeds only (pre-reg SHA-256 21ff8a6962c4434a2089a271f5497e019fd1065ad52c473769d0ccd866ffc854;
grid SHA-256 2e72f9338e6a44351a31688dca3f501bb302ca2bc93424a1fdc2cf7daad20b29). Eleven
candidates were tested; R×2 and R×0.5 were NIS-ineligible; no Q alternative beat the incumbent
beyond the 2% protection margin; P0×4 was tuning-best (mean outage 2D 11.882 m vs incumbent
14.693 m) but failed the pre-registered confirmation on validation (mean 24.544 m vs 23.525 m;
lower on only 2/5 seeds; mean 3D 24.925 m vs 23.905 m; NIS passed). The incumbent was therefore
retained and `configs/nav_conventional.yaml` remains byte-identical to the pre-registered base,
SHA-256 `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`. Evidence: tuning
`artifacts/logs/nav_baseline_regrid_tuning.json` (SHA 8b5b6e3d...), validation
`nav_baseline_regrid_validation.json` (SHA 8b09e2d9...), freeze record
`nav_baseline_regrid_frozen.json` (SHA 358ed1f9...), documented in docs/nav_assumptions.md. No
verification seed, no 50-run outage result and no DNN result influenced the grid/choice. The
optional 0.5×/2× step-bias amplitude sensitivity was not run (not a Gate A blocker). The critic
must audit the order, seeds, pre-registration, selection, validation and frozen hash as an
explicit D032 audit item.

## D035 — Pilot training/verification distribution mismatch and interpretation limits
2026-12-20. Status: Accepted (lead instruction).
The 60 s training windows and the use of only t=0-start training windows are accepted **only** as
documented pilot deviations, not as the paper-faithful configuration. The AI Gate A report and
docs/ai_api.md must state: (i) the exact initialization protocol for training windows versus the
50-run verification runs, including whether verification states/lengths are out-of-distribution
for a model trained only on t=0-start 60 s windows; (ii) that data-only alignment
(`align_gnss_aided`) was used throughout and reference PVA was not substituted to make
mid-trajectory windows work (record the failed mid-trajectory evidence and why those windows were
dropped); and (iii) the resulting limits on interpreting the learned-filter outage comparison.
Verification must explicitly report the training/verification distribution mismatch rather than
silently treating the pilot as representative. Simulation remains the primary claim but is
labelled pilot-scale (D034). No 30-D ablation launch yet; AI sends a bounded plan/ETA after Gate A
for lead decision. D032 baseline SHA-256
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb` and the baseline decision are
part of Gate C evidence. Gate A is certified only after the orchestrator independently reruns the
tests and reviews the pilot checkpoint/report; the lead then creates the critic.

## D036 — Real-pilot consistency limitation and split fully-aided reporting (lead guidance)
2026-12-20. Status: Accepted (lead).
A labelled zero-policy smoke on street00 (conventional filter only; no AI checkpoint; not a Gate V
result) passed the real-pilot tracking thresholds (2D 0.119 m, 3D 0.203 m, velocity 0.043 m/s,
attitude 0.0325 rad) but failed the pre-registered consistency checks (NIS mean 2.94, expected
4.5–7.5; 9-D PVA NEES mean 112.8, expected 6.75–11.25; 86% above the χ²₉ 99.9% bound). The lead
directed:
- Treat this as a documented real-pilot limitation, **not** permission to retune the frozen
  R/Q/baseline or alter pre-registered thresholds after seeing real data. Preserve the numbers
  and the failed consistency check in the protocol history.
- Split the fully-aided report into (i) tracking/no-divergence/no-drift against the reference and
  (ii) covariance consistency (NIS/NEES). The simulation primary gate requires the conventional
  MBKF tracking and consistency checks to pass, and the learned filter to pass
  tracking/no-divergence/no-drift (no covariance consistency claim; D026). For the real pilot,
  report both: tracking passed while the pre-registered consistency checks failed. A tracking
  pass must not be silently reported as a full consistent-filter pass.
- Do not claim real-data covariance validation. Simulation remains the primary independent
  fully-aided/consistency evidence; the real pilot is a limited integration check with a
  correlated reference (five GNSS/INS truth sequences share the OEM7 receiver) and a conservative
  constant R.
- Verification investigates and documents likely causes without tuning: shared OEM7
  receiver/reference correlation, conservative R/within-epoch covariance model, cross-time timing
  correlation, lever-arm/time alignment, initialization/transient handling, and extraction of the
  9-D PVA NEES. Suspected implementation defects are routed to nav-engineer and critic, not
  patched in verification.
- Gate V can proceed for the primary simulation claim once Gate A/C are complete; the final Gate V
  report must state the real-pilot consistency failure honestly and label real-data conclusions
  partial. A real-pilot outage analysis, if run, is only a clearly labelled partial/exploratory
  integration check after the tracking-only preconditions (both filters) pass; it is not
  gate-qualified, not covariance validation, and its exact scope/gating is audited by the critic.
  No final DNN outage comparisons before Gate C (D019/D034).
The critic must audit D036 explicitly, including the split reporting, no tuning, the preserved
earlier smoke numbers, the cause investigation, and the partial/exploratory labelling.

## D037 — Real-pilot outcome: gate-qualified no, exploratory (B) after Gate C only
2026-12-20. Status: Accepted (lead final decision).
- **Gate-qualified status (A):** under the current protocol there is NO gate-qualified real-pilot
  outage analysis. The gate-qualified real fully-aided result is recorded as: tracking passes
  (2D 0.119 m, 3D 0.203 m, velocity 0.043 m/s, attitude 0.0325 rad on the labelled zero-policy
  smoke; to be re-reported with the frozen checkpoint), while the pre-registered consistency
  checks fail (NIS 2.94; 9-D PVA NEES 112.8). A tracking pass is not a consistent-filter pass.
- **Exploratory path (B):** authorized only as an explicitly non-gate-qualified exploratory
  secondary analysis, and only after Gate C with critic approval. It must use the frozen D032
  baseline, D031 R/stream and the frozen AI pilot-scale checkpoint; no R/Q/model tuning and no
  threshold/seed changes now. The sequence/window/outage selection must be frozen and recorded
  before the exploratory run. Keep the correlated-reference and pilot-scale caveats prominent.
  It is not part of the primary claim and must not be titled Gate V-qualified.
- The learned filter must still pass the tracking-only fully-aided thresholds on real data before
  any exploratory outage comparison; the conventional baseline's consistency failure does not
  waive the learned-filter tracking check. The 50-pair simulation remains the primary claim.
- Record this as a protocol amendment/decision before running (verification protocol amendment
  v0.6, preserving the prior failed consistency numbers in protocol history). Critic audits this
  decision and the exploratory pre-registration before the exploratory run.

## D038 — NEES handling: D038 baseline consistency regrid authorized; diagnostic-only amendment held (lead)
2026-12-20. Status: Accepted (lead final decision; supersedes the initial diagnostic-only direction retained below).
A dev-seed-only diagnostic (no DNN, no verification seeds, no tuning) showed the frozen D032
conventional baseline passes NIS but fails NEES over 300 s fully-aided windows (15-D means 41.4,
62.2, 31.4 vs expected 15; 9-D PVA means 17.2, 28.6, 14.0; NIS 6.34, 7.26, 6.51); the extraction
reproduces nav-engineer's 120 s evidence.

**FINAL lead decision (later 2026-12-20) — option (1): authorize the narrow pre-registered D038
baseline consistency regrid on development seeds <10,000 (not the diagnostic-only amendment).**
Conditions: keep the 15-state architecture; Q/R/P0 (and any already-approved covariance) tuning
only; preserve D032 and its evidence as history and label it superseded only if D038 produces a
candidate that both validates the pre-registered consistency checks and remains a fair outage
baseline; before running, pre-register the grid, eligibility/selection metric, tie-breaks,
separate tuning seeds (9001/9002 with 9301/9302) and validation seeds (9004–9008 with 9304–9308),
the 300 s fully-aided window/scoring (60–300 s), the NIS+NEES bands (NIS 4.5–7.5 with χ²₆ tail
≤0.5%; 15-D NEES 11.25–18.75 with χ²₁₅ tail ≤0.5%; 9-D PVA NEES 6.75–11.25) and outage-fairness
metrics plus a fairness tolerance so consistency cannot come at material outage cost. No
verification seeds (10,000–10004 / 20,000–20049), real-pilot data or DNN results may influence
it. If D038 cannot satisfy consistency without materially degrading outage fairness, stop and
return to option (2) with a documented limitation rather than forcing a result. If D038 succeeds,
freeze the final baseline before Gate C; retain/restore the stronger pre-registered fully-aided
NIS/NEES gate; the diagnostic-only v0.6 amendment is NOT finalized. Preserve the full
D032→D038 history, hashes and candidate evidence for critic audit. Gate A is unaffected; Gate V
waits for the frozen baseline and Gate C.

**Initial lead direction (HELD, not to be finalized while D038 is pending):**
- Preserve the original pre-registered NIS/NEES results and the failure. Do NOT retune D032
  R/Q/P0, do not alter D031, and do not hide the dev-seed evidence.
- Prepare protocol v0.6 as a pre-registered amendment **before** any final 50-seed or DNN
  comparison runs. For Gate V admissibility, define the fully-aided gate by
  tracking/no-divergence/no-secular-drift thresholds for both filters; keep NIS and NEES as
  mandatory conventional-MBKF diagnostics reported across seeds and window lengths, not as a
  retroactive pass/fail requirement for the outage comparison. The learned filter has no
  covariance (D026). The original NEES check/failure stays in the record and final report.
- Rationale: the conventional 15-state MBKF is the paper's baseline with the known model
  deficiency (bias random walk absorbing GM/on-off errors); a consistency failure is exactly the
  kind of limitation the DLKF claims to address. The comparison must not become "only a
  consistent MBKF may be tested." The primary 50-run outage endpoint is unchanged.
- Nav-engineer confirms whether any implementation defect contributes; there is no refit of the
  frozen baseline to make NEES pass. Critic audits this amendment and the mechanism explanation
  before Gate V. No verification seed or final DNN result was used for this amendment.
- This supersedes the earlier implication (D036 real-pilot guidance) that the simulation primary
  gate requires NEES to pass; the conventional NIS/NEES failure remains a reported limitation and
  part of the scientific interpretation. Simulation remains primary; real-pilot A/B (D037)
  continues separately.

## D039 — Learned-filter no-drift criterion preserved; slope-CI diagnostic flagged for critic
2026-12-21. Status: Accepted (lead).
The AI's 6-seed, 300 s fully-aided validation analog showed the learned pilot's E-axis slope mean
+3.96e-4 m/s with a 95% run-bootstrap CI [6.95e-5, 7.70e-4] excluding zero, although the
magnitude is well below the pre-registered 2e-3 m/s effect-size limit and the half-split drift
test passes. The lead directed: do not change the no-drift criterion or protocol now; preserve
the 6-seed analog result as a diagnostic, not a formal 50-run gate result; keep the original
slope-CI and effect-size numbers; flag the statistical-vs-practical-significance question for
critic review (added explicitly to Gate C task-4). Any clarification must come through a
documented pre-registered amendment before the 50-run verification, with critic/lead review, not
after seeing final results. The formal 50-pair fully-aided gate remains as pre-registered; if it
fails, the learned outage result is not gate-qualified.

**Update (lead, later 2026-12-21):** the lead approved **in principle** a pre-data v0.6
equivalence-test amendment: replace "95% CI of mean OLS slope contains 0" with "the 95% CI of
the mean OLS slope lies entirely within ±0.002 m/s per axis", retaining the |mean slope| ≤
0.002 m/s magnitude limit and always reporting the original "CI contains 0" result and the
magnitude. The 6-seed analog remains diagnostic. The amendment must be prepared as a pre-data
draft, reviewed by the critic and lead before the formal 50-run, recorded in protocol v0.6, and
must not change any outcome if approved late. The critic's Gate C audit scope includes this
question (task-4).

**D039 draft review (lead, 2026-12-21):** the lead reviewed verification's draft
`verification/protocol_drafts/protocol_v0.6_draft.md` (SHA-256
ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46) §4.12 and accepts the
equivalence-test approach in principle: axes N/E separately for both filters, per-run OLS over
[60,300) s, equal-weight mean of 50 trials, trial-level and trajectory-clustered bootstrap CIs,
|mean slope| <= 0.002 m/s AND both 95% CIs entirely within ±0.002 m/s; D-axis descriptive only;
the original "CI contains 0" result and magnitude always reported; 6-seed analog diagnostic;
explicit approval flag after critic+lead review; draft hash/approval in run metadata; the v0.5
criterion remains in force until approved; late approval cannot change outcomes. No other
threshold/endpoint/seed/window/baseline change. The draft is inactive now and does not alter
current gates.

**D038 pre-registration approval (orchestrator, 2026-12-21).** The D038 pre-registration
`artifacts/logs/nav_d038_prereg.json` (SHA-256
0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9; candidate-grid SHA-256
c288bb626889e6d7c1836158e380f3956d26ab7d422fd1a75d749a991847a222) was reviewed and approved
before any grid run. It fixes 12 Q/R/P0 candidates (15-state architecture), dev tuning seeds
9001/9002+9301/9302 and validation seeds 9004–9008+9304–9308, 300 s fully-aided 60–300 s
scoring, pooled protocol-consistent NIS/NEES gates and tails, outage-fairness tolerance
(validation mean 2D/3D/aided-pre ≤1.10× incumbent; per-seed outage 2D ≤1.50× incumbent same
seed), 2% incumbent protection, tie-breaks, confirmatory validation with no promotion, and
explicit fallback to option (2). Early diagnostic flag: no simple scaling tested on
non-selection dev seed 9601 met both the 15-D NEES mean lower bound and the ≤0.5% tail
(q_bias×3: 19.16/9.6%; a10g3: 11.87/1.9%; a10g3+pva2: 9.98/1.25%; ×30: 7.22/0%). The formal grid
may fail; if so, stop with D032 preserved and report the fallback. Component ablation evidence
(step-only 41.105/no-step 7.151) and no-implementation-defect finding are accepted as D038
evidence.

**D038 failure (tuning stage, 2026-12-21T00:19:50Z).** Pre-registered tuning on dev seeds
9001/9301 and 9002/9302 completed; no candidate met both NEES15 mean 11.25–18.75 and tail
≤0.005, so per pre-registration tuning stopped before validation and the fallback option (2)
applies. Configs unchanged; D032 remains frozen (not superseded). Evidence:
artifacts/logs/nav_d038_tuning.json. Numbers (pooled 60–300 s): d032_incumbent NEES15 41.574,
tail 0.3920, NIS 6.417; q_bias_a15_g3 mean 11.259, tail 0.0079; q_bias_a10_g3 12.592/0.0171;
q_bias_a10_g3_pva2 12.368/0.0165; q_bias_a6_g3 14.896/0.0389; q_bias_x10_both 10.587/0.0133;
q_bias_x30_both 7.719/0.0000; q_bias_x3_both 19.593/0.0961; p0_x4 42.969/0.4047; r_cov2
NEES15 37.143, NIS 3.395 (NIS out); q_bias_a10_g3_r2 NIS 3.017. NIS tail passed all; 15-D NEES,
especially the tail, is the blocker. More conservative Q also degrades outage (q_bias_x10_both
tuning outage mean 21.53 m vs incumbent 14.69 m), so consistency+fairness is unlikely. Component
ablation (seed 9601, 300 s): full 41.397, step-only 41.105, no-step 7.151, model-matched white
16.543/9-D 7.192/NIS 5.701; no implementation/extraction defect. No validation run, no
verification seeds/real-pilot/DNN data used. The fallback (diagnostic-gate v0.6 amendment with
D032 frozen and NEES failure preserved) is pending lead confirmation; no config/criterion change
has been made.

**D038 fallback confirmed (lead, 2026-12-21).** D032 remains the frozen final conventional
baseline; no further Q/R/P0 regrids. D038 remains a failed pre-registered tuning attempt (tuning
only, no validation) with full evidence preserved and the step-bias/no-defect finding. Protocol
v0.6 is authorized for critic review: Gate V admissibility by tracking/no-divergence/no-drift for
both filters; NIS/NEES retained as mandatory conventional-MBKF diagnostics across seeds and
window lengths (no covariance/NEES claim for the learned filter; original NEES failure/thresholds
prominent). The D039 no-drift equivalence wording remains separate and inactive until critic+lead
approval before the formal 50-run. Gate V waits for critic review and Gate C. No verification
seeds or DNN results were used for D038.

**D038 final record (2026-12-21T00:22Z).** D038 is closed as a failed pre-registered tuning
attempt; validation was not run; D032 remains final and unchanged. Final artifacts/hashes:
pre-registration SHA 0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9;
tuning JSON SHA 3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334; result
record SHA 2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab; no validation JSON
exists; nav tests 71 passed (D038 did not change code/config). Tuning outage degradation:
incumbent mean 14.693 m; q_bias_a15_g3 16.447 m (1.119×), a10g3 15.895 m (1.082×), x10 21.529 m
(1.465×), x30 27.559 m (1.876×). The 15-D NEES tail ≤0.5% was the binding constraint. Full
details in artifacts/logs/nav_d038_{prereg,tuning,result}.json and docs/nav_assumptions.md.


## D040 — 30-D model selected as primary verification candidate; 31-D retained as ablation/sensitivity
2026-12-21. Status: Accepted (lead decision, pre-verification; supersedes D006's 31-D primary).
Rationale: the paper states a 1×30 LSTM input in both the text and Figure 3; the 31-D input was our
interpretation of the sentence saying CNN outputs are concatenated with the four 30-D state/GNSS
components. The controlled, identical-protocol pilot trained both variants (100×60 s windows,
80 epochs, batch 50, CPU float64; same dev seeds; validation seeds 9601–9606/9701–9706): their
validation-loss difference is statistically indistinguishable (paired 31-D−30-D mean −4.5e-4,
95% CI [−0.0783, 0.0604]; 31-D better on 3/6 seeds), as are aided/outage metrics (all primary CIs
include 0); 31-D adds 2,593 parameters (~0.12%). The 30-D model is simpler and paper-consistent,
so it becomes the PRIMARY verification candidate; 31-D is retained as a reported ablation/
sensitivity (no separate 50-pair run). Both pilot results are preserved; this is a
pre-verification selection using only dev/validation data, with no verification seeds consulted.
Gate A is certified using 30-D as the frozen verification candidate (SHA-256
611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779); 31-D checkpoint SHA-256
1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757 remains available for the
ablation. All docs (AGENTS.md, contracts/D006, state, AI docs/gate report, verification protocol
v0.6, critic brief) are updated to 30-D primary + 31-D ablation/sensitivity. Critic audits the
selection and both checkpoints.

## D041 — Protocol v0.6 acceptance target frozen for Gate C review
2026-12-21. Status: Accepted as the single Gate C acceptance target (not protocol acceptance).
The frozen target is `verification/protocol_drafts/V06_critic_review_1c4f8064.md`, SHA-256
`1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`;
`verification/protocol_drafts/protocol_v0.6_draft.md` is byte-identical. Earlier targets
(738b7f97, ec2d812a) are superseded history. Contents: D040 frozen 30-D primary checkpoint
611d1e98… with 31-D ablation/sensitivity only; D038 failure/closed and D032 final baseline;
D038 fallback diagnostic-gate amendment; D036 split reporting; D037 real-pilot A/B; D039
no-drift equivalence words separate and INACTIVE. Approval guards remain false
(V06_PROTOCOL_APPROVED=False, D039_NO_DRIFT_EQUIVALENCE_APPROVED=False), the runner defaults to
v0.5 and refuses unapproved v0.6/equivalence, and final 50-pair runs require the frozen 30-D
primary. Verification tests: 50 passed. No edits to the target after freeze without a documented
decision and critic recheck. Live accepted protocol remains v0.5 (SHA 66a56262…). The draft's
status text saying Gate A awaits certification predates Gate A certification; approval metadata
will reference docs/reports/gate_a_certification.md and no technical content changes are needed.

## D042 — D039 sign-convention errata (critic M-1; reporting only)
2026-12-21. Status: Accepted correction (lead classified M-1 Major, reporting-only).
Critic M-1 found the AI 6-seed 300 s analog computed position errors as estimate − truth
(`p_err = p_ned − truth_p` in `analyze_pilot.py` and `compare_pilots.py`), opposite the frozen
convention `e = true − estimate` (D003, contracts §3, verification §4.4); this affected reported
slope signs and any signed-error outputs, not any filter, gate, or verification code. Original
AI analog raw values (estimate − truth): 30-D E +3.97e-4 m/s (CI [7.13e-5, 7.70e-4]); 31-D E
+3.96e-4 m/s (CI [6.95e-5, 7.70e-4]). Frozen-convention values: 30-D N +8.717e-5 m/s (CI
[−1.963e-4, 3.568e-4]), E −3.9658e-4 m/s (CI [−7.700e-4, −7.125e-5]); 31-D N +8.812e-5 m/s (CI
[−1.959e-4, 3.573e-4]), E −3.9585e-4 m/s (CI [−7.696e-4, −6.954e-5]). Critic independent 30-D
run: N mean +8.72e-5; E mean −3.966e-4, trial CI [−7.70e-4, −7.13e-5], trajectory-cluster CI
[−7.73e-4, −6.85e-5]. Magnitudes, CI containment, TOST/equivalence outcomes and the live v0.5
learned E-axis gate result are unchanged; under proposed D039 §4.12 equivalence both axes pass
(TOST p≈1e-4), under live v0.5 E fails (CI excludes 0). The frozen v0.6 target
(V06_critic_review_1c4f8064.md, SHA 1c4f8064…) and D039 archive ae26d1df define true−estimate and
contain no positive 3.96e-4 value; they are unchanged. AI-engineer must correct scripts, saved
summaries, plots and docs, preserve original evidence with hashes and an explicit errata, and
audit all AI-derived slope/error artifacts; critic re-audits. No final runs.


**D042 scope addendum (2026-12-21).** The M-1 sign audit also covers
`artifacts/logs/ai/float32_vs_float64_check.py`, whose signed `final_position_error_ned_m` /
`initial_position_error_ned_m` vectors (reported in docs/ai_api.md and the Gate A report) were
estimate−truth; AI-engineer is correcting/relabelling them, preserving originals and updating
hashes/docs (MSE/float32 conclusions unchanged). Internal `src/dlkf/nn/losses.py` uses
estimate−truth for sign-invariant smooth-L1/squared losses; it produces no signed slope/error
claim and is not changed.

## D043 — Gate C acceptance bar and batch-2 findings disposition (lead)
2026-12-21. Status: Accepted.
(1) M-2 (`--mode both` guard bypass) must be fixed and critic-re-audited before Gate C acceptance;
a final-like `--mode both` path bypassing the fully-aided gate is not acceptable in the
deliverable runner. (2) M-3: D031/protocol §6 real-pilot sensitivities S1 (diagonal R) and S2
(conventional-only position-only/velocity-inflated; learned 9×6 interface unchanged) must be
implemented with tests and scheduled before Gate V, and the critic must verify the
implementation/tests before Gate C acceptance; S3 is optional if feasible, otherwise record a
lead-approved omission rationale. Actual sensitivity results belong to Gate V; the code and
frozen protocol must exist at Gate C. (3) Gate C acceptance bar: zero unresolved Critical **and**
zero unresolved Major; M-1 (sign fix/errata, including AI signed-error artifacts), M-2 and M-3
must be closed and re-audited; minors affecting interpretation, reproducibility or report
accuracy must be closed; purely cosmetic minors may be carried only with a named owner and
deadline before Gate V. No Major may be carried without explicit lead approval. (4) The frozen
v0.6 target (1c4f8064…) remains unchanged unless the critic finds actual text errors; S1/S2 are
already required by §6/D031. No final 50-pair or real-pilot outage runs until Gate C acceptance
and M-3 code/sensitivities are approved. D038 closed; D032 final; D040 primary; D039 inactive.

## D044 — S3 quality-screened GNSS sensitivity omitted (lead-approved)
2026-12-21. Status: Accepted.
The D031/protocol §6 real-pilot sensitivity list is S1 (diagonal R, no within-epoch p–v cross
term) and S2 (conventional-only position-only/velocity-inflated; learned 9×6 interface unchanged),
both of which are implemented/scheduled for Gate V. S3 (raw vs quality-screened real GNSS) is
optional and is omitted: raw GNSS remains the primary stream, and quality screening would
introduce a new causal, reference-free screening rule and extra scope not required by D031. This
omission is explicit (not silently dropped), to be recorded in non-frozen final-run/approval
documentation and the Gate V report; the frozen v0.6 target (1c4f8064…) is unchanged.

## D045 — Gate C/v0.6 approval workflow and conditions (lead)
2026-12-21. Status: Accepted.
Workflow: owner fixes → critic re-audit + full Gate C report with v0.6/D039 recommendation →
lead approvals → verification activation → critic activation re-audit → Gate C acceptance → Gate V.
No blanket pre-approval of v0.6/D039; formal approval only after the full report verifies fixes,
M-2 seed guard, S1/S2 implementation, explicit S3 omission, and activation procedure. Approval
conditions: frozen target 1c4f8064… accurately records D040, D038 fallback/D032 final, D036/D037,
S1/S2, S3 omission, D039 separate/inactive; original v0.5 drift results remain mandatory;
approval records/hashes explicit; activation must not consume test data; final runs blocked until
Gate C acceptance. The target's §6 treats S3 as optional ("may be reported"), so the lead-approved
S3 omission (D044) is recorded in D031/decisions/state, protocol_constants, final_run_plan,
approval metadata and Gate V report without editing the frozen target; the target's historical
status lines ("Gate A awaits certification", "Gate C not yet created") are recorded as historical
in approval metadata per D041. Do not change the target unless a real text error is found.


**D042 completion evidence (AI, 2026-12-21).** M-1/m-2/m-8 fixes delivered and committed
(ae0c53e). Errata archive: `artifacts/logs/ai/errata_M1_estimate_minus_truth/` (originals,
manifest.json, README, audit_scan, regen_checks, test_run); manifest SHA-256
980eefc7be7ba9263579d6be7f48ec5761e5a9c0bf3c82be8d543eaaaa3e576e; refreshed
`final_artifact_hashes.txt` SHA-256
0eef65260e26df39c45c3db55325eb60b6496187f3aacf0399401262525afb7d (all `shasum -c` OK); 114 tests
passed in 63.94 s. Corrected scripts/artifacts: analyze_pilot (both pilots), compare_pilots,
float32_vs_float64_check, burnin_validation summaries; originals archived. Frozen-convention
slopes: 30-D N +8.717e-5 CI [−1.963e-4, 3.568e-4], E −3.966e-4 CI [−7.700e-4, −7.125e-5]; 31-D
N +8.812e-5 CI [−1.959e-4, 3.573e-4], E −3.959e-4 CI [−7.696e-4, −6.954e-5]. No
training/checkpoint/src/frozen-target change. Stale D038-pending wording and D040 config comments
corrected; run-recorded vs current config hashes documented (c220…/7e6d… vs fe054…/9f66…; YAML
equal). m-8 audit: compare_pilots has no signed output; float32 vectors corrected;
checkpoint_learning_diagnostics no signed trajectory error; losses.py sign-invariant internal
only, unchanged. M-1 closes after critic re-audit.


**D042 re-audit status (critic, 2026-12-21).** M-1/m-2/m-8 re-audit PASS on substance (85/86
checks in artifacts/critic/probe_ai_d040.py): corrected scripts/evidence match the critic's
independent 30-D run; errata 19 entries and hashes verified; float32 vectors corrected with MSE
unchanged; old positive E values only in labelled history/errata; m-2 YAML equal and both hashes
documented; D038 wording clean; m-8 confirmed. One new minor m-12: docs/ai_api.md quick-start
example uses verification seeds (20000/10000); AI is replacing it with a dev pair and refreshing
`final_artifact_hashes.txt`; M-1 closes after m-12 re-audit.

## D046 — v0.6 protocol accepted by lead (frozen target 1c4f8064…)
2026-12-21. Status: Accepted; activation authorized (no text changes to target).
The lead formally approved adoption of the frozen v0.6 target SHA-256
`1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c` as the accepted protocol,
including §4.13 D038 fallback diagnostic gate. Conditions: D032 final baseline; D038
failed/no validation; NIS/NEES mandatory conventional-MBKF diagnostics; no covariance/NEES claim
for the learned filter; both filters tracking/no-divergence/no-drift; original NEES failure and
D038 evidence prominent; per-window NIS/NEES run/reported; M-2 gate path enforced; approval
records/hashes filed; historical status lines handled via D041/activation metadata. Verification
authorized to activate with no test data consumed. The v0.6 approval record's
`gate_c_accepted=true` requirement is satisfied per the lead-approved workflow with notes that
Gate C was recommended by critic report (SHA 591bdb55…) and final closure follows the critic
activation re-audit.

## D047 — D039 §4.12 no-drift equivalence approved for pre-data activation
2026-12-21. Status: Accepted; active after protocol activation and before formal 50-pair data.
The lead approved the D039 equivalence rule exactly as reviewed: axes N/E, |mean OLS slope| ≤
0.002 m/s per axis and both trial-level and trajectory-clustered 95% CIs entirely within ±0.002
m/s, TOST alpha 0.025 one-sided, D-axis descriptive only, frozen `e = true − estimate` convention,
original v0.5 CI/magnitude always reported, reviewed-draft/target hashes and explicit approval
record in metadata, no test data consumed by activation, no post-hoc activation. Frozen target
1c4f8064… unchanged; historical "not in force" text handled by records, not a silent edit.

## D048 — D037 exploratory (B) conditionally approved; endorsements; m-3 closed
2026-12-21. Status: Accepted.
D037 exploratory real-pilot outage path (B) approved only after Gate C acceptance and active
protocol; learned real tracking-only fully-aided gate must pass; frozen 30-D checkpoint,
D032/D031 and sensitivities unchanged; no tuning; non-gate-qualified labels and
correlated-reference/pilot-scale caveats prominent; not part of the primary claim. Lead endorsed
D040 30-D primary/31-D ablation, D005/D007/D024/D026/D027/D030/D031/D036, and S3 omission per
D044. m-3 final-report test count fixed to 66 verification tests and accepted.


**D046 safeguard (lead, 2026-12-21, before activation).** The lead accepts the transparent
`gate_c_accepted` representation only with explicit safeguards: the approval record and activation
metadata must state that `gate_c_accepted=true` is a **temporary activation-authorization value**
for a Gate C whose critic report (SHA 591bdb55…) recommends acceptance and whose lead approval of
v0.6/D039 is recorded, while final Gate C acceptance remains contingent on the critic's activation
re-audit; no final-like or verification-seed runs occurred between activation and final closure;
the flag alone must not be cited as Gate C acceptance. After the activation re-audit, final Gate C
acceptance is recorded separately, citing the report SHA and closure; only then is Gate V
authorized.


**Activation-ordering audit item (lead, 2026-12-21).** The first activation at 01:02:22 occurred
before the lead's safeguard HOLD arrived; no final-like or verification-seed runs occurred.
Verification is rolling back to v0.5/flags false, preserving the first attempt and rollback, adding
the exact temporary-activation-authorization wording to approval record/activation metadata/
script/tests, and re-activating cleanly. Critic must explicitly verify in the activation re-audit:
(a) no final-like or verification-seed runs during the first activation/rollback interval; (b)
rollback restored v0.5/flags false before the clean attempt; (c) first attempt and rollback
preserved in protocol_history/records; (d) clean activation carries the exact
temporary-activation-authorization wording; (e) frozen target remained unchanged. If confirmed,
the event is a documented process deviation, not a data/technical defect. No final runs until final
Gate C acceptance.


**D046 activation completion (2026-12-21 ~01:05).** Clean activation committed a13db95 after
rollback of the 01:02:22 first attempt. Live protocol is byte-identical target 1c4f8064…; target
never edited; flags PROTOCOL_VERSION=v0.6, V06_PROTOCOL_APPROVED=True,
D039_NO_DRIFT_EQUIVALENCE_APPROVED=True. Records: ACTIVATION_RECORD 3b15510c…, V06 acceptance
2a92858a…, D039 approval 671960ef…, D037B approval 5e2322d1…. Temporary gate_c safeguards recorded;
first attempt/rollback preserved in protocol_history. Tests 67 passed + 1 state-aware skip.
Activation re-audit pending; final Gate C acceptance to be recorded separately (D049) after critic
PASS.

## D049 — Final Gate C acceptance
2026-12-21. Status: Accepted (final Gate C closure; Gate V authorized).
Gate C is accepted based on the independent critic report `docs/critic_report.md` (SHA-256
`591bdb555c8ee4cdeab2ad33a1b290e3aef4116deedaa701bc78959ad3716c7f`) and its activation re-audit
addendum `docs/critic_report_activation_addendum.md` (SHA-256
`6ed8e6225bee83c3db31b9ed331fa277a8d5e3f913e433020f2843ed2ade4509`; activation commit a13db95;
probe 55/55 checks; evidence artifacts/critic/probe_activation_audit*). No Critical findings and no
open Major findings: M-1/M-2/M-3 closed after re-audit; m-9 closed; remaining minors closed or
accepted as historical/process. The first-activation/rollback ordering event (first activation
01:02:22, rollback, clean activation 01:04:00) is audited and classified as a documented process
deviation, not a data or technical defect: no final-like/verification-seed runs or data occurred in
the interval; rollback restored v0.5/flags false before the clean attempt; first attempt and
rollback are preserved in protocol_history; the clean activation carries the lead-required
temporary `gate_c_accepted` safeguards; frozen target 1c4f8064… was never edited. Activated state:
live protocol = target 1c4f8064…; flags v0.6/D039 true; records ACTIVATION_RECORD 3b15510c…, V06
acceptance 2a92858a…, D039 approval 671960ef…, D037B approval 5e2322d1…; tests 67 passed + 1
state-aware skip; 114 nav+AI tests pass. Previous approvals: D046 v0.6, D047 D039 equivalence,
D048 D037-B conditional; D032 final baseline, D040 30-D primary. No final 50-pair or real-pilot
outage runs occurred before this record. Gate V/task-5 is authorized; verification may claim/start
task-5 once task-4 is completed (critic marking final closure). Gate V must follow
final_run_plan.md under the activated v0.6 + D039 equivalence protocol; no tuning.

## D050 — Framing of the Gate V negative result and Gate M mechanism scope (lead)
2026-12-21. Status: Accepted.
The gate-qualified primary result is preserved exactly: conventional mean 2D outage RMS 19.96 m vs
learned pilot 30-D 36.14 m; paired mean difference learned−conventional +16.19 m (trial 95% CI
[10.56, 21.87]; cluster [9.64, 22.97]); 13/50 wins. No rerun, retuning, architecture swap or
post-hoc threshold change; no longer retrain as a reaction without a separate lead-approved,
pre-registered follow-up proposal after Gate M. The final framing is precise: this is a negative
result for this pilot-scale 30-D model under the OOD 60 s outage / 300 s horizon (80 epochs,
t=0-only 60 s training, D035), not a refutation of the paper's paper-scale claim. Gate M mechanism
must quantify training adequacy/OOD, learned-vs-true IMU errors, learned gain vs MBKF/K_init,
baseline/known limitations (D032 NEES failure, high bias Q, no learned bias states), rule out
implementation/leakage causes, and explain why fully-aided learned error is also worse (2D 0.638 m
vs 0.223 m; att 0.028 vs 0.00456 rad). Verification finishes real-pilot primary/S1/S2, report and
task-5; critic audits Gate V and reviews Gate M/final claims; lead assigns task-6 to nav-engineer.
No 31-D 50-pair run; D037-B remains conditional.

## D051 — Gate M intervention matrix and seed set confirmed
2026-12-21. Status: Accepted (for execution once lead assigns task-6 after Gate V/task-5).
The Gate M plan (docs/nav_gate_m_plan.md, SHA-256
fb1c3150ed4ef3f383ae201d1b54ad1af31fe7f3d065cdc8bbe320a0c0b10c5f) and frozen analysis
(artifacts/logs/nav_gate_m_frozen_analysis.json, SHA-256
d9ab16c6eb00b54c35f7cde14cdae693dc08345fc4e20f93dd192abb8fed36e7) are accepted as the basis.
Interventions: learned_normal (learned K + learned c); K_init (initial checkpoint constant K_init,
c=0); freeze_gain (K fixed at K_init, learned correction + hidden updates); zero_correction
(learned K, c=0, held zero in outage); zero_policy (K=0, c=0); conventional D032; optional
labelled diagnostics only if needed. Same outage semantics (no policy calls inside outage; held
correction), frozen 30-D/D032/v0.6+D039, data-only init, gate disabled. Seeds: primary
9601–9606/9701–9706; optional secondary 9004–9008/9304–9308; no verification seeds; same-seed
120 s/30 s contrast; reproduce 40.85 m analog. No retraining/tuning/architecture swap or
production/checkpoint/verification/AI edits; primary result frozen. Deliver final mechanism
report/evidence under D050 framing, with critic review. Task-6 assignment pending lead after
task-5.

## D052 — Gate M plan approved in principle with critic additions
2026-12-21. Status: Accepted (for plan update; execution only after task-6 assignment).
Critic independently reproduced Gate M frozen window statistics/primary aggregates and approved
the plan in principle, adding pre-task-6 requirements: outage-only zero-held-correction
intervention (default-unchanged diagnostic hook + test) to separate held-correction harm from
aided-phase correction; same-seed conventional control (9601–9606) rather than cross-seed D032
means; explicit 15→9 gain caveat; pre-declared optional seeds; same-seed 120 s/30 s contrast and
reproduction of 40.85/9.43/0.6397 analogs; required quantifications (true IMU bias components vs
learned correction/conventional bias, attitude-growth mechanism, gain comparison, outage
decomposition, training adequacy/OOD, leakage/reproduction); separate diagnostic outputs/labels;
no retraining/tuning/31-D/50-pair/verification seeds; claims/data-sufficiency wording; critic
pre-execution review and post-execution audit. No execution/claim until lead assigns task-6 after
task-5.


**Gate V completion (2026-12-21).** Task-5 completed; verification report
`verification/reports/verification_report.md` SHA-256 e0950417…, summary
`artifacts/verification/gate_v_summary.json` SHA-256 355a67a4…. The gate-qualified simulation
primary is preserved as an honest negative: conventional mean 2D outage RMS 19.96 m vs learned
36.14 m; paired +16.19 m (trial 95% CI [10.56, 21.87]; cluster [9.64, 22.97]); 13/50 wins; no
retune/rerun. Conventional NIS 6.55 in band but NEES 43.67 (outage-window 65.16) fails as
mandatory diagnostic; no baseline covariance-consistency claim. Real pilot: learned 0/5 qualified
tracking (attitude), conventional 4/5 (playground00 R limitation; S2 passes all five),
consistency fails; no gate-qualified real outage; D037-B not run. S1/S2 conventional-only; S3
omitted D044. Verification suite 69 collected (68 passed + 1 state-aware skip); 114 nav+AI tests.
Critic consolidated Gate V audit and task-6/Gate M remain.

## D053 — Final Gate V acceptance
2026-12-21. Status: Accepted (task-5 complete; no final reruns).
Gate V is accepted based on verification report `verification/reports/verification_report.md`
SHA-256 `727975f1dea0ef3957bf170fdefe7a63100cd6d62884a95206e408b13891f33a`
(gate_v_summary SHA-256 `355a67a435b63adf6c1dfcc30a48daf10ec5ca5d5fb42483b7a5676a729b5c44`)
and the critic's consolidated Gate V audit `docs/critic_report_gate_v.md` SHA-256
`c9f5607c29804bce9b7134b217311878048ec56d3664a02dbbcffe499989ea9e` (93/93 independent checks;
m-14 closed; no Critical/Major findings; Gate V recommendation ACCEPT). The gate-qualified
simulation primary is preserved exactly: conventional mean 2D outage RMS 19.955 m vs learned
36.145 m; paired mean difference learned−conventional +16.189 m (trial 95% CI [10.564, 21.873];
trajectory-cluster [9.637, 22.972]); 13/50 wins; all five clusters favor conventional; both
filters passed the 50-pair fully-aided gate under active v0.6+D039 with the original v0.5 no-drift
result reported. Conventional NEES failure is prominent (full 43.67, outage window 65.16; NIS
tail fails outage/post), with no baseline covariance-consistency claim. Real pilot: learned
qualified tracking 0/5 (attitude), conventional 4/5 (playground00 R sensitivity; S2 passes all
five but consistency fails), conventional consistency fails (NIS 61.60, 9-D NEES 4394.77);
building00 stress descriptive; no gate-qualified real outage; D037-B not run; S1/S2
conventional-only; S3 omitted D044; no learned covariance claim. No 31-D 50-pair run, no tuning,
no post-hoc changes, no primary reruns; 69 collected (68 passed + 1 state-aware skip); 114
nav+AI tests. The negative framing is D050 (pilot-scale 30-D under OOD 60 s outage/300 s horizon,
not a refutation of the paper's paper-scale claim). Gate M task-6 is next; final claims/limits
require critic review before release.


**D053 lead formal acceptance (2026-12-21).** The lead formally accepted Gate V, citing critic
consolidated audit SHA c9f5607c…, Gate V report SHA 727975f1…, and summary 355a67a4…; no
Critical/Major findings; m-13/m-14 closed; task-5 complete. Preserve D050 framing and all frozen
primary results exactly; real pilot remains secondary/limited and negative; no learned covariance
or baseline-consistency claim; no further primary/31-D/retuning runs. Gate M may execute once the
critic approves the task-6 addendum, on dev/validation seeds only, with the frozen primary and
diagnostic hook default-off. Critic must review Gate M evidence and final report claims/limits
before release; final report routed to lead for final approval.

## D054 — Gate M task-6 code-scope authorization and addendum v2
2026-12-21. Status: Accepted (lead Gate M execution authorization; critic pre-review).
Authorized code/doc scope for task-6: `src/dlkf/nav/runners.py` default-off diagnostic hook
(`zero_held_correction_at_outage` only; default path byte-identical; learned-only; finite
interval validation; zeroes held correction only for propagation intervals whose endpoint is in
(lo,hi]; restores in finally; records zeroed indices/interval; post-check no policy calls in
[lo,hi)); regression tests in `tests/test_nav_learned.py`; `scripts/nav_gate_m_*` analysis
runners; `docs/nav_gate_m_task6_protocol_addendum.md`; DIAGNOSTIC outputs under
`artifacts/logs/nav_gate_m/` only. No configs, checkpoints, default behavior, verification or AI
files changed; no edits after the first Gate M run. Addendum v2 SHA-256 e82f17c4… (status +
implemented-hook record) supersedes v1 3cd18bb3… (which the critic cited in its pre-execution
approval); v2 is frozen for critic re-check before execution. Critic reviewed the hook/tests:
initial.pt K_init confirmed, hook tests 2/2 pass, full tests 116 passed; plan/frozen-analysis
hashes unchanged. Conditions: reproduction gate first (40.85/9.43/186.21/29.27/0.6397/0.6919;
>2% mismatch stop), 300 s (120,180)/120 s (60,90) zeroed counts 3000/1500, no policy calls in
outage, hidden freeze/correction resumption, wrappers for all matrix variants, same-seed
conventional, optional 9004–9008 only, D050 framing, no verification seeds/50-pair/31-D/tuning/
retraining/primary reruns.

**D054 critic final pre-execution approval (2026-12-21).** Critic re-verified addendum v2 SHA
e82f17c4… (v2 adds §3.1 hook/test hashes and §6 authorization state; substantive protocol unchanged
from v1), hook in `src/dlkf/nav/runners.py` SHA 39adf1c1…, tests `tests/test_nav_learned.py` SHA
78fa1401…, nav test log ef4ac124… (73 passed), full `pytest tests` 116 passed (73 nav incl. 2 new
hook tests + 43 AI); plan/frozen-analysis/initial.pt unchanged; no config/checkpoint/verification/
AI edits. Gate M execution authorized. Conditions: commit addendum+hash record+hook+tests+task-6
runner; exact code-scope hashes; reproduction gate first + no-hook dev replay; hook 300 s (120,180)/
120 s (60,90), zeroed counts 3000/1500, 0 outage calls, hidden freeze/correction resumption;
same-seed conventional 9601–9606; zero_held in matrix; 120/30 contrast; optional 9004–9008;
quantifications; artifacts/logs/nav_gate_m/ DIAGNOSTIC + manifest; no verification seeds/primary/
50-pair/31-D/retraining/tuning; D050 framing; mechanism report for critic audit/final review.

## D055 — Final Gate M acceptance
2026-12-21. Status: Accepted (lead formal acceptance; task-6 completion to be marked by nav-engineer).
Gate M is accepted based on the nav-engineer mechanism investigation and the independent critic
Gate M audit. Accepted evidence hashes: mechanism report `docs/nav_gate_m_mechanism.md` SHA-256
`f8741b11e14956a29daa5688dadc8537110a27021ac1aeb673adb5106985fa40`; mechanism evidence
`artifacts/logs/nav_gate_m/mechanism_evidence.json` SHA-256
`53dab75b6b1733cd8278c5db72f9902eea1ef6ba96b1e5594d769c50fc3b0449`; verdicts
`mechanism_verdicts.json` SHA-256 `3fb603e5a1fbd2ae577f2d02218f6620f4411a1b064058b3b4218abc725553d6`;
`final_manifest.json` SHA-256 `f17412e2bc1745ce495aebf90b5c3f46a4a5c9b2e37af5afe9ef5a6c35bc4d8b`
(81/81 files match); `run_manifest.json` SHA-256 `3d4c7d3dfa5487ea0fe56a037d335f0dd9f847df08a82cab7c735d0adfe017e2`;
`m15_erratum.json` SHA-256 `fff287280ad5287208292f10967b59aa7c8ea1dfa869e6706953bc455313ab58`;
`scripts/nav_gate_m_analyze.py` SHA-256 `4cbfa8f42984d9dc47551220a4f9f215b390e863174c0844b71239c607bc8e2c`;
code scope commit `fae7ccc` (hook `39adf1c1…`; tests `78fa1401…`); task-6 addendum v2 SHA
`e82f17c4…`; critic Gate M audit `docs/critic_report_gate_m.md` SHA-256
`dcfdc0759b1947d3083bdd2c1f2f988b05325eb090e8c2efa664ddcae14fb8ab`. No Critical/Major; m-15
(metadata reconciliation, verified metadata-only relative to audited `7e058891…`/`dd07e888…`) and
m-16 report edits closed. The critic report final hash `dcfdc075…` supersedes `ffb836ca…` cited in
the lead's earlier acceptance message after this metadata-only reconciliation; conclusions and
D050 framing are unchanged. Mechanism findings: reproduction exact / fully aided within 1.3e-5;
no implementation/leakage defect; 9-state shell has no bias states and its trained gain/correction
are effectively static and far below the D029 total bias (residual/true 1.025/1.066 vs
conventional 0.639/0.804); attitude grows over 300 s; held outage correction is not the primary
cause (+0.3 m); learned gain helps over K_init but loses to D032; baseline D032 is NEES-deficient
but still better; OOD amplifies an in-present in-distribution gap. Six-seed matrix is descriptive/
unpowered; 50-pair Gate V primary remains authoritative; optional 9004–9008 not run. No
retraining/tuning/architecture swap/31-D/50-pair/primary reruns; D050 framing preserved.
Final report release candidate `docs/final_report.md` SHA-256
`e5dab9fc3ad776a850a4b90b49adf79a3f1d20ce607427bf9d5242d1a3bb4d30`; lead final approval (D056)
pending. Task-6 to be marked completed by nav-engineer.

## D056 — Lead final approval and release of the final report
2026-12-21. Status: Accepted and released.
The lead reviewed and approved the release candidate `docs/final_report.md` SHA-256
`e5dab9fc3ad776a850a4b90b49adf79a3f1d20ce607427bf9d5242d1a3bb4d30` as FINAL. The critic
verified that release candidate (no issues; all 14 cited hashes match actual bytes; claims/limits,
D055 consistency and gate framing pass; m-15/m-16 closed; task-6 completed). The report was then
marked FINAL by a metadata-only status/D056-citation edit; final SHA-256 is
`b8b0f9a825c2d3b62aaf127629ed6876d7408d0aa99f178ed4c21cd0c43fba38`. No result, evidence, threshold, seed, configuration or checkpoint changed; no
reruns occurred. Gate C, Gate V and Gate M remain accepted (D049/D053/D055); D050 framing, frozen
primary negative, real-pilot/no-outage limitations and data-sufficiency limits are preserved.
Release headline: gate-qualified 50-pair simulation primary is an honest negative for this
pilot-scale 30-D model under the OOD 60 s outage/300 s horizon (conventional mean 2D outage RMS
19.96 m vs learned 36.14 m; paired +16.19 m, trial 95% CI [10.56, 21.87], cluster [9.64, 22.97];
13/50 wins), not a refutation of the paper's paper-scale claim; real pilot limited/negative (no
gate-qualified real outage; D037-B not run); mechanism predominantly structural no-bias-state/
static-policy plus pilot-training/objective, with OOD amplification; no implementation/leakage
defect; implementation and all gates independently verified (116 nav+AI tests; 69 verification
collected, 68 passed + 1 state-aware skip).
