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
2026-12-20. Status: Accepted (follows the lead's approved plan; paper evidence recorded).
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
i2Nav-Robot: ~3.95 h (10 sequences, 1060–2110 s), ADIS16465 at 200 Hz, F9P/OEM7 1 Hz positions,
reference PVA at IMU centre, GPS SOW timestamps. Only text files (IMU, GNSS, truth, odometry,
calibration) are to be downloaded; no bags. F9P `.pos` files provide position and std only, no
velocity: verification must document the velocity construction (e.g. differencing the GNSS
positions, with noise accounting) and apply it identically to both filters; reference velocity must
not be used. UrbanNav (Xsens 400 Hz, SPAN-CPT 1 Hz truth, GNSS RINEX 1 Hz) is secondary; obtaining
PV requires a GNSS processor (e.g. RTKLIB), and feasibility is pending. Different IMUs are never
pooled in one model; sensor-specific retraining requires a frozen sequence-level split audited by
the critic. Public data support a pilot; the paper's 42 h/9 h/2 h real budget is not available.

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
2026-12-20. Status: Accepted.
The learned filter must pass fully-aided playback (tracks reference/GNSS error floor, covariance/
innovation consistency, no secular drift) before its outage performance is interpreted. If it
fails, report failure and fix or document; outage wins cannot be claimed from a broken estimator.
No unresolved critical critic findings may precede verification.

## D020 — Data sufficiency conclusion (pre-registered)
2026-12-20. Status: Accepted.
Simulation supports the 50-run experiment and mechanism tests. Public i2Nav-Robot (~4 h) and
UrbanNav (~1.7 h) support a pilot, not the paper's 9 h training / 2 h test headline budget. The
paper's 42 h of real data and its code are not public. The final report must state this and all
achieved scales. This conclusion may not be weakened to fit results.

## D021 — Learned correction timing and freeze semantics
2026-12-20. Status: Accepted.
At a scheduled valid GNSS epoch k: propagate to t_k with the held correction; build CNN window and
features; call policy; apply gain update with measurement y_k; snapshot pre-injection xpost; apply
feedback; replace the held correction with the new 6-vector for intervals after t_k. During
outages/stride skips there is no policy call; correction and LSTM hidden are unchanged. The policy
is called only for active samples; batch gather/scatter must leave skipped hidden intact.

## D022 — Learned-filter covariance diagnostics
2026-12-20. Status: Accepted.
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
