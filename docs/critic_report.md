# Independent critic report — Gate C audit

**Author:** `critic` (independent, read-only with respect to production code, tests, configs, data,
checkpoints, verification results and orchestrator-owned docs). **Date:** 2026-12-21
(Asia/Singapore). **Scope:** Gate C independent audit requested by the lead/orchestrator and shared
task `task-4` (see [`docs/briefs/critic.md`](briefs/critic.md) and [`docs/state.md`](state.md)).
**Evidence:** all critic scripts, logs and summaries are under `artifacts/critic/`; this report is
the only file I write outside that directory. **No production code, tests, data, checkpoints,
configs, verification results or orchestrator docs were modified by the critic.**

> **Status: Gate C audit complete; Major M-1/M-2/M-3 are CLOSED after re-audit (§9).** Remaining
> items are the m-3 draft test-count line in `docs/final_report.md` (orchestrator, before report
> release) and, only if v0.6/D039 are activated before Gate C acceptance, the activation
> re-audit (§9.5). No Critical finding has been identified at any point.

---

## 1. Gate C recommendation and unresolved-critical statement

**Unresolved Critical findings: NONE.** I found no defect that invalidates the frozen conventions
(frames, error-state sign, attitude injection, lever arm, Earth/gravity/transport), the shared
mechanization/filter core, causality or outage semantics, D005 data-only initialization, D024
position-only real-GNSS handling, the conventional/learned comparison fairness, the D032/D038
baseline record, the D040 model selection, a verification endpoint, or a result used by the
Gate V protocol.

**Major findings (gate/reporting integrity; all three closed after re-audit per lead ruling D043):
M-1, M-2, M-3** — see §3 for reproduction and §9 for closure evidence. They were
reporting/guard/procedure findings, not errors in the simulation/filter math or in the formal
verification metrics. **No Major or Critical finding remains open.**

**Gate C recommendation: ACCEPT Gate C** — no unresolved Critical or Major findings; the
remaining minors are either closed or process/draft items that do not affect any result or claim
(m-3 draft test-count line in `docs/final_report.md`; m-9 closes automatically when activation is
re-audited; m-4 accepted as historical). Conditions on Gate V, not blockers to Gate C:
1. m-3 draft test-count line updated (currently "50"/"18→47"; final count 66 verification tests)
   before the final report is released;
2. if v0.6 acceptance and/or D039 approval is activated before Gate C acceptance, the activation
   re-audit in §9.5 must be completed (I re-audit the activated state: live protocol hash, flags,
   approval records, state-aware tests, no data consumed, guards intact);
3. Gate V runs only after Gate C acceptance, using the frozen 30-D checkpoint, D032 baseline,
   approved protocol/rule and the two-step gate; no 31-D 50-pair run; D037-B only under its
   conditions.

The live accepted protocol remains **v0.5** (`verification/protocol.md`, SHA-256
`66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8`) until lead approval; the
frozen v0.6 acceptance target is `verification/protocol_drafts/V06_critic_review_1c4f8064.md`
(SHA-256 `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`). No final 50-pair,
real-pilot outage or verification-seed run occurred during my audit.

---

## 2. Independence, method and evidence inventory

I read `AGENTS.md`, `docs/contracts.md`, `docs/decisions.md` (through D044), `docs/state.md`,
`docs/briefs/critic.md`, the Gate A certification, the paper (`shuoli_2026.pdf` facts frozen in
contracts §2 and cross-checked against the protocol), nav/AI API and assumptions docs, the v0.5
protocol and the frozen v0.6 target, the D039 archive, and the code/tests/evidence. I then wrote
independent probes rather than relying only on owner tests.

**Seed discipline:** all critic probes use development/validation seeds (<10 000) only. I did not
run any trial on verification geometry seeds 10 000–10 004 or trial seeds 20 000–20 049, and I
scanned all pre-Gate-C verification artifacts: zero final-like seed mentions; every pre-Gate-C
smoke uses dev seeds 9001–9003/9301–9303 or validation seeds 9601–9606/9701–9706. No final
50-pair artifact exists (`artifacts/verification/mc/` absent).

**Test suites re-run by the critic (final fixed tree in §9.4):**
- `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` → **114 passed** (nav 71 + AI 43) on the
  pre-fix tree and **114 passed** (68.69 s) after the AI fixes.
- `MPLCONFIGDIR=.cache/mpl PYTHONPATH=src python3 -m pytest verification/tests -q` → **50 passed**
  pre-fix; **66 passed** (20.96 s) on verification commit `71b74ce`.

**Independent probe inventory** (`artifacts/critic/`; summaries are JSON files with every check):

| Probe script | Checks (pre-fix) | Main evidence |
|---|---:|---|
| `probe_nav_core.py` | 39/39 | WGS-84/quaternion/Euler/SO(3), Earth/gravity/derivatives, lever arm, ideal-IMU truth replay, Earth/gravity activation, Φ/F/H finite differences, Q PSD/units, inject/state-error roundtrip, R |
| `probe_filters_causal.py` | 33/33 | D005 truth-mutation, D007 future/xpost causality, outage no-call/hidden-freeze/held-correction, correction sign, measurement timing, shared core, gating/P0/fairness |
| `probe_ai_d040.py` | 70/70 pre-fix; **87/87** post-fix | 30-D/31-D checkpoints via API, architecture/CNN bypass/eval/dropout/hidden/batch-independence/normalization, training logs/selection, D040 paired stats, structured seed-leakage scan, dev-rollout z-scores/outputs, D040 relabel, claims, M-1/m-2/m-8/m-12 closure |
| `probe_sim_d029.py` | 38/38 | ADIS datasheet conversions, D029 bounds/uniformity/independence/streams/geometry, white/GM/step statistics, 12 h Allan ARW/BI, 3-D trajectory diversity, truth antenna lever arm/derivative, GNSS noise/outage, train/verify generator match |
| `probe_d032_d038.py` | **45/45** | D032/D038 hashes/pre-reg order/grid hashes/seeds/recomputed eligibility/D032 final/no validation, independent NEES/NIS recomputation on 120 s and 300 s dev seeds, endpoint-convention reconciliation |
| `probe_data_d024.py` | 38/38 | 24 raw-file checksums vs manifest, mirror/license/provenance, causal GNSS differencing, R structure/cross-cov, 200→50 Hz decimation, lever-arm sign, D036 smoke reproduction, D037 labels/guards, same stream for both filters |
| `probe_protocol_guards.py` | 41/42 pre-fix (stale m-1); **61/61** post-fix | v0.5/v0.6 hashes and invariants, approval guards/CLI refusals, M-2 refusals/hardening, M-3 sensitivity dry-runs/S3, m-5 PD gate, m-6 caption, m-10 trace, activation readiness, no-drift synthetic cases/TOST/cluster CI, 6-seed analog gate, plot contract/figdata, stale-metadata scan |
| `probe_d033_d039_stats.py` | 6/6 | float32-vs-float64 independent reproduction in frozen sign convention, D039 operating-characteristic simulation |

**Additional critic runs:** 6-seed 300 s fully-aided analog with the frozen 30-D checkpoint
(`artifacts/critic/d039_analog_30d/`); 1-trial dev-seed 300 s/60 s-outage smoke
(`artifacts/critic/dev_smoke_30d_outage/`, dev pair 9001:9301, labelled dev smoke); independent
D036 zero-policy real smoke on `street00` (`artifacts/critic/real_smoke_street00/`).

Exact commands are listed in §8.

---

## 3. Findings

Severity definitions used: **Critical** — can invalidate a reported conclusion or a frozen
convention/claim (frames/sign/units, leakage, causality, outage semantics, baseline fairness,
gate order, endpoint); **Major** — serious integrity/reporting/guard/procedure defect that does
not itself change a validation result; **Minor** — small accuracy/reproducibility/metadata issue.
Per lead ruling D043, Gate C acceptance requires zero unresolved Critical **and** zero unresolved
Major; interpretation/reproducibility/report-accuracy minors must be closed; purely cosmetic
minors may be carried only with a named owner and a pre-Gate-V deadline.

### Critical

None.

### Major

#### M-1 — AI 6-seed diagnostic and float32 signed errors used `estimate − truth` (reporting-only sign convention) — **CLOSED after re-audit (§9.1)**
- **Where:** `artifacts/logs/ai/pilot_{30d,31d}/analyze_pilot.py` (`p_err = res.p_ned − truth_p`),
  `artifacts/logs/ai/compare_pilots.py`, `artifacts/logs/ai/float32_vs_float64_check.py`
  (`err = res.p_ned − truth`). The frozen convention is `e = true − estimate` (D003, contracts §3,
  `mc_metrics.pva_errors`, protocol §4.12).
- **Impact:** the 6-seed analog's reported learned E-axis slope sign was opposite (+3.966e-4 vs the
  frozen-convention −3.966e-4 m/s); signed float32/float64 error vectors were likewise opposite.
  Magnitudes, CIs, TOST/equivalence outcomes, MSE and the live v0.5 gate result are unchanged
  (sign-symmetric). No filter, verification metric, gate, checkpoint or protocol code used the
  wrong sign; the formal verification metrics were already correct.
- **Reproduction:** inspect `analyze_pilot.py` line 84 (pre-fix) and compare with
  `verification/scripts/mc_metrics.py:pva_errors`; my independent 300 s run gives E mean
  −3.966e-4 m/s, trial CI [−7.70e-4, −7.13e-5], cluster CI [−7.73e-4, −6.85e-5], N +8.72e-5.
- **Fix/owner:** ai-engineer (lead ruling D042); originals preserved under
  `artifacts/logs/ai/errata_M1_estimate_minus_truth/`; scripts, signed summaries, float32 evidence
  and docs corrected; D039/state/protocol-notes errata recorded; frozen v0.6 target unchanged
  (it contains no numeric 6-seed slope and defines `e = true − estimate`). Verified in §9.1.

#### M-2 — `--mode both` (and unvalidated dev-pair seeds) could bypass the fully-aided gate guard for final-like runs — **CLOSED after re-audit (§9.2)**
- **Where:** `verification/scripts/run_sim_verification.py` (pre-fix L667–675):
  `is_final_like` runs requiring `--confirm-aided-gate` were enforced only for `--mode outage`;
  `--mode both` merely printed a warning and then ran the outage without a gate check. In
  addition, `--dev-pair(s)` seeds were not validated `< 10000`, and a `--policy zero` run without
  dev pairs was exempt from final-like checks, so verification seeds could be consumed by a
  non-final/zero-policy run without the gate or D040 30-D restriction.
- **Impact:** the protocol says "the runner enforces this with `--confirm-aided-gate`"; a final
  50-pair outage could be produced without a passing fully-aided gate if the two-step plan were
  not followed. No final run occurred; the planned two-step path refused correctly.
- **Reproduction:** `artifacts/critic/probe_protocol_guards.py`
  (`OBSERVED_guard_gap_mode_both_bypasses_aided_gate` on the pre-fix tree; in-process patch of
  `run_group` so no data or verification seeds were generated; `artifacts/critic/guard_probe_both/`).
- **Fix/owner:** verification-engineer; refuse final-like `--mode both`, validate dev-pair seeds,
  close the no-dev/zero-policy exemption, add tests; two-step gate remains. Verified in §9.2.

#### M-3 — D031/protocol §6 real-pilot sensitivities S1/S2 were not runnable or scheduled — **CLOSED after re-audit (§9.3)**
- **Where:** protocol v0.5/v0.6 §6 and D031 require reporting S1 (diagonal R, no within-epoch
  p–v cross term) and S2 (conventional-only position-only/velocity-inflated; learned 9×6
  interface unchanged). `i2nav_prep.py` computed `R_metadata_diagonal`, but pre-fix
  `run_real_pilot.py` had no flag to use it and no S2 path; `final_run_plan.md` did not schedule
  S1/S2. S3 (quality-screened GNSS) was optional.
- **Impact:** the limited real-pilot report would have omitted D031-required sensitivities. The
  simulation primary claim was unaffected; no sensitivity result existed yet.
- **Fix/owner:** verification-engineer: `--sensitivity {s1_diag_r,s2_pos_only}` conventional-only,
  fully-aided-only path (learned not run; 9×6 interface untouched), tests, and final-run-plan
  scheduling; S3 omitted explicitly per lead D044. Verified in §9.3.

### Minor

| ID | Finding | Owner | Status / deadline |
|---|---|---|---|
| m-1 | Stale "D038 pending" wording in non-frozen metadata/docs: `verification/scripts/protocol_constants.py` (baseline status), `consistency_windows.py` (docstring/JSON note), `run_real_pilot.py` (run_info/summary), plus AI docs `docs/ai_api.md` L614/L795/L852 and `artifacts/logs/ai/gate_a_report.md` L273/L331/L354, and `docs/briefs/verification-engineer.md` L133 | verification-engineer; ai-engineer; orchestrator (brief) | Closed in §9.4 |
| m-2 | Stale D040 header comments in `configs/ai_*.yaml` and `docs/briefs/ai-engineer.md` "primary = 31-D"; comment-only, YAML values unchanged; run-recorded config hashes retained | ai-engineer; orchestrator (brief) | Closed in §9.4 |
| m-3 | `docs/final_report.md` draft stale items: "50 verification tests" (L15) and "18→47 verification tests" (L154) should be 66; earlier "v0.6 target hash to be frozen"/"advertises" wording fixed | orchestrator | **Open (draft/report accuracy; close before final report release; not a Gate C blocker)** |
| m-4 | Frozen v0.6 target retains pre-Gate-C status text ("Gate C has not yet been created", "Gate A awaits certification"); historical, acknowledged in D041; activation metadata must record this | orchestrator | Accepted as historical; owner note before activation |
| m-5 | Protocol §4.6/§4.13 states conventional covariance PD as a no-divergence criterion, but pre-fix `simulation_aided_gate` checked only finite RMS/max error; no explicit PD/min-eigenvalue check | verification-engineer | Closed in §9.4 |
| m-6 | `plot_mc.py` reacquisition caption hardcoded `/50` for non-50 dev-smoke plots | verification-engineer | Closed in §9.4 |
| m-7 | `docs/nav_imu_profiles.md` says 23 µg/√Hz ≈ 0.0138 m/s/√hr; correct value is 0.01353 m/s/√hr (config uses correct datasheet value) | nav-engineer | Closed in §9.4 |
| m-8 | `src/dlkf/nn/losses.py` uses estimate−truth for smooth-L1/RMS; sign-invariant, no signed output; audited and documented, no production change | ai-engineer (documentation) | Closed in §9.4 |
| m-9 | Pre-acceptance verification tests assert live v0.5, flags false, no approval records; activation will make them fail unless updated state-aware without weakening guards | verification-engineer | Process item; must close before activation (§9.5) |
| m-10 | m-2 comment edits changed current config file hashes (30-D `fe054418…`, 31-D `9f66056c…`) while run-recorded/checkpoint hashes remain `c220cb95…`/`7e6d3717…`; document both in Gate V metadata | verification-engineer / orchestrator | Closed in §9.4 |
| m-11 | S3 omission (lead D044) must be explicit in non-frozen docs/plan/approval metadata/Gate V report | verification-engineer / orchestrator | Closed in §9.4 |

---

## 4. Audit findings by area

### 4.1 Frames, geodesy, quaternions, Earth/gravity/transport, lever arm

**Verdict: PASS.** Independent checks (`probe_nav_core.py`, 39/39):
- WGS-84 constants/known points: equator ECEF `(6378137, 0, 0)`, pole z `6356752.314245` m,
  geodetic↔ECEF↔NED roundtrips ≤`1e-9` m; `e²=f(2−f)`; Ω=7.2921150e-5.
- Quaternion Hamilton scalar-first `q_nb` body→NED; yaw +90° maps body x to NED East; roll +90°
  maps body y to Down; pitch +90° maps body x to Up; ZYX Euler/DCM/quaternion roundtrips exact;
  `euler_rates_to_omega_nb_body` matches the numerical derivative of `R_nb=Rz Ry Rx` (≤`1e-7`).
- `R_true = Exp([δψ]×)R_hat`, `x=true−estimate`, `δψ=rotvec(q_true⊗q_hat⁻¹)`: injection/extraction
  roundtrip; F/H are consistent with these signs (below).
- Earth rate `Ω[cosφ,0,−sinφ]`; transport rate formula checked against radii; Somigliana gravity
  at equator/pole `9.7803253359`/`9.8321849379` m/s²; latitude/height derivatives match finite
  differences; `g_n` includes the centrifugal term consistently with the NED navigation equation
  `v̇=f_n−(2ω_ie+ω_en)×v+g_n` (truth generation is the exact inverse).
- Ideal-IMU truth replay with the shared mechanization: 60 s position error `1.58e-3` m, velocity
  `1.02e-4` m/s, attitude `4.7e-7` rad; 300 s `0.105` m, `5.4e-4` m/s, `1.0e-6` rad (coning/sculling
  discretisation; documented; consistent with the `~0.27 m` upper claim). Earth/gravity terms are
  demonstrably active: disabling them gives `14.8 m` (no Earth) and `17.7 km` (no gravity) error
  over 60 s versus `1.6 mm` full.
- Lever arm: `p_ant=p_imu+R l_b`, `v_ant=v_imu+R(ω_eb×l_b)` with Earth-referenced `ω_eb`; using
  `ω_ib` instead would create a spurious `1.6e-5` m/s stationary antenna velocity; verified
  stationary Earth-relative case gives zero difference; inverse roundtrip exact. Real-data lever
  arm sign/axes confirmed on clean RTK `building02` (median Down residual: calibrated `−0.010` m,
  zero lever `−0.376` m, negated `−0.742` m). Simulation primary lever arm is zero; calibration
  value `[0,−0.07,−0.365]` m matches upstream `calibration.yaml` (FRD).
- Origin-NED chart approximation (`inject_errors` local geodetic increments) is documented; at
  136 m from the origin the roundtrip offset is `~1e-6–1.5e-5` m; for 2.5 km trajectories the
  frame-rotation approximation is `~4e-4` rad (sub-mm for aided errors, ~4 cm at 100 m outage
  error), acceptable and documented in `docs/nav_conventions.md`.
- H neglects the attitude dependence of `C_n^b ω_ie` in the lever-arm velocity block (frozen
  D004); measured neglected term `6.7e-7` m/s for a 1 m lever and 0.02 rad attitude error; the
  velocity residual in my H check was `5.0e-6` m/s and the position residual `7.4e-5` m, explained
  by the second-order `½|δψ|²|l|` term (`1.13e-4` m). No sign error in any block.

### 4.2 Filter core, error-state dynamics, Q/P0/R/PSD, measurement model

**Verdict: PASS.** (`probe_nav_core.py`, `probe_filters_causal.py`; tests `test_nav_filters.py`,
`test_nav_mechanization.py`):
- One shared `propagate_state`/mechanization in `src/dlkf/nav/mechanization.py`; no duplicate
  mechanization in runners/core; both filters run through `NavFilterCore`/`_run`. Conventional runs
  under `torch.no_grad()`; learned is differentiable.
- Midpoint mechanization matches the documented ODE; Φ consistency against nonlinear propagation
  (truth = `inject_errors(est, dx)`, truth bias = hat bias + δb): max absolute residual `1.6e-5`
  (relative `1.3e-4`) for full 15-D dx; learned 9×9 is the exact PVA block of the 15-D F. F row
  finite-difference checks match to `1.3e-4` relative on velocity/attitude/bias rows; the
  position-velocity block is exactly `I3`. `error_transition` returns F at the midpoint and
  `Phi=I+Fdt+½F²dt²`.
- Q: symmetric PSD (min eigenvalue `3.4e-14`); terms `Q_vv=q_a dt`, `Q_pv=q_a dt²/2`,
  `Q_pp=q_a dt³/3`, `Q_ψψ=q_g dt`, bias RW `q_b dt`; learned Q is the leading 9×9 block. Accel/gyro
  white PSDs match ADIS noise densities (`5.087e-8` m²/s³, `1.9038e-9` rad²/s); bias PSDs
  `1e4×`/`30×` GM driving PSD are documented TUNED under D032; GM driving PSD `2σ²/τ` verified.
- R for the simulation is diagonal 6×6 (`σ_p=0.5` m, `σ_v=0.05` m/s per axis), matches the
  simulator noise. Conventional update is Joseph form; gain solve and bias feedback/reset
  verified. Update application is gated symmetrically (both configs disable gating; gating
  sensitivity test exists).
- Measurement model/innovation: zero lever arm reduces exactly to `H=[I6 0]`; explicit blocks
  `H_p,δψ=−[R l_b]×`, `H_v,δψ=−[R(ω_eb×l_b)]×`, `H_v,δb_g=+R[l_b]×`, accel-bias unobservable
  correct. H finite-difference residual (conventional and learned) `≤7.4e-5`, explained by
  second-order rotation; no sign discrepancy. Innovation uses the **pre-update** predicted state
  at the mapped epoch (verified: zero-gain path, and conventional first innovation equals
  measurement minus initial state to `0` difference); GNSS mapping is exact on the 1 Hz/50 Hz grid.
- Initialization: `align_gnss_aided` has no truth argument; both filters receive the identical
  state and P0 (leading 9×9 equal); P0 is block-diagonal config; no reference data enters init;
  oracle initializer only in `alignment.py`/test-only re-export, never called in production
  (source scan: zero call sites outside `alignment.py`).
- No covariance/NIS/NEES claim for the learned filter (D026): verification disables learned
  covariance tracking; learned has no reported claimed 1σ; my probes confirm the learned
  trajectory does not depend on R or internal P.

### 4.3 Conventional 15-state baseline: D032 history, D038 failure, NEES consistency

**Verdict: PASS on the record and fairness; D032 final; D038 closed failed; v0.6 §4.13 fallback
recommended (see §5.1).** (`probe_d032_d038.py`; independent NEES recomputation):
- D032 pre-registration (`nav_baseline_regrid_prereg.json`, SHA `21ff8a69…`) created
  15:26:38Z before tuning 15:32:30Z, validation 15:35:22Z and freeze 15:36:14Z; 11-candidate grid
  hash `2e72f933…` recomputed exactly; seeds are dev only (tuning 9001/9301 & 9002/9302;
  validation 9004–9008/9304–9308; no verification seeds). My recomputation reproduces eligibility
  (9 candidates), the tuning finalist `p0_x4` (mean tuning outage 2D 11.882 m vs incumbent
  14.693 m; incumbent not within 2%), the validation failure (`p0_x4` 24.544 m vs incumbent
  23.525 m; lower on <4/5 seeds; 3D not lower), and the incumbent retention. D032 config SHA-256
  is `62ef439f…`, unchanged.
- D038 pre-registration (`nav_d038_prereg.json`, SHA `0ca9f2e3…`) created 16:11:49Z before tuning
  16:19:50Z and record 16:21:39Z; git ancestry confirms approval commit `c5edc32` precedes failure
  commit `31f900c`; grid hash `c288bb62…` recomputed; 12 candidates (15-state, Q/R/P0 only);
  same dev seeds; no verification/real/DNN/50-run data. From the raw per-seed rows I recomputed
  all pooled NIS/NEES means and tails and confirmed **no candidate passes** NIS mean 4.5–7.5,
  NIS tail ≤0.005, 15-D NEES mean 11.25–18.75 and NEES tail ≤0.005; eligibility = ∅; tuning
  stopped; no validation ran (`nav_d038_validation.json` absent); D032 preserved unchanged.
  P_min eigenvalue > 0 and `P_finite` for every tuning row. Component ablation numbers
  (full 41.397; step-only 41.105; no-step 7.151) match the record; the failure tracks the
  unmodelled on/off step bias of the 15-state RW model, not an implementation/extraction defect.
- Independent NEES/NIS recomputation (frozen D032, fully aided, dev seeds, `e=true−estimate`,
  true biases from the simulator):
  - 300 s: `9601/9601` 15-D NEES **41.397** (tail 0.4044), 9-D **17.225**, NIS **6.336**;
    `9004/9304` 62.209, 28.598, 7.261; `9005/9305` 31.445, 14.020, 6.513. These match
    `nav_nees_diagnostic_frozen.json` and the D038 record.
  - 120 s method validation reconciled: 160 samples over `30–110 s` excluding `110.0` give
    NEES 15.50 (nav evidence); 161 samples including `110.0` give 15.67 (verification report);
    NIS over all 121 used updates is 5.688 in both. Both are correct under their endpoint/sample
    conventions; no extraction defect.
  - NIS mean is in-band; 15-D NEES and its tail are the failure; the accel-bias group is largest;
    P is positive definite throughout.
- Baseline fairness: both filters consume the identical dataset, data-only init/P0, valid mask,
  outage, lever arm, Earth model and R/settings; gating is off for both; the learned filter gets
  no extra measurements, future data or truth. The conventional baseline was tuned only on dev
  seeds under pre-registered grids and frozen before any verification result. D038's broadened
  grid found no consistency-preserving improvement within outage-fairness tolerance (e.g.
  `q_bias_x10_both` outage 21.53 m vs incumbent 14.69 m), so the remaining inconsistency is a
  model-class limitation of the frozen baseline, not avoidable mis-tuning evidenced here. It is
  preserved as a known failure — see §5.1.

### 4.4 Learned 9-state shell, shared core, D005, D007, outage semantics, timing, fairness

**Verdict: PASS.** (`probe_filters_causal.py` 33/33; `tests/test_nav_learned.py`,
`test_nav_alignment.py`, `test_nn_training.py`):
- 9 error states `[δp,δv,δψ]`, learned 9×6 gain and 6-D correction; the 6-D correction is
  subtracted from raw IMU (`f_used=f_raw−c_a`, `ω_used=ω_raw−c_g`), sign verified
  (`c_a=[0.05,0,0]` gives `Δv≈−0.05 m/s` after 1 s) and held between updates; learned internal
  covariance is optional and disabled in verification.
- Shared core: with no updates, conventional and learned trajectories are identical to `1e-12`;
  the learned gain is not computed from P/R in the runner (DNN-supplied); `run_conventional` has
  no policy/hidden parameter and the shared driver rejects a policy in conventional mode.
- D005 data-only initialization: mutating every reference-derived array (`truth_*`,
  `gnss_pv_true`, `imu_ideal`, `gnss_noise`) to NaN leaves the data-only init and both filter
  trajectories and all policy inputs bit-identical; the loss still changes with truth. The
  alignment signature has no truth/reference argument; oracle init is never called in production.
- D007 causality: policy inputs at update `k` are independent of the current gain/posterior
  (overriding event-2 gain/correction leaves inputs at events 0–2 identical, changes event 3
  through `xpost_2`); first-event history is zero-filled; corrupting future IMU/GNSS leaves
  earlier inputs and states unchanged; the 30-D feature formulas match D007
  (`xpost_{k-1}−xpost_{k-2}`, `xpost_{k-1}−xpred_{k-1}`, `y_k−y_{k-1}`, `innovation_k`; current
  `xpost_k` absent).
- Outage semantics (8–12 s outage probe with the frozen 30-D checkpoint): zero policy calls in the
  outage; epochs inside the outage have `used=0`/`policy_called=0`; the hidden state passed at the
  first post-outage call equals that returned by the last pre-outage call; consecutive active
  calls carry hidden correctly; the learned trajectory over the outage equals propagation from
  the last pre-outage state with the **held** correction (max difference `2.4e-9` m, roundoff from
  reconstructing the state). No gain/correction update in the outage.
- One-update-lag/hidden/feature ordering in the runner is consistent; GNSS epochs map explicitly
  to the nearest IMU state epoch (no interpolation) and mapping/timing errors are returned.
- Fairness/no privileges: same measurement stream, masks, init, outage and output epochs; gating
  off; conventional R/P0 not accessible to the learned gain; R does not affect the learned
  trajectory; the learned filter has no truth, future data or extra sensors. Training/validation
  and verification use the same generator profile/GNSS noise/D029 distribution (verified in §4.6).

### 4.5 D006→D040 model selection, checkpoints, training/inference parity, seeds

**Verdict: PASS (M-1 reporting fix verified in §9.1).** (`probe_ai_d040.py` 70/70; checkpoint API):
- Frozen primary: `artifacts/checkpoints/ai/pilot_30d/best.pt` SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`, 2,152,252 params, input
  mode 30, **no CNN** (CNN bypassed; changing the CNN window does not change output), loadable in
  eval/CPU float64. Ablation/sensitivity: `pilot_31d/best.pt` SHA-256
  `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`, 2,154,845 params
  (+2,593), CNN scalar + 30 features, CNN window affects output. Both best epochs (69/79) are the
  argmin of recorded validation loss; best losses 0.828773/0.828322; initial loss 2.370885 (both);
  initial heads have zero weights and gain bias = `K_init`, zero correction, identical initial
  outputs; trained checkpoints differ (26/30 tensors moved; head weights/biases nonzero).
- Parity: dropout 0.5 active only in `train()`; eval deterministic; no BatchNorm/InstanceNorm/
  LayerNorm; batch-independent outputs; hidden state used and updated; layer layout
  `(B,4,256)`; normalization buffers stored in checkpoint and state dict, identical for both
  pilots, computed from the 100 training windows only (`active_updates=1375`, `cnn_rows=68750`,
  rng seed 6161, outage/stride applied), tamper detected by loader. Training uses CPU float64;
  config validation rejects float32/MPS; independent float32 reproduction (D033) gives zero-policy
  MSE 1.326 (float64) vs 51.614 (float32), K_init 0.193 vs 2.466, signed errors corrected in §9.1.
- Training logs: 80 epochs, 160 steps, batch 50, 100×60 s = 1.667 h, wall 1355.5 s (30-D) /
  1171.4 s (31-D), 20 s warm-up → 60 s by epoch 40, outages only from epoch 40; finite losses and
  grads; `paper_scale=false`. No NaNs/overflow; dev-rollout normalized inputs max |z| ~3.6 (CNN)
  and ~2.5 (features), gain |max| ~0.96, correction |max| ~1.1e-3–1.6e-3; 30-D and 31-D behaviours
  finite on a 30 s validation seed.
- Seeds: training geometry 2000–2099/trial 4000–4099; validation 9601–9606/9701–9706; no overlap;
  structured scan of AI logs/checkpoints/configs found **zero** verification-seed uses outside the
  explicitly forbidden metadata/statement contexts; verification 50-pair seeds were not consulted.
  `artifacts/verification/mc/` does not exist (no final 50-pair run); no 31-D 50-pair artifacts.
- D040 selection evidence independently reproduced from per-seed validation data: paired
  31-D−30-D validation-loss mean −4.51e-4, 95% CI [−0.0783, 0.0604], 31-D better on 3/6; aided/outage
  CIs include 0; 300 s aided difference −1.04e-3 m (6/6), 300 s outage difference −0.846 m
  (CI includes 0); 31-D adds 2,593 params; paper text/Figure 3 specify 1×30. The selection used only
  dev/validation data and preceded any final run; both pilot results are preserved; 30-D is
  primary and 31-D is reported as an ablation/sensitivity only (no separate 50-pair run enforced
  by the runner, verified in §9.2).
- D040 relabel: current AI/nav/verification docs and config comments no longer call 31-D primary
  or "D006 extension"; historical mentions are labelled. (M-1 errata adds the sign correction.)
- **Training-sufficiency assessment:** the checkpoint is pilot-scale only (1.667 h, 80 epochs) and
  out-of-distribution for 300 s/60 s outage; the 6-seed analog outage error (~40.8 m 2D RMS) and
  my dev-seed 300 s outage smoke (conventional 3.98 m vs learned 41.45 m on dev pair 9001:9301,
  labelled dev smoke, **not** a Gate V result) indicate the learned filter is not expected to beat
  the baseline on OOD outages at this scale. This is a training-sufficiency/OOD limitation, not
  an implementation defect; Gate V must report it honestly and Gate M must diagnose it. On my dev
  outage run the policy call count inside outage was **0**.
- Adaptive-weight diagnostic (documented): the inverse-EMA raw attitude weight is far above the
  upper clip 50, so attitude is underweighted ~60× relative to position/velocity; selection is
  position-dominated; final aided attitudes still pass the 0.03 rad threshold (30-D 0.0204 rad at
  300 s). This is a recorded pilot limitation, not changed mid-run; relevant to Gate M.
- Loss sign: `src/dlkf/nn/losses.py` uses estimate−truth for smooth-L1/RMS (sign-invariant; no
  signed output); audited and documented (m-8), no production change.

### 4.6 Simulator, industrial IMU profile, D029, Allan evidence, test-seed isolation

**Verdict: PASS.** (`probe_sim_d029.py` 38/38):
- Profile: ADIS16465-class primary, BNO055-class secondary, never pooled. Datasheet conversions
  verified: gyro noise density 0.0025 °/s/√Hz = 4.3633e-5 rad/s/√Hz (=0.15 °/√hr), gyro BI
  2 °/hr = 9.696e-6 rad/s, accel noise 23 µg/√Hz = 2.2555e-4 m/s²/√Hz, accel BI 3.6 µg =
  3.5304e-5 m/s², GM τ=100 s (assumption), step amplitudes 0.02 m/s² / 0.0002 rad/s (assumption),
  D029 uniform ±0.02 m/s² / ±0.0002 rad/s (stress assumption, not datasheet). Sources recorded
  in `docs/nav_imu_profiles.md`; the contract's 50 mGal accel BI discrepancy is documented and the
  vendor value is used.
- D029: deterministic per trial seed; geometry-independent; independent per-axis and per-sensor
  streams; 8000-seed draw is inside bounds, zero-mean, uniform (KS 0.008/0.012 vs crit ~0.018),
  max |corr| 0.022; disabling the draw leaves GM/step/white/GNSS streams identical; draw recorded
  in dataset `bias_*_const` and metadata; both filters consume the same realization.
- Components: white sample std matches `N/√dt` (accel 1.598e-3 vs 1.595e-3; gyro 3.086e-4 vs
  3.085e-4); GM stationary std matches BI (3.53e-5 vs 3.53e-5; 9.20e-6 vs 9.70e-6), ACF(20 s)
  0.822/0.802 and ACF(100 s) 0.359/0.314 vs exp(−0.2)=0.819/exp(−1)=0.368 (4 h series; finite-
  record); on/off step present; GM driving PSD `2σ²/τ` = 2.493e-11/1.880e-12.
- Independent 12 h Allan (white+GM, no step/turn-on): ARW accel 2.261e-4 vs 2.256e-4 m/s/√s (+0.2%);
  gyro 4.376e-5 vs 4.363e-5 rad/√s (+0.3%); BI accel 3.392e-5 vs 3.530e-5 m/s² (−3.9%); gyro
  8.995e-6 vs 9.696e-6 rad/s (−7.2%). Consistent with the recorded Gate N evidence and docs.
- Truth: 3-D trajectory diversity (speed 0–18.4 m/s, yaw range 6.94 rad, altitude 12.9 m, roll/
  pitch ~0.14 rad); truth antenna = IMU + lever arm exactly (`≤1e-10`); antenna velocity matches
  the numerical derivative of position at 100 Hz (median `1.3e-4` m/s); GNSS white noise stats and
  outage NaN mask (`[120,180)` = 60 invalid epochs) correct; truth/IMU relation validated by the
  ideal replay in §4.1.
- Training vs verification generator: `ai_sim_train.yaml` and `sim_mixed.yaml` share the same IMU
  profile, trajectory family/timing, GNSS rates/noise/lever arm and no simulator outage (outage
  applied by masks); 300 s template; D029 profile identical. Seed isolation: AI training/validation
  never uses verification seeds; verification uses 50 unique trial seeds/5 geometries.
- Minor doc arithmetic m-7 (0.0138 vs 0.01353 m/s/√hr) is cosmetic and routed.

### 4.7 D024/D030/D031/D036/D037 real pilot

**Verdict: PASS on data handling, provenance, causal stream, R, lever arm, D036 smoke and limits;
M-3 S1/S2 closure verified in §9.3; S3 omitted explicitly per D044.** (`probe_data_d024.py` 38/38;
`i2nav_prep.py`, `run_real_pilot.py`, `run_real_smoke`):
- D030 provenance: i2Nav-Robot official portal inaccessible; six sequences from the independent
  academic mirror `hsuhernandez/Robust-MHE-Huber` commit `a37d9815…`; GPLv3 academic-only license
  retained; raw files gitignored and absent from git history; 24 manifest file URLs/checksums
  verified against local raw files (all match); six sequences total 9,377 s (2.60 h); F9P/ROS/
  LiDAR/odometry not downloaded; UrbanNav not processed (documented limitation).
- Lever arm: official upstream `calibration.yaml` `adis16465.gnss_lever: [0.0, -0.07, -0.365]` FRD;
  independent sign/axes audit on clean RTK `building02` (calibrated Down residual −0.010 m vs
  −0.376 m zero vs −0.742 m negated). Adopted in both filter configs identically.
- D024 stream: OEM7 `.pos` positions + per-axis std only (std columns documented in metres;
  values 0.008–0.1 m; RTK-consistent); velocity is the causal backward difference
  `v_k=(p_k−p_{k−1})/(t_k−t_{k−1})`, epoch 0 invalid, no future epoch, no reference velocity;
  independently recomputed positions/velocities match exactly; truncating future epochs leaves
  earlier velocities unchanged. Same stream, valid mask, init and R/lever are passed to both
  filters; the learned 6-D measurement interface is unchanged.
- D031 R: full 6×6 with within-epoch `R_pp=diag(σ²)`, `R_pv=diag(σ²)/Δt`, `R_vv=2diag(σ²)/Δt²`
  at p95 reported std over the pilot window; symmetric PD; diagonal variant computed (zero cross
  block); cross-time correlation limitation documented; protocol sigma values match metadata.
  200→50 Hz decimation independently reproduced (sum of four increments / 20 ms; leftovers
  dropped); pilot start = first causal moving GNSS epoch (speed > 1 m/s) so data-only alignment
  uses velocity heading; 300 s pilot/240 s scored windows match the table.
- D023/truth alignment: one constant translation fixed at the first common GNSS/truth epoch using
  the lever arm and truth attitude; truth otherwise scoring-only; D005/initialisation never uses
  truth. The five qualified sequences share the OEM7 receiver with the reference truth →
  correlated-reference caveat is stated prominently; `building00` (MM/INS independent truth,
  degraded GNSS) is descriptive/stress only and not gated.
- D036 smoke: my independent zero-policy `street00` run reproduces tracking 2D 0.119 m, 3D
  0.203 m, velocity 0.0431 m/s, attitude 0.0325 rad and consistency failure NIS 2.9449, 9-D NEES
  112.815 (86.1% above χ²₉(0.999)); output is labelled `NOT_A_GATE_V_RESULT`, zero-policy smoke,
  no checkpoint; split tracking-pass/consistency-fail; learned zero-policy diverged (not a
  learned result). No retuning; D032 baseline with R/lever overrides.
- D037: gate-qualified real-pilot outage is not allowed and the runner refuses it; exploratory
  (B) requires `--confirm-full-aided-pass` + `--confirm-exploratory-approval` + a passing learned
  real tracking-only fully-aided summary and is conventional... (checked: outage refused without
  flags; without approval; without gate summary). The pre-declared B sequence/window/outage rule
  is frozen in protocol §5.6; learned must first pass its real tracking-only gate. As critic, I
  approve the B design **in principle/conditionally** (see §5.4).
- Real-pilot sensitivities: S1/S2 implemented and scheduled (M-3 closure, §9.3); S3 explicit
  lead-approved omission (D044) to be documented in non-frozen plan/working/approval docs/Gate V
  report (verified in §9.4).

### 4.8 Protocol v0.5 vs frozen v0.6, D038 fallback, D039 equivalence, no-drift, plotting

**Verdict: PASS on substance and guards (M-2 closed, M-1 sign erratum closed; m-1/m-4/m-5/m-6/m-9
handled as listed).** (`probe_protocol_guards.py`; `probe_d033_d039_stats.py`; docs):
- Hashes: live v0.5 `66a56262…` equals its history snapshot; frozen v0.6 target `1c4f8064…` equals
  `protocol_v0.6_draft.md` and the archived `V06_critic_review_1c4f8064.md`; pre-D040 archive
  `738b7f97…` and D039 archive `ae26d1df…` preserved; history README records all. The frozen target
  changes only the intended areas (D036/D037/D038/D039/D040/status) and retains every v0.5 seed,
  window, endpoint, R/baseline value and threshold (invariant string check both ways). It contains
  no positive-sign 6-seed slope claim; §4.12 defines `e = true − estimate`; §4.13 is the diagnostic
  gate; D040 30-D primary / 31-D ablation is recorded; D039 is separate/inactive.
- Guards: `V06_PROTOCOL_APPROVED=False`, `D039_NO_DRIFT_EQUIVALENCE_APPROVED=False`, no approval
  JSONs; templates false with required fields; CLI refuses unapproved `--admissibility-rule v0.6`,
  `--no-drift-rule equivalence`, 31-D final-like runs, and outage without `--confirm-aided-gate`;
  direct guard calls reject missing flags/records/hashes/Gate-C acceptance. Two-step gate checks
  config hashes, checkpoint hash, trial count, rule/approval hashes, and (v0.5) consistency pass.
  M-2's `--mode both` gap and unvalidated dev-pair / zero-policy exemption were fixed and verified
  in §9.2.
- D038 fallback (§4.6/§4.9/§4.13): both filters' fully-aided admissibility = tracking/no-divergence/
  no-drift; conventional NIS/NEES are mandatory conventional-only diagnostics across seeds and
  window lengths (my `consistency_windows.py` review: windows 60–120, 120–180, 180–300, 60–180,
  120–300, 60–300, per-trial + aggregate, CSV/JSON); original v0.5 stronger-gate failure and
  thresholds preserved and required prominent; no baseline consistency claim; no learned
  covariance/NIS/NEES claim; D032 final. My assessment: scientifically sound as a documented
  fallback (see §5.1).
- D039 (§4.12): separate and inactive until critic+lead approval; equivalence rule = |θ̂|≤0.002 m/s
  and **both** trial-level and trajectory-clustered 95% CIs inside `[−0.002,+0.002]` for N and E,
  both filters; TOST α=0.025 per side (95% CI containment is stricter than 90% TOST); original
  v0.5 CI/magnitude always reported; D-axis descriptive only; half-split unchanged; both bootstrap
  seeds (20261220/20261221) and 10,000 resamples recorded; no seed/window/threshold change. The
  target §4.12 matches the D039 reviewed archive except for the lead-approved added
  "separate/inactive" clarification paragraph. My assessment: approve in principle (§5.2).
- No-drift implementation (`mc_metrics.no_drift_diagnostics`): synthetic checks confirm zero slope
  passes both; tiny systematic slope splits rules; >bound fails both; near-bound wide CI fails
  equivalence; cluster CI can bind; TOST p-values are consistent with 95% CI containment;
  D-axis is not gated. Independent 6-seed analog confirms learned E fails live v0.5 and passes
  proposed equivalence; conventional passes both on those seeds.
- Grey/red/blue contract (D026/D027): `plot_mc.py` requires light-grey individual traces, blue
  empirical 1σ, red MBKF-claimed 1σ only for conventional; it **raises** if claimed σ is supplied
  for the learned filter; learned plots carry the explicit "No covariance P… no claimed 1-sigma,
  NEES or consistency claim" annotation and are grey+blue only; conventional plots label the red
  curve "MBKF claimed 1σ (sqrt diag P; mean over runs)" and include NIS/NEES plots for the
  conventional filter only; outage shading, reacquisition median/rug/censor markers, boxplots and
  paired differences, citation to SensorFusionDemo Lesson 4 (MIT). I visually inspected
  `artifacts/verification/plot_smoke_b2/mc_{learned,conventional}_position.png`: labels and
  absence/presence of red are correct. Figdata check: conventional npz has
  `claimed_sigma_fig`; learned npz does not.
- Stale metadata m-1/m-5/m-6/m-9: see table and §9.4/§9.5.

### 4.9 50-pair design and pre-registration integrity

**Verdict: PASS.**
- 50 unique trial seeds 20 000–20 049 paired 10-per-geometry with five held-out geometries
  10 000–10 004; 300 s trajectories, 50 Hz IMU/1 Hz GNSS, outage `[120,180)` s, data-only init at
  t=0, identical D029/GM/step/white/GNSS realizations for both filters in each trial; same
  initialization, P0 leading block, valid mask/update schedule, lever arm (zero in simulation);
  conventional with `torch.no_grad()`, learned frozen checkpoint eval/CPU float64; gating off;
  hidden zero-initial and carried 300 s; no policy call/update in outage.
- Primary endpoint pre-registered: 2D N/E position RMS over the 60 s outage, with secondary 3D/
  velocity/attitude, reacquisition (5 consecutive post-outage GNSS epochs within
  `max(1.0 m, 2×pre-outage aided 2D RMS)`, censor 60 s), per-run sanity, max error, half-split
  drift, OLS N/E slope with trial and cluster bootstraps, and conventional NIS/NEES diagnostics.
  Bootstrap seeds 20261220/20261221, 10,000 resamples.
- Fully-aided admissibility and outage gate ordering are pre-registered; gate summary must match
  configs/checkpoint/rule and all 50 pairs; runner enforces the two-step path after M-2 fix.
- Pre-registration integrity: v0.5 accepted; v0.6 target frozen/hash-checked; approval guards
  false until approval; no verification seeds used in training/validation/tuning/normalization or
  pre-Gate-C smokes; no final results exist; 31-D has no separate 50-pair run; D040 frozen primary.
- Planned analysis/plots match the protocol (§4.4/§4.8/§7); `consistency_windows.py` covers the
  v0.6 §4.9 window requirements; `final_run_plan.md` lists preconditions/commands (updated for
  S1/S2/S3 and M-2 in the owner fix pass — verify in §9).

### 4.10 Do the tests prove what they claim?

I reviewed the test suites and replicated the main claims independently:
- Nav tests cover WGS-84/quaternion/Euler/SO(3), Earth/gravity/transport activation, lever-arm
  blocks and sign, F/H finite differences (including mid-point/transport blocks), truth replay,
  PSD/Q units, data-only alignment (truth-mutation test), both-filters shared init/core, outage/
  hidden-freeze/no-call, D007 feature semantics/causality/future corruption, gradients and finite
  differences through the learned runner, D029 bounds/independence/determinism, Allan ARW/BI,
  conventional fully-aided/outage and NEES/NIS, gating symmetry, seed policy. These assertions
  are meaningful and can fail for the right reason (e.g., truth-mutation and future-corruption
  tests compare arrays/inputs exactly; policy-call tests count calls; `_max_scaled_error` compares
  nonlinear propagation to Φdx).
- AI tests cover architecture/guard/parameter counts, CNN bypass, hidden layout/batch leading,
  train/eval dropout, batch independence, normalization buffers, head initialisation/learning,
  seed manifest/forbidden seeds, D029 simulator match, training determinism/resume, loss/gradient
  finite differences, reference-only-in-loss mutation, policy input signature, config validation,
  float64/CPU. I confirmed the same properties independently.
- Verification tests cover protocol constants/design, D032/D038/D039/D040 records, approval guards
  and runner refusals, no-drift math, windowed consistency, covariance PD, sensitivity/plot/real
  gates; new tests for M-2/M-3/M-5/m-6 are re-audited in §9.
- Limits of tests (not defects): losses are sign-invariant (so signed errors need separate audit
  — M-1); tests asserting the pre-acceptance state must be updated at activation (m-9); a test
  proving a gate function does not by itself prove the CLI uses it (M-2 demonstrated the value of
  independent CLI probes).

### 4.11 Claim traceability

Key numbers in docs were checked against artifacts: 30-D/31-D parameter counts (2,152,252 /
2,154,845), checkpoint hashes, best epochs/losses (69/0.828773, 79/0.828322), initial loss
2.370885, 1.667 h/80 epochs/160 steps/batch 50/wall 1355.5 s & 1171.4 s, 120 s metrics (30-D aided
2D 0.67627 m/outage 9.43244 m; 31-D 0.67301/9.11361 m), 300 s analog (30-D aided 2D 0.63966 m,
31-D 0.63819 m; outage 2D 40.848/39.843 m), D040
paired CIs, D032/D038 values, NEES/NIS values, D036 smoke values, real-data sigma/window counts,
D029/Allan values, hashes. D040 relabel is complete in current docs; remaining "31-D primary"
mentions are historical/errata-labelled. See §7 for the traceability table.

---

## 5. Required critic assessments and approvals

**Recommendation summary:** approve **v0.6** (including §4.13 diagnostic-gate amendment) and
approve the **D039 §4.12** no-drift equivalence amendment for pre-data activation; approve the
**D037 exploratory (B)** design conditionally; endorse **D040** 30-D primary / 31-D
ablation-sensitivity. Detailed conditions are in §5.1–§5.5.

### 5.1 v0.6 §4.13 D038 fallback diagnostic-gate amendment — **ACCEPT in principle; conditional approval**
The original v0.5 gate required conventional NIS/NEES consistency before outage interpretation.
D032 is the frozen final baseline and fails the 15-D NEES band at 300 s (my independent recompute:
41.40/62.21/31.44 on dev seeds); its pre-registered D032/D038 tuning could not find a candidate
that met consistency without degrading outage fairness, and the component ablation attributes the
failure to the known unmodelled on/off/GM bias processes, not an implementation defect. Requiring
a consistent baseline would make a D032/DLKF comparison impossible; the learned filter has no
covariance. Therefore making tracking/no-divergence/no-drift the admissibility rule for **both**
filters, while retaining conventional NIS/NEES as **mandatory diagnostic reporting across seeds and
window lengths** and preserving the original v0.5 gate failure and thresholds prominently, is
scientifically defensible and consistent with the pre-data timing (no 50-run results seen; D038
used dev seeds only; lead-authorized). Conditions: (i) original v0.5 stronger-gate failure and
D038 evidence remain prominent in the Gate V/final report; (ii) NIS/NEES per-window diagnostics
are actually run and reported (both fully-aided and outage modes); (iii) no baseline
covariance-consistency claim is made; (iv) the M-2 gate-enforcement fix is in place; (v) explicit
approval record/hashes and Gate C acceptance are filed before the formal 50-pair data. The frozen
target's historical status lines should be recorded as historical in the acceptance metadata.

### 5.2 D039 §4.12 no-drift equivalence amendment — **ACCEPT / recommend approval, with conditions**
- The live v0.5 criterion (95% CI of mean OLS slope contains 0) conflates statistical significance
  with practical drift: the 6-seed analog shows a tiny learned E slope (−3.97e-4 m/s, ~0.095 m
  total over 240 s) whose CI excludes 0 while the magnitude is 5× below the pre-registered
  2e-3 m/s limit and half-split drift passes.
- Replacing only the CI clause with a pre-registered equivalence rule (|θ̂|≤2e-3 m/s **and** both
  trial-level and trajectory-clustered 95% CIs inside ±2e-3 m/s, for N/E and both filters, TOST
  α=0.025 per side) is a standard, conservative TOST-style formulation. It is **pre-data** with
  respect to the 50-run verification (no 50-pair data seen; D038/analog are dev seeds only), keeps
  the magnitude bound and half-split criterion, applies symmetrically, reports the original v0.5
  result and magnitude alongside, keeps D descriptive, and cannot be switched post hoc (approval
  record/flag/`--no-drift-rule equivalence`, guarded). The 95% CI containment is stricter than the
  90% CI of a conventional α=0.05 TOST.
- Operating characteristics (my approximate simulation, total slope SD 4.9e-4 m/s calibrated to the
  6-seed analog; normal-approximation CIs; 20,000 replicates): under a trial-only decomposition,
  v0.5 passes 94.6% at zero true drift and 0% at 4e-4; under balanced/cluster-heavy decompositions
  the trial-level bootstrap **undercovers trajectory clustering** (v0.5 passes only 56%/43% at zero
  true drift), while the D039 equivalence rule passes 100% at zero and 100% at 4e-4, 99%/70–95% at
  1.2e-3, ~6% at 2e-3 and 0% at 2.5e-3. Thus the D039 rule is not a free pass for material drift
  and is more robust than v0.5 to trajectory-clustered errors; requiring the cluster CI is
  important.
- Practical size: 2e-3 m/s over the 240 s scored window = 0.48 m total drift (0.12 m over a 60 s
  outage), versus the observed 6-seed aided 2D RMS floor ~0.64 m and the 1.0 m admissibility bound.
  The bound is meaningful, not trivially loose; it should be stated in practical terms in the
  report.
- Conditions: (i) approval record/flags filed **before** the formal 50-pair data, with live
  protocol hash and D039 archive hash; (ii) original v0.5 result/CI/magnitude always reported;
  (iii) D-axis descriptive only; (iv) the 6-seed numbers are reported in the frozen
  `e=true−estimate` convention (M-1 erratum); (v) when D039 is activated, the live protocol/metadata
  should make its active status unambiguous even though the frozen target text retains the
  "NOT in force" draft wording (approval record/run metadata as authoritative, or a documented
  status edit with updated approved hash); (vi) no post-hoc activation. Under these conditions I
  recommend approval. The live v0.5 criterion remains the gate until approval.

### 5.3 6-seed 300 s analog (flagged E-axis slope CI issue)
Independently reproduced with the frozen 30-D checkpoint on validation seeds 9601–9606/9701–9706
(genuine dev_smoke=True run; no verification seeds): learned N mean +8.717e-5 m/s, CI
[−1.963e-4, 3.568e-4]; E mean **−3.966e-4 m/s**, trial CI [−7.700e-4, −7.125e-5], cluster CI
[−7.732e-4, −6.846e-5]; half-split passes; per-run RMS ≤0.66 m, max 2D 1.58 m; aggregate aided 2D
0.6397 m, 3D 0.7756 m, velocity 0.0897 m/s, attitude 0.0204 rad. Under live v0.5 the learned
E-axis gate **fails** (CI excludes 0); under proposed D039 equivalence it would pass both axes
(TOST p≈1e-4), as would the conventional filter. The sign shown here is the frozen convention; the
AI analog's earlier positive sign was M-1. This is a diagnostic, not a formal gate result; the
formal 50-pair fully-aided gate remains required before any outage interpretation. The issue is
real and confirms the motivation for D039; it is not evidence of a bug in the filter/core, and it
is a known pilot-scale limitation.

### 5.4 D037 exploratory real-pilot (B) path — **approve conditionally**
The pre-declared B design (gate-qualified real outage is not allowed; exploratory artificial 60 s
outage at t_start+120–180 on pre-declared sequences/windows; frozen inputs/config/checkpoint;
learned real tracking-only fully-aided gate must pass first; non-gate-qualified labelling; no
tuning; separate report section) is acceptable **provided** (i) Gate C is accepted and v0.6 (and
D039 if approved) is active; (ii) the learned real tracking-only gate passes on the qualified
five; (iii) inputs/sequence/window/outage are frozen before the run and recorded; (iv) results are
labelled exploratory/non-gate-qualified and excluded from the primary claim; (v) no post-hoc
changes. The D036/D037 guards currently refuse the outage without the required flags and a
passing learned gate (verified). I do not approve using B results as a covariance-validated or
gate-qualified claim.

### 5.5 D040, D005, D007, D024, D026, D027, D030/D031/D036 — endorsements
- **D040:** endorse 30-D primary (paper-consistent 1×30), 31-D reported ablation/sensitivity only;
  selection on dev/validation data only; both checkpoints preserved; no separate 31-D 50-pair run.
- **D005:** endorse data-only `align_gnss_aided` throughout; reference only for loss/scoring and
  labelled test oracles.
- **D007:** endorse causal one-update-lag features; current posterior excluded; outage no-call/
  held correction/hidden freeze verified.
- **D024:** endorse positions-only causal backward-difference velocity, identical stream for both
  filters, full 6×6 R with within-epoch p–v covariance and documented cross-time caveat.
- **D026/D027:** endorse no covariance/NIS/NEES claim for the learned filter and the grey/blue
  (learned) vs grey/red/blue (conventional) plot contract.
- **D030/D031/D036:** endorse the six-sequence mirror subset (GPLv3 academic, raw gitignored,
  checksums), the correlated-reference caveat, building00 stress-only status, split tracking vs
  consistency reporting, and the real-pilot limits; D031 S1/S2 must be run in Gate V and S3 is
  explicitly omitted (D044).

---

## 6. Residual risks and limitations (non-blocking)

1. **Pilot-scale training / OOD.** 100×60 s windows (1.67 h), 80 epochs, t=0 starts; verification
   is 300 s with a 60 s outage and late manoeuvres; 60 s outage is 2–6× training outages. The
   learned filter may perform poorly on OOD outages (dev smoke: 41.45 m vs conventional 3.98 m;
   6-seed analog 40.85 m). Any conclusion must be limited to this frozen pilot checkpoint and
   cannot support paper-scale 0.63 m/1.43 m claims.
2. **6-seed analog no-drift warning.** The learned E-axis slope CI excludes zero on the 6-seed
   analog; formal 50-pair fully-aided gate must pass before outage interpretation (D019), and if
   v0.5 remains the rule the learned filter can fail on a tiny slope; D039 §4.12 addresses this
   only if approved before formal data.
3. **Baseline consistency deficiency.** D032's conventional MBKF is not NEES-consistent at 300 s
   (accel-bias group dominant); D038 could not fix it within fairness; the comparison is against a
   known model-deficient baseline. NIS/NEES diagnostics must remain prominent; mechanism
   attribution belongs to Gate M.
4. **Adaptive-weight clip.** Attitude is underweighted ~60× in the pilot loss; the selection metric
   is position-dominated; final aided attitude passes 0.03 rad but the training objective is not
   scale-balanced. Documented; no mid-run change.
5. **Normalization buffers** were computed from one initial-policy training pass (K_init, zero
   correction); attitude feature channels are clamped at std floor 0.01. In-distribution dev
   z-scores are small (≤2.5) on a 30 s validation window, but OOD feature scales on 300 s/late
   manoeuvres are not guaranteed; this is a documented engineering choice, not tuned on test data.
6. **Real pilot is not independent covariance evidence.** Five qualified sequences use the same
   OEM7 receiver for GNSS and GNSS/INS truth (correlated-reference caveat); building00 has
   independent truth but degraded GNSS and is descriptive only; the learned model is zero-shot
   with sensor/sample-rate mismatch (ADIS16465 200→50 Hz vs paper BNO055); no real-data training.
7. **S3 (quality-screened GNSS) omitted** per lead D044; explicitly documented, not silently
   dropped. S1/S2 are conventional-only sensitivities; S2 keeps R_pv while inflating R_vv (velocity
   effectively ignored).
8. **Trajectory-clustered bootstrap with 5 clusters** is conservative but percentile coverage with
   5 clusters is approximate; the design requires both trial and cluster CIs (D039) or reports
   both (v0.5). No verification data seen.
9. **Origin-NED chart linearization** and neglected `ω_ie` lever-arm attitude term are documented
   approximations (sub-mm aided, ~4 cm at 100 m outage, <1e-6 m/s respectively); acceptable.
10. **No learned covariance/NIS/NEES**; no consistency claim can be made for the learned filter.
11. **Real pilot D037 B** results (if run) are exploratory only; any real-pilot result is a limited
    integration check, not paper-scale validation.

---

## 7. Claim traceability (selected)

| Claim | Evidence |
|---|---|
| 30-D primary / 31-D ablation; params, epochs, losses, hashes | `artifacts/checkpoints/ai/pilot_{30d,31d}/best.pt`; `pilot_*/summary.json`, `validation.jsonl`; `pilot_comparison.json`; `docs/reports/gate_a_certification.md`; §4.5 |
| D040 paired validation comparison | `pilot_comparison.json` (`paired_best_31_vs_30`); `pilot_*/validation_per_seed_120s.json`; §4.5 |
| 6-seed analog slopes/CI (frozen sign) | `pilot_{30d,31d}/burnin_validation.json` (corrected), errata archive; critic `artifacts/critic/d039_analog_30d/`; §5.3 |
| D032 final baseline hash/config | `configs/nav_conventional.yaml` (`62ef439f…`); `nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`; §4.3 |
| D038 failure/no-validation | `nav_d038_{prereg,tuning,result}.json`; absence of `nav_d038_validation.json`; §4.3 |
| NEES/NIS failure & extraction | `nav_nees_diagnostic_frozen.json`, `_ablation`, `_white_matched`, `nav_nees_nis_evidence.json`; critic recompute in `probe_d032_d038_summary.json`; §4.3 |
| D036 real smoke | `real_pilot_smoke_zero/`, `protocol_history/real_pilot_smoke_evidence_D036.md`; critic `artifacts/critic/real_smoke_street00/`; §4.7 |
| D030/D031 data, windows, R, lever arm | `data/manifests/i2nav_robot_manifest.json`, `_audit.json`; `artifacts/verification/i2nav_pilot_prepared_metadata.json`; critic `probe_data_d024_summary.json`; §4.7 |
| D029/ADIS/Allan | `configs/nav_imu_*.yaml`; `docs/nav_imu_profiles.md`; `artifacts/verification/nav_allan_*`; critic `probe_sim_d029_summary.json`; §4.6 |
| Float32 non-equivalence | `artifacts/logs/ai/float32_vs_float64_check.json` (corrected); critic `probe_d033_d039_stats_summary.json`; §4.5 |
| Protocol v0.5 / v0.6 target / D039 archive | hashes in §1; `protocol_history/README.md`; `verification/protocol_approvals/`; §4.8 |
| Plot contract | `verification/scripts/plot_mc.py`; `artifacts/verification/plot_smoke_b2/`; §4.8 |

---

## 8. Exact probe commands (run from repository root)

```bash
# Owner test suites (pre-fix tree; post-fix rerun in §9)
MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q
MPLCONFIGDIR=.cache/mpl PYTHONPATH=src python3 -m pytest verification/tests -q

# Independent critic probes
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_nav_core.py
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_filters_causal.py
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_sim_d029.py
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_ai_d040.py
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_d032_d038.py
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_data_d024.py
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_protocol_guards.py
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_d033_d039_stats.py

# 6-seed 300 s fully-aided analog (validation seeds; dev smoke, no verification seeds)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy checkpoint \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --dev-pairs 9601:9701,9602:9702,9603:9703,9604:9704,9605:9705,9606:9706 \
  --batch-size 6 --outdir artifacts/critic/d039_analog_30d

# Dev-seed 300 s/60 s-outage smoke with the frozen 30-D checkpoint (labelled dev smoke)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 verification/scripts/run_sim_verification.py \
  --mode outage --policy checkpoint --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --dev-pairs 9001:9301 --batch-size 1 --outdir artifacts/critic/dev_smoke_30d_outage

# Independent D036 zero-policy real smoke on street00
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 verification/scripts/run_real_pilot.py \
  --mode fully_aided --policy zero --sequences street00 --outdir artifacts/critic/real_smoke_street00
```

---

## 9. Re-audit addendum (closure of M-1/M-2/M-3 and minors)

### 9.1 M-1 re-audit — **CLOSED**

Owner: ai-engineer; lead ruling D042. Re-audit evidence: `probe_ai_d040.py` → **87/87 checks
pass** (`artifacts/critic/probe_ai_d040_summary.json`), plus full tests.

- **Scripts corrected:** `pilot_{30d,31d}/analyze_pilot.py`, `compare_pilots.py` and
  `float32_vs_float64_check.py` now compute `e = truth − estimate`; my scan finds no
  `p_err = res.p_ned − …` or `err = res.p_ned − truth` signed-error pattern. The 4 corrected sites
  are present. `checkpoint_learning_diagnostics.py` has no signed truth error/slope; `losses.py`
  hash is unchanged from its pre-fix value and remains sign-invariant (m-8; documented, no
  production change).
- **Corrected evidence matches my independent run:** burn-in 30-D best N `+8.717e-5`, E
  `−3.9658e-4` (CI `[−7.700e-4, −7.125e-5]`); 31-D best N `+8.812e-5`, E `−3.9585e-4` (CI
  `[−7.696e-4, −6.954e-5]`); `sign_convention = e = true - estimate`; initial slopes corrected
  (`+1.69e-4 / −5.44e-4`). Float32 signed vectors corrected (float64 final `[−2.255, −0.616,
  3.489]` m, float32 `[−29.719, 0.542, 3.719]` m; MSE unchanged `1.326` vs `51.614`, K_init
  `0.193` vs `2.466`). Only signed values/CI bounds changed; `regen_checks.txt` verifies nothing
  else changed.
- **Errata archive:** `artifacts/logs/ai/errata_M1_estimate_minus_truth/` (README, manifest,
  19 originals, audit_scan, regen_checks, test_run). Manifest SHA-256 `985d73e7…`; all 19
  original/corrected hash pairs match the files (0 bad); `final_artifact_hashes.txt` SHA-256
  `a083eaca…` lists the manifest and every listed file hash matches current bytes.
- **Historical values labelled:** the old positive E values appear only in 5 clearly labelled
  history/errata contexts (AI docs/gate report/pilot comparison markdown and
  `pilot_comparison.json` `sign_convention = estimate - truth (historical; not current)` blocks);
  0 unlabelled occurrences. Frozen target/D039 archive untouched and contain no positive numeric
  claim (verified in §4.8).
- **m-12:** `docs/ai_api.md` quick-start now uses the validation pair `9601/9701` for API
  illustration only; no current AI doc/example uses verification seeds (remaining
  10000–10004/20000–20049 mentions are policy/forbidden-range statements). Archived originals
  retain the old example as historical copies.
- **m-2/m-8/m-1:** config YAML values equal the run-recorded configs; comments corrected; both
  run-recorded and current hashes documented; AI docs/gate report no longer say D038 pending or
  31-D primary; `final_artifact_hashes` refreshed. Tests: 114 passed (my rerun 68.69 s on the
  fixed tree).
- **Conclusion:** M-1, m-2, m-8 and m-12 are **closed**. The corrected sign convention is
  consistent with D003/§4.4 and my independent 30-D run; magnitudes/CI/TOST/equivalence and the
  live v0.5 learned E-axis failure are unchanged.

### 9.2 M-2 re-audit — **CLOSED**

Owner: verification-engineer; lead ruling D043. Re-audit evidence: `probe_protocol_guards.py` →
**61/61 checks pass** (`artifacts/critic/probe_protocol_guards_summary.json`).

- **`--mode both` fixed:** for final-like runs (`is_final_like = not dev_specs`), `--mode both`
  now exits nonzero before any simulation with `refusing final --mode both: … two-step plan …`.
  The in-process pre-fix reproduction (`artifacts/critic/guard_probe_both/`, warning + both
  `run_group` calls without refusal) is retained as pre-fix evidence only.
- **Two-step gate retained:** final-like `--mode outage` without `--confirm-aided-gate` refuses;
  with confirm but no gate summary refuses (`does not exist`); the gate still checks trial count,
  config hashes, checkpoint role/hash, rule/approval hashes, and (v0.5) the consistency pass.
  31-D final-like runs remain refused (D040).
- **Dev-pair seed validation:** `--dev-pair`/`--dev-pairs` now rejects any geometry or trial seed
  ≥10000 before simulation (`10000:9301`, `9001:20000`, `20000:10000` all refused with the dev
  seed message). A no-dev `--policy zero --trial-indices 0-49` run is refused (`refusing --policy
  zero without --dev-pair/--dev-pairs`), closing the zero-policy verification-seed exemption.
- **Tests:** `verification/tests/test_runner_guards.py` covers final-like `--mode both` refusal,
  outage confirm/gate-summary refusals, dev-pair seed validation and no-dev zero-policy refusal.
  My independent CLI probes confirm all of these on the current tree.
- **Conclusion:** M-2 is **closed**; final verification test rerun 66 passed (§9.4).

### 9.3 M-3 re-audit — **CLOSED**

Owner: verification-engineer; lead ruling D043/D044. Re-audit evidence:
`probe_protocol_guards.py` M-3 checks (all pass) and independent dry-runs
`artifacts/critic/real_sens_reaudit_{primary,s1_diag_r,s2_pos_only}/`.

- **Implementation:** `run_real_pilot.py` adds `--sensitivity {none,s1_diag_r,s2_pos_only}`.
  `sensitivity_R()` implements S1 = `R_metadata_diagonal` (R_pv=0, same R_pp/R_vv) and S2 =
  primary full R with `R_vv×1e6` (R_pp/R_pv retained, PD checked). S1/S2 are conventional-only
  and fully-aided-only: `--mode outage` with a sensitivity is refused; the learned filter is not
  loaded/run (`policy_mode=conventional_sensitivity_only`, `learned_filter_run=false`), and its
  9×6 interface/training is untouched.
- **My independent dry-run re-audit:** for `street00`, primary R has `R_pv=σ²/Δt`, `R_vv=2σ²/Δt²`;
  S1 R has zero cross blocks and identical diagonal blocks; S2 R equals primary with `R_vv×1e6`
  (min eigenvalue `3.005e-3 > 0`); all sensitivity outputs use separate names
  (`real_fully_aided_sensitivity_*`, `real_pilot_dry_run_sensitivity_*`,
  `run_info_real_fully_aided_sensitivity_*`) and never create primary summary/run_info names;
  run_info records `conventional_only=true`, `learned_filter_run=false`,
  `scheduled_d031_sensitivities=[s1_diag_r,s2_pos_only]`, `s3_quality_screened_gnss=omitted_per_D044`
  and the D044 rationale.
- **Scheduling:** `final_run_plan.md` has an S1/S2 schedule with separate outdirs; actual
  sensitivity results are Gate V work (not run by critic).
- **S3 explicit omission:** D044 is recorded in `docs/decisions.md`, `docs/state.md`,
  `docs/final_report.md`, `verification/scripts/protocol_constants.py`
  (`S3_QUALITY_SCREENED_GNSS_STATUS="omitted_per_D044"`), `final_run_plan.md`,
  `protocol_approvals/README.md`, the v0.6 approval template, `s3_quality_screen_omission.md` and
  run_info/summary; my check found it explicit in all 8 inspected locations.
- **Tests:** `verification/tests/test_real_pilot_sensitivities.py` covers R constructions, output
  naming, S3 constants, outage refusal, and dry-run labels/no-learned.
- **Conclusion:** M-3 is **closed**; final verification test rerun 66 passed (§9.4).

### 9.4 Minor closure

| ID | Closure evidence | Status |
|---|---|---|
| m-1 | `probe_protocol_guards.py`/`probe_ai_d040.py`: 0 stale D038-pending/31-D-primary/D006-extension lines in verification scripts/reports and AI docs/configs/brief; D038 metadata constants updated; `ai_config_hash_trace` + D038 status recorded in run_info | **Closed** |
| m-2 | AI config comments D040-clean; YAML values equal run-recorded configs; both hashes documented | **Closed** |
| m-3 | `docs/final_report.md` updated for D040/D044 etc.; remaining draft-only count lines "50 verification tests" (L15) and "18→47 verification tests" (L154) should be 66; close before final report release | **Open (orchestrator, draft/report accuracy; not a Gate C blocker)** |
| m-4 | Historical pre-Gate-C status lines in frozen target accepted (D041); approval metadata must reference Gate A certification; no target edit | **Accepted/noted** |
| m-5 | `mc_metrics.covariance_diagnostics` + `require_covariance_pd` gate check; `_score_outcome` records `cov_min_eig`/`cov_all_finite`; `simulation_aided_gate` includes `covariance_pd` in pass; `test_covariance_pd.py`; my probe verifies pass/fail/missing PD fields | **Closed** |
| m-6 | `plot_mc.py` caption uses `{len(cconv)}`/`{len(clearn)}`; my probe confirms no hardcoded `/50`; `test_plot_mc.py` updated | **Closed** |
| m-7 | `docs/nav_imu_profiles.md` now states `23e-6·9.80665·60 ≈ 0.01353 m/s/√hr` | **Closed** |
| m-8 | AI documented `losses.py` sign-invariant; hash unchanged; no signed claim | **Closed** |
| m-9 | `activate_protocol.py` + state-aware `test_protocol.py`/`test_d039_approval.py`/`test_activation_protocol.py` prepared; pre-activation tests pass and guards not weakened (see §9.5) | **Prepared; closes at activation** |
| m-10 | `protocol_constants.ai_config_hash_trace()` records run-recorded + current hashes and checkpoint authority; run_info includes it; docs list both | **Closed** |
| m-11 | S3 omission explicit everywhere (D044); see §9.3 | **Closed** |
| m-12 | `docs/ai_api.md` quick-start uses validation pair 9601/9701; no current AI doc example uses verification seeds; `final_artifact_hashes` refreshed | **Closed** |

**Final test reruns on the fixed tree (critic):**
- `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` → **114 passed** in 68.69 s (nav 71 + AI 43).
- `MPLCONFIGDIR=.cache/mpl PYTHONPATH=src python3 -m pytest verification/tests -q` → **66 passed**
  in 20.96 s on commit `71b74ce` (50 pre-existing + new `test_runner_guards.py`,
  `test_real_pilot_sensitivities.py`,
  `test_covariance_pd.py`, `test_activation_protocol.py`, plus state-aware updates).
Owner fix report: `verification/reports/gate_c_batch2_fix_report.md`; S3 record:
`verification/reports/s3_quality_screen_omission.md`; activation:
`verification/protocol_drafts/activation_procedure.md`; pre-activation snapshot:
`verification/protocol_history/pre_activation_snapshot_20261221/` (protocol/test/approval metadata
only; no verification data/results).

### 9.5 Activation re-audit — **PENDING lead approvals / activation**

`verification/scripts/activate_protocol.py` (owner verification-engineer) is a state-aware,
snapshot-first helper: it refuses activation without `--confirm-lead-approval` and a complete
v0.6 approval record; the accepted live protocol is a byte-identical copy of frozen target
`1c4f8064…`; D039 is activated only with its own complete approval record; pre-activation state is
snapshotted (protocol/test/approval files only; no data/results); a second activation is refused;
`--check` is non-destructive and currently reports `ready=False` (no approval records). My probe
verifies readiness dry-run makes no writes and activation without confirmation is refused.
Activation has not occurred; when it does I will re-audit the activated state (hash, live
protocol, flags/records, D039 status, tests, readiness, no verification-data consumption) in this
section.

### 9.6 Final Gate C recommendation

**All three Major findings are closed; no Critical and no Major remains open. Gate C is
recommended for acceptance** (subject to the activation re-audit in §9.5 if v0.6/D039 are
activated before Gate C acceptance, and to the orchestrator updating the m-3 draft test-count
line before the final report is released). The verification fix commit is `71b74ce`; final
re-audit used that committed tree. Frozen hashes remain v0.5 live `66a56262…`, v0.6 target
`1c4f8064…`, D039 archive `ae26d1df…`, D032 config `62ef439f…`, 30-D checkpoint `611d1e98…`,
31-D checkpoint `1042e59d…`; flags false, no approval records, no activation, no final runs.
No verification seeds were consumed by fixes or my re-audit (scan of all verification artifacts:
0 final-like seed mentions; new dev artifacts use dev seeds 9001/9301 etc.).
