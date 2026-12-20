# Gate C batch-2 fix report — M-2 / M-3 / m-1 / m-5 / m-6 / m-2 trace / M-1 / activation

Date: 2026-12-21. Owner: verification-engineer. Status: **fixes implemented in non-frozen
code/docs/tests; frozen v0.6 target unchanged; no activation; no final 50-pair or real-pilot
outage runs.** Ready for critic re-audit and Gate C report.

## Frozen target and invariants

- Acceptance target: `verification/protocol_drafts/V06_critic_review_1c4f8064.md`, SHA-256
  `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`; `protocol_v0.6_draft.md`
  byte-identical; **unchanged**.
- D039 reviewed archive `D039_v0.6draft_reviewed_ae26d1df.md` unchanged; v0.5 snapshot unchanged;
  live protocol remains v0.5 `66a56262…`; `V06_PROTOCOL_APPROVED=False`,
  `D039_NO_DRIFT_EQUIVALENCE_APPROVED=False`; no approval records; no activation.
- Tests: **66 passed** (`python3 -m pytest verification/tests -q`). Dev-only evidence:
  `artifacts/verification/dev_check_m5/`, `artifacts/verification/real_sens_dry_s1/`,
  `..._s2/`, `artifacts/verification/batch_primary30d_b{1,2}/`,
  `artifacts/verification/batch_crosscheck/primary30d_b2_vs_b1.json`; no verification seeds used.

## M-2 — final-like `--mode both` bypass + hardening (closed for re-audit)

**Changes** (`verification/scripts/run_sim_verification.py`):
- Final-like `--mode both` is **refused** with a two-step instruction; `--mode outage` still
  requires `--confirm-aided-gate` and a passing fully-aided gate summary for matching
  config/checkpoint/rule/acceptance; two-step plan unchanged.
- `is_final_like = not dev_specs` (no-dev runs are final-like/gate-relevant).
- Every `--dev-pair/--dev-pairs` geometry and trial seed must be an integer in `[0, 10000)`;
  ≥10000 (including 10000–10004 / 20000–20049) is rejected before policy load/trials.
- `--policy zero` without `--dev-pair(s)` is refused (no-dev zero run on verification seeds no
  longer possible).

**Tests** (`verification/tests/test_runner_guards.py`): final-like both refusal; outage
confirm/gate refusal; dev-pair 10000:9301, 9001:20000, 20000:10000 refusal; no-dev zero refusal.
Existing `test_d040_primary_model.py` still covers 31-D/other final-like refusal; D040/M-2 guards
are state-independent.

**Critic re-audit:** run the runner guards on the new commit; in-process guard probes should see
the same refusals. Two-step `--mode fully_aided` → `--mode outage --confirm-aided-gate` remains.

## M-3 — real-pilot S1/S2 sensitivities (closed for re-audit); S3 omitted per D044

**Changes** (`verification/scripts/run_real_pilot.py`, `protocol_constants.py`):
- `--sensitivity {none,s1_diag_r,s2_pos_only}` (default `none`).
- **S1 diagonal R:** `R_metadata_diagonal` (R_pv=0; same per-axis R_pp/R_vv as primary).
- **S2 position-only/velocity-inflated:** primary full 6×6 R with velocity block R_vv multiplied
  by `S2_VELOCITY_VARIANCE_INFLATION=1e6`; R_pp and R_pv retained; symmetrised/PD-checked.
- Both are **conventional-only, fully-aided only**; `--mode outage` + sensitivity refused.
  Learned 9×6 interface unchanged; learned filter **not run** (`learned_enabled` false;
  `policy_mode="conventional_sensitivity_only"`, `learned_filter_run=false`).
- Sensitivity outputs are separate (`real_fully_aided_sensitivity_<label>_summary.json`,
  `..._metrics.csv`, `run_info_real_fully_aided_sensitivity_<label>.json`,
  `figdata/fully_aided_sensitivity_<label>/`) and cannot overwrite the primary
  `real_fully_aided_summary.json`; scheduled in `final_run_plan.md` with separate outdirs
  `artifacts/verification/real_pilot_s1_diag_r`, `..._s2_pos_only`. Actual results belong to
  Gate V.
- **S3 omitted per lead-approved D044:** recorded in `verification/reports/final_run_plan.md`,
  `verification/reports/s3_quality_screen_omission.md`,
  `verification/protocol_drafts/M3_real_pilot_sensitivities_worknote.md`,
  `verification/protocol_approvals/README.md` + `V06_protocol_acceptance.template.json`
  (`s3_omission`, `d031_sensitivities`), and real-pilot run_info/summary
  (`s3_quality_screened_gnss: "omitted_per_D044"`).

**Tests** (`verification/tests/test_real_pilot_sensitivities.py`, 5 tests): S1/S2 R construction
(R_pv=0; R_pp/R_pv unchanged; R_vv ×1e6; PD; min eig); output names separate from primary;
`learned_enabled` true only for none; S3/D044 constants; outage+sensitivity refusal; dry-runs on
street00 (s1/s2) confirming no learned run, sensitivity-specific filenames, R construction,
S3 omission and run_info trace. Frozen target §6 already lists S1/S2/S3-optional; target unchanged.

## m-1 — stale D038 metadata (closed)

- `protocol_constants.py`: `CONVENTIONAL_BASELINE_STATUS` now D032 final after D038 failed/closed,
  NIS/NEES mandatory diagnostics under v0.6 draft (not in force), no baseline consistency claim;
  added `D038_STATUS` (failed/closed, no validation, D032 remains final) and
  `D038_RESULT_SHA256=2a673a62…`.
- `consistency_windows.py`: docstring/note no longer say D038 pending; D038 failed/closed, D032
  final; v0.6 diagnostic-gate not in force; no baseline consistency claim.
- `run_real_pilot.py`: `d038_baseline_consistency_status` / notes / summary updated; no "pending".
- Test: `test_activation_protocol.py::test_ai_config_hash_trace_and_d038_metadata_closed` plus
  dry-run run_info assertions.

## m-5 — conventional covariance PD / min-eigenvalue check (closed)

- `mc_metrics.covariance_diagnostics(p_hist, t_imu)`: finite check, min eigenvalue over full run
  and scored window; `positive_definite = all finite and min eig > 0`.
- `run_sim_verification._score_outcome` records `cov_min_eig`, `cov_min_eig_scored`,
  `cov_all_finite`, `cov_positive_definite` for conventional; learned marked not stored/claimed.
- `simulation_aided_gate` adds `covariance_check` and `checks["covariance_pd"]` (required for
  conventional: finite + min eig >0; learned required=False/no covariance claim); gate fails on
  non-PD/non-finite conventional P.
- Dev smoke (30-D, fully-aided, pair 9001:9301): `covariance_check.pass=true`,
  min eigenvalue **4.2626e-10** > 0, scored same; learned required=False. No D032/D038 behavior
  change.
- Tests: `verification/tests/test_covariance_pd.py` (PD/non-PD/non-finite; gate required vs
  learned; missing fields fail when required). `test_no_drift.py` rows updated with covariance
  fields.

## m-6 — reacquisition caption (closed)

- `plot_mc.plot_reacquisition` caption now uses `len(cconv)`/`len(clearn)` instead of hardcoded
  `/50`.
- Test: `test_plot_mc.py::test_reacquisition_caption_uses_run_count_not_hardcoded_50` (3-row dev
  CSV → "conventional 1/3, learned 1/3", no "/50"); final 50-run unchanged.

## m-2 config-hash traceability (closed)

- Frozen target lists run-recorded config hashes (30-D `c220cb95…`, 31-D `7e6d3717…`); current
  files changed only by comments (30-D `fe054418…`, 31-D `9f66056c…`; YAML values equal).
- `pc.ai_config_hash_trace()` records both run-recorded and current-file hashes plus checkpoint
  SHA-256 (`611d1e98…` primary; `1042e59d…` ablation), comment-only note and
  `checkpoint_sha256_authoritative=True`; run_info/summary include it in sim and real runners.
- No run refusal on current-file hash difference; checkpoint hash remains authoritative.
- Test: `test_activation_protocol.py::test_ai_config_hash_trace_and_d038_metadata_closed`;
  dry-run test asserts trace fields.

## M-1 sign convention (closed; target unchanged)

- Recorded in `verification/reports/d039_sign_convention_note.md` and non-frozen working note:
  AI 6-seed positive E value (+3.96e-4) was estimate−truth; frozen convention `e=true−estimate`;
  critic independent 30-D run: E mean −3.966e-4, CI [−7.70e-4, −7.13e-5], N +8.72e-5;
  magnitudes/CI/TOST/equivalence unchanged; live v0.5 learned E-axis gate still fails.
- Frozen target §4.12 defines `e=true−estimate` and has no positive numeric slope claim; hash
  unchanged.

## Activation procedure / state-aware tests / snapshot (prepared, NOT run)

- `verification/protocol_drafts/activation_procedure.md` and
  `verification/scripts/activate_protocol.py`: `--check` (readiness), `--snapshot`,
  `--activate --confirm-lead-approval` (refuses incomplete approvals). Activation keeps the frozen
  target byte-identical; live accepted protocol would be a byte-identical copy; approval records
  + `ACTIVATION_RECORD.json` + run metadata authoritative (D041); optional D039 activation only
  with its complete record; no target edit.
- Pre-activation snapshot created: `verification/protocol_history/pre_activation_snapshot_20261221/`
  (live v0.5, constants, target/archives, approval state, key tests; **no data/results**).
- State-aware tests: `test_protocol.py` (live hash/version, Gate A/C wording, D039 state) and
  `test_d039_approval.py` (defaults/refusals) branch on activation state while always asserting
  target/archives unchanged and guards intact. Synthetic guard tests unchanged.
- `test_activation_protocol.py`: snapshot no-data check; activation refuses without confirm;
  temp-root activation for v0.6 with D039 inactive and active (target unchanged, live byte-identical
  target, constants/flags, activation record, pre-snapshot, no artifacts/final runs, re-activation
  refused); M-1/m-2/m-1 metadata tests.
- No verification seeds/real-pilot/verification results consumed by activation; no final runs.

## Lead approval conditions — mapping

| Condition | Evidence |
|---|---|
| Frozen target 1c4f8064 accurately records D040, D038 fallback/D032 final, D036/D037, S1/S2, D039 separate/inactive | Target unchanged; tests `test_v06_draft_*`, `test_d040_primary_model.py`, grep; S1/S2 in §6; D039 inactive §4.12; D038/D032 in §4.11; D040 in §4.1/§4.10 |
| S3 optional in target; record lead-approved D044 omission explicitly in final_run_plan, approval metadata, Gate V report; no target edit | `s3_quality_screen_omission.md`; `final_run_plan.md`; `V06_protocol_acceptance.template.json` (`s3_omission`, `d031_sensitivities`); approval README; real run_info/summary fields; Gate V report to include (planned); target untouched |
| Original v0.5 drift results remain mandatory and reported | D039 gate summary always reports `original_v05_pass`, `ci_n/e`, mean, magnitude; `original_v05` in no-drift diagnostics; §4.12; tests `test_no_drift.py`; final report planned |
| Approval records/hashes explicit | V06/D039 templates + `approval_guard` + activation readiness/record; target/checkpoint/config trace hashes; `test_d039_approval.py` |
| Activation must not consume test/verification data; update pre-acceptance tests state-aware without weakening guards | `activate_protocol.py` reads protocol/approval/test-code only; snapshot no data; `test_activation_protocol.py`; state-aware edits in `test_protocol.py`/`test_d039_approval.py`; guards M-2/M-3/m-5/D040/D039 tests unchanged |
| Workflow: fixes → critic re-audit + Gate C report → lead approvals → activation → critic activation re-audit → Gate C acceptance → Gate V | Fixes complete; no activation; no final 50-pair/real-pilot runs; awaiting critic re-audit |

## Files changed / tests

- Code: `verification/scripts/run_sim_verification.py`, `run_real_pilot.py`, `mc_metrics.py`,
  `plot_mc.py`, `consistency_windows.py`, `protocol_constants.py`,
  `activate_protocol.py` (new).
- Tests: `test_runner_guards.py` (new), `test_real_pilot_sensitivities.py` (new),
  `test_covariance_pd.py` (new), `test_activation_protocol.py` (new), plus state-aware updates
  to `test_protocol.py`, `test_d039_approval.py`, `test_no_drift.py`, `test_plot_mc.py`.
- Docs/records: `verification/reports/final_run_plan.md`, `v06_gate_and_d039_guard.md`,
  `data_preparation_status.md`, `s3_quality_screen_omission.md`,
  `gate_c_batch2_fix_report.md`; `verification/protocol_drafts/M3_real_pilot_sensitivities_worknote.md`,
  `activation_procedure.md`; `verification/protocol_approvals/README.md` + V06 template;
  `verification/protocol_history/README.md` + `pre_activation_snapshot_20261221/`.
- Test command: `python3 -m pytest verification/tests -q` → **66 passed**.
- Commit: verification changes committed as a single commit for critic re-audit (hash reported in
  the message to orchestrator/critic; frozen target untouched).

No final 50-pair/real-pilot outage runs; no activation; target unchanged.
