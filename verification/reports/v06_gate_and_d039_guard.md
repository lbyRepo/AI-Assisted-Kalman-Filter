# v0.6 diagnostic-gate and D039 approval guards — implementation note for critic review

Date: 2026-12-21. Owner: verification-engineer. Status: **v0.6 and D039 ACTIVE** (live
byte-identical target `1c4f8064…`; flags true; approval/activation records present); **Gate A
certified; Gate C ACCEPTED (D049, commit 11999f0); Gate V EXECUTED 2026-12-21** (simulation
fully-aided PASS both; 50-pair outage negative for pilot-scale 30-D model 19.96 m vs 36.14 m;
real-pilot qualified gates/consistency FAIL; D037-B not run; S1/S2 completed; S3 omitted D044).
Temporary-gate_c safeguards are superseded by D049 final acceptance. See
`verification/reports/verification_report.md`, `gate_c_ordering_event_evidence.md`, and
`artifacts/verification/gate_v_summary.json`.

## Current state (activated cleanly 2026-12-21T01:04:00+08:00)

- `protocol_constants.PROTOCOL_VERSION = "v0.6"`; live `verification/protocol.md` is byte-identical
  to frozen target `V06_critic_review_1c4f8064.md` (SHA-256 `1c4f8064…`).
- `V06_PROTOCOL_APPROVED = True`; `D039_NO_DRIFT_EQUIVALENCE_APPROVED = True`; approval records
  `V06_protocol_acceptance.json`, `D039_no_drift_equivalence_approval.json`, activation record
  `ACTIVATION_RECORD.json`, conditional D037-B record, and pre-activation snapshots are present.
- `gate_c_accepted=true` is a **TEMPORARY activation-authorization value** only; final Gate C
  acceptance remains contingent on the critic's activation re-audit and separate orchestrator
  closure; the flag alone must not be cited as Gate C acceptance. No final-like/verification-seed
  runs occurred between activation and final closure.
- Runner use after Gate C acceptance: `--admissibility-rule v0.6 --no-drift-rule equivalence` on
  both fully-aided and outage runs (two-step plan; final-like `--mode both` refused). v0.5 default
  still available for non-final/dev guards; v0.6 no longer requires conventional consistency to
  pass for outage (mandatory diagnostics reported; original stronger-gate result reported).

## Archived reviewed drafts

- v0.6 critic-review draft: `verification/protocol_drafts/V06_critic_review_1c4f8064.md`,
  SHA-256 `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c` (current
  `protocol_v0.6_draft.md` is byte-identical; includes D040 frozen 30-D primary / 31-D
  ablation-sensitivity only, no separate 31-D 50-pair run).
- D039 reviewed draft: `verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md`,
  SHA-256 `ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46` (exact §4.12 version
  reviewed by the lead/orchestrator; the current v0.6 draft adds a separate/inactive clarification
  outside the reviewed procedure).

## v0.6 acceptance guard (D038 fallback diagnostic-gate amendment, §4.13)

`approval_guard.load_v06_acceptance` requires **all** of:
1. `V06_PROTOCOL_APPROVED is True` (set only after approval);
2. `pc.PROTOCOL_VERSION == "v0.6"` and the live accepted protocol contains the §4.13 heading
   marker `4.13 D038 fallback diagnostic-gate amendment`;
3. `V06_critic_review_1c4f8064.md` exists and matches the reviewed-draft SHA-256;
4. `verification/protocol_approvals/V06_protocol_acceptance.json` exists and has
   `approved`, `critic_approved`, `lead_approved`, `gate_c_accepted` all `true`, non-empty
   `critic`/`lead`/`approval_date`, `diagnostic_gate_section: "4.13"`, `protocol_version: "v0.6"`,
   `protocol_sha256` equal to the accepted live protocol hash, and `reviewed_draft_sha256` equal
   to the archived reviewed-draft hash.
5. The runner is invoked with `--admissibility-rule v0.6` on **both** the fully-aided and outage
   runs; the outage gate rejects a mismatched admissibility rule or acceptance record.

Setting a flag alone is insufficient; missing/mismatched records raise `ValueError` and the
runner refuses.

## D039 equivalence guard (§4.12, separate and inactive)

`approval_guard.load_d039_approval` requires its own:
1. `D039_NO_DRIFT_EQUIVALENCE_APPROVED is True`;
2. accepted protocol not v0.5 and containing `4.12 Proposed no-drift equivalence amendment`;
3. the D039 reviewed archive hash `ae26d1df…`;
4. `verification/protocol_approvals/D039_no_drift_equivalence_approval.json` with
   `approved`, `critic_approved`, `lead_approved` true, critic/lead/date, `no_drift_section:
   "4.12"`, accepted `protocol_version`/`protocol_sha256`, and reviewed-draft hash;
5. `--no-drift-rule equivalence` on **both** runs. v0.6 acceptance does not set this flag or
   activate §4.12.

## M-1 sign-convention confirmation (non-frozen; target unchanged)

The frozen target `V06_critic_review_1c4f8064.md` (SHA-256 `1c4f8064…`, unchanged) defines
`e = true − estimate` and contains no positive-sign numeric slope claim. The AI 6-seed diagnostic's
positive E value (+3.96e-4 m/s) was estimate−truth; the critic's independent 30-D frozen-convention
run gives learned E mean −3.966e-4 m/s, trial 95 % CI [−7.70e-4, −7.13e-5] (cluster
[−7.73e-4, −6.85e-5]), N +8.72e-5. Magnitudes/CI/TOST/equivalence are unchanged; the live v0.5
learned E-axis gate still fails. Evidence: `artifacts/critic/d039_analog_30d/`; record:
`verification/reports/d039_sign_convention_note.md`. No target/guard changes; D039 remains inactive.

## Gate behavior under each accepted rule

| Item | v0.5 (default) | v0.6 (only after acceptance) |
|---|---|---|
| Both filters' tracking/no-divergence/no-drift gates | required | required |
| Conventional NIS/NEES at fully aided | required to pass before outage | mandatory diagnostics, not admissibility; original pass/fail recorded/reported |
| Outage run gate check | requires consistency pass + rule/acceptance match | requires both track gates + same rule/acceptance match; consistency failure does not block |
| Learned covariance/NIS/NEES | no claim | no claim |
| No-drift rule | v0.5 (CI contains 0 + magnitude) | v0.5 unless D039 separately approved; then equivalence, with original result reported |
| D-axis slope | diagnostic only | diagnostic only |

The runner's `run_info` records protocol version/hash, admissibility rule, v0.6 acceptance record
hash/fields, reviewed v0.6 draft hash, `conventional_consistency_gate_required`, no-drift
rule/approval, reviewed D039 archive hash, and (on outage runs) the fully-aided consistency result.
The gate summary records the same fields plus `conventional_consistency` (original criteria),
`drift_slopes.original_v05`, `drift_slopes.proposed_equivalence`, and `d_axis_diagnostic`.

## Refusals and tests

- `--admissibility-rule v0.6` currently exits with
  `refusing --admissibility-rule v0.6: v0.6 protocol approval flag is not set ...`.
- `--no-drift-rule equivalence` currently exits with
  `refusing --no-drift-rule equivalence: D039 equivalence flag is not set ...`.
- Tests (`verification/tests`, 69 collected; activated 68 passed + 1 state-aware skip; nav+AI 114 passed): `test_d039_approval.py` covers archive/defaults, D039
  and v0.6 guard accept/reject cases, missing approval/Gate C/hash mismatches, and runner
  refusals; `test_d040_primary_model.py` covers D040 hashes/frozen primary/no-31-D-50-pair and
  the runner refusal; `test_no_drift.py` covers original/equivalence and D-axis diagnostic;
  `test_protocol.py` covers the v0.6 draft and live-v0.5 invariants.
- D040 primary-model guard: for final-like runs (no dev pairs, checkpoint policy), the runner
  requires the frozen primary 30-D checkpoint SHA-256 (`611d1e98…`); the 31-D checkpoint is
  classified `ablation_sensitivity_31d` and refused for a separate 50-pair run. Run metadata
  records `checkpoint_role`, `primary_model_label`, `primary_model_frozen`,
  `primary_model_checkpoint_sha256`, `ablation_model_checkpoint_sha256` and
  `no_separate_31d_50pair_run`. Dev-smoke run metadata confirms the default v0.5 rule, false
  flags, null acceptance records, reviewed-draft hashes,
  `conventional_consistency_gate_required=true` and the D040 fields.

## Activation procedure after approvals (not yet done)

1. Critic review/Gate C and lead acceptance of v0.6; update live protocol to accepted v0.6 and
   record its SHA-256; update `PROTOCOL_VERSION`; set `V06_PROTOCOL_APPROVED=True`; fill the v0.6
   acceptance record; archive the accepted protocol/reviewed draft hashes.
2. If D039 is also approved before formal data: fill its approval record, set its flag, and pass
   `--no-drift-rule equivalence` on both runs. Otherwise omit.
3. Run the final commands in `verification/reports/final_run_plan.md` and report both original and
   v0.6 results; D032/D038 evidence remains prominent.


## Batch-2/M-2/M-3 closure (non-frozen; target 1c4f8064… unchanged)

- **M-2:** final-like `--mode both` refused; two-step gate plan preserved; dev-pair seeds
  validated <10000; no-dev zero-policy refused; `is_final_like = not dev_specs`. Tests:
  `test_runner_guards.py` plus existing D040/outage guards.
- **M-3:** real-pilot `--sensitivity s1_diag_r|s2_pos_only` conventional-only flags; S1 diagonal
  R (R_pv=0); S2 velocity-variance block ×1e6 (R_pp/R_pv retained); learned 9×6 unchanged and
  learned filter not run; sensitivity outputs separate; schedule in `final_run_plan.md`; S3
  omitted per D044 recorded in `s3_quality_screen_omission.md`, approval template, run_info and
  summary. Tests: `test_real_pilot_sensitivities.py`.
- **m-5:** gate `covariance_check` requires conventional 15×15 P_hist finite and min eigenvalue
  >0 (full run; scored min reported); learned required=False/no covariance claim. Tests:
  `test_covariance_pd.py`; dev smoke min eig 4.26e-10 >0.
- **m-1/m-6/m-2:** D038 metadata closed; reacquisition caption n/n_trials; `ai_config_hash_trace`
  records run-recorded and current-file AI config hashes (checkpoint authoritative; no refusal).
- **Activation:** `activation_procedure.md` + `activate_protocol.py`; pre-activation snapshot
  `protocol_history/pre_activation_snapshot_20261221/`; state-aware tests; temp-root activation
  tests; no activation, no data consumed, no final runs.
