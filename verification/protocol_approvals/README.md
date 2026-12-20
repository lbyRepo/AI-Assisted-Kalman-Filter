# Protocol approval records

This directory holds formal approval records for protocol amendments that gate final verification
runs. **v0.6 and D039 were cleanly activated on 2026-12-21T01:04:00+08:00** (see
`ACTIVATION_RECORD.json` and `../protocol_history/activation_clean_20261221T010400/`):
V06_protocol_acceptance.json, D039_no_drift_equivalence_approval.json, D037B_exploratory_approval.json
and ACTIVATION_RECORD.json are authoritative. `gate_c_accepted=true` in the V06 record is a
**TEMPORARY activation-authorization value** only; final Gate C acceptance remains contingent on the
critic's activation re-audit and separate orchestrator closure; the flag alone must not be cited as
Gate C acceptance. Gate A certified (30-D primary). Frozen target `1c4f8064…` never edited; live is
byte-identical. First activation attempt/rollback preserved in
`../protocol_history/activation_attempt_20261221T010222/`; ordering evidence in
`../reports/gate_c_ordering_event_evidence.md`. No final 50-pair/real-pilot runs before Gate C
acceptance; D037-B conditional approval not yet run; S3 omitted per D044.

## D039 no-drift equivalence amendment (v0.6 §4.12)

- Reviewed draft archive: `verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md`
  (SHA-256 `ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46`; exact version
  reviewed by the lead/orchestrator; archived so later D038 merges cannot lose it).
- Current v0.6 draft (for critic review; D038 closed; D040 30-D primary):
  `verification/protocol_drafts/protocol_v0.6_draft.md`.
- Activation requires **all** of:
  1. critic review and approval, and lead approval, **before** the formal 50-pair data;
  2. the accepted live protocol (not v0.5) containing §4.12, with its hash recorded;
  3. `verification/protocol_approvals/D039_no_drift_equivalence_approval.json` filled from the
     template with `approved`, `critic_approved`, `lead_approved` all `true`, non-empty
     `critic`/`lead`/`approval_date`, `no_drift_section: "4.12"`, and the exact accepted
     `protocol_version`/`protocol_sha256` and reviewed `reviewed_draft_sha256`;
  4. `protocol_constants.D039_NO_DRIFT_EQUIVALENCE_APPROVED = True` set only after the above;
  5. the runner invoked with `--no-drift-rule equivalence` for **both** the fully-aided and
     outage runs.
- If any item is missing or inconsistent, `approval_guard.load_d039_approval` raises and the
  runner refuses to run with the equivalence rule. Setting the flag alone is insufficient.
- Default (no approval): `--no-drift-rule v0.5` (the accepted criterion). The equivalence
  diagnostics are still computed and reported alongside the original v0.5 result in every
  fully-aided gate summary.
- Run metadata records `protocol_version`, `protocol_sha256`, `no_drift_rule`,
  `d039_no_drift_equivalence_approved`, `d039_reviewed_draft_sha256`, and the approval record
  hash/fields when the amendment is used.
- The 6-seed AI analog remains a diagnostic; the D-axis slope is reported descriptively, not
  added to the gate. No other threshold/seed/window/endpoint changes.

**M-1 sign-convention note:** the 6-seed AI diagnostic's positive E value was estimate−truth; the
frozen convention is `e = true − estimate`, and the critic's independent 30-D run gives learned E
mean −3.966e-4 m/s, CI [−7.70e-4, −7.13e-5] (N +8.72e-5) with magnitudes/CI/TOST/equivalence
unchanged; the live v0.5 learned E-axis gate still fails. The frozen target has no numeric sign
claim and is unchanged. Evidence: `artifacts/critic/d039_analog_30d/`;
`verification/reports/d039_sign_convention_note.md`.

**Do not create the approval JSON until the critic and lead have approved the amendment before the
formal 50-pair run.** The template has all approval booleans false and is not accepted by the
guard.


## v0.6 protocol acceptance (includes D038 fallback diagnostic-gate amendment)

- Critic-review draft archive: `verification/protocol_drafts/V06_critic_review_1c4f8064.md`
  (SHA-256 `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`; exact v0.6
  draft sent for critic review, including D040 frozen 30-D primary / 31-D ablation-sensitivity
  with no separate 31-D 50-pair run).
- v0.6 acceptance must be recorded **before** any formal 50-pair/DNN run, after critic
  review/Gate C and lead acceptance. Fill
  `verification/protocol_approvals/V06_protocol_acceptance.json` from the template with
  `approved`, `critic_approved`, `lead_approved`, `gate_c_accepted` all `true`, named
  critic/lead, approval date, `diagnostic_gate_section: "4.13"`, accepted
  `protocol_version: "v0.6"`, accepted `protocol_sha256` (of the accepted live protocol after
  critic review/any accepted edits) and `reviewed_draft_sha256` (the archived reviewed draft
  above; D040 30-D primary, 31-D ablation/sensitivity). Set
  `protocol_constants.V06_PROTOCOL_APPROVED = True` only after the record exists.
- Activation requires the accepted live protocol to be v0.6 containing §4.13, the archived
  reviewed v0.6 draft hash to match, the complete acceptance record to match the accepted
  protocol/reviewed draft, and the runner invoked with `--admissibility-rule v0.6` on **both**
  fully-aided and outage runs. `approval_guard.load_v06_acceptance` rejects any missing or
  mismatched condition; the runner default remains `--admissibility-rule v0.5`. D040 freezes the
  30-D checkpoint as primary; the runner refuses a final 50-pair run with the 31-D sensitivity
  checkpoint (no separate 31-D 50-pair run).
- The v0.6 acceptance covers the D038 fallback diagnostic-gate rule (tracking/no-divergence/
  no-drift admissibility for both filters; conventional NIS/NEES mandatory diagnostics). It does
  **not** activate D039 §4.12; D039 has its own archive, flag, approval record and
  `--no-drift-rule equivalence` requirement.
- Run metadata records protocol version/hash, admissibility rule, v0.6 acceptance record
  hash/fields, reviewed v0.6 draft hash, no-drift rule, reviewed D039 draft hash, and the
  original/conventional consistency diagnostics.
- The accepted v0.5 protocol remains live until v0.6 acceptance; no final 50-pair/DNN runs before
  Gate C and v0.6 acceptance. D032 remains the final baseline; D040 freezes the 30-D checkpoint
  as primary (31-D reported as ablation/sensitivity only, no separate 50-pair run).


## M-3 / D031 sensitivities and S3 omission (non-frozen; target unchanged)

- D031-required real-pilot sensitivities are S1 diagonal R (R_pv=0, same per-axis variances) and
  S2 conventional-only position-only/velocity-inflated (primary full R with velocity variance
  block ×1e6; learned 9×6 interface unchanged and learned filter not run). Both are implemented
  and scheduled for Gate V in `verification/reports/final_run_plan.md` with separate outdirs and
  sensitivity-specific summary/metrics filenames.
- **S3 quality-screened real GNSS is omitted per lead-approved D044** (raw GNSS remains primary;
  optional causal screening would add a new rule/scope). Recorded in
  `verification/reports/s3_quality_screen_omission.md`, `final_run_plan.md`, approval template
  (`s3_omission`, `d031_sensitivities`), run_info/summary and the Gate V report.
- Implementation worknote: `verification/protocol_drafts/M3_real_pilot_sensitivities_worknote.md`.
- Frozen v0.6 target 1c4f8064… unchanged; no final runs before Gate C acceptance.


## D049 final acceptance and Gate V status (2026-12-21)

- **D049 final Gate C acceptance** (commit 11999f0; critic report `591bdb55…`; activation re-audit
  addendum `6ed8e622…`) supersedes the temporary `gate_c_accepted` activation-authorization
  status and the “final Gate C pending” wording in the V06 approval/activation records, which are
  preserved unedited; final closure is recorded separately by the orchestrator in D049.
- **Gate V executed 2026-12-21** under the activated records: simulation primary negative for the
  pilot-scale 30-D model (conventional 19.96 m vs learned 36.14 m outage 2D RMS, paired +16.19 m,
  trial CI [10.56, 21.87], 13/50 wins; D050 framing); fully-aided gates PASS both; conventional
  NIS/NEES failure prominent; real-pilot primary qualified gates FAIL and consistency FAIL;
  no gate-qualified real-pilot outage; **D037-B NOT run** because the learned real tracking-only
  gate failed (conditional approval 5e2322d1… remains unexecuted); S1/S2 conventional-only
  sensitivities completed (S1 gate fail; S2 gate pass, consistency fail); S3 omitted D044; no
  learned covariance claim. Evidence: `verification/reports/verification_report.md`,
  `artifacts/verification/gate_v_summary.json`.
