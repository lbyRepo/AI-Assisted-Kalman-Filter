# Gate C ordering-event evidence — first activation, rollback, clean re-activation

Date: 2026-12-21 (Asia/Singapore). Owner: verification-engineer. Status: **clean activation
completed with temporary-gate_c safeguards; final Gate C acceptance remains PENDING the critic's
activation re-audit and separate orchestrator closure; no final 50-pair/real-pilot runs.** Frozen
target `V06_critic_review_1c4f8064.md` was never edited.

## Timeline (local, +08:00)

| Time | Event |
|---|---|
| 01:02:22 | First activation completed from prior "ACTIVATE NOW" instruction (live copies target hash `1c4f8064…`; flags true; V06/D039 approval records and first `ACTIVATION_RECORD.json` written). |
| ~01:02:4x | Lead HOLD message received requiring explicit temporary `gate_c_accepted` safeguards before activation. Disclosed immediately to orchestrator. |
| 01:03:15 | Rolled back to pre-activation state: live v0.5 (`66a56262…`), constants v0.5, V06/D039 flags false, active V06/D039 approval records removed (preserved in first-attempt archive), activation record removed (preserved). First attempt preserved. |
| 01:03:15–01:03:5x | Safeguards added to V06 approval record notes/fields, `activate_protocol.py` validation/metadata, activation metadata and tests; pre-activation tests extended; safeguards re-checked. |
| 01:04:00 | Clean re-activation (`--check` ready=true; `--activate --confirm-lead-approval`) with safeguards; new pre-activation snapshot `pre_activation_20261221T010400+0800`; clean `ACTIVATION_RECORD.json` and `ACTIVATION_RECORD` copy/manifest. |
| 01:04:xx | Activated-state tests: **67 passed, 1 skipped** (68 collected; the skipped test is the pre-acceptance refusal test, state-aware not applicable once activated). No final-like/verification-seed runs. |

## (a) No final-like/verification-seed runs during first activation/rollback interval

- Only activation/rollback/test commands ran between 01:02:22 and 01:04:00. No
  `run_sim_verification.py`/`run_real_pilot.py` final-like run, no Gate V run, no verification
  seed (10 000–10 004 / 20 000–20 049) was consumed.
- `artifacts/verification/mc/` does not exist (no 50-pair results).
- `find artifacts/verification -newermt '2026-12-21 01:02:22' ! -newermt '2026-12-21 01:03:15' -type f`
  returned **empty** (no verification artifact written in the first-activation/rollback interval).
- `artifacts/verification/real_pilot/` contains only the Dec 20 data-only dry run
  (`real_pilot_dry_run.json`, `run_info_real_fully_aided.json`); no final real-pilot filter run.
- All simulation summaries present are dev/smoke or dev-seed cross-checks (pairs 9001/9301,
  9002/9302 or validation 9601–9606/9701–9706); no final 50-pair summary exists. Activation itself
  read only protocol/approval/test-code metadata; it did not read verification seeds, real-pilot
  data, checkpoints, or result artifacts.

## (b) Rollback restored pre-activation state before clean attempt

Recorded in `verification/protocol_history/activation_attempt_20261221T010222/rollback_evidence.json`:

- live `verification/protocol.md` SHA-256 `66a56262…` (accepted v0.5);
- `protocol_constants.PROTOCOL_VERSION="v0.5"`, `V06_PROTOCOL_APPROVED=False`,
  `D039_NO_DRIFT_EQUIVALENCE_APPROVED=False`;
- active V06/D039 approval JSONs absent (preserved in the first-attempt archive); activation
  record absent (preserved);
- target SHA-256 `1c4f8064…` unchanged.
- Clean-attempt `--check` then reported `ready: true`, `already_activated: false`, `errors: []`,
  `d039_will_activate: true`, live `66a56262…`.

## (c) First attempt and rollback preserved distinctly from clean attempt

- **First activation attempt (rolled back):**
  `verification/protocol_history/activation_attempt_20261221T010222/` — `README.md`,
  `first_activation_evidence.json`, first `ACTIVATION_RECORD.json` (SHA-256 `29b18874…`), first
  V06 approval (without safeguards; `dcd17172…`), first D039 approval (`b5b4e787…`), and
  `rollback_evidence.json`; first pre-activation snapshot
  `verification/protocol_history/pre_activation_20261221T010222+0800/`.
- **Clean activation (authoritative):** `verification/protocol_approvals/ACTIVATION_RECORD.json`
  (SHA-256 `3b15510c…`), V06 approval (`2a92858a…`), D039 approval (`671960ef…`), D037-B
  conditional approval (`5e2322d1…`); copies/manifest in
  `verification/protocol_history/activation_clean_20261221T010400/`; clean pre-activation snapshot
  `verification/protocol_history/pre_activation_20261221T010400+0800/`.
- Earlier manual pre-activation snapshot `verification/protocol_history/pre_activation_snapshot_20261221/`
  retained.

## (d) Clean activation carries exact temporary-gate_c safeguards

- V06 approval record fields: `gate_c_accepted=true` is accompanied by
  `gate_c_accepted_is_temporary_activation_authorization=true`,
  `gate_c_final_acceptance_contingent_on_critic_activation_reaudit=true`,
  `no_final_like_or_verification_seed_runs_between_activation_and_final_closure=true`,
  `gate_c_flag_alone_not_final_acceptance=true`, `critic_report_sha256=591bdb55…`, and notes
  containing the exact substance:
  > "`gate_c_accepted=true` is a TEMPORARY activation-authorization value, for a Gate C whose
  > critic report (SHA 591bdb55…) recommends acceptance and whose lead approval of v0.6/D039 is
  > recorded; final Gate C acceptance remains contingent on the critic's activation re-audit; no
  > final-like or verification-seed runs occurred between activation and final closure; the flag
  > alone must not be cited as Gate C acceptance."
- `ACTIVATION_RECORD.json` carries `gate_c_acceptance_status` with the same substance,
  `status: "TEMPORARY activation-authorization only; final Gate C acceptance PENDING critic
  activation re-audit and separate orchestrator closure"`, `flag_alone_not_final_acceptance=true`,
  `final_gate_c_acceptance_recorded_separately_by_orchestrator=true`.
- `activate_protocol.py` refuses activation unless these fields/notes are present (validated in
  `validate_v06_record`); tests include missing-safeguard refusal and activated-state consistency
  (`test_activation_protocol.py`). The `gate_c_accepted` flag alone is never cited as final Gate C
  acceptance; final acceptance is recorded separately by the orchestrator after critic re-audit.

## (e) Target unchanged and clean activation state

- Frozen target `verification/protocol_drafts/V06_critic_review_1c4f8064.md` SHA-256
  `1c4f8064…`; `protocol_v0.6_draft.md` identical; target never edited before, during or after
  first/clean activation.
- Clean live `verification/protocol.md` is byte-identical to the target (SHA-256 `1c4f8064…`);
  `PROTOCOL_VERSION="v0.6"`, `V06_PROTOCOL_APPROVED=True`,
  `D039_NO_DRIFT_EQUIVALENCE_APPROVED=True`; D039 reviewed archive `ae26d1df…` unchanged.
- Approval/activation record hashes as in (c); D037-B conditional approval recorded; S3 omission
  D044 in approval template/record and real-pilot metadata.
- **Final Gate C acceptance remains PENDING** the critic's activation re-audit (m-9) and separate
  orchestrator closure; no final 50-pair or real-pilot outage runs have been started.

## Test status

- Activated state: **67 passed, 1 skipped** (68 collected; skip is the state-aware pre-acceptance
  refusal test, not applicable once v0.6+D039 are active). During the transient pending-approval
  pre-activation state, five state-aware tests were initially too strict about approval-record
  absence; they were corrected to tolerate pending records (flags/live state authoritative), and
  the activated suite passes. The critic activation re-audit should confirm activated state and
  guards; no final runs.


## D049 final acceptance resolution

D049 (orchestrator, 2026-12-21; commit 11999f0) records **final Gate C acceptance** based on critic
report `docs/critic_report.md` (SHA `591bdb55…`) and activation re-audit addendum
`docs/critic_report_activation_addendum.md` (SHA `6ed8e622…`), after the critic's activation
re-audit (55/55 probe checks). The ordering event above is audited there and classified as a
documented process deviation, not a data/technical defect; D049 confirms no final-like/
verification-seed runs or data occurred in the first-activation/rollback interval, rollback
restored v0.5/flags false before clean activation, first attempt/rollback are preserved, clean
activation carries the required temporary-gate_c safeguards, and target `1c4f8064…` was never
edited. The temporary “final Gate C pending” wording in V06 approval/activation records is
superseded by D049 and remains unedited as historical metadata. Gate V was then authorized and
executed; see `verification/reports/verification_report.md`.
