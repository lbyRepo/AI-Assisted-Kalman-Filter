# v0.6 / D039 activation procedure (prepared; NOT activated)

Status: prepared 2026-12-21; **no activation until lead approval**. Frozen v0.6 target
`V06_critic_review_1c4f8064.md` (SHA-256 `1c4f8064…`) is never edited. No final 50-pair or
real-pilot runs happen at activation; Gate V follows Gate C acceptance.

## Binding workflow

fixes → critic re-audit + full Gate C report with v0.6/D039 recommendation → lead approvals →
verification activation → critic activation re-audit → Gate C acceptance → Gate V.

## Principles

1. **Frozen target byte-identical.** Accepted live protocol `verification/protocol.md` is a
   byte-identical copy of the frozen target (`1c4f8064…`). The target's historical status line
   (written before Gate A certification) stays; D041 and the approval/activation records and run
   metadata are authoritative that v0.6 is accepted and Gate A certified
   (`docs/reports/gate_a_certification.md`). No technical text changes.
2. **Approval records explicit.** Acceptance is recorded in
   `verification/protocol_approvals/V06_protocol_acceptance.json` (filled from the template)
   with `approved`, `critic_approved`, `lead_approved`, `gate_c_accepted` true, named
   critic/lead/date, `diagnostic_gate_section: "4.13"`, `protocol_version: "v0.6"`,
   `protocol_sha256 == 1c4f8064…`, `reviewed_draft_sha256 == 1c4f8064…`,
   `gate_a_certification`, `d031_sensitivities: ["s1_diag_r","s2_pos_only"]`, and
   `s3_omission` referencing lead-approved D044.
3. **D039 separate/inactive.** D039 activates only if
   `verification/protocol_approvals/D039_no_drift_equivalence_approval.json` is complete
   (`approved`/`critic_approved`/`lead_approved` true, `no_drift_section: "4.12"`,
   `protocol_version: "v0.6"`, `protocol_sha256 == 1c4f8064…`,
   `reviewed_draft_sha256 == ae26d1df…`). Otherwise `D039_NO_DRIFT_EQUIVALENCE_APPROVED` stays
   false and the v0.5 no-drift criterion remains the gate inside v0.6. v0.6 acceptance alone does
   not activate D039.
4. **No verification data consumed.** Activation/check/snapshot read only protocol, approval,
   test-code and constants metadata; they never read verification seeds, real-pilot data,
   checkpoints, or result artifacts. No filter run or data preparation is performed.
5. **State-aware, history-preserving tests.** Pre-acceptance tests branch on
   `PROTOCOL_VERSION`/flags/approval records: pre-activation live is v0.5 with flags false and no
   approval records; post-activation live is the byte-identical target v0.6 with valid approval
   records and flags true. History (v0.4/v0.5 snapshots, D039 reviewed archive, frozen target,
   pre-D040 archive) must remain unchanged. Guards are not weakened: the v0.6 guard still requires
   the accepted protocol hash, reviewed-draft hash and complete approval record; D040 still
   refuses 31-D 50-pair runs; M-2 hardening still refuses final-like `--mode both`, dev seeds
   ≥10000 and no-dev zero-policy runs.
6. **Pre-activation snapshot.** `verification/protocol_history/pre_activation_snapshot_20261221/`
   already captures the current pre-activation state (live v0.5, constants, target/archives,
   approval state, key tests; no data). The activation script writes another timestamped
   snapshot before modifying anything.

## Steps after lead approvals

1. Verify target/draft hashes: `V06_critic_review_1c4f8064.md` and `protocol_v0.6_draft.md` =
   `1c4f8064…`; D039 reviewed archive = `ae26d1df…`; live protocol still v0.5 `66a56262…`.
2. Critic/Gate C recommendation and lead approvals recorded; fill the V06 approval JSON (and
   optional D039 approval JSON) from templates. Do **not** edit the target.
3. Readiness check (no writes):
   `python3 verification/scripts/activate_protocol.py --check`
   Expected: `ready: true`, `already_activated: false`, `errors: []`; `d039_will_activate` true
   only if a valid D039 record exists.
4. Activate only after lead approval:
   `python3 verification/scripts/activate_protocol.py --activate --confirm-lead-approval`
   Effects:
   - writes a timestamped pre-activation snapshot;
   - copies the frozen target bytes to `verification/protocol.md` (hash stays `1c4f8064…`);
   - updates `protocol_constants.py`: `PROTOCOL_VERSION="v0.6"`, `PROTOCOL_V06_SHA256`,
     `V06_PROTOCOL_APPROVED=True`, `D039_NO_DRIFT_EQUIVALENCE_APPROVED=True` iff D039 approved;
   - writes `verification/protocol_approvals/ACTIVATION_RECORD.json` with target/live/approval
     hashes, D039 status, Gate A certification reference and pre-activation snapshot path;
   - does not modify the frozen target/archives, D032 config, D040 checkpoint, or any result data.
5. Run `python3 -m pytest verification/tests -q` (state-aware suite; no verification seeds/data),
   ask critic to re-audit the activated state, then proceed to Gate C acceptance and Gate V per
   `verification/reports/final_run_plan.md`.
6. Rollback (if needed): restore `verification/protocol.md` and `protocol_constants.py` from the
   pre-activation snapshot; target/archives were never changed.

## Planned test changes at activation

- `test_protocol.py`: live hash/version checks branch on v0.5 pre-activation vs v0.6 activated;
  Gate A/C status wording state-aware; D039 inactive vs active consistency; target/draft/archive
  hashes always checked unchanged.
- `test_d039_approval.py`: D039/v0.6 default tests branch: pre-activation no approval records and
  flags false; activated valid approval records and flags true; synthetic guard tests unchanged;
  pre-acceptance refusal test skipped/conditional only when its amendment is active.
- `test_activation_protocol.py`: pre-activation snapshot no-data check; refusal without confirm;
  temp-root activation for v0.6 with D039 inactive/active; target byte-identical, live copy,
  constants/flags, activation record, no artifacts/final runs; re-activation refused.
- All D040/M-2/M-3/m-5/m-6 guards remain state-independent and stay enforced after activation.

Prepared by verification-engineer; not activated. No final 50-pair or real-pilot outage runs.


## Activation outcome (clean attempt 2026-12-21T01:04:00+08:00)

- Clean activation executed after transparent rollback of a first attempt at 01:02:22 (which
  completed before the lead HOLD requiring temporary-gate_c safeguards). Rollback/clean details:
  `verification/reports/gate_c_ordering_event_evidence.md`,
  `verification/protocol_history/activation_attempt_20261221T010222/`,
  `verification/protocol_history/activation_clean_20261221T010400/`.
- Live `verification/protocol.md` = byte-identical frozen target `1c4f8064…`; target unchanged;
  `PROTOCOL_VERSION="v0.6"`, `V06_PROTOCOL_APPROVED=True`, `D039_NO_DRIFT_EQUIVALENCE_APPROVED=True`;
  V06/D039/D037-B approval records and `ACTIVATION_RECORD.json` present; pre-activation snapshots
  retained (`pre_activation_20261221T010400+0800`, plus earlier snapshots).
- **Temporary-gate_c safeguard:** `gate_c_accepted=true` is a TEMPORARY activation-authorization
  value only; final Gate C acceptance remains contingent on the critic's activation re-audit and is
  recorded separately by the orchestrator; flag alone must not be cited as Gate C acceptance.
  Activation script validation requires the safeguard fields/notes.
- Tests: activated state 67 passed, 1 state-aware skip (68 collected). No verification
  seeds/data/results consumed; no final 50-pair/real-pilot runs; Gate V waits for final Gate C
  acceptance after critic activation re-audit.


## Post-activation closure (D049; Gate V executed)

D049 (2026-12-21; commit 11999f0) records final Gate C acceptance after the critic activation
re-audit (critic report `591bdb55…` + addendum `6ed8e622…`), superseding the temporary
“final Gate C pending” status in the V06 approval/activation records (kept unedited as historical
metadata; `gate_c_accepted=true` alone was never cited as final acceptance). Gate V was then
executed under these records: simulation 50-pair fully-aided + outage, consistency windows, plots,
real-pilot primary + S1/S2; results and artifact hashes are in
`verification/reports/verification_report.md` and `artifacts/verification/gate_v_summary.json`.
No further runs/tuning; D037-B not run (conditions not met); S3 omitted D044.
