# Protocol version history

`verification/protocol.md` is the live pre-registration. Accepted snapshots are kept here;
drafts and review archives are under `verification/protocol_drafts/`.

| Version | File | SHA-256 | Status |
|---|---|---|---|
| v0.4 | `protocol_v0.4.md` | `ca084b6d82b47dc3e97ecb2efe1068184bb5a4137a611cc954a8d1bfc4fba72a` | Accepted by orchestrator for the data gate (2026-12-20); all five lead clarifications satisfied. |
| v0.5 | `protocol_v0.5.md` (also the current live `../protocol.md`) | `66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8` | **Accepted by orchestrator (2026-12-20); CURRENT ACCEPTED PROTOCOL.** Adds D032 baseline freeze hash, D035 training/verification mismatch and Gate A/Gate C status. |
| v0.6 | `../protocol_drafts/protocol_v0.6_draft.md` (exact archive: `../protocol_drafts/V06_critic_review_1c4f8064.md`; **live `../protocol.md` is byte-identical after clean activation 2026-12-21T01:04:00+08:00**) | `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c` | **ACCEPTED/ACTIVE after clean activation (lead-approved 2026-12-21; target never edited).** Includes D036 split reporting/early smoke, D037 A/B, D038 failure and D038 fallback diagnostic-gate amendment (§4.6/§4.9/§4.13), D032 final baseline, D040 frozen 30-D primary (31-D ablation/sensitivity only, no separate 31-D 50-pair run, D006 superseded), and D039 §4.12 **active under its separate approval record**. Approval/activation records authoritative; `gate_c_accepted=true` is a TEMPORARY activation-authorization value; final Gate C acceptance pending critic activation re-audit + orchestrator closure. |
| v0.6 pre-D040 archive | `../protocol_drafts/V06_critic_review_738b7f97.md` | `738b7f9769534b6a2ab12109ec44b8a265115120c2f4d4513540898b5d53012e` | Historical exact v0.6 draft before D040 (31-D primary). Superseded for critic review by `V06_critic_review_1c4f8064.md`; retained for history. |
| D039 reviewed archive | `../protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md` | `ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46` | Exact v0.6 draft reviewed by the lead/orchestrator for the D039 §4.12 no-drift equivalence wording; preserved separately so later D038 merges cannot lose the reviewed hash. Not accepted. |

The v0.4 and v0.5 snapshots are kept byte-identical to the accepted versions. v0.5 was live before
clean v0.6 activation; v0.6 is now active (live byte-identical target 1c4f8064…). The D039
amendment (§4.12) is active under its own critic+lead approval record, flag and
`--no-drift-rule equivalence`. D040 freezes the 30-D
checkpoint (`artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`; config hash
`c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04`) as the primary learned
checkpoint; 31-D (`artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
`1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`; config hash
`7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f`) is reported only as an
ablation/sensitivity with **no separate 31-D 50-pair run**; both pilot results are preserved and
D006's 31-D-primary arrangement is superseded by D040 for verification.

## D038 failure evidence (D032 final)

- `d038_failure_evidence.md` — D038 pre-registration/tuning failure, D032 final baseline,
  original NEES failure/thresholds, component ablation/no-defect evidence, and evidence hashes.
- `nees_diagnostic_evidence_D038.md` — verification NEES extraction validation and the
  dev-seed-only conventional-baseline NEES diagnostic (method evidence).
- D038 failed at the tuning stage (`artifacts/logs/nav_d038_tuning.json` SHA-256
  `3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334`); D038 result record
  `artifacts/logs/nav_d038_result.json` SHA-256
  `2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab`; D032 config SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb` remains final; no validation
  run; no verification seeds/real/DNN data used. D038 is closed (2026-12-21T00:22Z).

## Evidence records (D036/D038)

- `real_pilot_smoke_evidence_D036.md` — labelled zero-policy street00 smoke; conventional
  tracking-pass + pre-registered consistency-fail; preserved numbers and failed checks.
- `d038_failure_evidence.md` — D038/D032 record as above.
- `verification/reports/real_pilot_consistency_investigation.md` — probable causes and
  investigation record for the real-pilot conventional consistency failure.

## Approval records

- `verification/protocol_approvals/` — D039 and v0.6 approval templates/README only. **No
  approval record exists; both flags (`D039_NO_DRIFT_EQUIVALENCE_APPROVED`,
  `V06_PROTOCOL_APPROVED`) are False.** The runner defaults to the accepted v0.5 protocol and
  refuses unapproved `--admissibility-rule v0.6` or `--no-drift-rule equivalence`; the
  `approval_guard` checks flags, accepted protocol hash/version, reviewed-draft archive hashes
  and complete critic/lead (and Gate C for v0.6) records.

## Other records

- `verification/reports/batch_runner_crosscheck.md` — dev-seed batched-vs-single runner
  equivalence.
- `verification/reports/data_preparation_status.md` — data-gate status and late updates.
- `verification/reports/final_run_plan.md` — post-Gate A/C/v0.6 commands and conditional guards.


## Gate A certification and v0.6 target freeze (2026-12-21)

- **Gate A certified** 2026-12-21 with the frozen primary 30-D checkpoint (SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`) and 31-D as a reported
  ablation/sensitivity only (SHA-256 `1042e59d…`; no separate 31-D 50-pair run). Evidence:
  `docs/reports/gate_a_certification.md`; D040/D006 superseded for verification.
- **D041:** the single Gate C acceptance target is
  `verification/protocol_drafts/V06_critic_review_1c4f8064.md` (SHA-256 `1c4f8064…`;
  `protocol_v0.6_draft.md` byte-identical). The frozen target predates Gate A certification in
  its status line; approval metadata will reference Gate A certification with no technical
  content change. No edits to the target after freeze without a documented decision + critic
  recheck.
- **Clean activation (2026-12-21T01:04:00+08:00):** live protocol is byte-identical v0.6 target
  `1c4f8064…`; flags true; V06/D039 approval records and activation record present; temporary
  `gate_c_accepted` safeguards recorded. **Final Gate C acceptance is PENDING** the critic
  activation re-audit + separate orchestrator closure; no final 50-pair or real-pilot outage runs
  until then. First attempt/rollback evidence preserved separately.


## D039/M-1 sign-convention record (2026-12-21; non-frozen)

Critic MAJOR M-1: the AI 6-seed diagnostic computed estimate−truth and reported a positive E-axis
mean (+3.96e-4 m/s); the frozen convention is `e = true − estimate`. The critic's independent 30-D
run gives learned E mean −3.966e-4 m/s, trial CI [−7.70e-4, −7.13e-5], N +8.72e-5; magnitudes,
CI width, TOST and equivalence are unchanged, and the live v0.5 learned E-axis gate still fails.
The frozen v0.6 target `V06_critic_review_1c4f8064.md` (hash unchanged) contains no positive-sign
numeric slope claim and defines `e = true − estimate`; D039 reviewed archive unchanged. The AI is
issuing errata for its scripts/summaries/plots/docs. Evidence: `artifacts/critic/d039_analog_30d/`;
verification record: `verification/reports/d039_sign_convention_note.md`.


## Pre-activation snapshot and M-2/M-3 closure (non-frozen; target unchanged)

- Pre-activation snapshot: `verification/protocol_history/pre_activation_snapshot_20261221/`
  (live v0.5, constants, frozen target/archives, approval state and key tests; no data). Activation
  procedure: `verification/protocol_drafts/activation_procedure.md` +
  `verification/scripts/activate_protocol.py`; not activated until lead approves v0.6/D039.
- Frozen target `V06_critic_review_1c4f8064.md` unchanged. M-2 hardening, M-3 S1/S2
  conventional-only sensitivities, S3 omission (D044), m-1/m-5/m-6 and AI config hash trace are
  recorded in `verification/reports/gate_c_batch2_fix_report.md` and `data_preparation_status.md`;
  tests 66 passed. No final runs.


## Activation record (2026-12-21) and ordering event

- **Clean activation** 2026-12-21T01:04:00+08:00: live `verification/protocol.md` is byte-identical
  to frozen target `V06_critic_review_1c4f8064.md` (SHA-256 `1c4f8064…`), target never edited;
  `PROTOCOL_VERSION="v0.6"`, `V06_PROTOCOL_APPROVED=True`,
  `D039_NO_DRIFT_EQUIVALENCE_APPROVED=True`. Authoritative records:
  `verification/protocol_approvals/V06_protocol_acceptance.json` (SHA `2a92858a…`),
  `D039_no_drift_equivalence_approval.json` (`671960ef…`), `D037B_exploratory_approval.json`
  (`5e2322d1…`), `ACTIVATION_RECORD.json` (`3b15510c…`); clean copy/manifest:
  `activation_clean_20261221T010400/`.
- **Transparent ordering event:** first activation completed at 01:02:22 from the prior ACTIVATE
  NOW instruction; lead HOLD requiring temporary `gate_c_accepted` safeguards arrived immediately
  after; rolled back at 01:03:15 to pre-activation state (live v0.5 `66a56262…`, flags false, no
  active V06/D039 approval records), safeguards added to approval record/activation metadata/script/
  tests, then clean re-activation at 01:04:00. First attempt/rollback preserved distinctly in
  `activation_attempt_20261221T010222/`. **No final-like/verification-seed runs occurred**; target
  `1c4f8064…` unchanged. Evidence:
  `verification/reports/gate_c_ordering_event_evidence.md`.
- **Temporary-gate_c safeguard:** `gate_c_accepted=true` is a TEMPORARY activation-authorization
  value only; final Gate C acceptance remains contingent on the critic's activation re-audit and is
  recorded separately by the orchestrator; the flag alone must not be cited as Gate C acceptance.
- Approval records, activation record and run metadata are authoritative; live target historical
  status is covered by D041/activation metadata. Final Gate C acceptance still PENDING critic
  activation re-audit; no final 50-pair or real-pilot outage runs.


## D049 final Gate C acceptance and Gate V completion (2026-12-21)

- D049 records final Gate C acceptance (commit 11999f0) based on critic report `591bdb55…` and
  activation re-audit addendum `6ed8e622…`; this supersedes the temporary “final Gate C pending”
  status in the V06 approval/activation records, which remain unedited historical records. The
  first-activation/rollback ordering event is audited and classified as a documented process
  deviation, not a data/technical defect.
- Gate V executed 2026-12-21 under v0.6 + D039: simulation fully-aided gate PASS both filters;
  50-pair outage primary negative for pilot-scale 30-D (conventional 19.96 m vs learned 36.14 m;
  paired +16.19 m, trial CI [10.56, 21.87], 13/50 wins); conventional NIS/NEES failure prominent;
  real-pilot primary qualified gates FAIL (learned attitude 0/5; conventional playground00) and
  consistency FAIL; no gate-qualified real-pilot outage; D037-B NOT run (conditions not met);
  S1/S2 conventional-only sensitivities completed; S3 omitted D044. Evidence:
  `verification/reports/verification_report.md`, `artifacts/verification/gate_v_summary.json`.
- No final-like/verification-seed runs occurred before D049; no reruns/tuning/post-hoc changes.
