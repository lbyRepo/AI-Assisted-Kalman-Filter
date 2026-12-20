# D039 / M-1 sign-convention confirmation (non-frozen record)

Date: 2026-12-21. Owner: verification-engineer. Status: **reporting-only correction to non-frozen
notes; frozen v0.6 acceptance target unchanged; no final runs.** This note addresses critic MAJOR
M-1 and the lead's ruling.

## Finding and ruling

- The AI 6-seed diagnostic (`artifacts/logs/ai/analyze_pilot.py`; outputs under
  `artifacts/logs/ai/pilot_comparison.*`) computed **estimate − truth**. The frozen verification
  convention is **`e = true − estimate`** (`verification/scripts/mc_metrics.py: pva_errors`,
  `aided_metrics`; also protocol §4.12).
- Therefore the AI's reported positive learned E-axis mean (+3.96e-4 m/s) had the opposite sign.
  The critic's independent 30-D run using the frozen convention confirms:
  - learned E mean **−3.966e-4 m/s**, trial-level 95 % CI **[−7.70e-4, −7.13e-5] m/s**
    (cluster CI [−7.73e-4, −6.85e-5]); N mean **+8.72e-5 m/s**;
  - conventional E mean −3.225e-4 m/s (CI includes 0);
  - the E-axis magnitude, CI width, TOST and equivalence results are unchanged by the sign flip;
  - under the live v0.5 criterion the learned E-axis CI excludes 0, so the learned fully-aided
    gate still fails on this 6-seed analog; the proposed D039 equivalence rule would pass.
- The 6-seed analog remains a diagnostic, not a formal 50-pair gate result.
- Lead ruling: reporting-only sign bug in the AI diagnostic; the AI is correcting scripts, saved
  summaries, plots and docs while preserving originals with errata.

## Frozen target confirmation (no edit)

- Acceptance target: `verification/protocol_drafts/V06_critic_review_1c4f8064.md`, SHA-256
  `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`;
  `verification/protocol_drafts/protocol_v0.6_draft.md` is byte-identical; **hash unchanged**.
- Grep of the frozen target for positive-sign/numeric slope claims (`3.96`, `0.000396`, `396e`,
  `-3.96`, `positive slope`, etc.) returns no numeric slope claim. Its §4.12 defines
  `e = true − estimate` (line ~698) and contains no 6-seed E-axis number; its §4.6/§4.12/§10
  wording is sign-agnostic; the D040 paragraph merely says the 6-seed E-axis slope-CI condition
  fails for both checkpoints. No target edit is warranted.
- D039 reviewed archive `D039_v0.6draft_reviewed_ae26d1df.md` is also unchanged and contains no
  numeric sign claim.
- The target's status line predates Gate A certification; as recorded in D041, approval metadata
  will reference `docs/reports/gate_a_certification.md` with no technical content change.

## Non-frozen corrections made

- `verification/protocol_drafts/amendment_option_no_drift_equivalence.md`: corrected the 6-seed
  sign statement to the frozen convention, added the critic's evidence and noted the target is
  unchanged.
- D039 sign-convention/evidence notes added to non-frozen reports (data-preparation status, guard
  note, run plan, approval README, protocol history). No frozen target/archive edits.

## Critic evidence paths

- `artifacts/critic/d039_analog_30d/fully_aided_sim_summary.json`
- `artifacts/critic/d039_analog_30d/fully_aided_trials.csv`
- `artifacts/critic/d039_analog_30d/run_info_fully_aided.json`
- `artifacts/critic/d039_analog_30d.log`
- AI diagnostic script/evidence: `artifacts/logs/ai/analyze_pilot.py`,
  `artifacts/logs/ai/pilot_comparison.{md,json,py}` (AI is applying errata).

No final 50-pair or real-pilot outage runs; live protocol remains v0.5; D039 remains inactive.
