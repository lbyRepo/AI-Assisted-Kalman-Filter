# Draft amendment option — no-drift criterion equivalence (working note; superseded by v0.6 draft §4.12)

> **Working note only.** The exact draft wording and procedure for critic/lead review are now in
> `verification/protocol_drafts/protocol_v0.6_draft.md` §4.12. This file is retained as working
> history and must not be used as the authoritative wording.

Status: **proposal only**, prepared 2026-12-21 for lead/critic decision. It does not change the
accepted protocol v0.5 or the held v0.6 draft unless approved before the formal 50-pair runs. No
verification-seed or final DNN result was used to prepare it.

## Issue

Protocol v0.5 §4.6/§10 pre-registers no secular drift as:
- `|mean OLS slope| ≤ 0.002 m/s` per horizontal position axis, and
- the 95 % paired-bootstrap CI of the mean slope must contain 0.

The 6-seed AI analog recorded in `docs/state.md` has an E-axis slope of 3.96e-4 m/s (well inside
0.002 m/s) but its CI excludes 0. If the formal 50-pair check behaves similarly, the learned
fully-aided gate would fail on statistical significance despite a practically negligible slope.
This is a Gate V risk; no threshold was changed by verification.

## Proposed pre-data amendment (if approved before the formal 50-pair run)

Replace the "CI contains 0" clause with an equivalence clause, keeping the magnitude threshold:

> No secular drift: (a) the aggregate mean OLS slope of the N and E position error over the
> scored window satisfies |mean slope| ≤ 0.002 m/s per axis; and (b) the 95 % paired-bootstrap CI
> of the mean slope lies entirely within ±0.002 m/s per axis. Per-run slopes are reported; a mean
> slope outside the practical bound or a CI extending beyond it fails the no-drift check.

Rationale: a small but statistically detectable systematic slope below the pre-registered
practical magnitude bound should not fail the learned fully-aided gate; the magnitude bound is
unchanged. The early analog evidence is dev/validation evidence, not a verification-seed result;
the critic audits the amendment and the final report records the original v0.5 criterion and any
approved change in the change log.

## If not approved

The current v0.5 criterion stands; the formal 50-pair result will be reported against it honestly.
No baseline/model/R/threshold tuning will be done in response.

## Required record if approved

- Dated change-log entry in the active protocol/amendment; v0.5 snapshot/hash history preserved.
- Orchestrator/critic approval recorded; all seeds/windows/endpoints and the D032/D038 baseline,
  D031 R and frozen checkpoint unchanged.
- The final report states both the original and amended no-drift operationalisation.
