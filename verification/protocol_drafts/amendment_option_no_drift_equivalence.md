# Draft amendment option — no-drift criterion equivalence (working note; superseded by frozen v0.6 §4.12)

> **Working note only; sign-convention correction (critic MAJOR M-1, 2026-12-21).** The
> acceptance-target v0.6 draft `verification/protocol_drafts/V06_critic_review_1c4f8064.md`
> (SHA-256 `1c4f8064…`) is **frozen and unchanged** by this note. It contains **no positive-sign
> numeric slope claim**: §4.12 defines `e = true − estimate` and the only 6-seed-analog wording
> says the E-axis slope-CI condition fails for both checkpoints. This working note is retained as
> non-frozen history and is updated below with the frozen-convention signs and the critic's
> independent evidence. It must not be used as the authoritative wording; §4.12 is authoritative.

Status: **proposal only**, prepared 2026-12-21 for lead/critic decision. It does not change the
accepted protocol v0.5 or the frozen v0.6 target. No verification-seed or final DNN result was
used to prepare it.

## Issue

Protocol v0.5 §4.6/§10 pre-registers no secular drift as:
- `|mean OLS slope| ≤ 0.002 m/s` per horizontal position axis, and
- the 95 % paired-bootstrap CI of the mean slope must contain 0.

**Frozen sign convention and corrected 6-seed analog numbers.** The verification convention is
`e = true − estimate` (`verification/scripts/mc_metrics.py: pva_errors`, `aided_metrics`). The AI
6-seed analysis (`artifacts/logs/ai/analyze_pilot.py`; output in
`artifacts/logs/ai/pilot_comparison.*`) computed **estimate − truth**, so its reported positive
E-axis mean (+3.96e-4 m/s) has the opposite sign. The critic's independent 30-D run using the
frozen convention (`artifacts/critic/d039_analog_30d/fully_aided_sim_summary.json`,
`fully_aided_trials.csv`, `run_info_fully_aided.json`; log `artifacts/critic/d039_analog_30d.log`)
confirms for the learned filter:

| Axis (frozen `e = true − estimate`) | Mean [m/s] | Trial-level 95 % CI [m/s] | Cluster 95 % CI [m/s] |
|---|---:|---|---|
| N | **+8.72e-5** | [−1.96e-4, +3.57e-4] | [−2.04e-4, +3.68e-4] |
| E | **−3.966e-4** | [−7.70e-4, −7.13e-5] | [−7.73e-4, −6.85e-5] |

The E-axis magnitude, CI width, TOST and equivalence result are **unchanged by the sign flip**;
only the sign differs. Under the live v0.5 criterion the learned E-axis trial CI excludes 0, so
the learned fully-aided gate still fails on this 6-seed analog. The proposed equivalence rule
(both CIs within ±0.002 m/s) would pass. The conventional filter's E mean is −3.225e-4 m/s with
CI including 0 (original and equivalence pass). The 6-seed analog remains a diagnostic, not a
formal 50-pair gate result.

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
approved change in the change log. The acceptance target's §4.12 procedure (N/E axes, per-run OLS
over [60,300) s, trial-level seed 20261220 + trajectory-clustered seed 20261221 CIs, TOST
alpha=0.025 one-sided, magnitude limit retained, original v0.5 result always reported) is unchanged
and contains no numeric sign claim.

## If not approved

The current v0.5 criterion stands; the formal 50-pair result will be reported against it honestly.
The 6-seed analog remains diagnostic. No baseline/model/R/threshold tuning will be done in
response.

## Required record if approved

- Dated change-log entry in the active protocol/amendment; v0.5 snapshot/hash history preserved.
- Orchestrator/critic approval recorded; all seeds/windows/endpoints and the D032/D038 baseline,
  D031 R and frozen primary 30-D checkpoint unchanged.
- The final report states both the original and amended no-drift operationalisation, with the
  frozen sign convention and the critic's sign-convention evidence noted.

## Critic M-1 evidence paths (non-frozen)

- `artifacts/critic/d039_analog_30d/fully_aided_sim_summary.json`, `fully_aided_trials.csv`,
  `run_info_fully_aided.json`, and `artifacts/critic/d039_analog_30d.log`.
- `verification/reports/d039_sign_convention_note.md` (verification record of the sign-convention
  confirmation and target-hash invariance).
