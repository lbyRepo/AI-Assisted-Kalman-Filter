# S3 real-pilot quality-screened GNSS sensitivity — omitted (lead-approved D044)

Date: 2026-12-21. Owner: verification-engineer. Status: **lead-approved omission; not a silent
drop; to be recorded in the Gate V report and final-run/approval metadata.** Frozen v0.6 target
1c4f8064… unchanged.

## Decision (D044)

The D031/protocol §6 real-pilot sensitivity list for Gate V is:

- **S1** diagonal R (R_pv = 0, same per-axis variances) — implemented (conventional-only).
- **S2** position-only/velocity-inflated (conventional-only; primary full R with velocity variance
  block inflated 1e6×; R_pp/R_pv retained) — implemented (conventional-only; learned 9×6 interface
  unchanged and learned filter not run).
- **S3** raw vs quality-screened real GNSS — **omitted per lead-approved D044**.

Rationale (D044): raw GNSS remains the primary stream; S3 is optional and would introduce a new
causal, reference-free quality-screening rule and extra scope not required by D031. D031 requires
S1 and S2, both of which are implemented and scheduled for Gate V. This omission is explicit and
will be stated in the Gate V report, final_run_plan, approval metadata and run metadata
(`s3_quality_screened_gnss: "omitted_per_D044"` in real-pilot run_info/summary).

## Where recorded (non-frozen; target untouched)

- `verification/reports/final_run_plan.md` — S1/S2 scheduling and S3 omission note.
- `verification/protocol_approvals/README.md` and `V06_protocol_acceptance.template.json` —
  `s3_omission`/D044 reference and scheduled S1/S2.
- `verification/protocol_drafts/M3_real_pilot_sensitivities_worknote.md` — S1/S2 implementation
  and S3 omission working note.
- Real-pilot run_info/summary fields: `scheduled_d031_sensitivities`, `s3_quality_screened_gnss`,
  `s3_omission_rationale`.
- Gate V report (to be written after Gate C): explicit "S3 omitted per D044" in sensitivities and
  limitations.

No final runs; frozen v0.6 target unchanged.
