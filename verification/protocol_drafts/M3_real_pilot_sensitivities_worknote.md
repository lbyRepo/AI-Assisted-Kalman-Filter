# M-3 / D031 real-pilot sensitivities — implementation and S3-omission working note

Date: 2026-12-21. Owner: verification-engineer. Status: implementation complete in non-frozen
runner/docs; **actual sensitivity results belong to Gate V**, no final runs. Frozen v0.6 target
1c4f8064… unchanged.

## Flags and labels (`run_real_pilot.py`)

- `--sensitivity none|s1_diag_r|s2_pos_only` (default `none`).
- S1/S2 are **conventional-only** and **fully-aided only**; `--mode outage` with a sensitivity is
  refused. The learned filter is **not run** (`learned_enabled()` false; `policy_mode:
  conventional_sensitivity_only`; `learned_filter_run: false`) and the learned 9×6 interface is
  unchanged.
- Sensitivity outputs are separate files so they cannot overwrite the primary:
  `real_fully_aided_sensitivity_<label>_summary.json`, `..._metrics.csv`,
  `run_info_real_fully_aided_sensitivity_<label>.json`, `figdata/fully_aided_sensitivity_<label>/`.
  Scheduled with separate outdirs:
  `artifacts/verification/real_pilot_s1_diag_r`, `artifacts/verification/real_pilot_s2_pos_only`.
- Sensitivity dry-runs record the R construction/min eigenvalue and metadata; S3 omission fields
  are recorded in every real-pilot run_info/summary.

## R constructions (exact)

- **S1 diagonal R:** `R_metadata_diagonal` from `i2nav_prep.metadata_R(..., include_cross=False)`:
  R_pp = diag(σ²), R_pv = 0, R_vv = 2 diag(σ²)/dt²; same per-axis variances as primary.
- **S2 position-only/velocity-inflated:** primary full 6×6 R (D031) with the velocity variance
  block R_vv multiplied by `S2_VELOCITY_VARIANCE_INFLATION = 1e6`; R_pp and R_pv retained at
  nominal; symmetrised and PD-checked (min eigenvalue > 0); velocity measurement effectively
  ignored (position-only). Documented in run_info/summary R construction and metadata.
- Same GNSS stream, windows, data-only initialization, lever arm and D032 baseline; the only
  change is the conventional R. R does not enter `align_gnss_aided`; learned 9×6 unchanged/not run.

## S3 omission (lead-approved D044)

S3 quality-screened real GNSS is omitted: raw GNSS remains primary; S3 optional and would add a
new causal, reference-free quality-screening rule/scope. Explicitly recorded in
`verification/reports/s3_quality_screen_omission.md`, `final_run_plan.md`, approval metadata
(`s3_omission`, `d031_sensitivities`) and Gate V report; not silently dropped.

## Tests

`verification/tests/test_real_pilot_sensitivities.py`: S1/S2 R construction (R_pv=0; R_pp/R_pv
retained and R_vv inflated 1e6×; PD), separate output names/labels, learned enabled only for
`none`, S3/D044 constants, outage+sensitivity refusal, and dry-runs on street00 confirming
conventional-only metadata, sensitive output filenames, R construction and no learned run.
`test_runner_guards.py` covers M-2 hardening; `test_covariance_pd.py` covers m-5; `test_plot_mc.py`
covers m-6.

No final 50-pair/real-pilot outage runs; target unchanged.
