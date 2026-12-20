# D036 evidence — labelled zero-policy real-pilot smoke (not a Gate V result)

Date: 2026-12-20. Owner: verification-engineer. **This is not a Gate V result. No AI checkpoint
was used; the learned-filter path used a zero dummy policy and diverged; only the conventional
MBKF results are context.** The smoke was run after protocol v0.4/v0.5 pre-registration and was
not used to select sequences, windows, thresholds, R, seeds or models.

## Command

```bash
PYTHONPATH=src python3 verification/scripts/run_real_pilot.py \
  --mode fully_aided --policy zero --sequences street00 \
  --outdir artifacts/verification/real_pilot_smoke_zero
```

Run info records `policy_mode: zero_dummy_smoke`, no checkpoint. The sequence qualification
(five metadata-qualified sequences; `building00` stress-only), windows (300 s from the first
moving GNSS epoch, 60 s burn-in), thresholds, D031 R and frozen D032 baseline were pre-registered
before this smoke.

## Conventional MBKF (street00, fully aided, 60–300 s scored)

- Tracking/no-divergence/no-drift: **pass** — 2D position RMS 0.119 m, 3D 0.203 m, 3D velocity
  RMS 0.043 m/s, geodesic attitude RMS 0.0325 rad.
- Pre-registered covariance consistency: **fail** — NIS mean 2.9449 (band 4.5–7.5; 95 %
  exceedance 0.025, 99.9 % exceedance 0.00417); 9-D PVA marginal NEES mean 112.815, median
  76.247, 86.1 % above the χ²₉ 99.9 % bound, 7.2 % within the 95 % interval (band 6.75–11.25).
- A tracking pass is not a consistent-filter pass; real data cannot support a
  covariance-validation claim.

## Labels and decisions

The zero-policy learned filter result (divergent) is **not** a learned-filter result and is not
interpreted. The conventional consistency failure is preserved as a documented limitation
(D036); no retuning of R/Q/P0/thresholds was done. D037 records the gate-qualified status (A: no
gate-qualified real-pilot outage under the current protocol) and the pre-declared exploratory
option (B, after Gate C + critic approval). D038 authorizes a narrow pre-registered baseline
consistency regrid on dev seeds; the diagnostic-only NEES amendment is HELD. The simulation
50-pair experiment remains the primary claim.

## Artifacts and hashes

- `artifacts/verification/real_pilot_smoke_zero/real_fully_aided_summary.json` —
  SHA-256 `3d6711ea22fb274e25fba71f87fe1df217d27464fcec89cef0375fb9ff87f59f`
- `artifacts/verification/real_pilot_smoke_zero/real_fully_aided_metrics.csv` —
  SHA-256 `ff0c291ae6430fa1aedb56d0aaca83bd16dfacf02ea8bbb3d2519f9819713ab0`
- Investigation: `verification/reports/real_pilot_consistency_investigation.md`
