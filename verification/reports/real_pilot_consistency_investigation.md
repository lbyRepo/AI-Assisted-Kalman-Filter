# Real-pilot conventional-MBKF consistency failure — investigation record (D036/D037/D038)

Date: 2026-12-20 (Asia/Singapore). Owner: verification-engineer. Status: diagnostic record; **no
R/Q/model or threshold tuning**; no final DNN or real-pilot outage run. The labelled zero-policy
smoke is not a Gate V result.

## 1. Labelled zero-policy smoke (D036)

Command (dev/no checkpoint; zero dummy learned policy):

```bash
PYTHONPATH=src python3 verification/scripts/run_real_pilot.py \
  --mode fully_aided --policy zero --sequences street00 \
  --outdir artifacts/verification/real_pilot_smoke_zero
```

This used **no AI checkpoint** and a zero learned gain/correction policy only to exercise the
runner; the zero-policy learned filter diverged and its numbers are **not** a learned-filter
result. The conventional MBKF is independent of that policy. The sequence `street00` was chosen
solely to exercise the runner; sequence qualification (metadata rule), windows, thresholds, R and
the D032 baseline had all been pre-registered in protocol v0.4/v0.5 before this smoke. The smoke
was not used to select sequences, thresholds, R, windows, seeds or models.

Conventional MBKF result on the 300 s street00 pilot window (60–300 s scored; constant full 6×6
p95 R with within-epoch p–v covariance; calibrated lever arm; frozen D032 Q/P0):

- **Tracking/no-divergence/no-drift: pass.** 2D position RMS 0.119 m, 3D 0.203 m, 3D velocity RMS
  0.043 m/s, geodesic attitude RMS 0.0325 rad. These are within the pre-registered real-pilot
  tracking thresholds.
- **Pre-registered covariance consistency: fail.** NIS mean 2.9449 (pre-registered band 4.5–7.5;
  95 % exceedance 0.025, 99.9 % exceedance 0.00417); 9-D PVA marginal NEES mean 112.815, median
  76.247, 86.1 % above the χ²₉ 99.9 % bound, only 7.2 % within the 95 % interval (pre-registered
  band 6.75–11.25). A tracking pass is **not** a consistent-filter pass; real data cannot support
  a covariance-validation claim.

These numbers and failed checks are preserved in `verification/protocol_history/` and the smoke
artifacts. No retuning was done.

## 2. Verification extraction validation

A 120 s fully-aided simulation with the frozen D032 baseline, seed 9601/geometry 9601, reproduces
`artifacts/logs/nav_nees_nis_evidence.json`:

| Quantity | Verification method | Nav-engineer evidence |
|---|---:|---:|
| 15-D NEES mean (30–110 s, 0.5 s samples) | 15.67 | 15.50 |
| 15-D NEES median | 11.72 | 11.68 |
| NIS mean | 5.688 | 5.688 |
| 9-D PVA marginal NEES mean (30–110 s) | 7.48 | — |

The verification NEES/9-D extraction therefore matches the Gate N evidence; the real-pilot
consistency failure is not explained by a 9-D extraction bug alone.

## 3. Conventional-baseline NEES over longer windows (D038 context)

Dev-seed-only control (validation seeds <10,000; no verification seeds; no learned filter; frozen
D032 config; fully aided; scoring 60–300 s for 300 s runs):

| Geometry / trial | Duration | 15-D NEES mean | 9-D PVA NEES mean | NIS mean |
|---|---:|---:|---:|---:|
| 9601 / 9601 | 120 s (30–110 s) | 15.67 | 7.48 | 5.688 |
| 9601 / 9601 | 300 s | 41.40 | 17.23 | 6.34 |
| 9004 / 9304 | 300 s | 62.21 | 28.60 | 7.26 |
| 9005 / 9305 | 300 s | 31.44 | 14.02 | 6.51 |

Even at 120 s, seeds 9004/9304 and 9005/9305 give 15-D NEES (60 s+) 38.06 / 30.31. NIS stays in
the pre-registered 4.5–7.5 band; NEES is seed-dependent and grows with the window length. The
likely cause is unmodelled on/off step + GM bias versus the bias random-walk covariance over
longer windows (D032 was selected on NIS/outage 2D RMS). The extraction is validated above, so
this is a conventional-baseline model-consistency limitation, not a verification-math defect
identified here. Nav-engineer is confirming whether any implementation defect contributes.

**D038 outcome (lead-confirmed 2026-12-21):** the pre-registered baseline consistency regrid on
dev seeds (<10,000) **failed at the tuning stage** (no candidate met the NIS+NEES bands; no
validation run); **D032 remains the final frozen baseline** and the original D032/NEES evidence
and failure are preserved. The v0.6 draft (authorized for critic review, not accepted/in force;
live protocol remains v0.5) proposes the D038 fallback diagnostic-gate amendment: admissibility
by tracking/no-divergence/no-drift for both filters, NIS/NEES as mandatory conventional-only
diagnostics, no baseline covariance-consistency claim. D039 is separate/inactive. No R, Q, P0,
threshold, window or seed was changed by verification. No verification seed, real pilot or DNN
result was used in this diagnostic; D038 used dev seeds only.

## 4. Probable causes of the real-pilot conventional consistency failure (no tuning)

1. **Correlated OEM7 reference.** The test GNSS `.pos` and the GNSS/INS reference truth come from
   the same OEM7 receiver; the truth is not independent of the measurement errors. Innovation
   statistics and truth-referenced state errors can disagree in ways that would not occur with
   independent truth.
2. **Conservative constant R.** The p95 reported-std R makes the filter under-confident in
   measurement space; the observed NIS mean 2.94 is below 6. This is expected by construction and
   is not a filter inconsistency in the usual sense.
3. **Within-epoch and cross-time correlation of backward differencing.** R contains the
   within-epoch p–v covariance but a static R cannot represent `v_k` sharing `p_{k−1}` with the
   previous epoch or consecutive differenced-velocity correlation. The backward difference is an
   interval-average velocity applied at the current epoch (timing error of order 0.5·a·Δt), so
   velocity innovations are correlated and biased under acceleration.
4. **Lever arm / time alignment.** The official lever arm was validated (calibrated vs zero vs
   negated Down residuals), but residual timestamp mapping (nearest 50 Hz epoch; sub-10 ms
   offsets), 200→50 Hz decimation and GNSS/IMU timing can produce small systematic errors.
5. **Initialization/transient handling.** Data-only `align_gnss_aided` at the first moving GNSS
   epoch uses the GNSS velocity heading; the yaw error at the start of scoring (~0.064 rad) decays
   to ~0.006 rad, while the filter's yaw covariance shrinks faster than the actual convergence.
   The early window (92–120 s) has much larger NEES than later windows, but later windows remain
   elevated, so the transient is not the whole explanation.
6. **9-D PVA covariance extraction.** The real-pilot NEES uses the top-left 9×9 marginal block of
   the 15-state covariance (true biases unavailable). The extraction reproduces the 120 s Gate N
   evidence, but the high full-inverse NEES on real data is driven by off-diagonal covariance
   correlations rather than the diagonal (diagonal-only normalized score ≈31.6 vs full-inverse
   112.8 on the smoke). This indicates overconfidence in correlated PVA modes, not an extraction
   arithmetic bug.
7. **Other real-data effects.** GNSS quality/silent-degradation episodes, outliers, 50 Hz
   decimation, IMU noise/bias mismatch versus the simulator, and reference/truth smoothing.

The learned filter has no covariance output in the paper's formulation (D026); no covariance/NIS/
NEES consistency claim is made for it. The simulation remains the primary independent evidence.
No suspected implementation defect has been identified in the verification path; any such finding
from nav-engineer/critic should be routed to the owner, not patched by verification.

## 5. Artifacts / commands

- Smoke summary: `artifacts/verification/real_pilot_smoke_zero/real_fully_aided_summary.json`
  (SHA-256 `3d6711ea22fb274e25fba71f87fe1df217d27464fcec89cef0375fb9ff87f59f`); metrics CSV
  `ff0c291ae6430fa1aedb56d0aaca83bd16dfacf02ea8bbb3d2519f9819713ab0`.
- Dev-seed consistency control: `artifacts/verification/diagnostics/dev_seed_consistency_control.json`
  (`c1817c72…`), `nees_window_seed_control.json` (`aacb95c5…`); script
  `verification/scripts/dev_seed_consistency_control.py`.
- Protocol history: `verification/protocol_history/` (accepted v0.4/v0.5 snapshots and hashes;
  v0.6 draft for critic review, not accepted; D038 failed, D032 final; evidence records).
