# D038 evidence — verification NEES validation and conventional-baseline NEES diagnostic (dev seeds only)

Date: 2026-12-20. Owner: verification-engineer. **Diagnostic only: no learned filter, no
verification seeds (10 000–10 004 / 20 000–20 049), no real data, no tuning, no threshold
change.** Frozen D032 conventional baseline `configs/nav_conventional.yaml` SHA-256
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`.

## Verification NEES method validation

120 s fully-aided simulation, seed 9601 / geometry 9601, NEES sampled at 0.5 s over 30–110 s:

| Quantity | Verification method | Nav-engineer evidence (`artifacts/logs/nav_nees_nis_evidence.json`) |
|---|---:|---:|
| 15-D NEES mean | 15.67 | 15.50 |
| 15-D NEES median | 11.72 | 11.68 |
| NIS mean | 5.688 | 5.688 |
| 9-D PVA marginal NEES mean | 7.48 | — |

The verification 15-D NEES and 9-D PVA marginal extraction reproduce the Gate N evidence; an
extraction bug is not the explanation for the conventional baseline's longer-window NEES.

## 300 s fully-aided diagnostic (frozen D032 baseline)

Dev-seed-only control; scoring 60–300 s; expected 15-D NEES 15, 9-D PVA NEES 9, NIS 6:

| Geometry / trial | 15-D NEES mean | 9-D PVA NEES mean | NIS mean | NIS in 4.5–7.5? |
|---|---:|---:|---:|---|
| 9601 / 9601 | 41.40 | 17.23 | 6.34 | yes |
| 9004 / 9304 | 62.21 | 28.60 | 7.26 | yes |
| 9005 / 9305 | 31.44 | 14.02 | 6.51 | yes |

Even at 120 s, seeds 9004/9304 and 9005/9305 give 15-D NEES (60 s+) 38.06 / 30.31. The
inconsistency is seed-dependent and grows with window length while NIS stays in band. Likely
cause: unmodelled on/off step + GM bias versus the bias random-walk covariance over longer
windows (D032 was selected on NIS/outage 2D RMS). Nav-engineer is confirming whether any
implementation defect contributes.

## D038 outcome and handling

The D038 pre-registered baseline consistency regrid on dev seeds (<10 000) was authorized, ran
and **failed at the tuning stage** (2026-12-21T00:19:50Z): no candidate met both the NEES15 mean
11.25–18.75 and tail ≤0.005 bands; per pre-registration tuning stopped before validation. **D032
remains the final frozen baseline** (`configs/nav_conventional.yaml` SHA-256
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; configs unchanged). The full
D038 record and evidence hashes are in `verification/protocol_history/d038_failure_evidence.md`;
the tuning evidence is `artifacts/logs/nav_d038_tuning.json` SHA-256
`3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334`. The original pre-registered
NEES failure/thresholds are preserved; the v0.6 draft (authorized for critic review, not accepted)
contains the D038 fallback diagnostic-gate amendment (§4.6/§4.9/§4.13; not in force); D039 is
separate/inactive. No verification seed, real data, DNN result, R/Q/P0 or threshold was
used/changed here.

## Artifacts and commands

- Script: `verification/scripts/dev_seed_consistency_control.py`
- `artifacts/verification/diagnostics/dev_seed_consistency_control.json` —
  SHA-256 `c1817c72175a215a1c198c4c002893514b2555b3d99a1cc2fa693f5a7400aef3`
- `artifacts/verification/diagnostics/nees_window_seed_control.json` —
  SHA-256 `aacb95c5a0b6b7359c0ed7c97375e2ad34c4e6f15555b80f79f6ada69826a544`
- Reproduction: frozen config + `simulate` with outages removed, 120 s / 300 s, seeds above;
  `run_conventional(..., store_covariance=True)`; NEES via `mc_metrics.nees_from_result`
  (15-D) and `mc_metrics.nees_9d_from_pva` (9-D); NIS from the driver.
