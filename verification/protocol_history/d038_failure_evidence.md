# D038 failure evidence and preserved D032 NEES failure (D038 fallback)

Date: 2026-12-21. Owner: verification-engineer for this record; D038 pre-registration, tuning and
component ablation are nav-engineer/orchestrator evidence. **No final 50-pair/DNN runs; no
verification-seed, real-pilot or DNN data used; no retuning by verification.** D032 remains the
final frozen baseline.

## D032 baseline (final)

- `configs/nav_conventional.yaml` SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb` (unchanged; D038 did not
  supersede it).
- D032 original regrid evidence: `artifacts/logs/nav_baseline_regrid_{prereg,tuning,validation,frozen}.json`
  (tuning SHA-256 `8b5b6e3dd5347b21ee56b5670196df35edb4d3ecdf38a2a94a2ca52e94e89365`).
- Pre-registered stronger-gate evidence is preserved: the original v0.5 fully-aided protocol
  requires conventional NIS/NEES consistency (§4.6/§4.9 of v0.5; also recorded in v0.6 §4.9 and
  §4.11). D032 fails it; D038 failed to find a consistent baseline without materially degrading
  outage fairness.

## Original NEES evidence (verification, dev seeds/real smoke only)

- Method validation: 120 s fully-aided seed 9601/9601, D032: 15-D NEES over 30–110 s at 0.5 s
  sampling mean **15.67**, median **11.72**, NIS mean **5.688**, matching nav-engineer's
  `artifacts/logs/nav_nees_nis_evidence.json` (SHA-256
  `91a576d34be28c04e2b1d55a3b17312df39ea8d9b0b8aec7bf6f62c3fe212bc8`: 15.50 / 11.68 / 5.688);
  9-D PVA marginal NEES 7.48.
- Dev-seed 300 s fully-aided (60–300 s), D032: 15-D NEES means **41.40 / 62.21 / 31.44** for
  9601/9601, 9004/9304, 9005/9305 (expected 15); 9-D PVA NEES **17.23 / 28.60 / 14.02**
  (expected 9); NIS means **6.34 / 7.26 / 6.51** inside the original 4.5–7.5 band. Artifacts:
  `artifacts/verification/diagnostics/dev_seed_consistency_control.json` (SHA-256
  `c1817c72175a215a1c198c4c002893514b2555b3d99a1cc2fa693f5a7400aef3`),
  `nees_window_seed_control.json` (SHA-256
  `aacb95c5a0b6b7359c0ed7c97375e2ad34c4e6f15555b80f79f6ada69826a544`).
- Real-pilot zero-policy smoke (street00; D036; not a Gate V result; no AI checkpoint): tracking
  pass (2D 0.119 m, 3D 0.203 m, velocity 0.043 m/s, attitude 0.0325 rad), original consistency
  fail: NIS mean **2.94** (band 4.5–7.5), 9-D PVA NEES mean **112.8** (band 6.75–11.25), 86.1 %
  above the χ²₉ 99.9 % bound. Preserved at
  `verification/protocol_history/real_pilot_smoke_evidence_D036.md`.

## D038 pre-registered consistency regrid (dev seeds only; failed at tuning)

- Pre-registration: `artifacts/logs/nav_d038_prereg.json` SHA-256
  `0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9`; candidate-grid SHA-256
  `c288bb626889e6d7c1836158e380f3956d26ab7d422fd1a75d749a991847a222`. 12 Q/R/P0 candidates,
  15-state architecture unchanged; tuning dev seeds 9001/9002 + 9301/9302; validation seeds
  9004–9008 + 9304–9308 (not reached); 300 s fully-aided 60–300 s scoring; pooled NIS/NEES bands
  (NIS 4.5–7.5 and χ²₆ tail ≤0.5 %; 15-D NEES 11.25–18.75 and χ²₁₅ tail ≤0.5 %); outage-fairness
  tolerance (mean ≤1.10× incumbent, per-seed outage 2D ≤1.50× incumbent); 2 % incumbent
  protection; tie-breaks; fallback to option (2).
- **Failure (2026-12-21T00:19:50Z):** no candidate met both NEES15 mean 11.25–18.75 and tail
  ≤0.005; per pre-registration tuning stopped **before validation**; configs unchanged; D032
  remains final. Evidence: `artifacts/logs/nav_d038_tuning.json` SHA-256
  `3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334`.
- Representative pooled 60–300 s values (NEES15 mean / tail):
  incumbent D032 **41.574 / 0.3920** (NIS 6.417); q_bias_a15_g3 **11.259 / 0.0079**;
  q_bias_a10_g3 **12.592 / 0.0171**; q_bias_a10_g3_pva2 **12.368 / 0.0165**; q_bias_a6_g3
  **14.896 / 0.0389**; q_bias_x10_both **10.587 / 0.0133**; q_bias_x30_both **7.719 / 0.0000**;
  q_bias_x3_both **19.593 / 0.0961**; p0_x4 **42.969 / 0.4047**; r_cov2 NEES15 37.143 / NIS 3.395
  (NIS out); q_bias_a10_g3_r2 NIS 3.017. NIS tails passed; the 15-D NEES mean/tail is the blocker.
  Conservative Q also degrades outage (q_bias_x10_both tuning outage mean 21.53 m vs incumbent
  14.69 m), so consistency and outage fairness could not both be met.
- Component ablation (seed 9601, 300 s): full 41.397; step-only 41.105; no-step 7.151;
  model-matched white 16.543 / 9-D 7.192 / NIS 5.701; **no implementation/extraction defect
  found**. Evidence: `artifacts/logs/nav_nees_diagnostic_frozen.json` SHA-256
  `e9e5c128a66f17df3dc5e329832ffb15521228ee380fa4a129ff79e44253080e`;
  `nav_nees_diagnostic_ablation.json` SHA-256
  `f74535c97ae9fa249c3149f166b8d9aabc25fd3d34be6ced85051967ff0f77cf`;
  `nav_nees_diagnostic_white_matched.json` SHA-256
  `187fb8f734235b33c931e8dec093876213974bce279d128331f9a44a4bae8d75`.
- Early diagnostic flag (D038 pre-registration): no simple scaling tested on the non-selection dev
  seed 9601 met both the NEES mean lower bound and ≤0.5 % tail (q_bias×3: 19.16/9.6 %; a10g3:
  11.87/1.9 %; a10g3+pva2: 9.98/1.25 %; ×30: 7.22/0 %).
- **D038 closed (2026-12-21T00:22Z):** final result record
  `artifacts/logs/nav_d038_result.json` SHA-256
  `2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab`; no validation JSON
  exists; D038 changed no code/config (nav tests 71 passed); D032 remains unchanged. Tuning
  outage degradation (mean): incumbent 14.693 m; q_bias_a15_g3 16.447 m (1.119×);
  q_bias_a10_g3 15.895 m (1.082×); q_bias_x10_both 21.529 m (1.465×); q_bias_x30_both 27.559 m
  (1.876×). The 15-D NEES tail ≤0.5 % was the binding constraint; no candidate passed.
- No verification seeds (10 000–10 004 / 20 000–20 049), real-pilot data or DNN results were used;
  no validation run was made; D032 config hash unchanged.

## Fallback (lead-confirmed 2026-12-21) and v0.6 authority

- D032 remains the final baseline. Original NEES failure/thresholds and D038 evidence are preserved
  prominently.
- Protocol v0.6 is authorized **for critic review only** (not accepted/in force); live protocol
  remains v0.5 (SHA-256 `66a56262…`). Its D038 fallback diagnostic-gate amendment (§4.6/§4.9/§4.13)
  would make tracking/no-divergence/no-drift the fully-aided admissibility for both filters and
  conventional-MBKF NIS/NEES mandatory conventional-only diagnostics across seeds/window lengths,
  with no baseline covariance-consistency claim and no learned-filter covariance claim.
- D039 (§4.12) is separate/inactive; v0.6 acceptance does not activate it.
- No final 50-pair/DNN runs before critic review/Gate C and v0.6 acceptance; the runner's v0.6
  approval guard defaults to v0.5 and rejects unapproved v0.6 use. D032 is final.
