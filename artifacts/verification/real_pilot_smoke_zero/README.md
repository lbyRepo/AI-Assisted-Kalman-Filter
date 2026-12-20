# NOT A GATE V RESULT — zero-policy real-pilot runner smoke

This directory contains a **labelled runner smoke test only**, not a verification result.

- Run: `PYTHONPATH=src python3 verification/scripts/run_real_pilot.py --mode fully_aided
  --policy zero --sequences street00 --outdir artifacts/verification/real_pilot_smoke_zero`
- Date: 2026-12-20. **No AI checkpoint was used.** The learned-filter path used a zero dummy
  gain/correction policy (it diverged; its numbers are not a learned-filter result).
- The conventional MBKF result is context only: tracking thresholds passed (2D 0.119 m, 3D
  0.203 m, velocity 0.043 m/s, attitude 0.0325 rad) while the pre-registered consistency check
  failed (NIS mean 2.94; 9-D PVA NEES mean 112.8). See
  `verification/protocol_history/real_pilot_smoke_evidence_D036.md` and
  `verification/reports/real_pilot_consistency_investigation.md`.
- Sequence qualification, windows, thresholds, D031 R and the frozen D032 baseline were
  pre-registered before this smoke. The smoke did not select or change any of them. No retuning
  was done. D037: no gate-qualified real-pilot outage analysis under the current protocol.
  D038 baseline-consistency regrid failed at tuning; D032 remains the final baseline; the v0.6
  draft diagnostic-gate amendment is for critic review only and is not in force.
