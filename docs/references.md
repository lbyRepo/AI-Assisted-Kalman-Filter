# External references used by this testbed

This file records external methodological references (not the paper under reproduction). The
paper is Li et al. (2026), DOI 10.33012/navi.787, local `shuoli_2026.pdf`.

## SensorFusionDemo Lesson 4 — Monte Carlo validation plot language

- **Title:** *Sensor Fusion with Extended Kalman Filters — a practical course*, Lesson 4
  "Monte Carlo Validation (the Grey / Red / Blue Plots)".
- **Web:** https://lbyrepo.github.io/SensorFusionDemo/#lesson-4
- **Source:** https://github.com/lbyrepo/SensorFusionDemo/blob/main/docs/04-monte-carlo-validation.md
- **License:** MIT (per the lead/user instruction; confirm the repository LICENSE before
  redistribution).
- **Accessed:** 2026-12-20.
- **Used for:** the verification-engineer-owned 50-run Monte Carlo plotting contract:
  - light grey = every individual Monte Carlo run's error trace;
  - red = filter-claimed 1σ from `sqrt(diag(P))`, averaged over runs;
  - blue = empirical 1σ = standard deviation of the error across the 50 runs;
  - red ≈ blue indicates consistency; blue ≫ red indicates overconfidence;
  - the same sensor/bias/noise realisation is fed to all filters within a run;
  - constant biases and sensor noise are redrawn for each run;
  - NEES = errorᵀ P⁻¹ error with chi-square consistency checks.

**Adaptation for this testbed (D026/D027):** the learned DLKF has no covariance output in the
paper's formulation (learned gain and 6-D IMU errors only). It is therefore plotted grey + blue
only, explicitly labelled as lacking a covariance, with no claimed-1σ, NEES, or consistency
claim. The conventional 15-state MBKF gets the red claimed-1σ trace, NIS, and (where the full
error-state covariance is available) NEES chi-square checks. If the MBKF's claimed bound is
overlaid on a learned-filter plot, it is labelled as the baseline's claim, not the DLKF's.

This reference is methodological only. Its citation here does not imply an endorsement of our
results or that its original data/model are comparable to the GNSS/INS system in the paper.
