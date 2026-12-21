# Independent check — why the MBKF model-claimed 1σ (blue, 31.55 m) and empirical 1σ (red, 56.16 m) diverge in Figure 2

**Task:** task-9 (shared post-release investigation; nav-engineer owns the root-cause analysis;
verification-engineer is co-investigator and **independent checker**).
**Author of this note/evidence:** `verification-engineer`. **Date:** 2026-12-21
(Asia/Singapore). **Scope:** frozen Gate V 50-pair primary outage evidence only; no filter rerun,
no new/other verification seeds, no tuning, no changes to frozen Gate V artifacts, the released
final report, README, or AGENTS.md.

**Evidence produced by verification-engineer:**
- Script: `verification/scripts/check_mbkf_consistency.py`
- Evidence: `artifacts/verification/consistency_investigation/blue_red_consistency_check.json`,
  `blue_red_curve_decomposition.csv` (3,001-point 10 Hz curve table),
  `blue_red_consistency_diagnostic.png` (independent diagnostic, not a Gate V figure).
- This note: `verification/reports/blue_red_consistency_check.md`.
- nav-engineer's separate root-cause evidence lives under
  `artifacts/logs/nav_consistency_investigation/` and `docs/nav_consistency_investigation.md`
  (not written by verification-engineer).

## 1. Bottom line

1. **No plotting bug and no definitional mistake in Figure 2.** The blue/red definitions match
   the post-release specification, captions, and code; the curves reproduce independently from
   frozen data. Time grid (3,001 samples, 0–300 s at 10 Hz), outage window `[120,180)` s (601
   samples; t=180 excluded), 50 unique seeds `20000–20049`, 10 per geometry, both filters on the
   same seeds, `ddof=1`, `mean` over runs of `sqrt(P_NN+P_EE)`, blue only on the MBKF panel, and
   the shared y-axis (`0–190.1498 m`) all check out.
2. **Blue really is the conventional MBKF's model-claimed 1σ** from its covariance diagonal:
   `claimed_sigma_fig` (10 Hz) = `sqrt(diag(P_hist)[:9])` sampled at the figdata grid, with
   columns 0/1 = `sqrt(P_NN)`, `sqrt(P_EE)`. No full 15×15 `P` is stored in any frozen output;
   full `P` is used internally only for scalar NEES and covariance diagnostics. The learned
   DLKF has no `claimed_sigma_fig` and no blue curve.
3. **The divergence is real covariance inconsistency, dominated by the 60 s outage.** At the
   outage peak `t=179.9 s`: blue **31.5539 m**, red **56.1616 m**, ratio **1.7799**
   (red²/blue² = **3.1679**). Of that variance gap, **≈99.97%** comes from the MBKF covariance
   under-estimating the 2D position error variance (`ρ_red = red² / mean_i(P_NN+P_EE) = 3.1657`,
   i.e. actual sample variance ≈3.17× mean model P, σ ≈1.779×); the mean-of-sqrt vs sqrt-of-mean
   Jensen/aggregation factor contributes only **≈0.03%** of the variance gap (1.000688 in
   variance). **ddof=1 is the unbiased sample-variance convention, not an upward bias:** under a
   consistent zero-mean filter E[red²] = mean_i(P_NN+P_EE) = 31.5647², so a consistent filter
   would give red ≈ **31.5–31.6 m** (finite-sample sqrt concavity lowers E[red] slightly, ~0.25%)
   instead of 56.16 m; ddof=0 would give 55.60 m and is still ≈1.76× blue. (An earlier draft
   multiplied by 50/49 and quoted 31.89 m / 99.0–1.0%; that treated ddof=1 as inflation and is
   corrected here, per nav-engineer's precision point and a 50-run iid Gaussian MC check.)
4. **The gap is outage-specific and directly related to, but not identical with, the known NEES
   failure.** In GNSS-aided windows the 2D position covariance is consistent (red/blue mean 0.988
   before outage, 1.001 post-outage; `ρ_red` 0.980 / 1.008; `ρ_about` 0.980 / 1.004), whereas
   during the outage the red/blue ratio rises to mean 1.585 and peak 1.780 (`ρ_red` mean 2.562,
   peak 3.166). The known NEES failure is
   broader: fully-aided 15-D NEES is **43.67** (2.91×15) even though its 2D position block is
   consistent (~1.00/dof), because velocity, attitude and bias-related states are inconsistent;
   in the outage window NEES **65.16** (4.34×15) includes position (≈2.54/dof), velocity
   (≈4.60/dof), attitude (≈2.96/dof) and an indicative bias residual (≈5.18/dof). NIS mean is in
   band (6.55 aided full; 6.61 outage full), consistent with aided position/measurement
   consistency, but NIS tail fails in the outage full window (0.00567 > 0.005) and post window
   (0.00617); fully-aided NIS tail passes (0.0033). NIS mean in band therefore does **not**
   validate the state covariance or outage error growth.
5. **Would a properly tuned/consistent filter show blue ≈ red?** Yes, modulo small
   definitional/aggregation effects: for unbiased errors with correct `P`, `E[e e^T] ≈ P`, so
   `sqrt(Var_N+Var_E) ≈ mean sqrt(P_NN+P_EE)` (differences from ddof=1, Jensen/mean-of-sqrt,
   mean-error offset, and geometry/run heterogeneity are ~1–2% here). D032's position
   covariance is consistent in aided windows but too optimistic during GNSS denial; this is
   consistent with D038 having failed to find a consistent + outage-fair replacement, and no
   retune/fix was performed here. The detailed D032 Q/R/P0/bias mechanism is nav-engineer's
   root-cause task; this note establishes the plotting/definitional verdict, the magnitude of
   each contribution, and the link to NIS/NEES.

## 2. Definitions audited and independent reproduction

Frozen source: `artifacts/verification/mc/figdata/outage/trial{00..49}_{20000..20049}_{conventional,learned}.npz`.
- **Grey:** per-run `h_i(t) = sqrt(dp_N,i(t)^2 + dp_E,i(t)^2)`, where `dp_fig = true − estimate`
  (frozen error convention); 50 grey lines per panel.
- **Red (empirical 2-D 1σ):**
  `σ_emp(t) = sqrt( Var_i(dp_N,i(t)) + Var_i(dp_E,i(t)) )`, sample variance across the 50 runs
  (`ddof=1`) at each time.
- **Blue (MBKF model-claimed 2-D 1σ, MBKF panel only):**
  `σ_model(t) = mean_i sqrt( P_NN,i(t) + P_EE,i(t) )`, where
  `P_NN,i = claimed_sigma_fig[i,:,0]^2`, `P_EE,i = claimed_sigma_fig[i,:,1]^2`.
- **DLKF panel:** grey runs + red empirical 1σ only; no covariance P, no blue line, explicit
  annotation.

Independent reproduction (50 runs, all frozen):
- Red max = **56.161633 m** at t=179.9 s (MBKF); learned red max = **97.234018 m**.
- Blue max = **31.553877 m** at t=179.9 s; model RMS `sqrt(mean_i(P_NN+P_EE))` max =
  **31.564724 m**; per-run error maxima = **122.232 m** (MBKF) / **182.836 m** (DLKF); shared
  y-limit `[0, 190.1498] m`.
- All of these match `artifacts/verification/post_release_comparison/provenance.json` and the
  frozen Figure 2 values (`empirical_2d_1sigma_max` 56.1616/97.2340; model max 31.5539;
  per-run maxima 122.232/182.836; ylim 190.1498).

**Checks (all pass):** 3,001-point uniform 10 Hz grid 0–300 s; outage mask `(t>=120)&(t<180)`
with 601 samples; t=180 excluded and error drops at t=180 (MBKF 34.80 m at 179.9 s → 0.446 m at
180.0 s); 50 unique seeds, both filters; 10 runs per geometry `10000–10004`; blue only MBKF;
learned has no covariance; shared y-axis set on both panels; captions state both formulas and
the DLKF no-covariance rule. **Plotting-bug verdict: none found.**

## 3. Peak decomposition (t = 179.9 s, 50 frozen runs)

| Quantity | Value |
|---|---|
| Blue = mean_i sqrt(P_NN,i + P_EE,i) | **31.5539 m** |
| Model RMS = sqrt(mean_i(P_NN,i + P_EE,i)) | 31.5647 m |
| Red = sqrt(sample Var_N + sample Var_E), ddof=1 | **56.1616 m** |
| Red with ddof=0 (reference) | 55.5972 m |
| Error RMS about zero = sqrt(mean e_N² + mean e_E²) | 55.9289 m |
| Mean error (N, E) | (+5.806, −1.813) m (magnitude 6.082 m) |
| red / blue | **1.7799** |
| red² / blue² | **3.1679** |
| Model RMS² = mean_i(P_NN+P_EE) | 996.332 m² (31.5647²) |
| Jensen/heteroscedastic variance factor (model RMS² / blue²) | 1.000688 |
| Covariance inflation ρ_red = red² / mean_i(P_NN+P_EE) | **3.1657** |
| Covariance inflation about zero ρ_about = (mean e_N²+mean e_E²) / mean(P_NN+P_EE) | 3.1396 |
| Mean-offset variance-ratio contribution | 0.0371 (1.18% of about-zero SS) |
| Consistent expected red² = mean P | **996.33 m²** → red ≈31.5–31.6 m (E[red] slightly lower by sqrt concavity) |
| Variance gap red²−blue² | 2,158.5 m² |
| Share of variance gap from covariance (red²−meanP) | **99.97%** |
| Share of variance gap from Jensen (meanP−blue²) | **0.032%** |
| Axis sample-variance ratios ρ_N, ρ_E (ddof=1) | 2.65, 3.68 |

**Exact identity:** `red²/blue² = ρ_red × Jensen = 3.165742 × 1.000688 = 3.167919`.
Here `ρ_red = red² / mean_i(P_NN+P_EE)` is the genuine covariance-inflation factor; `Jensen =
mean_i(P_NN+P_EE)/blue²` is the mean-of-sqrt averaging effect. Under a consistent zero-mean
filter, the ddof=1 sample variance is unbiased for the true variance: E[red²] = mean P =
M_rms²; the 50/49 factor is the unbiased-variance convention, not definitional inflation.
Consequently, a consistent filter would give red ≈31.5–31.6 m (not 31.89 m); ddof=0 would give
55.60 m (biased low by ~2%) and is still 1.76× blue. The mean error (6.08 m) is excluded by the
centered sample-variance red formula and is small relative to 56 m; it would be included in
NEES. The model-claimed 1σ is an honest, correctly computed MBKF claim; the empirical spread
shows the state covariance is understated.

**Systematic, not outlier-driven.** At the outage peak, 78% of runs have
`h_i = sqrt(e_N²+e_E²) > sqrt(P_NN+P_EE)` (a consistent 2D Gaussian gives 60.7%); 50% of runs
have `|e_N| > sqrt(P_NN)` and 58% have `|e_E| > sqrt(P_EE)` (consistent 1D Gaussian: 31.7% each);
20% exceed 2× the model radial 1σ (expected 13.5%) and 8% exceed 3× (expected 1.1%). The
`h_i/P_rad` quantiles (10/25/50/75/90%) are 0.63/1.06/1.44/1.86/2.68. Per-axis sample-variance
ratios (ddof=1 / mean P_diag) are N 2.65, E 3.68, D 8.17 (about-zero ratios: N 2.66, E 3.61,
D 8.42), matching nav-engineer's N 2.65 / E 3.68 / D 8.17: the understatement is broad across
runs and strongest in E (and D, not used by Figure 2).

## 4. Window pattern — outage-specific position inconsistency

Outage-run Fig 2 data (10 Hz; NEES/NIS recomputed from frozen 50 Hz/1 Hz series with correct
99.9% chi-square thresholds: χ²₆=22.458 for NIS, χ²₁₅=37.697 for NEES):

| Window | red/blue mean (max) | ρ_red mean | 15-D NEES mean (tail) | NIS mean (tail) |
|---|---|---|---|---|
| Aided 60–120 s | 0.988 (1.123) | 0.980 | 49.974 (0.429) | 6.751 (0.00467, pass) |
| Outage 120–180 s | **1.585 (1.780)** | **2.562** | **65.159 (0.698)** | n=0 |
| Post 180–300 s | 1.001 (1.227) | 1.008 | 37.288 (0.361) | 6.542 (0.00617, fail tail) |
| Full 60–300 s | 1.144 (1.780) | 1.390 | 47.427 (0.462) | 6.612 (0.00567, fail tail) |

Fully-aided run (no outage; same 50 seeds): full 60–300 s red/blue mean **0.999** (ρ_red ≈1.00),
NEES **43.675** (tail 0.412), NIS **6.551** (tail 0.00333, pass). The 43.67 NEES
figure therefore is the fully-aided run; the outage-run full window is 47.43 and its outage
window is 65.16. (Inclusive-end summary counts: outage-run full NIS n=9050 mean 6.6119 tail
0.00564; NEES n=600050 mean 47.426; the half-open values above match the window artifacts.)

**Interpretation:**
- In GNSS-aided windows, 2D position covariance is consistent (red/blue ≈1; ρ_red 0.980–1.008),
  and NIS mean is in the 4.5–7.5 band. During GNSS denial, actual horizontal error growth
  outpaces the model P: over the outage window actual 2D variance is ≈2.56× the model mean
  trace, rising to ≈3.17× at the end (σ ≈1.60× and ≈1.78×). This is exactly the condition a
  tuned/consistent covariance would not show; a properly tuned filter would keep red ≈ blue
  within roughly the ≤1% aggregation/Jensen/mean-offset effects.
- NIS in band does not contradict this: NIS checks GNSS residual consistency against R when
  GNSS is available; it says nothing about state-covariance growth during the outage. The
  NIS-tail failure in the outage-run full/post windows is a separate, smaller symptom.
- The full 15-D NEES failure is broader than the 2D position block. Approximate diagonal-
  normalized blocks (using the frozen diagonal `claimed_sigma_fig`; **indicative only**, ignoring
  full-P off-diagonals and bias states): fully-aided full: pos2D 1.003/dof, vel3D 2.054/dof,
  att3D 2.877/dof, residual-approx 4.28/dof; outage window: pos2D 2.540/dof, pos3D 3.808/dof,
  vel3D 4.598/dof, att3D 2.963/dof, residual-approx 5.18/dof. Thus:
  - the fully-aided NEES 43.67 failure is driven mainly by velocity/attitude/bias-approx, not
    2D position;
  - the outage-window NEES 65.16 failure includes substantial 2D/3D position inflation alongside
    velocity/attitude/bias;
  - the Figure 2 blue/red gap is the **2D position manifestation of the same D032 covariance
    inconsistency**, quantified as ρ_red ≈3.17 at peak / 2.56 over the outage window.
  Exact full-P/bias-block attribution requires a dev/validation-seed diagnostic (nav-engineer's
  scope); it cannot change the frozen-data conclusion here.

## 5. Heteroscedasticity / pooling / geometry / per-run checks

- **Per-run model P heterogeneity is small:** at peak, per-run `sqrt(P_NN+P_EE)` is 29.88–32.23 m
  (mean 31.55 m, CV 2.6%). The mean-of-sqrt vs sqrt-of-mean Jensen factor is only **1.000688**
  in variance (0.034% in σ). Pooling/averaging does not explain the gap.
- **Per-run errors are highly variable and weakly predicted by P:** at peak, per-run error
  magnitude is 1.71–122.23 m (mean 49.45 m); correlation between per-run model σ and error is
  **0.181**. P does not anticipate which runs/geometries accumulate the largest outage error.
- **Geometry heterogeneity is modest in the variance decomposition:** at peak, between-geometry
  share of centered error SS is **5.0%**; 95.0% is within-geometry run-to-run variance. Per-
  geometry peak red/blue ratios: 10000 1.28 (40.60/31.74 m), 10001 2.65 (84.91/31.99 m), 10002
  1.98 (63.65/32.12 m), 10003 1.58 (47.20/29.92 m), 10004 1.07 (34.22/32.00 m). Blue is nearly
  constant (~30–32 m) across geometries, while empirical error growth varies; this is genuine
  unmodelled error growth, not an averaging artifact.
- **Seed/run handling:** 50 unique seeds `20000–20049`; 10 per geometry; same seeds for both
  filters; no cross-seed pairing bugs; robust to ddof=0/1 (55.60 vs 56.16 m at peak; still
  1.76–1.78× blue).
- **10 Hz vs 50 Hz:** Figure 2 and the red/blue check use the frozen 10 Hz figdata; the exact
  frozen NEES use 50 Hz. The peak is at 10 Hz t=179.9 s (last pre-GNSS sample); this is the same
  figure convention described in the captions and matches the frozen reproduction; it is not a
  plotting bug. Using ddof=1 vs 2.04% variance difference is documented, not an error.

## 6. Blue source / no-hidden-full-P audit

- Frozen conventional figdata keys: `t_fig, dp_fig, dv_fig, dpsi_fig, reacquisition_time_s,
  reacquisition_censored, claimed_sigma_fig, t_imu_full, t_gnss, nis, nis_used, nees_fig, nees`.
  No `P_hist` / 15×15 covariance array is stored in any frozen artifact, summary or run_info.
- `verification/scripts/run_sim_verification.py`: `P = res.P_hist[0]` (conventional 15×15);
  `sd = sqrt(max(diag(P)[:, :9], 0))`; `npz["claimed_sigma_fig"] = sd[fig_idx]`. Full P is used
  internally for scalar `nees`/`nees_fig`, NIS, and `covariance_check` min-eigenvalue/all-finite.
- `verification/scripts/plot_post_release_comparison.py`: `model = sqrt(claimed_sigma_fig[:,0]^2
  + claimed_sigma_fig[:,1]^2)` per run; `model_mean = mean over runs`; plotted only on the MBKF
  panel (`ax_bot`), never on DLKF (`ax_top`). Learned npz lacks `claimed_sigma_fig`; the DLKF
  panel has no blue line and explicit no-covariance annotation.
- For a 2D position trace, `P_NN + P_EE` uses only covariance diagonals, so `claimed_sigma_fig`
  is sufficient and exact; no cross-covariance term is needed. **Blue is not synthetic and does
  not come from an unrelated quantity.**
- Optional full-P identity verification (dev-seed only, labelled diagnostic) belongs to
  nav-engineer's root-cause work; our primary check is frozen-only. The code path plus frozen
  keys establish the blue source without a rerun.

## 7. Verdict on the three candidate causes

| Candidate cause | Verdict | Quantification |
|---|---|---|
| (a) Genuine covariance inconsistency / model mismatch | **Dominant** | ρ_red = 3.17 at peak (2.56 outage mean); 99.97% of variance gap; outage-specific (aided/post ≈0.98/1.01); consistent with NEES 65.16 and D038 failure |
| (b) Plotting / aggregation / definition issue | **Not the cause; only ~0.03% Jensen** | Jensen 1.000688 (0.03% variance); ddof=1 is the unbiased sample-variance convention (ddof=0 still 1.76× blue); mean offset 1.18% of about-zero SS; geometry between-share 5%; no plotting bug; curves reproduce |
| (c) Implementation / unit bug | **None found in the blue/red calculation** | Blue = mean sqrt(P_NN+P_EE) in metres from conventional P diagonal; time/filter/state ordering correct; learned no P; frozen provenance matches |

**Root cause (frozen evidence):** D032's conventional MBKF position covariance growth is
inconsistent with actual horizontal error growth during the 60 s GNSS denial
(`P` understates 2D variance by ≈2.56× on average and ≈3.17× at outage end; ≈1.60× and ≈1.78× in
σ). This is a genuine D032 covariance/model limitation (Q/R/P0/bias/GM/on-off/D029/trajectory-
dependent error growth) — the same limitation that produces the NEES failure and that D038 could
not fix without failing outage fairness. It is not caused by the Figure 2 plotting/aggregation,
and the blue curve should **not** be rescaled or hidden: it is the honest MBKF model claim, while
the red empirical 1σ exposes the inconsistency. No fix or retuning is proposed here; any baseline
change would require separate approval and a new pre-registered evaluation.

## 8. Coordination and files

- Independent verification evidence (this task): **verification-engineer** —
  `verification/scripts/check_mbkf_consistency.py`;
  `artifacts/verification/consistency_investigation/blue_red_consistency_check.json`
  (SHA-256 `8faeb95d…`), `blue_red_curve_decomposition.csv` (`97bec54e…`),
  `blue_red_consistency_diagnostic.png` (`3edf5e57…`),
  `nav_dev_crosscheck.json` (`65f734ae…`); scripts `check_mbkf_consistency.py` and
  `check_nav_dev_crosscheck.py`; this report. Cross-checked nav evidence at the time of writing:
  `docs/nav_consistency_investigation.md` (SHA `bad212f3…`), `artifacts/logs/nav_consistency_investigation/`
  (frozen JSON `82027fc4…`, dev aggregate `166ad127…`, script `848f1331…`, PNG `b5877685…`), D038
  files `f74535c9…` / `187fb8f7…` / `2a673a62…` / `3b864407…` / script `35c0c183…`.
- Root-cause decomposition (Q/R/P0/bias/GM/on-off/D029, dev/validation diagnostics, D038
  assessment): **nav-engineer** — evidence under `artifacts/logs/nav_consistency_investigation/`
  and `docs/nav_consistency_investigation.md` (not produced by verification-engineer).
- **Independent cross-check of nav-engineer's dev-only outage aggregate (read-only; completed):**
  evidence `artifacts/verification/consistency_investigation/nav_dev_crosscheck.json`
  (SHA-256 `954d4792…`), script `verification/scripts/check_nav_dev_crosscheck.py`; inputs are
  nav-owned files under `artifacts/logs/nav_consistency_investigation/`. The dev diagnostic uses
  **11 dev/validation pairs only** (trial seeds 9304–9308, 9701–9706; geometry seeds 9004–9008,
  9601–9606; no verification seeds) and is **not** a Gate V result. Independent recomputation
  from the delivered NPZs confirms every headline/mode number:
  - **Full-P identity:** `P10` shape (11,3001,15,15), symmetric (max asymmetry 0), finite,
    `Pdiag10 == diag(P10)`, min eigenvalue 4.21316e-10 (>0); 10 Hz `blue` from
    `sqrt(Pdiag_NN+Pdiag_EE)` equals nav's 31.5808 m; full 15-D NEES at 50 Hz outage =
    53.6693 (10 Hz group full 53.6778). PVA/position/velocity/attitude group NEES recomputed
    from full-P submatrices and errors match nav group10 exactly: position 9.5149, velocity
    12.7996, attitude 10.1358, PVA 29.9459; aided position 3.1749 (≈df 3), aided velocity 8.556,
    attitude 14.374, accel_bias 23.919, bias 34.017, full 67.503; outage accel_bias 13.154,
    gyro_bias 8.207, bias 20.990, full 53.678. Sum of the five marginal groups (53.811) differs
    from the joint full block (53.678) only by cross-covariances, as expected.
  - **Dev outage peak:** blue 31.5808 m (matches frozen 31.55, +0.09%), red 69.0936 m, ratio
    2.1878, NEES15 outage 53.6693; Jensen 1.001597; `ρ_about` 4.3915; `ρ_red` (ddof=1) 4.7790;
    consistent expected red = model RMS 31.606 m; variance gap covariance 99.96% / Jensen 0.04%.
    (nav's `peak_rho_centered` 4.3445 is centered population ddof=0 over pooled P; same ddof
    convention note as above; nav's `rho_about` matches ours.)
  - **Component modes (all independently match to 1e-9):** full 69.09/53.67; step_only
    68.12/53.43; no_step 18.79/5.70; white_only 18.88/5.64; constant_only 18.86/5.63;
    no_constant 69.23/53.71; no_gm 67.98/53.39 (red/NEESout). Removing steps removes **92.61%**
    of full peak error variance; step-only accounts for **96.96%** of full excess variance over
    the white-only baseline; D029-constant removal changes peak variance by −0.38% (negligible);
    GM ablation removes ~3.2%; blue stays 31.581–31.583 m across modes.
  - **D038 fully-aided ablation / white-matched / D038 closure (cross-checked read-only):**
    pre-existing nav evidence (all dev seeds, no verification seeds, files read-only):
    `artifacts/logs/nav_nees_diagnostic_ablation.json` (SHA `f74535c9…`; seed 9601
    fully-aided): full NEES15 **41.397**, step_only **41.105**, no_step **7.151**, white_only
    **6.890**, constant_only **6.899**, no_constant **41.387**, no_gm **41.114**; position
    group 2.469, velocity 6.276, attitude 5.263, accel_bias 14.991, bias 21.846; all modes PD
    (P_min≈4.2e-10), `full == group full`, `NEES9 == PVA`; matches nav's stated numbers to
    rounding. `artifacts/logs/nav_nees_diagnostic_white_matched.json` (SHA `187fb8f7…`; seed
    9601, in-memory overrides q_bias_mult=0/q_accel_bias_mult=0/q_gyro_bias_mult=0,
    p0_bias_mult=0.01, q_pva/p0/r=1; **not** a frozen config change): NEES15 **16.543**,
    NEES9 **7.192**, NIS **5.701**, position group **2.697** (P_min 7.5e-12 > 0), labelled
    white-only diagnostic. D038 closure files verified: `nav_d038_result.json` SHA `2a673a62…`
    status `FAILED_CONSISTENCY_AT_TUNING; lead-confirmed fallback option (2); D032 remains
    frozen`, `validation_run=false`, no verification seeds/real-pilot/DNN/50-run results;
    `nav_d038_tuning.json` SHA `3b864407…` base config D032 `62ef439f…`, tuning seeds
    9001:9301/9002:9302 (dev), prereg `0ca9f2e3…`. Verification did not rerun or alter any
    D038/config file.
  - Interpretation supported by this cross-check: the on/off step-bias process is the dominant
    source of the outage position-covariance misspecification for D032; D029 constant/GM/white
    do not explain the gap. The same step-bias ablation drives the **fully-aided** NEES failure
    (41.40 full vs 41.11 step-only; no-step 7.15, white-only 6.89), whereas the aided 2D
    position group is consistent (2.47); the white-matched Q diagnostic reaches NEES15 16.54 /
    NIS 5.70 but was a diagnostic only—D038 found no consistent + outage-fair replacement and was
    closed, D032 remains final. This is a dev-only attribution diagnostic, not a change to
    frozen results or a retuning proposal. No discrepancy was found in the delivered dev
    aggregate, D038/white-matched evidence, or D038 closure records.
- **Cross-check with nav-engineer (frozen numbers):** nav-engineer independently reconstructed
  the same frozen quantities: peak red 56.1616 m / blue 31.5539 m / ratio 1.7799; RMS about zero
  55.9289 m; pooled blue 31.5647 m; Jensen 1.000688; ddof 50/49; mean error
  (N,E,D)=(+5.806,−1.813,+3.468) m; geometry ratios 1.28/2.65/1.98/1.58/1.07; aided 0.988,
  outage 1.585 mean/1.780 max, post 1.001; per-axis N 2.65, E 3.68, D 8.17; 78% of runs
  `h>P_rad`, 50%/58% of N/E exceed 1σ. These match our independent values (our ddof=1 per-axis
  ratios N 2.65, E 3.68, D 8.17; about-zero D 8.42). nav-engineer also correctly noted that
  ddof=1 is the unbiased sample-variance convention, not an upward bias: under consistency
  E[red²]=mean P=M_rms² (31.5647²), so a consistent filter gives red ≈31.5–31.6 m, not 31.89 m;
  the corrected gap split is 99.97% covariance / 0.03% Jensen. Our report/evidence were updated
  accordingly. Our geometry ANOVA: between-geometry share 5.04%, within 94.96% of centered SS
  at peak; model σ CV 2.62%, corr(model σ, error)=0.181; per-run error range 1.71–122.23 m. nav-engineer's dev-only full-P/NEES and D029/GM/on-off/white component
  ablations were still running at the time of this note; verification-engineer will cross-check
  those numbers when delivered. No ablations were duplicated here.
- Frozen Gate V artifacts/final report/checkpoints/configs were not modified; no verification
  seeds were consumed; no filter rerun or tuning occurred.

**Reproduce:** `python3 verification/scripts/check_mbkf_consistency.py` (frozen-only; writes
only under `artifacts/verification/consistency_investigation/`).
