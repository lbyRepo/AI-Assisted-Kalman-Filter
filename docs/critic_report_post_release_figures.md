# Critic audit — task-8 post-release supplemental comparison figures

**Author:** `critic` (independent; read-only on frozen evidence and released artifacts).
**Date:** 2026-12-21. **Scope:** task-8 supplemental figures (`fig1_trial23_trajectory_comparison`,
`fig2_50run_horizontal_error`) derived from frozen Gate V 50-pair primary evidence.
**Status:** **PASS — no Critical/Major findings; m-17 CLOSED** (text-only clarification committed
as `1e53ca6`; figures byte-identical). Frozen Gate V results, released final report, README and
historical Gate V plots are unchanged.

## Audited artifacts

- Specification: AGENTS.md post-release supplement section (commit `fced123`); task-8 completed on
  the team board. Frozen evidence: Gate V commit `93bee84`; final report SHA-256
  `b8b0f9a825c2d3b62aaf127629ed6876d7408d0aa99f178ed4c21cd0c43fba38`; Gate V report
  `727975f1…`; `gate_v_summary.json` `355a67a4…`; Gate V plots 18/18 hashes unchanged.
- Delivery commits `5beaa55` (figures/initial text) and `1e53ca6` (m-17 text-only clarification):
  `verification/scripts/plot_post_release_comparison.py`,
  `artifacts/verification/post_release_comparison/{fig1_trial23_trajectory_comparison.{png,pdf},
  fig2_50run_horizontal_error.{png,pdf},captions.md,README.md,provenance.json}`.
  Output hashes: fig1 PNG `56028978…`, PDF `5a2e8b8b…`; fig2 PNG `3294fbe7…`, PDF `2c9b4dce…`;
  captions `19ac9700…`; README `6fa45855…`; provenance `d05ff471…`; script `3713bcdd…`
  (figures unchanged from `5beaa55`).
- Critic evidence: `artifacts/critic/post_release_figures_audit.json`.

## Independent verification

- **Scope/freeze:** commit `5beaa55` adds only the eight post-release files; the released final
  report (`b8b0f9a8…`), root README, Gate V report/summary, 100 figdata NPZ, checkpoints, configs,
  protocol and all 18 historical Gate V plots are unchanged (hashes re-checked; no frozen plot
  hash mismatch). Script uses only frozen figdata + deterministic simulator truth; **no filter
  rerun, no new seeds, no tuning**; no writes outside the specified outdir (plus `.cache/mpl`
  cache); source hashes and 100-file figdata manifest match `provenance.json`.
- **Trial selection:** from `mc_paired_trials.csv`, median paired difference is 15.550073 m;
  trial 23 difference 15.006902 m, absolute distance 0.543171 m. Seed 20033 is tied at the same
  0.543171 m (difference 16.093243 m); trial 23 is explicitly named in the pre-declared task-8
  spec and the tie/no-reselection is disclosed in README/captions/provenance. No other trial is
  closer; selection is compliant and transparent.
- **Truth reconstruction (no filter rerun):** I independently ran
  `simulate(SimConfig.from_yaml("configs/sim_mixed.yaml"), seed=20023, geometry_seed=10002)` and
  data-only `align_gnss_aided`: reconstructed dataset SHA-256
  `aa7f5abcf9ebab17986423b6054c69a078f9e641f901bcb39ebf15eded0213a0` and init SHA-256
  `96217da3e988fe9ec614475cd857c78a458eabc3e5262a23c6365eb5aa1e933c` match the frozen trial-23
  row exactly. `truth = truth_p_ned_imu[init.imu_index:][::5]` gives 3001 samples matching
  `t_fig`; estimates are `truth − dp_fig` (frozen `e = true − estimate` convention).
- **Figure 1 numbers:** frozen 50 Hz trial-23 outage max/outage-end horizontal error =
  MBKF **34.9558 m**, DLKF **69.2444 m** (both equal max=end for this trial); 10 Hz figdata
  recover 34.7968 / 68.9871 m at t=179.9 s; first post-outage 10 Hz sample (t=180.0 s) is
  0.4461 / 7.2570 m. All recomputed exactly; 10 Hz vs 50 Hz difference is disclosed in
  caption, annotations and README.
- **Figure 2 numbers (all 50 frozen runs, 0–300 s, 10 Hz figdata):** empirical 2-D 1σ
  `sqrt(Var_i(dp_N)+Var_i(dp_E))` (ddof=1) maxima MBKF **56.1616 m**, DLKF **97.2340 m** at
  t=179.9 s; MBKF model-claimed 2-D 1σ `mean_i sqrt(P_NN+P_EE)` max **31.5539 m** at t=179.9 s;
  per-run grey max MBKF 122.2324 m, DLKF 182.8363 m; shared y-axis `[0, 190.1498]` m
  (=1.04 × max grey). All recomputed exactly from the 100 frozen NPZ files whose hashes match the
  provenance manifest.
- **Figure content/contract (visual inspection + code):** Fig1 shows black truth, blue MBKF,
  orange DLKF on one equal-aspect N/E map with thick grey outage truth path, gold star at the
  10 Hz outage-end truth, × estimates, dashed error vectors, zoom inset, and both 50 Hz exact and
  10 Hz sampled errors; Fig2 is 2×1 with DLKF top / MBKF bottom, grey 50 runs, outage shading,
  red empirical 2-D 1σ, blue MBKF model-claimed 1σ only, shared y-scale, explicit formulas in
  captions/legend/footer, and an explicit “no covariance P / no blue model-1σ / no NIS/NEES”
  annotation for DLKF. No fabricated DLKF model-1σ curve.
- **Determinism/reproducibility:** regenerating to a temporary critic outdir reproduced the
  figures, captions and README **byte-for-byte** (identical SHA-256); only `provenance.json`
  differed in expected run metadata (command/outdir/timestamp/git state). Script validates frozen
  input hashes before/after and strips PDF creation metadata.
- **Script audit:** calls only `simulate`/`align_gnss_aided` (truth reconstruction); no
  `run_conventional`/`run_learned`/filter calls; asserts the seed set is exactly 20000–20049
  with 10 per geometry 10000–10004; writes only to the requested outdir; task-8 spec/board
  consistent.

## Findings

- **Critical/Major:** none.
- **m-17 (minor; CLOSED; documentation wording only; no figure data change):** the opening sentence in
  `captions.md` (and the README/provenance color-mapping note) says “These two figures use the
  post-release colour mapping (grey = runs, red = empirical 1σ, blue = model-claimed 1σ)”. That
  mapping is correct for **Figure 2** (the 50-run error plot), but Figure 1 has no run/1σ series
  and uses black = truth, blue = MBKF trajectory, orange = DLKF trajectory, thick grey = outage
  truth path (its own caption correctly defines these). Recommend clarifying that the
  grey/red/blue mapping applies to Figure 2’s run/1σ lines (and to the distinction from the
  historical Gate V red-claimed/blue-empirical plots), while Figure 1 uses its explicitly stated
  legend colors; optionally align the AGENTS wording (“for the 50-run error figure”). This is
  text-only (no figure regeneration required); if captions/README/provenance are edited, update
  their hashes and README table. No impact on data, results or the released final report.
  **Closure (`1e53ca6`):** captions/README/provenance/script now explicitly scope the grey/red/blue
  run/1σ mapping to Figure 2, define Figure 1's colours (black truth, blue MBKF, orange DLKF,
  thick grey outage truth path; no run/1σ series), and keep the historical Gate V mapping note.
  Figures are byte-identical (`56028978…`/`5a2e8b8b…`/`3294fbe7…`/`2c9b4dce…`); provenance
  `outputs` match README `6fa45855…`, captions `19ac9700…`, figures, and provenance `d05ff471…`;
  README table captions hash updated; only the four text/script files changed; frozen final
  report/Gate V/Gate V plots unchanged; no reruns/new seeds. **m-17 closed.**
- **Observation (no action):** trial 23 vs seed 20033 tie (0.543171 m from median) is disclosed;
  trial 23 is explicitly pre-declared in task-8, and no reselection occurred. The absence of a
  separate decision-entry for the post-release task (spec is in AGENTS commit `fced123`, task-8
  board record, README/provenance) is acceptable for a post-release supplemental task.

## Verdict

**Task-8 supplemental figures PASS; m-17 closed.** They are accurate, traceable, deterministic, correctly
scoped to frozen Gate V evidence, and compliant with the user-requested specification and the
no-fabricated-DLKF-covariance rule. No Critical/Major issue exists. Frozen Gate V results and the
released final report are unchanged.

*End of post-release figures audit.*
