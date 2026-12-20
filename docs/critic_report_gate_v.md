# Critic Gate V independent audit — protocol compliance, primary preservation, real pilot, sensitivities, and Gate V recommendation

**Author:** `critic` (independent; read-only with respect to verification/AI/nav production code, data,
checkpoints, verification artifacts and results). **Date:** 2026-12-21 (Asia/Singapore).
**Audited state:** verification commit `93bee84`, plus m-14 report-only corrections in commit
`62c5358`; Gate V report `verification/reports/verification_report.md` SHA-256
`727975f1dea0ef3957bf170fdefe7a63100cd6d62884a95206e408b13891f33a` (m-14 closed); machine summary
`artifacts/verification/gate_v_summary.json` SHA-256
`355a67a435b63adf6c1dfcc30a48daf10ec5ca5d5fb42483b7a5676a729b5c44`.
**Evidence:** `artifacts/critic/probe_gate_v_audit.py`,
`artifacts/critic/probe_gate_v_audit_summary.json` / `.log` (**93/93 checks pass**), independent
recomputations of all primary aggregates, paired/cluster bootstraps, consistency windows
(all 50 trials), real-pilot gates/consistency, S1/S2 R structures/gates, plot contract and m-13
closure, plus the m-14 report text/no-data-change checks.
closure. **Related records:** Gate C report `docs/critic_report.md` (SHA `591bdb55…`), activation
addendum `docs/critic_report_activation_addendum.md` (SHA `6ed8e622…`), D049 final Gate C
acceptance (commit `11999f0`), D050 negative-result framing, D051/D052 Gate M scope.

## 1. Overall conclusion and recommendation

**Gate V execution, evidence, and reporting PASS the critic audit. I recommend Gate V acceptance.**
Report-only **m-14** was fixed by verification in commit `62c5358` (report SHA `727975f1…`; no
result/JSON/CSV/figdata/NPZ/plot-data changes; `gate_v_summary.json` unchanged `355a67a4…`) and is
**closed** in §9.

- **No Critical finding. No Major finding.** The primary negative result is preserved exactly,
  protocol compliance is complete, and every primary/secondary number, CI, win count, cluster sum,
  consistency-window statistic, real-pilot gate and sensitivity check I recomputed matches the
  frozen artifacts.
- The gate-qualified simulation primary is an **honest negative** for this pilot-scale 30-D model
  under the OOD 60 s outage / 300 s horizon: conventional MBKF mean 2D outage RMS **19.955 m** vs
  learned **36.145 m**; paired difference learned−conventional **+16.189 m** (trial 95% CI
  [10.564, 21.873]; trajectory-cluster CI [9.637, 22.972]); **13/50** learned wins. It is **not**
  a refutation of the paper's paper-scale claim (D050 framing).
- The real-pilot primary is **secondary/limited and negative**: learned fails the qualified
  tracking-only gate on all five qualified sequences (attitude 0.054–0.155 rad > 0.04); conventional
  fails only `playground00` (attitude 0.829 rad). Conventional real NIS/NEES fail. No
  gate-qualified real-pilot outage exists; **D037-B was not run** because the learned real
  tracking-only precondition failed. `playground00`'s primary conventional failure is tied to the
  pre-registered full-R velocity block (`R_vv`); S2 (`R_vv×10^6`) fixes it, while the learned filter
  was not run in S1/S2 and remains 0/5 — a limitation/sensitivity, not a retune.
- Conventional simulation NIS mean is in band, but 15-D NEES mean 43.67 / tail 0.412 fails the
  pre-registered v0.5 stronger gate and is reported prominently; no baseline covariance-consistency
  claim is made. D032 remains final; D038 failed/closed.
- No tuning, rerun, architecture swap, post-hoc threshold/window/seed change, 31-D 50-pair run, or
  pre-D049 final-like run occurred. All runs were after D049 final Gate C acceptance
  (01:10:18); S3 is omitted per D044; no learned covariance/NIS/NEES claim was fabricated.

## 2. Protocol and freeze compliance (independently verified)

- **Approvals/activation:** live `verification/protocol.md` = byte-identical frozen target
  `V06_critic_review_1c4f8064.md` SHA `1c4f8064…`; V06 approval `2a92858a…`, D039 approval
  `671960ef…`, activation `3b15510c…`, D037-B conditional `5e2322d1…`; D049 final Gate C
  acceptance recorded. Temporary `gate_c_accepted` wording from the activation event is superseded
  by D049; ordering event audited in the activation addendum.
- **Ordering:** recorded `created_local` for all Gate V runs is after D049 (commit `11999f0`
  authored 01:10:18): fully-aided 01:10:48, outage 01:13:43, real primary 01:19:08, S1 01:22:31,
  S2 01:24:27. No final-like or verification-seed data existed before D049.
- **Frozen inputs:** 30-D primary checkpoint `611d1e98…`; D032 config `62ef439f…`; learned config
  `2e92cc28…`; both AI config hashes recorded (`c220cb95…`/`fe054418…`; `7e6d3717…`/`9f66056c…`),
  checkpoint authoritative; 31-D `1042e59d…` never run on 50 pairs; D038 result `2a673a62…`.
- **Simulation 50-pair runs:** commands, rule/approval flags (`--admissibility-rule v0.6
  --no-drift-rule equivalence`), 50 pairs `20000–20049` mapped 10/geometry `10000–10004`,
  `dev_smoke=false`, batch 10, two-step `--mode outage --confirm-aided-gate`, gate-summary SHA
  `7fd58c14…` matching the fully-aided summary; `--mode both` never used; no 31-D path.
- **Real-pilot runs:** frozen 30-D checkpoint, D032, zero-shot (no real training/normalization;
  `track_covariance=false`), primary label `real_pilot_fully_aided_primary_Gate_C_accepted_D049`
  (m-13 fix), six sequences with pre-registered qualified five + `building00` stress descriptive;
  300 s windows, 60 s burn-in, 240 s scored, 240 GNSS epochs, 300 policy calls/sequence,
  0 policy calls inside any outage. S1/S2 conventional-only, separate dirs and names, learned not
  run. No real-pilot outage artifact exists.
- **No post-hoc changes:** run metadata `git` commits match the documented sequence; source/configs/
  checkpoints unchanged across runs; artifacts frozen; plot layout fix regenerated plots only
  (no result JSON/CSV edits; hashes unchanged); mc_metrics note change is future-runs-only.

## 3. Simulation fully-aided 50-pair (v0.6 admissibility + active D039)

Source: `artifacts/verification/mc/fully_aided_sim_summary.json` (SHA `7fd58c14…`),
`fully_aided_trials.csv`, 100 figdata NPZ. My independent recomputation from the CSV/figdata:

- **Gate PASS both filters** (all checks): conventional 2D **0.2231 m**, 3D 0.2813 m, velocity
  0.0544 m/s, attitude 0.004558 rad; learned 2D **0.6384 m**, 3D 0.7821 m, velocity 0.0905 m/s,
  attitude 0.0280 rad. Half-split pass (conv 0.2253/0.2209; learned 0.6366/0.6401); per-run/max/
  finite checks pass; aggregate RMS values match CSV recomputation to 1e-15.
- **Covariance PD (m-5):** conventional required=True, min eigenvalue 4.2132e-10 (full and scored),
  all finite, 0 non-PD; learned required=False, no covariance/NIS/NEES claim.
- **No-drift (original v0.5 and D039 equivalence both pass):** conventional N −1.019e-4 (trial CI
  [−2.635e-4, 6.544e-5], cluster [−1.387e-4, −6.513e-5]), E +8.735e-5 ([−6.735e-5, 2.435e-4],
  cluster [−4.059e-5, 1.936e-4]); learned N −1.667e-5 ([−1.166e-4, 8.360e-5], cluster
  [−7.196e-5, 3.863e-5]), E +3.952e-5 ([−8.207e-5, 1.587e-4], cluster [−8.113e-5, 1.525e-4]).
  My independent `M.no_drift_diagnostics` recompute (trial seed 20261220, cluster seed 20261221,
  geometry clusters) matches means, CIs and pass flags exactly; original-v05 and equivalence fields
  both reported; D-axis descriptive only.
- **Pair integrity:** 50 unique pairs, 10 per geometry; identical `dataset_sha256`/`init_sha256`
  across filters per trial; 301 GNSS/policy steps each, 0 inside outage (fully-aided has none);
  seeds match outage run.
- **Context:** learned is already ~2.9× worse in 2D and ~6.1× worse in attitude with full GNSS;
  this is a fully-aided quality gap, not an outage-only artifact.

## 4. Simulation outage primary/secondary (60 s outage)

Source: `mc_outage_summary.json` (SHA `5135b0d5…`), `outage_trials.csv` (`ad6cd6a5…`),
`mc_paired_trials.csv` (`2194c1e6…`), 100 figdata NPZ, `run_info_outage.json` (`0fd25b2f…`).

| Endpoint | Conventional | Learned | Learned − conventional |
|---|---:|---:|---:|
| Mean 2D RMS over 60 s outage | **19.955 m** | **36.145 m** | **+16.189 m** |
| Median 2D RMS | 19.284 m | 35.820 m | median +15.550 m |
| Trial bootstrap 95% CI (seed 20261220, 10k) | — | — | [10.564, 21.873] m |
| Trajectory-cluster 95% CI (5 clusters, seed 20261221, 10k) | — | — | [9.637, 22.972] m |
| Win rate (learned < conventional) | 37 wins | **13 wins** | 0.26; trial CI [0.14, 0.38]; cluster [0.16, 0.34] |

- **Independent recomputation:** all 100 rows, 50 paired indices, identical dataset/init hashes,
  241 active updates each, `n_outage_samples=3000`, first post-outage GNSS at 180.0 s, 0 policy
  calls inside outage, no non-finite/divergent/censored runs; per-filter means/medians exactly
  match; paired mean/median/CIs and win count reproduce **exactly** with
  `M.paired_bootstrap`/`M.cluster_bootstrap`; win definition is strict learned<conventional (no
  ties); per-cluster means match report §5 and all five clusters favor conventional (learned wins
  1–4/10 per cluster).
- **Secondary:** 3D +16.869 m [11.283, 22.507]; final 2D +38.654 m [24.517, 52.645]; peak 2D
  +38.674 m [24.554, 52.641]; velocity +0.809 m/s [0.517, 1.099]; attitude +0.01247 rad
  [0.00910, 0.01605]; reacquisition +1.42 s [1.16, 1.68] (median 0.0 vs 1.5 s; 0 censored both);
  pre-outage aided 2D +0.418 m [0.403, 0.432] (0/50 learned wins); independently recomputed.
- **Outage semantics:** policy calls inside outage 0; held correction/hidden state; same GNSS
  outage mask for both filters (`t_gnss` NaN rows inside [120,180); `nis_used` all false; no
  updates); learned has no covariance/NIS/NEES outputs.
- **Interpretation:** systematic negative result, not an outlier cluster; preserved without
  retuning. Mechanism explanation is Gate M (task-6), not claimed by verification.

## 5. Conventional consistency diagnostics (failure prominent)

Source: `conventional_consistency` blocks + `consistency_windows_{fully_aided,outage}.json`
(`b351f8fa…` / `b21b8a35…`), independently recomputed for **all 50 trials × 6 windows** from
`nis`/`nis_used`/`t_gnss`/`nees`/`t_imu_full` in figdata.

- **Fully aided, full [60,300):** NIS n=12,000, mean 6.551 (in 4.5–7.5), tail >0.999 = 0.0033
  (≤0.005) → mean and tail pass; **15-D NEES n=600,000, mean 43.675, >0.999 tail 0.412, within
  0.95 0.415 → fails** band 11.25–18.75.
- **Outage full [60,300):** NIS mean 6.612 passes, **NIS tail 0.00567 > 0.005 fails**; NEES mean
  47.427, tail 0.462 fails. **Outage window [120,180):** NIS n=0 (no GNSS updates); NEES mean
  65.159, tail 0.698, within 0.95 0.155 → fails. **Post [180,300):** NIS mean 6.542, **tail 0.00617
  > 0.005 fails**; NEES mean 37.288, tail 0.361 fails. Other windows fail NEES (means 37.5–50.0).
- **Original v0.5 stronger-gate failure is preserved prominently** (D032 final; D038 failed/closed;
  no covariance-consistency claim; no retuning). My recomputation matches every window exactly
  (all n, means, tails, NEES-within fractions).
- **Report wording minor (m-14):** the report's "NIS pass" column marks outage full/post as True
  although only the NIS **mean** passes there (tail fails); §6 should split mean/tail and state
  the original v0.5 outage failure includes NIS-tail; the aggregate real-consistency scope
  (qualified five) also needs clarification (m-14 item 3–4).

## 6. Real-pilot primary (secondary/limited; i2Nav-Robot)

Source: `real_fully_aided_summary.json` (`602b1581…`), `real_fully_aided_metrics.csv`
(`7c15add2…`), `run_info_real_fully_aided.json` (`bb7bbda9…`); 6 × 300 s windows, 60 s burn-in,
qualified five + `building00` stress descriptive. I recomputed every gate via
`M.real_aided_gate`, matched every CSV row to the summary, recomputed the qualified-five
NIS/NEES aggregate, and verified metadata/R/lever/window counts.

- **Qualified conventional:** passes 4/5 (`building02`, `street00`, `street01`, `street02`);
  fails `playground00` on attitude only (0.8289 rad; 2D 0.127 m, other checks pass). Qualified
  gate overall **FAIL**.
- **Qualified learned:** fails **all five** on attitude only (0.0763 / 0.0977 / 0.0620 / 0.1549 /
  0.0541 rad > 0.04); position/velocity/3D/max/slope/finiteness checks pass. 2D 0.166 / 0.070 /
  0.111 / 0.189 / 0.139 m; qualified gate overall **FAIL**. The learned tracking-only
  precondition is therefore not met.
- **Stress `building00` (MM/INS, descriptive only):** fails 2D/3D/vel/att/max for both
  (conv 2.042 m, learned 3.651 m); not part of pass/fail; excluded from the qualified aggregate.
- **Conventional real NIS/NEES (qualified five; n=1200, 9-D NEES n=60,010):** NIS mean **61.60**
  (band 4.5–7.5; tail 0.213), 9-D NEES mean **4394.77** (band 6.75–11.25; tail 0.877; within 0.95
  0.068) → **FAIL**; per-sequence NIS 2.95–379.81, NEES 112.8–21420.6 (playground00 drives max;
  `building00` descriptive excluded from aggregate). Consistent with static-R/correlated-reference
  limitations; no covariance-validation claim; no retune.
- **`playground00` conventional attitude anomaly:** yaw error ~0.66 rad mean / 0.83 RMS while
  position is 0.127 m; primary R is the pre-registered full 6×6 with tiny `R_vv` from p95
  GNSS/INS residuals (`R_sigma_pos` ~0.009–0.027 m). S1 diagonal R still fails attitude (0.790 rad);
  S2 `R_vv×10^6` fixes it (0.0159 rad; 2D 0.028 m; qualified PASS). This is a **limitation of the
  pre-registered primary R**, not a retune; primary remains unchanged; learned not run in S1/S2.
- **D037-B / real outage:** conditions not met (learned tracking gate failed); **not run**;
  `gate_qualified_real_pilot_outage_under_current_protocol=false`, `exploratory_d037_b=false`;
  no `real_outage_summary.json` or outage artifacts; D037-B conditional approval remains not run.
- **Limitations (should stay prominent in final claims):** correlated OEM7 reference (not
  independent truth; `primary_independent_evidence=false`), positions-only GNSS with causal
  backward-difference velocity, static R not representing cross-time correlation, pilot-scale
  30-D model, mirror subset/licence caveats (D030/D031); real pilot is secondary/limited.

## 7. S1/S2 sensitivities and S3 omission

- **Compliance:** conventional-only (`conventional_only=true`, `learned_filter_run=false`,
  `primary_claim=false`, `learned_filter_note` records not-run); separate outdirs and filenames
  (`real_fully_aided_sensitivity_{s1_diag_r,s2_pos_only}_{summary,metrics}.json/csv`,
  `run_info_real_fully_aided_sensitivity_*`); no primary summary/metrics file in either dir; no
  learned NPZ; six sequences; qualified-five gates recomputed; primary hashes untouched.
- **R structures (independent check on street00 and all sequences):** S1 zero cross blocks with
  identical R_pp/R_vv to primary; S2 R_pp and R_pv identical to primary, R_vv×1e6, PD. Matches M-3
  implementation; learned 9×6 untouched.
- **Results:** S1 qualified gate **FAIL** (playground00 attitude 0.790 rad; four pass);
  consistency **FAIL** (NIS 36.42, NEES 2640.76, tail 0.773). S2 qualified gate **PASS** all five
  (playground00 2D 0.028 m, attitude 0.0159 rad; `building00` stress still fails); consistency
  **FAIL** (NIS 0.487 too low, NEES 188.64, tail 0.766). S2 PASS is a conventional-only secondary
  sensitivity; it does not change the primary or the learned result.
- **S3:** omitted per lead-approved D044; run metadata/summary record `omitted_per_D044`; no S3
  artifacts/results.

## 8. Plots and grey/red/blue/no-covariance contract

- **18 PNGs** present in `artifacts/verification/mc/plots/` (all hashes match
  `gate_v_summary.json`): six conventional and six learned component plots (outage + fully-aided),
  NIS/NEES histograms/time series (conventional only), primary-endpoint boxplot, paired
  differences (distribution + per-trajectory), reacquisition. (Report §9's "25 PNGs" is a
  report-only count error — m-14 item 1; actual 18.)
- **Contract verified visually and in code:** light-grey individual runs; blue empirical 1σ; red
  claimed 1σ only for conventional; learned plots show grey + blue only and the explicit "No
  covariance P … no claimed 1-sigma, NEES or consistency claim" annotation; no learned NIS/NEES
  plot; plot module refuses claimed sigma for learned; conventional-only consistency plots;
  citation present; reacquisition caption dynamic (0/50 censored).
- **Layout fix:** title/caption overlap and footer clipping fixed in `plot_mc.py`; plots
  regenerated from the same result data; **no result JSON/CSV edits** (hashes unchanged; verified).
- I inspected `mc_conventional_position.png`, `mc_learned_position.png`,
  `mc_learned_position_fully_aided.png`, `mc_primary_endpoint_boxplot.png`,
  `mc_paired_differences.png`, `mc_reacquisition.png`, `mc_conventional_nees_time.png`; they
  accurately show the negative result and the no-covariance contract.

## 9. Findings

### Critical / Major
**None.**

### Minor
- **m-13 (closed):** stale pre-activation wording. Verification fixed `run_real_pilot.py` primary
  label (`real_pilot_fully_aided_primary_Gate_C_accepted_D049`), `consistency_windows.py` active
  v0.6/D049/D039 notes, `mc_metrics.py` notes for future runs, status headers in
  `final_run_plan.md` / `data_preparation_status.md` / related reports, and tests; legacy
  `proposed/unless approved/not in force` note embedded in the already-written
  `fully_aided_sim_summary.json` was **not** edited and is explicitly superseded in report §10 by
  D039 record `671960ef…`, activation `3b15510c…` and D049, with the original v0.5 result and CI
  still reported. Plots regenerated; result JSON/CSV untouched. **Closed.**
- **m-14 (CLOSED; report-only; owner verification; commit `62c5358`; report SHA `727975f1…`):**
  1. §9 "25 PNGs" → **18 PNGs** (actual count and `gate_v_summary.json`).
  2. §7/§8 S2 `playground00` attitude **0.0162 rad** → **0.0159 rad** (actual 0.015912).
  3. §6 "NIS pass" column marks outage full 60–300 (tail 0.0057) and post 180–300 (tail 0.0062)
     as pass; only NIS **mean** passes there (`nis_pass_tail=false`; `tail_max=0.005`). Split
     mean/tail and note the original v0.5 stronger-gate failure includes the outage NIS tail.
     Also adjust "NEES ~2.3–2.6×" wording (full windows 2.33×/2.53×; outage window 3.48×; post
     1.99×; other windows 2.0–2.7×).
  4. §6 real-consistency: state aggregate is qualified five only (NIS n=1200, NEES n=60010;
     `building00` excluded/descriptive); per-sequence range includes `building00`; `playground00`
     drives the NEES maximum.
  5. Optional: label historical "pending critic activation re-audit" lines in
     `data_preparation_status.md` as historical/superseded by D049.
  **Closure evidence (re-audited):** report SHA `727975f1…`; commit `62c5358` changed only
  `verification_report.md` and `data_preparation_status.md`; §6 table now splits NIS mean/tail
  pass (outage full 0.0057 and post 0.0062 fail; footnote records summary n=9050/tail 0.00564);
  NEES wording ~2.0–3.5×; real-consistency scope qualified-five only (n=1200/nees_n=60010;
  `building00` excluded; playground00 max; street00 min); §9 "18 PNGs"; S2 0.0159 rad; historical
  labels applied (`data_preparation_status.md` L252; one optional historical line at L270 still
  reads as pre-D049 narrative inside the historical §10 record — cosmetic, superseded by the
  final header/D049; not a blocker). No result JSON/CSV/figdata/NPZ/plot data changed; my probe
  re-checked hashes and report text (**93/93 checks pass**).

## 10. Independent evidence and exact commands

- `PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_gate_v_audit.py` →
  **93/93 checks pass** (`artifacts/critic/probe_gate_v_audit.log` / `_summary.json`). It
  recomputes: run metadata/two-step gate; fully-aided aggregates/no-drift/PD/pair integrity/figdata;
  outage pair fairness/interface/bootstrap/win/secondary/cluster/figdata; all-50-trial consistency
  windows; plot files/contract; real-pilot gates/CSV/consistency/limitations/D037-B; S1/S2
  structures/gates/labels/outputs; m-13 code/tests; m-14 report-text/no-data-change checks; and
  runs `pytest verification/tests -q -rs` (**69 collected; 68 passed, 1 state-aware skip**).
- Independent checks were also recorded for the frozen Gate V evidence: all summary hashes in
  `gate_v_summary.json` match files; plot hashes match; `run_info` git commits match; no
  verification seeds consumed outside the final 50 pairs.
- Key hashes: fully-aided summary `7fd58c14…`, outage summary `5135b0d5…`, paired CSV `2194c1e6…`,
  consistency windows `b351f8fa…`/`b21b8a35…`, real primary summary `602b1581…`, real primary CSV
  `7c15add2…`, S1 summary `be8a4a92…`, S2 summary `df11093f…`, gate summary `355a67a4…`.

## 11. Gate V recommendation and handoff

**Recommendation: ACCEPT Gate V.** m-14 is closed (report SHA `727975f1…`, commit `62c5358`;
report-only; no reruns/changes to results). Conditions/limits carried forward:

1. Preserve the primary negative result exactly (conv 19.955 vs learned 36.145 m; paired +16.189
   m, CIs above; 13/50 wins) and the D050 framing — negative for this pilot-scale 30-D model under
   OOD 60 s outage/300 s horizon; not a refutation of the paper's paper-scale claim. No claim that
   learned outperforms conventional in the primary; no post-hoc change.
2. Report conventional NEES failure prominently (43.67 full; 65.16 outage window; NIS tail fails
   in outage full/post) and make no baseline covariance-consistency claim; D032 final, D038
   failed/closed.
3. Report real-pilot as secondary/limited and negative: learned 0/5 qualified attitude pass,
   conventional 4/5 (playground00 attitude, tied to pre-registered R_vv; S2 fixes it but is a
   sensitivity), conventional consistency failure, correlated OEM7 reference, no gate-qualified
   real-pilot outage, D037-B not run.
4. S3 omitted per D044; learned not run in S1/S2; no 31-D 50-pair run; no learned covariance/NIS/
   NEES claim.
5. Gate M (task-6, nav-engineer + critic) remains for the mechanism explanation, training
   adequacy/OOD quantification, learned-vs-true IMU-error analysis, gain/bias comparison, and
   data-sufficiency conclusion; final synthesis (orchestrator) and final claim/limit review
   (critic) follow Gate M. Any larger retraining/follow-up requires a separate lead-approved
   pre-registered protocol after Gate M.

*End of Gate V audit report.*
