# Critic Gate M independent audit — mechanism evidence, D050 assessment, and final-claim/limit review

**Author:** `critic` (independent; read-only with respect to production code, data, checkpoints,
verification/AI/mechanism artifacts; audit evidence under `artifacts/critic/**`). **Date:**
2026-12-21 (Asia/Singapore). **Status:** **Gate M mechanism evidence/verdicts PASS; Gate M
acceptance recommended.** No Critical or Major finding; no reruns needed. **m-15 CLOSED**
(nav commits `87ad704`/`669e646`/`af21545`/`4e20aab`); **m-16 applied except final acceptance/finalization steps**
(final report draft `6b2df319…`; finalization instructions in §9.2, to be verified before release).

**Audited State:** Gate M code scope commit `fae7ccc`; evidence commit `235cec7`; manifest
refresh `ed20a45`. Deliverables reviewed:
- `docs/nav_gate_m_mechanism.md` SHA-256 (final, m-15 corrected + errata/analyzer reference)
  `f8741b11e14956a29daa5688dadc8537110a27021ac1aeb673adb5106985fa40`;
- `artifacts/logs/nav_gate_m/mechanism_evidence.json` SHA-256
  `53dab75b6b1733cd8278c5db72f9902eea1ef6ba96b1e5594d769c50fc3b0449`;
- `artifacts/logs/nav_gate_m/mechanism_verdicts.json` SHA-256 (m-15 corrected)
  `3fb603e5a1fbd2ae577f2d02218f6620f4411a1b064058b3b4218abc725553d6`;
- `artifacts/logs/nav_gate_m/final_manifest.json` SHA-256 (final refresh with m-15 errata)
  `f17412e2bc1745ce495aebf90b5c3f46a4a5c9b2e37af5afe9ef5a6c35bc4d8b` (**81/81 listed files
  match** current bytes); `run_manifest.json` refreshed to `3d4c7d3d…` with the corrected
  `matrix_stdout.log` entry and a maintenance note; `m15_erratum.json` SHA-256
  `fff287280ad5287208292f10967b59aa7c8ea1dfa869e6706953bc455313ab58` preserves the original
  discrepancy and corrections; commits `87ad704`/`669e646`/`af21545`/`4e20aab`;
- `docs/nav_gate_m_task6_protocol_addendum.md` v2 SHA-256 `e82f17c4…`; `docs/nav_gate_m_plan.md`
  SHA-256 `fb1c3150…`; frozen analysis `d9ab16c6…`; hook `src/dlkf/nav/runners.py` `39adf1c1…`;
  tests `tests/test_nav_learned.py` `78fa1401…`; analysis script `scripts/nav_gate_m_analyze.py`
  `4cbfa8f8…`.
- **Final report drafts reviewed:** `2942757d…` (m-16 findings raised) and `6b2df319…`
  (m-16 fairness/clarity edits applied; final hash after acceptance/citation finalization to be
  recorded in the Gate M acceptance record and verified in §9.2).

**Independent evidence:** all 20 diagnostic raw NPZ/JSON runs (`artifacts/logs/nav_gate_m/raw/`),
datasets/inits (`datasets__*.npz`, `inits__*.npz`), reproduction files, manifests, test logs and
`mechanism_evidence.json` were re-read/recomputed with my own scripts (not relying on nav's
analyzer); numbers below are my recomputations unless stated.

## 1. Overall verdict

**Gate M mechanism evidence and D050 assessment PASS the critic audit; recommend Gate M
acceptance.** The mechanism report is honest, well-scoped, quantitatively supported, and preserves
the frozen Gate V primary and real-pilot results exactly. **No Critical and no Major finding.**
**m-15 is closed**; m-16 fairness/clarity edits are applied and only final acceptance/finalization
steps (hash citations, pending→accepted wording, final report SHA, lead approval) remain (§9.2).

The evidence supports the revised, evidence-driven cause ranking:
1. **Primary structural cause:** the 9-state learned shell has no bias states, and its trained
   gain/correction are effectively static and far too weak to cancel the simulated D029 total IMU
   bias (learned correction RMS 0.00145 m/s² accel / 2.8e-5 rad/s gyro vs true total bias
   0.0229 / 2.35e-4; residual/true 1.025 / 1.066 vs conventional 0.639 / 0.804). The K_init
   control already shows a structural fully-aided deficit (0.692 vs 0.215 m).
2. **Major contributor:** pilot-scale training/objective/selection (1.667 h, 80 epochs/160 steps,
   60 s t=0 windows, 10–30 s outages; unweighted position-dominated selection with tiny attitude
   loss and ~60× adaptive attitude underweighting; component minima at different epochs).
3. **Amplifier:** D035 OOD (300 s horizon / 60 s outage / late manoeuvres). Learned is **already
   worse in-distribution** (8.72 vs 6.13 m mean at 120 s/30 s) and structurally worse fully aided;
   OOD raises both filters' errors and widens the absolute gap (+2.59 m mean at 120 s → +13.48 m at
   300 s).
4. **Held outage correction is not the primary cause:** normal−zero_held changes outage 2D by
   −0.32 m mean (normal slightly better; range −1.37..+1.27 m), attitude +0.0003 rad, velocity
   −0.021 m/s. Learned gain adaptation is the main beneficial learned component (K_init/freeze_gain
   173.80–176.14 m outage vs 39.76 m), but it does not reach conventional D032.
5. Baseline deficiency is context, not cause: D032 is NIS-consistent (6.55) but NEES-failing
   (43.67, tail 0.412) with high bias Q; it still outperforms the pilot learned filter.
6. **Implementation/leakage defect excluded** by exact/no-hook reproduction, hook checks, zero
   outage policy calls, hidden freeze, seed/hash isolation, input isolation and 116 passing tests.

D050 framing and the proposed claim/limit wording in mechanism report §7 / verdicts are approved
in substance: the result is an honest negative for **this pilot-scale 30-D model under the OOD
60 s outage / 300 s horizon protocol**, not a refutation of the paper's paper-scale claim; the
six-seed comparisons are descriptive/unpowered and the 50-pair Gate V primary remains
authoritative; no retraining/tuning/architecture swap/31-D/50-pair/verification-seed run; any
scale follow-up requires a separate lead-approved, pre-registered protocol.

## 2. Freeze, scope, seed and provenance checks (verified)

- **Code scope frozen:** `git diff fae7ccc..HEAD` for `runners.py`, `test_nav_learned.py`,
  addendum v2, `nav_gate_m_run.py`, `policies.py`, `metrics.py` is empty; raw run code signatures
  are identical (`462a5004…`). Analysis script/report/evidence were added after execution; no hook
  or definition edits after the first run.
- **Only approved scope:** code changes are the default-off hook + its tests; no edits to nav
  defaults/configs/checkpoints/verification/AI files. Frozen hashes unchanged: Gate V report
  `727975f1…`, Gate V summary `355a67a4…`, best checkpoint `611d1e98…`, initial checkpoint
  `39938e6e…`, D032 config `62ef439f…`, learned config `2e92cc28…`, sim config `f73f13ac…`, live
  protocol `1c4f8064…`.
- **Seeds/data:** only primary pairs `(9601,9701)…(9606,9706)` in all datasets (`geometry_seeds`,
  `trial_seeds` arrays) and all 20 raw runs; no secondary `9004–9008` and **zero** verification
  seeds (`10000–10004`/`20000–20049`). Same dataset/init hashes across all variants within each
  protocol; identical active masks/call counts (301 fully aided, 241 at 300 s outage, 91 at
  120 s/30 s) and paired same-seed conventional D032.
- **Labels/layout:** every Gate M output carries `diagnostic_not_gate_v=true` and
  `DIAGNOSTIC — NOT GATE V`; outputs only under `artifacts/logs/nav_gate_m/`; no writes to
  `artifacts/verification/**`, checkpoints, configs, verification or AI files.
- **Manifests:** `final_manifest.json` **81/81** file hashes match current bytes; key hashes match
  report/evidence/verdicts/hook/addendum/plan/frozen analysis. One stale entry in
  `run_manifest.json` (`matrix_stdout.log` recorded as 0 bytes; actual 1695 bytes/`5a59b52c…`) is
  superseded by `final_manifest.json` (m-15 item 1).
- **Tests/logs:** `full_pytest.log` = **116 passed in 69.47 s** (nav 73 incl. 2 hook tests + 43
  AI; my independent run earlier: 116 passed in 72.61 s); `nav_gate_m_tests.log` = 73 passed;
  `selftest.log` all checks pass; hook tests verified default/no-hook and outage-only zeroing.

## 3. Reproduction and hook verification

- **Reproduction gate:** learned_normal/K_init at 300 s/60 s and 120 s/30 s match the pre-hook AI
  analogs **exactly** (40.84803395021201, 186.20983832013897, 9.432443424556645,
  29.27342609469282 m); fully-aided 300 s matches within 1.2–1.3e-5 relative (0.6396667 vs
  0.6396592; 0.6919403 vs 0.6919311), far inside the pre-registered 2% tolerance; ordering checks
  pass. The AI per-run `pos2d_rms` convention is per-axis RMS (1/√2 of total-2D RMS); after
  normalization, per-seed values match to ~1e-16 (outage) and ≤5.2e-5 (fully aided). This closes
  the no-hook/default-path reproduction check.
- **Hook integration (all `zero_held_correction_at_outage` runs):** 3000 zeroed IMU steps at
  `[120.02, 180.0]` s and 1500 at `[60.02, 90.0]` s; zero policy calls inside any outage; hidden
  state frozen across the outage and causally chained; post-outage correction resumption matches a
  one-step normal propagation; conventional runs have no policy calls. These match my pre-execution
  review and the addendum.
- **Input isolation/leakage:** filters receive only IMU, GNSS PV/valid/mask, data-only initial
  state and frozen checkpoint; truth/bias arrays are scoring/analysis only; no truth enters policy
  inputs/features; existing D005/D007/Gate A/critic audits remain applicable; no new input path.

## 4. Intervention matrix — independent recomputation (six dev seeds; descriptive)

All values below recomputed from raw NPZ (mean = mean of per-seed RMS; aggregate = pooled RMS);
every value matches the report/evidence.

**300 s outage [120,180):**

| variant | mean 2D (m) | aggregate 2D (m) | mean attitude (rad) | conventional wins vs variant |
|---|---:|---:|---:|---:|
| learned_normal | 39.76 | 40.85 | 0.01769 | — |
| K_init | 176.14 | 186.21 | 0.02932 | 6/6 |
| freeze_gain | 173.80 | 183.80 | 0.03088 | 6/6 |
| zero_correction | 40.32 | 41.55 | 0.01635 | 4/6 |
| zero_held_correction_at_outage | 40.09 | 41.26 | 0.01736 | 4/6 |
| zero_policy | 955.81 | 1041.12 | 0.02922 | 6/6 |
| conventional D032 | **26.29** | **27.25** | **0.00782** | — |

Paired vs learned_normal (2D mean): K_init +136.37; freeze_gain +134.04; zero_correction +0.56
(2/6 wins); zero_held +0.32 (2/6); zero_policy +916.05; conventional −13.48 (median −20.02,
range −27.18..+7.89; 4/6 conventional wins).

**300 s fully aided [60,300):** mean/aggregate 2D: learned 0.6395/0.6397; K_init 0.6918/0.6919;
freeze_gain 0.6917/0.6919; zero_correction 0.6395/0.6397; zero_policy 2641.99/2809.03;
conventional **0.2147/0.2150** (conventional wins 6/6, paired mean −0.425 m). Attitude mean
(aggregate): learned 0.01617 (0.02040); K_init 0.03249; freeze_gain 0.03465; zero_correction
0.01469 (0.01787); conventional 0.00417 (0.00423).

**120 s/30 s in-distribution:** mean/aggregate 2D: learned 8.72/9.43; K_init 26.96/29.27;
freeze_gain 26.91/29.30; zero_correction 8.78/9.42; zero_held 8.72/9.45; zero_policy 152.26/157.75;
conventional **6.13/6.94** (conventional wins 5/6; paired mean −2.59 m). Learned is worse
in-distribution; OOD amplifies an existing gap.

## 5. Required quantifications — verified

- **True IMU bias / residual (body FRD, `e = true total bias − applied correction/estimate`):**
  outage true total bias RMS accel 0.0229 m/s², gyro 2.35e-4 rad/s (component means: accel const
  0.0196, GM 6.7e-5, step 0.0093; gyro const 2.27e-4, GM 1.9e-5, step 1.28e-4); learned correction
  0.00145 / 2.8e-5 (≈6%/12%), residual/true **1.025 / 1.066**; conventional estimates 0.0248 /
  2.17e-4, residual/true **0.639 / 0.804**. Fully aided: learned 1.024 / 1.029 vs conventional
  0.597 / 0.497; temporal correlations learned 0.106 / −0.014 vs conventional 0.239 / 0.381.
  All recomputed exactly. The boundary t=120.0 pre-outage sample for zero_held is negligible and
  not quoted; optional convention note (m-15 item 4).
- **Drift prediction (open-loop, outage):** learned observed vs predicted change RMS — attitude
  0.00825 vs 0.01162 (corr 0.872), velocity 2.11 vs 1.42 (0.958), position 41.87 vs 26.20 (0.927);
  conventional 0.00510/0.00546 (0.893), 1.40/0.93 (0.843), 27.12/16.36 (0.799). Residual dynamics
  capture the shape but underestimate magnitude; fully-aided open-loop attribution explicitly not
  used. Verified.
- **Gain:** learned gain time std ~6e-7 (mean), max 1.6e-6; correction std ~5e-7; mean |c| per axis
  [0.00080, 0.00056, 0.00108; 2.0e-6, 1.4e-5, 2.4e-5]; learned gain diag 0.902/0.952, deviation RMS
  from K_init 0.021 (max 0.075), attitude rows small; K_init diag 0.973/0.990 with zero attitude
  rows and zero correction; conventional 15×6 gain described only descriptively with explicit
  no-15→9-mapping caveat. Verified.
- **Outage decomposition/start state:** pre-aided mean 2D 0.609 vs 0.216; start mean 2D 0.694 vs
  0.135, attitude 0.0123 vs 0.0046, velocity 0.0809 vs 0.0401; end mean 2D 97.53 vs 65.42,
  attitude 0.0227 vs 0.0110, velocity 4.34 vs 2.92; end−start mean 2D growth 96.8 m learned, 65.3
  conventional, 395.6 K_init, 1003.1 zero_policy; measured held/aided/total correction effects as
  in §4. Verified.
- **Attitude growth/early transient:** windows 60–120/120–240/240–300: learned 0.01036 → 0.01986
  → 0.02773 rad (growth +0.01737); conventional 0.00558 → 0.00366 → 0.00370 (−0.00189); K_init
  0.02022 → 0.03367 → 0.04402; zero_correction 0.00947 → 0.01756 → 0.02389. Early 0–60 s: learned
  2D 0.636 m/attitude 0.00454 rad vs conventional 0.272 m/**0.03624 rad**; the conventional early
  attitude transient resolves by 60 s (0.0056 rad at 60–120) and is outside the pre-registered
  60–300 s scoring window. Verified; the mechanism report states this; final report should add it
  (m-16 item 1).
- **Training adequacy/objective:** 100×60 s t=0 windows = 1.667 h, 80 epochs/160 steps, batch 50,
  outage augmentation from epoch 40 (10–30 s), 120 s/30 s validation, paper-scale 8 h/500 epochs
  not run; best unweighted epoch 69 (0.82877) vs component minima at different epochs; loss
  components position 0.791, velocity 0.0376, attitude 4.48e-5; ~60× adaptive attitude
  underweighting documented in AI diagnostics (`docs/ai_api.md`, `gate_a_report.md`). Verified.
- **Baseline/D032:** NIS 6.55/tail 0.00332 pass; 15-D NEES 43.67/tail 0.412 fail; outage-window
  NEES 65.16; D038 failed; D032 final. Verified against Gate V report/evidence.

## 6. Verdicts and D050 framing

H1 (pilot training + OOD) **partially supported/major contributor, not sole cause**; H2 (no bias
states/static correction) **supported**; H3 (weak/static gain + attitude/selection) **supported**;
H4 (held correction causes loss) **not supported**; H5 (learned correction helps fully aided)
**not supported / neutral-to-adverse for attitude**; H6 (baseline deficiency explains loss) **not
supported as cause**; H7 (implementation/leakage) **excluded**. Cause ranking (structural primary;
training/objective major; OOD amplifier; held correction minor; baseline context; implementation
excluded) is supported by the data and is properly qualified as six-seed descriptive/unpowered
evidence. D050 framing and mechanism report §7/verdicts claim wording are approved in substance:
no paper-scale refutation, no real-world/BNO055 claim, no retraining as correction, 50-pair
authoritative, any scale follow-up requires separate pre-registered lead approval.

## 7. Findings

### Critical / Major
**None.**

### Minor — mechanism report/evidence (m-15; **CLOSED**; owner nav-engineer; report/metadata only; no reruns)
1. `run_manifest.json` records `matrix_stdout.log` as 0 bytes/`e3b0c44…`; actual is 1695
   bytes/`5a59b52c…`. `final_manifest.json` has the correct hash (and all 80 files match).
   Refresh `run_manifest.json` or add a note that its stdout entry is point-in-time and
   `final_manifest.json` supersedes it.
2. H5/§2.2 "freeze_gain is not better than K_init": actual outage mean 173.80 vs 176.14 m
   (slightly lower/better; aggregate 183.80 vs 186.21), fully aided equal (0.6917 vs 0.6918;
   agg 0.6919), attitude worse (0.03465 vs 0.03249). Reword to "no material improvement (outage
   slightly lower, fully aided equal, attitude worse)".
3. Add a §2 convention footnote: "mean = mean of per-seed RMS; aggregate = pooled RMS"; the
   narrative start/end/pre values are means (e.g., end 97.53/65.42 mean vs 133.33/67.11 aggregate;
   fully-aided 0.6395 mean vs 0.6397 aggregate). Tables label both; footnote removes ambiguity.
4. Optional technical note: zero-held effective-correction series zeroes `(120,180]`, so the
   `[120,180)` residual window includes the t=120.0 pre-outage boundary sample (tiny ~2.7e-5
   accel RMS); negligible and not quoted, but state convention if zero-held residual ratios are
   ever quoted.
5. After any mechanism-report/verdict edits, refresh `final_manifest.json` and its key hashes so
   the manifest continues to match current bytes.

### Minor — final report (m-16; owner orchestrator; report-only; **items 1/3 applied; finalization steps pending**)
1. **Add the conventional 0–60 s attitude transient and scoring-window note** in §5.4/§7:
   conventional early attitude 0.03624 rad vs learned 0.00454 rad, resolving to ~0.0056 rad by
   60–120 s, outside the pre-registered 60–300 s scoring window. The mechanism report states this;
   the final report currently omits it, which is material for fair interpretation.
2. **Update pending/critic-audit statements after Gate M acceptance:** header status/DRAFT,
   §0 Q1 "critic audit pending", §5.4 heading "(critic audit pending)", §5.4 item 7 "independently
   audited by critic probes", §8 "critic mechanism/final-claims review pending" → cite this audit
   (`docs/critic_report_gate_m.md` SHA) and the Gate M acceptance record; update mechanism
   report/evidence/verdicts/final_manifest hashes if nav edits change them; record the final
   report SHA in the acceptance record.
3. **Clarity/wording:** consider "multi-cause (predominantly structural + pilot-training; OOD
   amplification)" instead of "overdetermined"; "NEES inconsistency ... due to the unmodelled
   on/off step bias" → "consistent with"; table note `zero_held_correction_at_outage` fully-aided
   "—" = outage-only variant not run (identical to learned_normal through the aided phase); add
   `scripts/nav_gate_m_analyze.py` and `mechanism_verdicts.json` references in §8 as appropriate;
   keep 116 nav+AI / 69 collected (68 passed + 1 state-aware skip) counts (verified).
4. No substantive claim/limit changes otherwise: primary negative preserved; real pilot
   secondary/limited & negative; D050 framing; no learned covariance/baseline consistency claim;
   D037-B not run; S3 omitted; 31-D not 50-pair; no retraining.

## 8. Gate M acceptance recommendation and final-report handoff

**Recommendation: ACCEPT Gate M.** m-15 is closed (refreshed hashes recorded in §9.1). The Gate V
primary and real-pilot results remain frozen; task-6 can complete after acceptance. Final report
release requires only:
- orchestrator finalization per §9.2 (current m-16 edits applied): replace stale mechanism
  report/verdicts/final_manifest hash citations with the m-15 hashes, cite this audit and the Gate
  M acceptance record, update pending→audited/accepted status wording, set FINAL after lead
  approval, and record the final report SHA in the acceptance/lead record;
- critic re-check of the final report claims/limits and final SHA (confirmation recorded in §9.2).

**Evidence/commands:** independent recomputation scripts/notes in this audit used
`artifacts/logs/nav_gate_m/{raw,datasets__*.npz,mechanism_evidence.json,mechanism_verdicts.json,
final_manifest.json,reproduction_gate*.json,full_pytest.log,nav_gate_m_tests.log,selftest.json}`
and `docs/nav_gate_m_mechanism.md`; no Gate M artifact was modified by the critic.

## 9. Closure

### 9.1 m-15 closure — **CLOSED**

Verified nav commits `87ad704` (H5 wording, footnotes, boundary note, corrected
`run_manifest.json` `3d4c7d3d…` entry 1695 bytes/`5a59b52c…` + maintenance note), `669e646`
(manifest refresh), `af21545` (mechanism report final `f8741b11…` adding analyzer SHA
`4cbfa8f4…` and errata reference; plus `m15_erratum.json` `fff28728…` preserving the original
discrepancy) and `4e20aab` (final refresh `final_manifest.json` `f17412e2…`; **81/81 file
hashes match current bytes**; key hashes for report/evidence/verdicts/run_manifest/erratum/
analyzer/plan/addendum/hook/tests current). All five m-15 items verified:
1. run manifest stdout entry corrected/noted; final manifest authoritative;
2. H5/§2.2 freeze_gain wording now "no material improvement" with exact numbers (173.80 vs
   176.14 mean; 0.6917 vs 0.6918 fully aided; attitude worse 0.03465 vs 0.03249); verdicts match;
3. reporting-convention footnote added (mean vs aggregate);
4. zero-held `(lo,hi]` boundary convention note added;
5. final manifest refreshed and matched; errata preserve the original pre-correction hashes
   (report `5a81489e…`, verdicts `9c3275ec…`, run_manifest `82ecfeb8…`, final_manifest
   `dd07e888…`).
Code scope `fae7ccc` and addendum v2 `e82f17c4…` still have no post-run edits; no raw/result
values changed (evidence `53dab75b…` unchanged). **m-15 closed.**

### 9.2 m-16 verification and finalization steps

Final report `6b2df319…` verified: (i) conventional 0–60 s attitude transient (0.03624 rad vs
learned 0.00454; resolves to ~0.0056 rad by 60–120 s; outside pre-registered 60–300 s scoring)
added in §5.4 with fairness note; (ii) "overdetermined" → multi-cause (structural + pilot-training;
OOD amplification) in §0/§7; (iii) "due to unmodelled on/off step bias" → "consistent with" in
§4/§7; (iv) `zero_held` fully-aided "—" footnote added; (v) `scripts/nav_gate_m_analyze.py` added
to §8; (vi) test counts 116 nav+AI / 69 collected (68 passed + 1 state-aware skip) remain correct;
(vii) substantive claims/limits unchanged and consistent with mechanism evidence/D050.

**Remaining finalization edits (report-only; no claim changes) before release:** in
`docs/final_report.md`, replace stale hash citations with current values — mechanism report
`f8741b11…`, verdicts `3fb603e5…`, final manifest `f17412e2…` (evidence `53dab75b…` unchanged;
run_manifest `3d4c7d3d…`, m15_erratum `fff28728…`, analyzer `4cbfa8f4…` optional) —
in §5.4 heading and §8; update pending/critic-audit wording in header status, §0 Q1, §5.1, §5.4
heading/item 7, and §8 to "Gate M accepted" with this audit's SHA and the Gate M acceptance
record; set status FINAL after lead approval; record the final report SHA in the Gate M
acceptance/lead record. After these edits, send the final report SHA for critic confirmation of
claims/limits and hashes; no further substantive review is expected.

*End of Gate M audit report.*
