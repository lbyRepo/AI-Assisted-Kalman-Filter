# Gate V verification report — final 50-pair simulation, conventional consistency, real pilot, and sensitivities

**Author:** `verification-engineer` (independent verification). **Date:** 2026-12-21
(Asia/Singapore). **Status:** Gate V executed under D049 final Gate C acceptance; primary
simulation result frozen; real-pilot primary/S1/S2 complete; **no final-like/verification-seed
runs occurred before D049**. No tuning, rerun, architecture swap, or post-hoc threshold/window/
seed change. **The gate-qualified simulation primary is a negative result for the pilot-scale 30-D
model**: the conventional MBKF outperforms the learned DLKF in the 60 s outage. A machine-readable
extract is `artifacts/verification/gate_v_summary.json` (SHA-256
`355a67a435b63adf6c1dfcc30a48daf10ec5ca5d5fb42483b7a5676a729b5c44`).

## 1. Headline results

| Item | Result |
|---|---|
| Simulation 50-pair fully-aided gate | **PASS** for both filters under active v0.6 + D039 equivalence (conventional 2D 0.2231 m; learned 2D 0.6384 m) |
| Simulation 50-pair outage primary (2D RMS, 60 s outage) | conventional mean **19.955 m** (median 19.284); learned **36.145 m** (median 35.820) |
| Paired primary difference (learned − conventional) | mean **+16.189 m**, trial bootstrap 95% CI **[10.564, 21.873] m**, trajectory-cluster 95% CI **[9.637, 22.972] m**; win rate **0.26 (13/50)** |
| Learned vs conventional in outage | **learned is worse** in all five trajectory clusters; negative primary result preserved exactly (D050) |
| Conventional NIS/NEES (diagnostic under v0.6) | NIS mean 6.55 in band (4.5–7.5) but **NIS tail fails in outage full/post** (0.0057 / 0.0062 > 0.005); **NEES mean 43.67 fails** 11.25–18.75, tail >0.999 = 0.412; original v0.5 stronger-gate failure retained and prominent |
| Real-pilot primary (i2Nav, secondary/limited) | **qualified-five gates FAIL** (learned attitude RMS >0.04 rad on all five; conventional fails playground00 attitude); **conventional consistency FAILS** (NIS 61.60; NEES 4394.77, tail 0.877) |
| Real-pilot outage / D037-B | **NOT RUN**: no gate-qualified real-pilot outage; D037-B conditions not met (learned real tracking-only gate failed) |
| S1/S2 real-pilot sensitivities | conventional-only, separate outdirs: **S1** gate FAIL (playground00 attitude 0.790 rad), consistency FAIL; **S2** qualified gate PASS, consistency FAIL; S3 omitted per lead-approved D044 |
| Learned covariance/NIS/NEES | **none claimed** (no covariance P in DLKF; grey/blue only; covariance_check.required=false) |
| Claim scope | negative for **this pilot-scale 30-D model** under OOD 60 s outage / 300 s horizon (80 epochs; t=0-only 60 s training; D035); **not** a refutation of the paper's paper-scale claim |

## 2. Provenance, approvals, and frozen inputs

**Protocol and approvals (authoritative records; frozen target never edited):**

- Live `verification/protocol.md` = byte-identical frozen target
  `verification/protocol_drafts/V06_critic_review_1c4f8064.md`, SHA-256
  `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`; target never edited.
- `V06_protocol_acceptance.json` SHA-256 `2a92858a70afa98ff0ef7fae34ae18bc5ef2da7608b84d5a2b92909ba434f166`;
  `D039_no_drift_equivalence_approval.json` SHA-256
  `671960efc42bf65bb0dc8d9b29b12faeb210bd469cd3d9d1c05a1d0850b3d6ec`; `ACTIVATION_RECORD.json`
  SHA-256 `3b15510c6858d5cb45188686c7a63117621f094ad39e3540ac3cb02ad6892c02`;
  `D037B_exploratory_approval.json` SHA-256
  `5e2322d15611c83782e2632331e1ea547b33fcc1ecfbe873ba25f7d7ba4c9d5e`.
- D046 v0.6 acceptance, D047 D039 approval, D048 D037-B conditional approval, **D049 final Gate C
  acceptance** (commit `11999f0`; critic report `docs/critic_report.md` SHA-256
  `591bdb55…`, activation re-audit addendum `6ed8e622…`). The temporary `gate_c_accepted=true`
  activation-authorization safeguard in the V06 record/activation record is superseded by D049
  final acceptance; D049 is the final closure record. Activation ordering event (first attempt
  01:02:22 → rollback → clean activation 01:04:00) preserved in
  `verification/protocol_history/activation_attempt_20261221T010222/` and
  `activation_clean_20261221T010400/`; audited in D049; evidence in
  `verification/reports/gate_c_ordering_event_evidence.md`.

**Frozen inputs:**

- D032 final conventional baseline: `configs/nav_conventional.yaml` SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`; D038 failed/closed
  (result `artifacts/logs/nav_d038_result.json` SHA-256 `2a673a62…`; no validation run).
- Learned config: `configs/nav_learned.yaml` SHA-256
  `2e92cc282f6e47edc8bda2b2f8be01d8b479995bec6fd0ca36636c1dbf234bf0`.
- D040 primary 30-D checkpoint: `artifacts/checkpoints/ai/pilot_30d/best.pt` SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779` (2,152,252 params; 30-D
  input; CNN bypass). 31-D (`1042e59d…`) is **reported ablation/sensitivity only; no separate
  31-D 50-pair run**. D006 superseded by D040.
- AI config hashes (both recorded; checkpoint SHA authoritative; no refusal on comment-only
  difference): 30-D run-recorded `c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04`,
  current file `fe054418ba6af5de5e1b0e49c85ed4719be12d0af2c8eff96cf851b54089cd5c`; 31-D
  run-recorded `7e6d3717…`, current file `9f66056c…`; `ai_config_hash_trace` present in all run
  metadata/summaries. No config values changed; comments only.
- Gate A certified 2026-12-21 (`docs/reports/gate_a_certification.md`); data preparation and
  i2Nav mirror subset per `docs/data.md`, D030/D031 (correlated OEM7 reference; positions-only
  causal velocity; full 6×6 R with within-epoch p–v cross-covariance).

**Exact commands (as recorded in run_info; all with `cwd` = repository root):**

```bash
# 1) Simulation fully-aided 50 pairs (run_info created 01:10:48; git 9477f59, artifacts untracked)
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy checkpoint \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --admissibility-rule v0.6 --no-drift-rule equivalence \
  --batch-size 10 --outdir artifacts/verification/mc

# 2) Simulation outage 50 pairs (run_info created 01:13:43; --confirm-aided-gate; gate summary SHA 7fd58c14…)
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode outage --policy checkpoint \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --admissibility-rule v0.6 --no-drift-rule equivalence --confirm-aided-gate \
  --batch-size 10 --outdir artifacts/verification/mc

# 3) Windowed conventional NIS/NEES diagnostics and plots (generated after m-13 note closure)
python3 verification/scripts/consistency_windows.py --mc-dir artifacts/verification/mc --out-dir artifacts/verification/mc
python3 verification/scripts/plot_mc.py --mc-dir artifacts/verification/mc --out-dir artifacts/verification/mc/plots

# 4) Real-pilot primary, all six sequences (run_info created 01:19:08; git 3c63dd6)
PYTHONPATH=src python3 verification/scripts/run_real_pilot.py \
  --mode fully_aided --policy checkpoint \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt --outdir artifacts/verification/real_pilot

# 5) S1/S2 conventional-only sensitivities (separate outdirs; learned NOT run)
PYTHONPATH=src python3 verification/scripts/run_real_pilot.py --mode fully_aided \
  --sensitivity s1_diag_r --outdir artifacts/verification/real_pilot_s1_diag_r
PYTHONPATH=src python3 verification/scripts/run_real_pilot.py --mode fully_aided \
  --sensitivity s2_pos_only --outdir artifacts/verification/real_pilot_s2_pos_only
```

Run_info git commits: fully-aided `9477f59`; outage `3474085`; real primary `3c63dd6`; S1
`985ca06`; S2 `39d379b` (dirty=true because artifacts were untracked during runs; no source
changes during a run). The exact per-run `command`, `created_local`, config/checkpoint hashes and
gate-summary linkage are stored in each `run_info_*.json`.

## 3. Design and methods (as pre-registered)

- **Paired Monte Carlo design:** 50 unique trial seeds `20000–20049`, mapped 10 per geometry seed
  `10000–10004`; each pair gives both filters identical IMU noise, GNSS noise/outage realization,
  initial state and D029 turn-on bias draw. Seeds are verification-only (no training/model
  selection). 300 s sequences; 60 s artificial GNSS outage `[120,180)` s; scoring window
  `[60,300)` s; 50 Hz IMU, 1 Hz GNSS; data-only initialization; trajectories held out from
  training/model selection.
- **Two-step gate (M-2):** final-like `--mode both` is refused; fully-aided 50-pair runs first,
  reviewed, then outage `--mode outage --confirm-aided-gate` with a passing gate summary matching
  config/checkpoint/rule/approval hashes. Both steps use the same frozen primary 30-D checkpoint
  and D032 baseline.
- **Admissibility (active v0.6, §4.13):** tracking/error-floor, no-divergence, no-drift,
  half-split, per-run, max-error, finiteness, and half-split/no-drift checks for both filters;
  conventional NIS/NEES are **mandatory per-window conventional-only diagnostics**, not
  admissibility gates (original v0.5 stronger-gate failure still reported); conventional 15×15
  covariance must be finite and PD (`covariance_check`, m-5); the learned filter is not required
  to have covariance and no covariance/NIS/NEES claim is made for it.
- **D039 no-drift equivalence (active §4.12):** N/E axes; per-run OLS over `[60,300)` s;
  equal-weight mean of 50 slopes; trial-level seed `20261220` and trajectory-clustered seed
  `20261221` 95% CIs; pass iff `|mean| ≤ 0.002 m/s` and both CIs entirely within ±0.002 m/s;
  TOST alpha=0.025 one-sided; D-axis descriptive; frozen `e = true − estimate`. The original v0.5
  “CI contains 0” result and magnitude are always reported alongside.
- **Primary endpoint:** 2D position RMS during the 60 s outage, per trial; paired difference
  learned − conventional; paired win rate; 10,000-resample bootstrap CIs (trial seed `20261220`,
  geometry-cluster seed `20261221`). Secondary: 3D, final/peak 2D, velocity, attitude, reacquisition
  time, pre-outage aided error.
- **Conventional consistency:** NIS (6-D GNSS PV residuals) and NEES (15-D simulation; 9-D as
  recorded in real-pilot summary) with pre-registered bands (NIS mean 4.5–7.5; NEES mean
  11.25–18.75); full window `[60,300)` and sub-windows `[60,120)`, `[120,180)` outage,
  `[180,300)`, `[60,180)`, `[120,300)`. No baseline covariance-consistency claim.
- **Real pilot (secondary/limited):** i2Nav-Robot; 300 s windows; burn-in 60 s; data-only
  initialization; causal positions-only GNSS velocity; full 6×6 R (95th percentile) with
  within-epoch p–v cross-covariance; calibrated lever arm; qualified five
  (`building02, playground00, street00, street01, street02`); `building00` descriptive stress only
  (MM/INS truth); frozen learned 30-D checkpoint; conventional baseline; no tuning. Learned
  tracking-only gate requires per-sequence 2D≤1.0 m, 3D≤1.5 m, velocity≤0.25 m/s, attitude≤0.04 rad,
  max 2D≤10 m, half-split, N/E slope ≤0.01 m/s, finite. D037-B exploratory outage was
  conditionally approved (5e2322d1…) but gated on the learned real tracking-only gate; it was
  **not** run because that gate failed. No gate-qualified real-pilot outage exists under the
  protocol.
- **D031/M-3 sensitivities:** S1 = diagonal R (`R_pv=0`, same `R_pp`/`R_vv`); S2 = primary full R
  with velocity block `R_vv × 10^6` (`R_pp`/`R_pv` retained; symmetrised/PD-checked);
  conventional-only, fully-aided only, separate outputs, learned 9×6 interface unchanged and
  learned filter **not run**. S3 quality-screened GNSS omitted per lead-approved D044.

## 4. Simulation 50-pair fully-aided results

Source: `artifacts/verification/mc/fully_aided_sim_summary.json` (SHA-256
`7fd58c1492d36dffd214ed438c2c82236543240cc88b6ec640a4199fe07f6ec6`), `run_info_fully_aided.json`
(SHA `b0bb5b19…`), `fully_aided_trials.csv` (SHA `37d15436…`), 100 figdata NPZ files.
`n_trials=50`, `dev_smoke=false`, `admissibility_rule=v0.6`, `no_drift_rule=equivalence`,
`conventional_consistency_gate_required=false`.

| Metric | Conventional MBKF | Learned DLKF (30-D pilot) |
|---|---|---|
| Gate pass | **True** (all checks) | **True** (all checks) |
| 2D position RMS (aggregate) | 0.2231 m | 0.6384 m |
| 3D position RMS | 0.2813 m | 0.7821 m |
| Velocity RMS | 0.0544 m/s | 0.0905 m/s |
| Attitude RMS | 0.00456 rad | 0.02800 rad |
| Half-split | pass (0.2253 / 0.2209 m; threshold 0.4380) | pass (0.6366 / 0.6401 m; threshold 1.0550) |
| Covariance PD (m-5) | required=True, pass=True; min eig 4.2132e-10 (full and scored), all finite, 0 non-PD | required=False; no covariance claim |
| Min/max per-run/max-error/finite | all pass | all pass |
| NIS/NEES | mandatory diagnostic; see §6 | not applicable/no claim |

**No-drift (fully-aided; original v0.5 and D039 equivalence both reported):**

| Filter | Axis | mean slope [m/s] | Original v0.5 trial CI | Original v0.5 pass | D039 trial CI | D039 cluster CI | D039 pass |
|---|---|---|---|---|---|---|---|
| conventional | N | −1.019e-4 | [−2.635e-4, 6.544e-5] | True | [−2.635e-4, 6.544e-5] | [−1.387e-4, −6.513e-5] | True |
| conventional | E | +8.735e-5 | [−6.735e-5, 2.435e-4] | True | [−6.735e-5, 2.435e-4] | [−4.059e-5, 1.936e-4] | True |
| learned | N | −1.667e-5 | [−1.166e-4, 8.360e-5] | True | [−1.166e-4, 8.360e-5] | [−7.196e-5, 3.863e-5] | True |
| learned | E | +3.952e-5 | [−8.207e-5, 1.587e-4] | True | [−8.207e-5, 1.587e-4] | [−8.113e-5, 1.525e-4] | True |

Magnitudes are far below the 0.002 m/s practical bound; the original v0.5 criterion and D039
equivalence both pass in this 50-pair run. The 6-seed D039 analog (E slope CI excluding 0 but
magnitude 3.96e-4 m/s) remains documented in `verification/reports/d039_sign_convention_note.md`;
the active rule and original criterion are both reported—no post-hoc change.

**Interpretation:** both filters pass the fully-aided gate; the learned 30-D pilot model already
has ~2.9× larger 2D error and ~6× larger attitude error than the conventional MBKF even with full
GNSS. This is a fully-aided quality difference, not an outage-only artifact, and is important
context for the outage result and Gate M mechanism investigation.

## 5. Simulation 50-pair outage primary and secondary results

Source: `artifacts/verification/mc/mc_outage_summary.json` (SHA-256
`5135b0d56051313f52e1e2520134184d8080ae73576c6d9cdb9138008fa119b0`), `run_info_outage.json`
(SHA `0fd25b2f…`), `outage_trials.csv` (SHA `ad6cd6a5…`), `mc_paired_trials.csv` (SHA
`2194c1e6…`), 100 figdata NPZ files. Outage run_info links the fully-aided gate summary SHA
`7fd58c14…`, identical 50 pairs/geometry/30-D/v0.6/D039 and `--confirm-aided-gate`; 0 policy calls
inside outage.

| Primary endpoint | Conventional MBKF | Learned DLKF | Paired difference (learned − conv) |
|---|---|---|---|
| Mean 2D RMS during 60 s outage | **19.955 m** | **36.145 m** | **+16.189 m** |
| Median 2D RMS | 19.284 m | 35.820 m | median +15.550 m |
| Trial bootstrap 95% CI of mean diff (seed 20261220) | — | — | [10.564, 21.873] m |
| Trajectory-cluster bootstrap 95% CI (5 clusters, seed 20261221) | — | — | [9.637, 22.972] m |
| Win rate (learned < conventional) | 37 wins | 13 wins | **0.26**; trial CI [0.14, 0.38]; cluster CI [0.16, 0.34] |

**By trajectory cluster (10 pairs each; all favor conventional):**

| Geometry seed | conventional mean 2D [m] | learned mean 2D [m] | mean diff [m] | learned wins |
|---|---|---|---|---|
| 10000 | 14.826 | 40.777 | +25.951 | 2/10 |
| 10001 | 30.425 | 35.106 | +4.681 | 3/10 |
| 10002 | 23.006 | 36.314 | +13.308 | 4/10 |
| 10003 | 17.017 | 41.265 | +24.248 | 1/10 |
| 10004 | 14.503 | 27.261 | +12.758 | 3/10 |

**Secondary endpoints (all favor conventional; positive difference = learned worse):**

| Metric | Mean diff (learned − conv) | Trial 95% CI | Learned win rate |
|---|---|---|---|
| 3D position RMS | +16.869 m | [11.283, 22.507] | 0.24 (12/50) |
| Final 2D error | +38.654 m | [24.517, 52.645] | 0.26 (13/50) |
| Peak 2D error | +38.674 m | [24.554, 52.641] | 0.26 (13/50) |
| Velocity RMS | +0.809 m/s | [0.517, 1.099] | 0.24 (12/50) |
| Attitude RMS | +0.01247 rad | [0.00910, 0.01605] | 0.16 (8/50) |
| Reacquisition time | +1.42 s (mean) | [1.16, 1.68] | 0.02 (1/50) |
| Pre-outage aided 2D RMS | +0.418 m | [0.403, 0.432] | 0.00 (0/50) |

- Reacquisition medians: conventional **0.0 s**, learned **1.5 s** (means 0.18 s vs 1.60 s);
  censoring 0/50 for both; no censored reacquisition.
- Policy calls inside outage: **0**; learned correction/gain held (no DNN call or gain update in
  outage). Interface checks pass. 50 unique pairs matched; same 50 trial seeds/geometries as
  fully-aided.
- **Interpretation (D050 framing):** This is a negative result for the pilot-scale 30-D model
  under the OOD 60 s outage / 300 s horizon (80 epochs; t=0-only 60 s training; D035), not a
  refutation of the paper's paper-scale claim. The learned filter is worse in outage on every
  primary/secondary aggregate and in all five trajectory clusters; it also starts outage with a
  worse aided state. No rerun/retuning/architecture swap/post-hoc threshold change was made.
  Mechanism explanation is Gate M (task-6, nav-engineer + critic), not claimed here.

## 6. Conventional MBKF consistency diagnostics (NIS/NEES) — failure prominent

Conventional-only; the learned DLKF has no covariance P, no NEES, and no claimed 1σ/consistency
claim. Under active v0.6, NIS/NEES are mandatory per-window diagnostics, not admissibility gates;
the original v0.5 stronger-gate failure is preserved and prominent. No baseline
covariance-consistency claim is made.

Sources: `artifacts/verification/mc/fully_aided_sim_summary.json` (`conventional_consistency`),
`mc_outage_summary.json`, `consistency_windows_fully_aided.json` (SHA `b351f8fa…`),
`consistency_windows_outage.json` (SHA `b21b8a35…`); per-window values in the JSON.
Pre-registered bands: NIS mean 4.5–7.5; NEES mean 11.25–18.75 (15-D simulation).

| Simulation window | NIS n | NIS mean | NIS mean pass (4.5–7.5) | NIS tail >0.999 | NIS tail pass (≤0.005) | NEES mean | NEES tail >0.999 | NEES within 0.95 | NEES pass (mean 11.25–18.75 & tail ≤0.005) |
|---|---|---|---|---|---|---|---|---|---|
| Fully-aided full 60–300 s | 12,000 | 6.551 | True | 0.0033 | **True** | **43.675** | **0.412** | 0.415 | **False** |
| Fully-aided 60–120 | 3,000 | 6.751 | True | 0.0047 | True | 49.974 | 0.429 | 0.409 | False |
| Fully-aided 120–180 (no outage in aided run) | 3,000 | 6.695 | True | 0.0040 | True | 49.795 | 0.496 | 0.338 | False |
| Fully-aided 180–300 | 6,000 | 6.379 | True | 0.0023 | True | 37.465 | 0.362 | 0.456 | False |
| Outage full 60–300 s | 9,000 | 6.612 | True | 0.0057 | **False** | **47.427** | **0.462** | 0.371 | **False** |
| Outage window 120–180 s | 0 | — | — | — | — | **65.159** | **0.698** | 0.155 | **False** |
| Outage post 180–300 s | 6,000 | 6.542 | True | 0.0062 | **False** | 37.288 | 0.361 | 0.459 | False |

*NIS tail threshold is 0.005 (pre-registered). Outage-full NIS tail is computed on n=9000 in
`consistency_windows_outage.json`; the full-run `conventional_consistency` block reports n=9050
and tail 0.00564 — both exceed 0.005 and fail the tail test. NIS mean passes in all
GNSS-available windows; NIS tail passes the fully-aided full window (0.0033) but **fails the
outage full window (0.0057) and post-outage window (0.0062)**. The original v0.5 stronger-gate
failure therefore includes this NIS-tail failure in the outage run, in addition to the NEES
failure.*

- NIS mean is within the 4.5–7.5 band in all GNSS-available windows (6.38–6.75), and the NIS tail
  passes the fully-aided full window (0.0033); however, NIS tail **fails** in the outage full
  window (0.0057) and post-outage window (0.0062), and NEES means are **~2.0–3.5× above the upper
  band mean** (full windows 43.675 = 2.33× and 47.427 = 2.53×; outage window 65.159 = 3.48×;
  post 37.288 = 1.99×), with 36–70% of epochs exceeding the 99.9% chi-square bound. The
  pre-registered v0.5 stronger-gate consistency gate therefore **fails** on both NIS-tail (outage
  run) and NEES. This is consistent with D038: the D032 final baseline fails NEES; D038 tuning was
  closed; no retuning or baseline substitution was done.
- **Real pilot conventional consistency also fails:** the aggregate **NIS mean 61.60** (band
  4.5–7.5; tail 0.213) and **NEES mean 4394.77** (band 6.75–11.25; tail 0.877; within 0.95 0.068)
  are computed over the **qualified five only** (`nis_n=1200`, `nees_n=60010`; `building00`
  descriptive stress is **excluded** from these aggregates). Across all six sequences
  (including descriptive `building00`), per-sequence NIS means range 2.95–379.81 and NEES means
  112.8–21420.6: `building00` stress has NIS 379.81 / NEES 2219.37 (not in aggregate);
  `playground00` drives the NEES maximum 21420.6 (NIS 286.97); `street00` is the minimum
  (NIS 2.94 / NEES 112.8). These are real-data diagnostics with correlated OEM7 reference, causal
  positions-only derived velocity, and a static R that does not represent cross-time correlation;
  no covariance validation/baseline-consistency claim is made.

## 7. Real-pilot primary (i2Nav-Robot; secondary/limited)

Source: `artifacts/verification/real_pilot/real_fully_aided_summary.json` (SHA-256
`602b15815af512654eb9bd4b71a88e8ed08c7f74ac1c927ab6b9f9a897c36ac5`),
`real_fully_aided_metrics.csv` (`7c15add2…`), `run_info_real_fully_aided.json` (`bb7bbda9…`),
figdata under `artifacts/verification/real_pilot/figdata/fully_aided/`. Analysis status:
`real_pilot_fully_aided_primary_Gate_C_accepted_D049`. All six sequences; qualified five:
`building02, playground00, street00, street01, street02`; `building00` is descriptive stress only
(MM/INS truth). No tuning.

| Sequence | Qual? | Conv 2D [m] | Learn 2D [m] | Conv 3D | Learn 3D | Conv vel | Learn vel | Conv att [rad] | Learn att [rad] | Conv gate | Learn gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| building00 | no (stress) | 2.042 | 3.651 | 2.132 | 3.867 | 0.499 | 3.605 | 0.4730 | 0.0716 | FAIL (2D,3D,vel,att,max) | FAIL (2D,3D,vel,att,max) |
| building02 | yes | 0.140 | 0.166 | 0.229 | 0.250 | 0.077 | 0.208 | 0.0121 | **0.0763** | pass | FAIL (att) |
| playground00 | yes | 0.127 | 0.070 | 0.131 | 0.079 | 0.135 | 0.153 | **0.8289** | **0.0977** | FAIL (att) | FAIL (att) |
| street00 | yes | 0.119 | 0.111 | 0.203 | 0.197 | 0.043 | 0.131 | 0.0325 | **0.0620** | pass | FAIL (att) |
| street01 | yes | 0.156 | 0.189 | 0.198 | 0.225 | 0.054 | 0.246 | 0.0255 | **0.1549** | pass | FAIL (att) |
| street02 | yes | 0.141 | 0.139 | 0.292 | 0.292 | 0.050 | 0.199 | 0.0278 | **0.0541** | pass | FAIL (att) |

- **Qualified learned gate: FAIL on all five** — attitude RMS 0.054–0.155 rad exceeds the
  pre-registered 0.04 rad threshold; 2D/3D/velocity/max-2D/half-split/slope/finiteness checks pass.
  The learned 2D errors (0.070–0.189 m) are broadly close to conventional (0.119–0.156 m), but
  attitude fails everywhere; this is a tracking-only gate failure, not a consistency claim.
- **Qualified conventional gate: FAIL on playground00 only** (attitude 0.8289 rad); the other four
  qualified sequences pass; `building00` stress fails all major checks for both filters.
- **Conventional real NIS/NEES fails** (see §6), and the learned filter has no covariance claim.
- **No gate-qualified real-pilot outage; D037-B NOT run:** the D037-B conditional approval
  (5e2322d1…, D048) requires Gate C acceptance and a passing learned real tracking-only gate; the
  learned gate failed, so the conditions are **not met**. `gate_qualified_real_pilot_outage_under_current_protocol=false`;
  `exploratory_d037_b=false`; **no real-pilot outage results exist**. No D037-B threshold change,
  rerun or fallback was attempted.
- **Primary R explanation / limitation:** the pre-registered primary real-pilot R is the D031 full
  6×6 matrix with within-epoch p–v cross-covariance (95th-percentile sigma; R_pp=diag(sigma²),
  R_pv=diag(sigma²)/dt, R_vv=2·diag(sigma²)/dt²; a static R that does not represent cross-time
  correlation). The primary playground00 conventional gate failure (attitude 0.8289 rad) is tied
  to this pre-registered R specification: S1 diagonal R does not fix it (0.790 rad), while S2
  inflating the velocity block R_vv×10^6 fixes it (qualified gate PASS; playground00 2D 0.028 m,
  attitude 0.0159 rad). This is a **limitation of the pre-registered primary R**, not a retune;
  the primary result remains the pre-registered R and is reported unchanged. S2 is a
  conventional-only secondary sensitivity; learned is not run in S1/S2 and learned remains 0/5
  qualified attitude-gate pass in the primary.
- R positive-definite: R min eigenvalue 2.89e-5 (playground00) to 6.42e-3; no PD failure. Data-only
  initialization, no oracle/reference leakage; 300 policy calls per sequence fully-aided; 0
  policy calls inside outage; fixed windows/sequences.
- Caveats: correlated OEM7 reference (not independent truth); positions-only GNSS with causal
  backward-difference velocity and static 6×6 R (cross-time correlation not represented);
  pilot-scale 30-D model; D030/D031 limits; real pilot is secondary/limited and not the primary
  independent evidence.

## 8. S1/S2 real-pilot sensitivities and S3 omission

S1/S2 are conventional-only, fully-aided secondary sensitivities; the learned filter is **not
run** (`learned_filter_run=false`, `primary_claim=false`, `conventional_only=true`); separate
outdirs/names; not primary, not D037-B gate evidence. S3 omitted per lead-approved D044.

| Sensitivity | Construction | Qualified conventional gate | Conventional consistency | Notes |
|---|---|---|---|---|
| S1 `s1_diag_r` | diagonal R (`R_pv=0`; same variances) | **FAIL** (playground00 attitude 0.790 rad; other four pass) | **FAIL** (NIS mean 36.42; NEES 2640.76, tail 0.773) | 2D: building00 1.924, building02 0.125, playground00 0.095, street00 0.106, street01 0.144, street02 0.120 m |
| S2 `s2_pos_only` | full R with R_vv × 10^6 (R_pp/R_pv retained) | **PASS** all five qualified (building00 stress still fails) | **FAIL** (NIS mean 0.487; NEES 188.64, tail 0.766) | 2D: building00 1.909, building02 0.127, playground00 **0.028**, street00 0.108, street01 0.146, street02 0.124 m |

- S2 improves playground00 position/attitude dramatically (2D 0.028 m, attitude 0.0159 rad) and
  makes the qualified conventional gate pass, but **consistency still fails** (NIS too low 0.487;
  NEES 188.64) and learned is not run; it is a sensitivity, not a primary or learned result. It
  identifies the primary playground00 conventional attitude failure as a limitation of the
  pre-registered R_vv/velocity-noise specification (primary R unchanged; no retune), while
  learned qualified tracking remains 0/5 attitude-pass in the primary.
- S1's diagonal R does not fix the attitude/R inconsistency (playground00 attitude 0.790 rad;
  consistency fails); S1 does not change the primary conclusion.
- **S3 omitted per D044:** quality-screened GNSS not run; raw GNSS remains primary; recorded in
  approval metadata/template, real run `run_info`/summary (`s3_quality_screened_gnss:
  "omitted_per_D044"`), `verification/reports/s3_quality_screen_omission.md`, and
  `M3_real_pilot_sensitivities_worknote.md`. No S3 results are claimed.
- Sensitivity artifacts: `artifacts/verification/real_pilot_s1_diag_r/` (summary SHA `be8a4a92…`,
  run_info `09ac8302…`), `artifacts/verification/real_pilot_s2_pos_only/` (summary `df11093f…`,
  run_info `d90cb9be…`).

## 9. Plots and grey/red/blue contract

Plots in `artifacts/verification/mc/plots/` (**18 PNGs**; hashes in `artifacts/verification/gate_v_summary.json`).
The plotting language follows SensorFusionDemo Lesson 4 (MIT; cited in every component plot):
light grey = individual 50 runs; blue = empirical 1σ across runs; red = filter-claimed 1σ
`sqrt(diag(P))` **only for conventional MBKF**; the learned DLKF gets grey + blue only and an
explicit “No covariance P … no claimed 1-sigma, NEES or consistency claim” annotation. The plot
module raises if a claimed-sigma argument is supplied for the learned filter.

Key figures (shown in this report):

- Primary endpoint paired boxplot (outage 2D RMS, log scale, paired lines):
  `artifacts/verification/mc/plots/mc_primary_endpoint_boxplot.png`
- Paired difference distribution and by trajectory:
  `artifacts/verification/mc/plots/mc_paired_differences.png`
- Reacquisition (censored at 60 s; D017 5 consecutive epochs):
  `artifacts/verification/mc/plots/mc_reacquisition.png`
- Conventional MBKF position error (grey/red/blue; outage shade):
  `artifacts/verification/mc/plots/mc_conventional_position.png`
- Learned DLKF position error (grey/blue only; no-covariance annotation):
  `artifacts/verification/mc/plots/mc_learned_position.png`
- Conventional NIS/NEES histograms/time series:
  `mc_conventional_nis_hist.png`, `mc_conventional_nees_time.png`, `mc_conventional_nees_hist.png`;
  fully-aided counterparts `_fully_aided.png` for position/velocity/attitude.

Layout note: after the first render, title/caption overlap in the primary-endpoint and
reacquisition plots and footer clipping in component plots were fixed in `plot_mc.py`; plots were
regenerated from the same result data. **No result JSON/CSV or numeric values were edited.**

## 10. Claim qualification and limitations

- **Primary claim:** For the pseudo-paper evaluation, the independent simulation primary is
  negative: conventional MBKF mean 2D outage RMS 19.96 m vs learned pilot-scale 30-D 36.14 m;
  paired mean difference +16.19 m (trial 95% CI [10.56, 21.87]; cluster [9.64, 22.97]); 13/50
  wins. No rerun, retuning, architecture swap, or post-hoc threshold/window/seed change was made.
  This is a negative result for **this pilot-scale 30-D model** under the OOD 60 s outage / 300 s
  horizon (80 epochs; t=0-only 60 s training; D035), **not** a refutation of the paper's
  paper-scale claim.
- **Simulation is the primary independent evidence;** real pilot is secondary/limited with a
  correlated OEM7 reference, D030 mirror-subset limits, D031 R/velocity assumptions, and no
  independent truth. The real-pilot primary also fails its pre-registered tracking gates and
  consistency; no gate-qualified real-pilot outage exists; D037-B was not run because its
  conditions were not met.
- **D032/D038 history:** D032 remains the final frozen conventional baseline; D038 failed at its
  pre-registered tuning stage and was closed (no validation run); the NEES failure is reported
  prominently and was not tuned away. No baseline covariance-consistency claim is made.
- **Learned covariance:** no covariance P in DLKF; no claimed 1σ, NEES, consistency, or baseline
  covariance validation for learned. Grey/blue only.
- **D040/D006:** 30-D primary; 31-D ablation/sensitivity only; no 31-D 50-pair run. AI config
  comment-only hash difference is recorded with both hashes; checkpoint SHA is authoritative.
- **S3:** omitted per D044; no quality-screened GNSS result; raw GNSS primary.
- **D037-B:** conditional approval recorded, **not run**; no real-pilot outage results. No
  mechanism/causal explanation is claimed here; Gate M (task-6) is the place for mechanism
  investigation and the final data-sufficiency conclusion.
- **m-13:** legacy “proposed D039 / v0.5 remains in force unless approved / not in force” note
  wording embedded in already-written `fully_aided_sim_summary.json` (written 01:13, before the
  m-13 note update) is **superseded** by the active D039 approval record (671960ef…), activation
  record (3b15510c…), and D049 final Gate C acceptance; the same summary records
  `no_drift_rule=equivalence`, `no_drift_approval.approved=true`,
  `original_v05_pass=true`, and the original v0.5 CI/magnitude. `mc_metrics.py` notes are updated
  for future runs; raw result JSONs were not edited. `run_real_pilot.py` primary analysis status is
  `real_pilot_fully_aided_primary_Gate_C_accepted_D049`; `consistency_windows.py` notes reflect
  active v0.6/D049/D039.

## 11. Tests, evidence trail, and reproducibility

- Verification tests: **69 collected; 68 passed, 1 state-aware skip** (the pre-acceptance refusal
  test is not applicable once v0.6+D039 are active); includes M-2 runner guards, D040/31-D refusal,
  D039 guard/synthetic tests, m-5 covariance PD, m-6 caption, S1/S2 R construction/refusal, m-13
  script-note checks, activation/temporary-gate_c safeguards. Nav+AI: 114 passed (D049).
- Test command: `python3 -m pytest verification/tests -q`. No verification seeds were consumed
  outside the final 50-pair runs; no verification data used by activation (snapshots contain only
  protocol/approval/test metadata).
- Result artifacts (all on disk; key hashes in `artifacts/verification/gate_v_summary.json` and
  below): `artifacts/verification/mc/{fully_aided_sim_summary.json,fully_aided_trials.csv,
  run_info_fully_aided.json,mc_outage_summary.json,outage_trials.csv,mc_paired_trials.csv,
  run_info_outage.json,consistency_windows_*.json,figdata/,plots/}`;
  `artifacts/verification/real_pilot/{real_fully_aided_summary.json,real_fully_aided_metrics.csv,
  run_info_real_fully_aided.json,figdata/}`;
  `artifacts/verification/real_pilot_s1_diag_r/`, `artifacts/verification/real_pilot_s2_pos_only/`.
- Gate V evidence/ordering: `verification/reports/gate_c_ordering_event_evidence.md`,
  `verification/protocol_approvals/`, `verification/protocol_history/`; D049 final Gate C
  acceptance; `gate_v_summary.json`; this report.
- **No final-like or verification-seed runs occurred before D049**; first activation attempt was
  rolled back before clean activation at 01:04:00 and no final runs/data occurred in the interval
  (D049 audit; ordering evidence).

## 12. Gate V conclusion and handoff

Gate V execution under the activated v0.6 + D039 protocol is **complete**: 50-pair fully-aided and
outage simulation runs, paired/bootstrap primary analysis, per-window NIS/NEES diagnostics,
grey/red/blue plots, real-pilot primary and S1/S2 sensitivities, and this report are delivered.
The primary simulation result is **negative for the pilot-scale 30-D learned filter under the
60 s outage**, preserved exactly without tuning; the real-pilot primary fails its pre-registered
tracking gates and consistency, and D037-B was not run because its conditions were not met.

**Handoff:** critic to audit Gate V protocol compliance/frozen evidence and review Gate M/final
claims; orchestrator to complete Gate M/task-6 (mechanism explanation and data-sufficiency
conclusion) and final synthesis. No final claim should state or imply that the learned filter
outperforms the conventional MBKF in the 60 s outage; no paper-scale refutation or real-world
outage validation is claimed.

**Author:** verification-engineer. **Date:** 2026-12-21.
