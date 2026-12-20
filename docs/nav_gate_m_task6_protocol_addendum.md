# Gate M task-6 protocol addendum (pre-execution)

Owner: nav-engineer.  Status: **protocol addendum v2 — task-6 is assigned and in_progress;
execution is authorized; this v2 records the confirmed matrix and the implemented, tested,
default-off diagnostic hook.  No intervention/diagnostic runs have been executed yet; this
addendum is frozen for critic pre-execution review.**  This addendum supplements
`docs/nav_gate_m_plan.md` and the frozen-evidence analysis
`artifacts/logs/nav_gate_m_frozen_analysis.json`.  It incorporates all critic pre-task-6
requirements.  The accepted plan and frozen-analysis files are **not edited** (their D051
hashes are preserved).  The only code/test changes are the approved default-off diagnostic
hook in `src/dlkf/nav/runners.py` and its regression tests in `tests/test_nav_learned.py`
(details in §3.1); no config, checkpoint, verification or AI files have been changed.

Hashes of the accepted basis (unchanged):
- plan: `docs/nav_gate_m_plan.md`, SHA-256
  `fb1c3150ed4ef3f383ae201d1b54ad1af31fe7f3d065cdc8bbe320a0c0b10c5f`
- frozen analysis: `artifacts/logs/nav_gate_m_frozen_analysis.json`, SHA-256
  `d9ab16c6eb00b54c35f7cde14cdae693dc08345fc4e20f93dd192abb8fed36e7`
- frozen 30-D primary checkpoint: `artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`
- frozen K_init comparator checkpoint: `artifacts/checkpoints/ai/pilot_30d/initial.pt`,
  SHA-256 `39938e6ea54b0058b12b85a8f6e7193fd88d0bc1002022a80a50a3290a5701a5`
- D032 final conventional baseline: `configs/nav_conventional.yaml`, SHA-256
  `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`
- frozen Gate V protocol basis: v0.6 reviewed draft SHA-256
  `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c`; D039 reviewed
  draft SHA-256 `ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46`.

This addendum is the operative protocol for task-6 once the lead assigns it.

## 1. Framing and immutable primary result

The Gate V primary is frozen and preserved exactly: conventional mean 2D outage RMS
19.955 m vs learned 36.145 m; paired mean difference learned−conventional +16.19 m (trial
95% CI [10.56, 21.87], cluster [9.64, 22.97]); 13/50 learned wins; zero policy calls inside
the outage.  The only permitted framing is the D050 one: **an honest negative for this
pilot-scale 30-D model under the OOD 300 s horizon / 60 s outage protocol (80 epochs,
t=0-only 60 s training, D035), not a refutation of the paper's paper-scale claim.**  No
rerun, retuning, architecture swap, 31-D 50-pair run, 50-pair rerun, post-hoc threshold
change, or retraining as a reaction is allowed.  Any larger retraining effort requires a
separate lead-approved pre-registered protocol after Gate M.

## 2. Seeds, pairing, and protocols

- **Primary diagnostic seeds:** (geometry, trial) pairs (9601,9701), (9602,9702),
  (9603,9703), (9604,9704), (9605,9705), (9606,9706).  These are the AI validation seeds;
  results are descriptive and unpowered (6 seeds).  All variants use the **same data,
  same data-only initial state, and same target epochs** for each seed.
- **Optional secondary seeds**, pre-declared: (9004,9304), (9005,9305), (9006,9306),
  (9007,9307), (9008,9308).  If run, they are reported separately as secondary
  diagnostics; they will never be used to select variants, choose claims, or substitute
  for the primary 6-seed set.
- **No verification seeds** (10 000–10 004 / 20 000–20 049) are used.  No 50-pair rerun.
- **Same-seed conventional control:** the D032 15-state MBKF is run on the **same
  9601–9606 pairs, same datasets, same initial state and same target epochs**.  D032's
  historical 9004–9008 means must not be compared with the primary 6-seed learned values
  as if paired.  They may appear only as separate historical context.
- **300 s protocols:** (a) fully aided, GNSS valid throughout, scored 60–300 s; (b) 300 s
  with the known outage [120,180), scored per v0.6 (outage 120–180, pre-outage aided
  60–120, post-outage windows reported).  Data-only `align_gnss_aided`, gate disabled,
  same simulator distribution (ADIS + D029 + GM + on/off steps), supplied t_imu/t_gnss.
- **Same-seed 120 s/30 s in-distribution contrast:** 120 s runs with the known outage
  [60,90), same six pairs.  Required variants: learned_normal, K_init, zero_policy and
  conventional; freeze_gain and zero_correction will also be run if feasible.  This
  contrast tests the horizon/outage-length OOD question, not a new primary endpoint.
- **Reproduction gate before interventions:** run learned_normal and K_init on the primary
  six pairs using the same protocol and data and compare against the frozen AI
  30-D-validation analogs on those same seeds:
  learned 300 s/60 s outage 2D RMS **40.85 m**; learned 120 s/30 s **9.43 m**;
  K_init 300 s/60 s **186.21 m**; K_init 120 s/30 s **29.27 m**; 300 s fully-aided
  learned 2D **0.6397 m** and K_init **0.6919 m**.  Because this is a deterministic
  same-seed replay, expect close agreement; a **material mismatch** is any mean metric
  differing by more than **2% relative** from these analogs, or any sign/ordering
  contradiction.  If material mismatch occurs, stop before the remaining interventions
  and diagnose/report before proceeding.

## 3. Operational definitions and confirmed intervention matrix

- `learned_normal`: frozen 30-D primary checkpoint; learned 9×6 gain and learned 6-D IMU
  correction; hidden state updated normally at active updates.
- `K_init`: the **initial checkpoint exactly** (`initial.pt`): constant K_init 9×6 gain,
  zero correction, hidden updates normal.  No second gain/correction is applied; no
  double counting.
- `freeze_gain`: K is fixed at the constant K_init 9×6 gain for every active update; the
  trained policy's learned correction and hidden-state updates remain active.  Record the
  actual gain used (must equal K_init).
- `zero_correction`: learned gain as normal; set the 6-D IMU correction to zero at every
  active update and hold zero through the outage.
- `zero_held_correction_at_outage` (new): normal learned (learned gain + learned
  correction) through the aided phase; at the known outage interval the **held correction
  is zeroed only for that interval**, with no policy calls inside the outage, then normal
  learned resumes after the outage with the frozen pre-outage hidden state.  The known
  protocol outage window is used; no truth is used.  This separates "held correction hurts
  during outage" from "learned correction hurts throughout".
  Implementation: implemented as a diagnostic-only, default-off optional keyword
  `diagnostic_zero_correction_interval_s=(lo, hi)` on `run_learned` (the 9-state learned
  runner), with default `None`; default behavior is byte-identical.  The hook is confined to
  `src/dlkf/nav/runners.py` and tested in `tests/test_nav_learned.py`; details and hashes are
  in §3.1.  It uses only the known protocol outage window (never truth), makes no policy
  calls, and records the zeroed IMU indices only when the hook is active.
- `zero_policy`: zero 9×6 gain and zero 6-D correction at active updates (pure propagation
  from the data-only initial state; control).
- `conventional`: D032 15-state MBKF on the same seeds/data/initialization/outage.
- **Optional variants:** a constant learned gain frozen at the first active update may be
  run only if the primary matrix leaves an unresolved ambiguity; its definition is
  "learned policy still produces correction and hidden updates, but the 9×6 gain returned
  is the learned gain from the first active update for all later updates."  It is
  labelled optional/diagnostic and is not part of the required matrix.  **No 15-state→9-state
  MBKF gain mapping or injection** will be fabricated; the 15×6 MBKF gain is compared only
  descriptively with an explicit state-dimension caveat.
- No policy calls inside a configured outage for any variant; correction is held (normal,
  or zero where specified) and hidden state is unchanged.  All variants share the same
  outage semantics and target epochs.

Provider: diagnostic-only policy wrappers will return/log the actual K and c used.  The
production `run_learned` default path remains unchanged except for the critic-required
default-off hook once authorized.

### 3.1 Implemented default-off diagnostic hook and regression tests

Files changed (the only source/test changes; no config/checkpoint/default changes):
- `src/dlkf/nav/runners.py` — SHA-256
  `39adf1c11bcda3920dc2fe2f2d463e6dee9662895f79e03295e0b0d2772cdf2d`
- `tests/test_nav_learned.py` — SHA-256
  `78fa140178ecaa1d3cff5dabaaed886f92f075173319582183bb1e6ca1baf79b`
- full nav test log: `artifacts/logs/nav_gate_m_tests.log`, SHA-256
  `ef4ac124fa61fdf438468f196c08ce9d330f745bdacba9010d368f00e0216e59`;
  command `PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m pytest tests/test_nav_*.py -q`
  → **73 passed in 62.43 s** (71 prior + 2 new hook tests).

Hook semantics:
- `run_learned(..., diagnostic_zero_correction_interval_s=(lo, hi))`; default `None`.
- For propagation intervals whose endpoint `t_imu[i]` lies in `(lo, hi]`, the held
  6-D correction is treated as zero; the actual held correction is restored immediately
  after each such step, so propagation after `hi` resumes the normal held correction.
- Policy calls are unchanged and forbidden inside the outage; the runner raises if any
  policy call falls in `[lo, hi)`.  Hidden state remains frozen (no calls inside outage).
- When the hook is active, `updates["diagnostic_zero_correction_interval_s"]` and
  `updates["diagnostic_zeroed_imu_indices"]` are recorded; when inactive these keys are
  absent.  Only this diagnostic path knows the interval; no truth enters inference.
- This is the only code path supporting `zero_held_correction_at_outage`; all other
  variants use the default path.

Tests added:
- `test_gate_m_hook_default_is_bit_identical_on_dev_seed`: default call and explicit
  `None` on the same dev-seed simulation are bit-identical across trajectories, features,
  updates, hidden state, policy call counts/times; no hook keys present.
- `test_gate_m_hook_zeroes_only_held_correction_inside_outage`: pre-outage states are
  identical to normal; hook states inside `(4, 6]` match manual zero-correction propagation
  from the `t=4` state; normal run differs inside outage; correction resumes immediately
  after `t=6` (matches one-step propagation with the normal correction); zeroed indices
  are exactly the expected interval endpoints; no policy call occurs in `[4,6)`, hidden
  inputs stay frozen across the outage, and hook/no-hook call counts and final hidden agree.
- The existing 71 nav tests remain green (73 total).

## 4. Required quantifications (Gate M acceptance items)

1. **Training adequacy / D035 OOD.**  Report the frozen training facts: 100×60 s windows,
   all t=0 starts, 1.667 h simulated, 80 epochs/160 steps, batch 50, outage augmentation
   only from epoch 40 with 10–30 s outages, 120 s/30 s validation; paper-scale reference
   8 h × 500 epochs not executed.  Compare validation 30 s outage, 120 s/30 s dev analog,
   300 s/60 s dev analog (learned 40.85 m; K_init 186.21 m) and Gate V 36.14 m.  Quantify
   the in-distribution vs OOD gap and the 300 s attitude-growth horizon effect.
2. **Learned vs true IMU error.**  For each primary seed/variant, log true total IMU bias
   from the simulator (`bias_a_total`, `bias_g_total`) and its constant-turn-on, GM and
   on/off-step components; log the learned 6-D policy correction at each active update and
   the conventional 15-state bias estimates.  Define the effective residual as
   `e = true total bias − applied correction/estimate` (FRD, same unit).  Report residual
   norms, per-axis RMS/means, correlations (and component-wise comparisons) over aided and
   outage windows; compare learned vs conventional.  Integrate the residual gyro/accel
   effects (with attitude coupling) to predict attitude, velocity and position drift over
   the same windows and compare with observed drift; state approximations and never use
   truth as a filter input.
3. **Gain vs MBKF / K_init.**  Record every learned gain actually used.  Quantify its
   variation with time/features, its difference from K_init (constant, stable control) and
   from the initial bias; report diagonal, off-diagonal and attitude-row magnitudes.
   Report the D032 conventional MBKF 15×6 gain/PVA block descriptively, with the explicit
   caveat that a 15-state gain including bias cross-couplings is not a 9×6 learned-filter
   gain and is not injected into the 9-state shell.  Do not fabricate a 9×6 MBKF gain.
4. **Outage decomposition.**  Report error at outage start (PVA, with attitude/velocity/
   position separate), the held-correction effect (normal vs
   `zero_held_correction_at_outage`), propagation growth during the outage, and posture
   (attitude/velocity/position) evolution.  Include pure-propagation (`zero_policy`) and
   conventional references.  Use the known outage window; no truth inside inference.
5. **Attitude-growth mechanism.**  Relate observed fully-aided/outage attitude growth to
   residual gyro-bias predictions; compare learned vs conventional; document the selection
   objective (best epoch 69 vs attitude/outage component minima) and the adaptive-weight
   attitude underweighting.  Separate training/selection effects from horizon OOD and
   from the no-bias-state structural limitation.
6. **Implementation / leakage / reproduction.**  Deterministic dev replay with the frozen
   checkpoint; zero policy calls inside outage; hidden freeze; no reference arrays in
   inputs; seed disjointness; checkpoint/config/code hashes; default-no-hook regression;
   same-data/same-init pairing for every variant; no writes to frozen primary evidence.
   Recompute aggregate intervention metrics independently; release a manifest.

All primary 6-seed comparisons are descriptive: report per-seed values, means, medians,
spreads and paired differences; **no significance/CI/"learning helps" claims** are made
from this unpowered diagnostic set.  Any CIs or inferential tests would be descriptive only
and must not be presented as mechanism proof; the frozen 50-pair primary stands as the
authoritative evidence.

## 5. Outputs, labels and provenance

- All task-6 diagnostic outputs go under `artifacts/logs/nav_gate_m/`; every JSON/CSV
  artifact carries a `diagnostic_not_gate_v: true` field and an explicit
  `DIAGNOSTIC — NOT GATE V` label.  No output is written under `artifacts/verification/**`,
  `artifacts/checkpoints/**`, `src/dlkf/nn/**`, `verification/**`, or any frozen Gate V
  file.  No verification or AI file is edited.
- A manifest records: protocol addendum hash, plan/frozen-analysis hashes, checkpoint and
  config hashes, code hashes (including the diagnostic hook/test), exact commands, seed
  list, data/simulation settings, run timestamps, file paths and SHA-256s.
- The standard 300 s primary Gate V evidence remains frozen; intervention runs are
  explicitly labelled DIAGNOSTIC and never replace or rerun it.
- A final mechanism report (nav-owned, e.g. `docs/nav_gate_m_mechanism.md`) will present:
  hypotheses supported/refuted, quantitative decomposition, data-sufficiency conclusion,
  and proposed final claim/limit wording.  It will preserve the D050 framing and the exact
  primary negative result.  It will not propose retraining as a correction; follow-up
  scale work requires a separate lead-approved, pre-registered protocol after Gate M.

## 6. Pre-execution conditions

Task-6 is assigned and execution is authorized under D051/D052/D053 and the lead's latest
authorization, including the default-off hook/test.  The hook/test has been implemented and
the nav suite passes (73 passed).  No intervention/diagnostic run has been executed yet.
This v2 addendum and the hook/test hashes are submitted to the critic for pre-execution
review; execution proceeds under dev/validation seeds only and the confirmed matrix.  No
config, checkpoint, verification or AI changes have been made; the source/test changes are
only the hook and its regression tests listed in §3.1.  The frozen plan and frozen analysis
remain at their D051 hashes.
