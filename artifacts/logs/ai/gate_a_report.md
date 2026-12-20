# Gate A report — learned-filter policy, training, and 30-D primary / 31-D ablation pilots

Owner: `ai-engineer`. Date: 2026-12-21 (Asia/Singapore). Status: **Gate A evidence
delivered and certified; critic Gate C active; D040 applies; M-1 sign erratum corrected; m-2 config comments corrected.**  All reported errors/slopes use `e = true − estimate`; all reported slopes use `e=true−estimate`.  No
nav/simulator/verification edits. No 8 h/500-epoch run launched. **D040 (supersedes
D006):** the paper-consistent 30-D model is the **primary verification candidate**
(frozen checkpoint `artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`); the 31-D
CNN-scalar extension is retained as a reported **ablation/sensitivity** only
(`artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
`1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`).  Both pilot
results and hashes are preserved; no 30-D or 31-D 50-pair runs have been performed by
AI; the 6-seed 300 s fully-aided analog E-slope CI warning applies to both models.
Config basenames are retained; header comments were corrected under D040 m-2 without
changing YAML values (original files/hashes are in the errata archive); D040 role labels
are used throughout this report.

## Files delivered

* `src/dlkf/nn/`: `model.py` (CNN-LSTM policy; 30-D paper-consistent primary and 31-D CNN-scalar ablation/sensitivity per D040; hidden
  layout, normalisation buffers), `losses.py` (smooth-L1 PVA, geodesic attitude,
  inverse-EMA adaptive weights, metrics), `data.py` (sim-window pools via
  `dlkf.nav.simulate` + data-only `align_gnss_aided`, per-epoch masks), `train.py`
  (end-to-end training through `run_learned`, warm-up/ramp, outage/stride sampling,
  validation, checkpoints, resume, logs/plots), `evaluate.py` (pool/dataset evaluation
  CLI), `checkpoints.py` (format, loader, environment/code hashes), `config.py` (seed
  policy/config validation), `__init__.py`.
* `configs/ai_sim_train.yaml` (same ADIS16465 + D029 + GNSS noise/trajectory family as
  `sim_mixed.yaml`; outages applied through masks), `configs/ai_smoke.yaml`,
  `configs/ai_pilot_31d.yaml`, `configs/ai_pilot_30d.yaml`,
  `configs/ai_train_31d.yaml`, `configs/ai_train_30d.yaml` (last two unexecuted).
* `tests/test_nn_model.py`, `test_nn_losses.py`, `test_nn_config.py`,
  `test_nn_training.py`, `test_nn_helpers.py` (43 AI tests).
* `docs/ai_api.md` (API, architecture assumptions, normalisation, loss/weights,
  training protocol, D035 documentation, float32 evidence, pilot results, limitations).
* Checkpoints/logs under `artifacts/checkpoints/ai/**`, `artifacts/logs/ai/**` (see below).

## Exact commands

```bash
# full test suite
MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q

# smoke (3 epochs, 4 x 8 s windows, ~9 s)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train \
  --config configs/ai_smoke.yaml --run-id smoke_31d --overwrite

# 30-D paper-consistent PRIMARY pilot (D040; 100 x 60 s windows, 80 epochs; CPU float64; ~22.6 min)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train \
  --config configs/ai_pilot_30d.yaml --run-id pilot_30d --overwrite \
  2>&1 | tee artifacts/logs/ai/pilot_30d_stdout.log

# 31-D CNN-scalar ablation/sensitivity pilot (D040; 100 x 60 s windows, 80 epochs; CPU float64; ~19.5 min)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train \
  --config configs/ai_pilot_31d.yaml --run-id pilot_31d --overwrite \
  2>&1 | tee artifacts/logs/ai/pilot_31d_stdout.log

# checkpoint evaluations via loader (validation seeds only)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.evaluate \
  --checkpoint artifacts/checkpoints/ai/pilot_31d/initial.pt \
  --config configs/ai_pilot_31d.yaml \
  --out artifacts/logs/ai/pilot_31d/initial_validation_120s.json
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.evaluate \
  --checkpoint artifacts/checkpoints/ai/pilot_31d/best.pt \
  --config configs/ai_pilot_31d.yaml \
  --out artifacts/logs/ai/pilot_31d/best_validation_120s.json

# post-pilot burn-in / 300 s validation-seed diagnostics (not training)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/logs/ai/pilot_31d/analyze_pilot.py
PYTHONPATH=src python3 artifacts/logs/ai/pilot_31d/checkpoint_learning_diagnostics.py
```

## Tests

* Final command: `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` →
  **114 passed** (71 nav + 43 AI; 66.64 s, final rerun after doc/config-comment
  cleanup 75.97 s). Orchestrator independently reran it: 114 passed in 66.20 s.
* AI coverage: 30-D primary/31-D ablation forward shapes and CNN bypass, hidden carry/freeze across
  outages with the real policy, no policy call during outage (B=1 and mixed B=2),
  train/eval parity + dropout semantics, gradients to gain/correction heads at step 0
  and all CNN/LSTM/FC parameters after one update, finite-difference gradient check
  through policy+runner, small overfit loss decrease, no reference in policy inputs
  (truth-mutation test; alignment state unchanged), no verification seeds/config
  seed-policy rejection, D029 distribution in data manifest, determinism (two fresh
  same-seed runs bit-identical; 1-epoch+resume == uninterrupted), checkpoint
  load/eval parity and production-path `SimDataset` integration, sealed no-policy-call
  outage tests.
* Long training is not in pytest. Smoke CLI artifacts:
  `artifacts/logs/ai/smoke_31d/` (3 epochs, 4×8 s, 6 steps, 8.5 s, best 0.140887 at
  epoch 2) and `artifacts/checkpoints/ai/smoke_31d/` (best SHA-256
  `a531b91963c95115bd546e0ca3ffadcb778db2c7d14504f2489585364890c138`).

## M-1 errata — error sign convention (e = true − estimate)

The original AI analog scripts computed position/velocity errors as
`estimate − truth`, opposite the frozen convention `e = true − estimate` (contracts §3,
D003, verification §4.4).  M-1 corrected:
* `artifacts/logs/ai/pilot_31d/analyze_pilot.py` and
  `artifacts/logs/ai/pilot_30d/analyze_pilot.py` (all position/velocity errors and
  drift slopes);
* `artifacts/logs/ai/compare_pilots.py` (internal errors; its saved outputs are
  loss/RMS and contain no signed slope/error);
* `artifacts/logs/ai/float32_vs_float64_check.py` (signed error vectors);
* the saved burn-in summaries, float32 evidence, comparison JSON/MD and the tables in
  this report and `docs/ai_api.md`.

Only the signs of signed errors/slopes and their mirrored bootstrap CIs changed.
Magnitudes, pass/fail checks, TOST/equivalence conclusions (none computed in the AI
analog), and all decisions are unchanged.  No training was run and no checkpoint or
verification-target file was changed.  Original files, original/corrected SHA-256
hashes and the audit note are preserved in
`artifacts/logs/ai/errata_M1_estimate_minus_truth/` (`manifest.json`, `README.md`).

Corrected frozen-convention (`e = true − estimate`) drift slopes, 6-seed 300 s analog:
* 30-D primary: N **+8.717e-5 m/s** (CI [−1.963e-4, 3.568e-4]); E **−3.966e-4 m/s**
  (CI [−7.700e-4, −7.125e-5]);
* 31-D ablation: N **+8.812e-5 m/s** (CI [−1.959e-4, 3.573e-4]); E **−3.959e-4 m/s**
  (CI [−7.696e-4, −6.954e-5]);
* initial K_init (both): N +1.693e-4 m/s (CI [−8.771e-5, 4.402e-4]); E −5.443e-4 m/s
  (CI [−9.473e-4, −2.011e-4]).

Both best models' E-axis CIs still exclude zero (same magnitude/threshold outcome);
all reported slopes use `e=true−estimate`.  Historical `estimate − truth` values
(30-D best E +3.97e-4, 31-D best E +3.96e-4, initial E +5.44e-4, with N signs flipped)
are preserved **only** in the errata archive as clearly labelled history.

Audit of other AI outputs: `compare_pilots.py` has no signed slope/error output (only
loss/RMS and embedded burn-in data from the corrected files); `float32_vs_float64_check.py`
signed vectors are corrected and regenerated; `checkpoint_learning_diagnostics.py`
contains no signed trajectory error/slope (only weight/bias diagnostics);
`src/dlkf/nn/losses.py` defines `p_err = p_hat - p_ref` / `v_err = v_hat - v_ref`
internally but they feed only even Smooth-L1 losses and squared-norm/RMS metrics, so no
signed slope/error is reported or saved from them and production/training code was not
changed; the PNG plots (loss curves, validation RMS, gradient norm) contain no signed
error/slope traces; per-seed validation JSONs contain only losses/RMS; the 120 s
validation metrics are sign-invariant, so those outputs are unchanged.

**D040 m-2 config-comment correction (minor).**  Header comments in
`configs/ai_pilot_30d.yaml`, `configs/ai_pilot_31d.yaml`, `configs/ai_train_30d.yaml`, and
`configs/ai_train_31d.yaml` were corrected to 30-D primary / 31-D ablation/sensitivity,
D006 superseded.  Only comments changed; YAML values and behavior are identical
(verified by `yaml.safe_load` equality).  Run records keep the original config hashes
(30-D pilot `c220...`, 31-D pilot `7e6d...`, in `summary.json`/checkpoints); current file
hashes are 30-D pilot `fe054418...`, 31-D pilot `9f66056c...`, 30-D train
`1b9b1909...`, 31-D train `88540fa6...`.  Originals and full hashes are in the errata
manifest; `pilot_30d/summary.json` and `pilot_31d/summary.json` were not changed.

## Pilot scale, seeds, checkpoint, and artifacts

**Role labels (D040).**  The paper-consistent 30-D pilot is the primary verification
candidate; the 31-D CNN-scalar pilot is the reported ablation/sensitivity.  This section
and the validation/burn-in sections preserve the full 31-D pilot record; the 30-D primary
record and the controlled comparison are in the Addendum.  Config basenames are
retained; header comments were corrected under D040 m-2 without changing YAML values
(see the M-1/errata section).

* **Achieved scale (31-D ablation/sensitivity pilot, `configs/ai_pilot_31d.yaml`)**: 100 simulated
  **60 s** windows starting at t=0 (geometry seeds 2000–2099, trial seeds 4000–4099) =
  **1.667 h simulated**; **80 epochs**, batch 50, **160 optimizer steps**; CPU float64,
  Apple M4/24 GB, 4 threads; **1171.4 s training+validation wall** (≈19.5 min; plus
  2.9 s data generation and 5.0 s normalisation). `paper_scale=false`. The 8 h/500-epoch
  configs are **unexecuted** and, because they retain the D035 60 s/t=0 deviations, are
  not paper-faithful; the pilot is **not** a paper-scale result.
* **Seeds**: training geometry 2000–2099, trial 4000–4099; validation geometry
  9601–9606, trial 9701–9706; slice RNG seed 5151; normalisation RNG seed 6161;
  training/model seed 4242; per-epoch condition RNG `SeedSequence([4242, epoch, 1009])`.
  The same seeds are used by both pilots; every seed is in each run's
  `seeds.json`/`data_manifest.json` (identical for 31-D and 30-D).  No seed in
  10 000–10 004 or 20 000–20 049 was used.
* **D029 draws**: each training window has its own trial seed/draw (uniform ±0.02 m/s²
  accel, ±0.0002 rad/s gyro, in addition to GM + on/off + white noise). Reconstructed
  per-window draws and bound metadata are in
  `artifacts/logs/ai/pilot_31d/d029_turn_on_draws.json` (verified identical to fresh
  simulator `bias_*_const` for the first training and validation windows; constant in
  time); the identical draw manifest is copied to
  `artifacts/logs/ai/pilot_30d/d029_turn_on_draws.json` (same trial seeds).
* **Checkpoint paths / SHA-256 (D040 roles)**:
  * **Frozen verification candidate — 30-D paper-consistent primary:**
    `artifacts/checkpoints/ai/pilot_30d/best.pt` —
    `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`;
    last/resumable: `artifacts/checkpoints/ai/pilot_30d/last.pt` —
    `2333e5986703717f23a8466882d5d6276007cfac2b96846e12edb65404942356`;
    initial/K_init comparator: `artifacts/checkpoints/ai/pilot_30d/initial.pt` —
    `39938e6ea54b0058b12b85a8f6e7193fd88d0bc1002022a80a50a3290a5701a5`.
  * **31-D CNN-scalar ablation/sensitivity:**
    `artifacts/checkpoints/ai/pilot_31d/best.pt` —
    `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`;
    last/resumable: `artifacts/checkpoints/ai/pilot_31d/last.pt` —
    `1d32e2517bcbc3f8c473f033bb388439ca4c663863770d6f40539c9b795857a8`;
    initial/K_init comparator: `artifacts/checkpoints/ai/pilot_31d/initial.pt` —
    `3076acbf22db43ec9057b06f4d9e615c3df1cd99a6802d425bd7ba395d218c23`.
* **Provenance and loading**: 30-D primary run-recorded config hash
  `c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04` (current
  comment-corrected file hash `fe054418...`); 31-D ablation run-recorded config hash
  `7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f` (current
  comment-corrected file hash `9f66056c...`);
  AI source SHA-256 `b1fbb69bcc0270bd8a9a8278b47c62aba02e3951eb63206fc2d8f65c392d3c46`;
  git HEAD `97f8552c...` (30-D) / `f5acd39b...` (31-D), both `git_dirty=true`;
  Python 3.13.9, torch 2.10.0.  Checkpoint load (frozen verification candidate):
  `from dlkf.nn import load_policy; policy = load_policy("artifacts/checkpoints/ai/pilot_30d/best.pt")`
  (returns CPU float64 `eval()` model; pass `hidden=None` to `run_learned` as in
  docs/ai_api.md §1; no covariance claim, D026).  The 31-D ablation loads identically
  from `artifacts/checkpoints/ai/pilot_31d/best.pt`.
* **Logs/curves**: 30-D primary in `artifacts/logs/ai/pilot_30d/`, 31-D ablation in
  `artifacts/logs/ai/pilot_31d/` — `summary.json`, `epochs.jsonl`, `steps.jsonl`,
  `validation.jsonl`, `loss_curves.png`, `validation_metrics.png`, `grad_norm.png`,
  `history_summary.json`, `normalization.json`, `seeds.json`, `data_manifest.json`.

## Validation comparison — 31-D ablation/sensitivity record (pre-registered: 120 s validation, fixed outage [60,90) s, stride 1 s; 30-D primary in Addendum)

Validation seeds 9601–9606 / 9701–9706 only; selection metric =
`validation_total_unweighted_loss` (unweighted sum of smooth-L1 P/V/geodesic attitude);
the epoch-0 initial model is a candidate. Lower is better.

| epoch | validation loss | outage 2D RMS [m] | outage V3D [m/s] | outage att [rad] | aided 2D RMS [m] | aided V3D [m/s] | aided att [rad] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (K_init) | 2.3709 | 29.27 | 2.554 | 0.0180 | 0.704 | 0.119 | 0.0160 |
| 9 | 1.2111 | 14.71 | 1.420 | 0.0329 | 0.689 | 0.106 | 0.0395 |
| 19 | 0.9856 | 11.18 | 1.112 | 0.0136 | 0.677 | 0.099 | 0.0143 |
| 39 | 0.9123 | 10.72 | 1.091 | 0.0107 | 0.689 | 0.107 | 0.0102 |
| 59 | 0.8320 | 9.59 | 1.008 | 0.0113 | 0.683 | 0.101 | 0.0106 |
| **79 (best)** | **0.8283** | **9.11** | **0.967** | **0.0091** | **0.673** | **0.099** | **0.0095** |

Best loss components: position 0.79155, velocity 0.03673, attitude 4.44e-5. Loader
evaluation on the same validation pool reproduces 2.3708845 (initial) and 0.828321764
(best) to ~1e-9 (`initial_validation_120s.json` / `best_validation_120s.json`).

**Learning beyond K_init.** Initial head weights are zero, gain bias is K_init
(position diag 0.9730, velocity diag 0.9901), corrections are zero. Best checkpoint:
gain bias position diag ≈0.900–0.904, velocity diag ≈0.939–0.957, attitude-gain bias
up to 0.0145; accel correction bias ≈[-0.00175, -0.00017, 0.00192] m/s²; gyro correction
bias ≈[9.2e-5, 4.1e-5, 8.2e-5] rad/s; head weights are nonzero (gain/accel/gyro
Frobenius 0.650/0.163/0.078 vs 0 at init) and CNN/LSTM/FC weights changed. Validation
loss fell 65%, 120 s outage 2D RMS fell 29.27→9.11 m, and aided attitude
0.0160→0.0095 rad. Diagnostics: `checkpoint_learning_diagnostics.json`.

## Burn-in and 300 s validation-seed diagnostics — 31-D ablation/sensitivity record (post-pilot; not used for selection; 30-D primary in Addendum)

Source: `artifacts/logs/ai/pilot_31d/burnin_validation.json` (6 validation seeds; **not**
the 50-pair verification gate).

* 120 s validation post-burn-in `[60,120)` (contains outage [60,90)): initial 2D RMS
  20.70 m / attitude 0.0216 rad → best **6.46 m / 0.0126 rad**. Post-outage aided
  `[90,120)`: initial 0.736 m / 0.0248 rad → best 0.742 m / 0.0154 rad.
* 300 s **fully-aided** analog scored on `[60,300)`:

| metric | initial (K_init) | pilot best | verification threshold |
|---|---:|---:|---:|
| aggregate 2D RMS [m] | 0.692 | **0.638** | ≤1.0 |
| aggregate 3D RMS [m] | 0.838 | **0.775** | ≤1.5 |
| velocity 3D RMS [m/s] | 0.168 | **0.089** | ≤0.20 |
| geodesic attitude RMS [rad] | 0.0340 | **0.0173** | ≤0.03 |
| worst per-run 2D RMS [m] | 0.499 | **0.463** | ≤2.0 |
| max 2D error [m] | 1.761 | **1.576** | ≤5.0 |
| drift `[180,300)` vs 1.5×first+0.1 [m] | 0.692 vs 1.137 | **0.637 vs 1.058** | pass |
| mean slope N / E [m/s] (`e = true − estimate`) | +1.69e-4 / −5.44e-4 | **+8.81e-5 / −3.96e-4** | abs ≤0.002 |
| 95% run-bootstrap CI of slope contains 0 | N yes / **E no** | N yes / **E no** | required |

  The 31-D best passes all indicative magnitude thresholds but the **E-axis slope CI
  excludes zero** (mean −3.96e-4 m/s, CI [−7.70e-4, −6.95e-5]) on these 6 validation runs;
  the initial model additionally fails the attitude threshold.  The 30-D primary best has
  the same E-slope CI failure (Addendum); the warning applies to both models. This is a 6-run
  validation analog; the formal 50-pair fully-aided gate belongs to verification and
  must pass before outage interpretation (D019). No covariance/NIS/NEES claim (D026).
* 300 s **outage** analog (fixed outage [120,180) s, 6 validation seeds): initial →
  best 2D RMS **186.21 → 39.84 m**, 3D RMS 186.70 → 42.37 m, velocity 3D 8.08 → 2.18 m/s,
  geodesic attitude 0.0307 → 0.0167 rad, max 2D error 534.0 → 139.8 m, pre-outage aided
  2D RMS 0.658 → 0.609 m, post-outage aided [180,300) 2D RMS 1.261 → 1.194 m.  The 60 s
  outage is twice the longest training outage and the 300 s horizon/late manoeuvres are
  OOD; the learned pilot is **not** claimed to beat the conventional baseline. The
  currently frozen baseline (D032) had mean validation-seed outage 2D ≈23.5 m on its
  own seeds (9004–9008, not these seeds); **D032 is the final baseline** — D038 closed
  as a failed pre-registered tuning attempt (tuning only, no validation), so D032 remains
  final and unchanged — and the paired 50-trial comparison will be run by
  verification-engineer against that final baseline.

## Adaptive-weight/clip limitation and attitude (requested diagnostic)

The unweighted attitude loss (~1e-4) is far below position (~1.4), so its inverse-EMA
raw weight is far above the configured upper clip 50. With the clip binding, the
attitude term is underweighted ~60× relative to scale balance (example EMA
(0.141, 0.0017, 1.5e-5) → raw (0.34, 27.4, 3165) → clipped/normalised
(0.013, 1.06, 1.93) → weighted contributions (0.0018, 0.0018, 2.9e-5)). The
pre-registered selection metric is unweighted and position-dominated. This is a real
engineering limitation of the pilot and was **not** changed mid-run. Nevertheless the
final 30-D primary/31-D ablation aided attitudes were 0.0090/0.0095 rad at 120 s
validation and 0.0204/0.0173 rad on the 300 s fully-aided analog (both below the 0.03 rad
gate threshold); the early 31-D transient (0.0395 rad at epoch 9) was not the final
state.
A future pre-registered run could raise/remove the upper clip and/or include the
fully-aided attitude/no-drift conditions in validation selection; not done here.

## Float32 evidence (D018/D033)

`artifacts/logs/ai/float32_vs_float64_check.json` (reproducer script alongside):
20 s ADIS/D029 simulation, zero policy (K=0/correction=0), data-only init: mean squared
NED position error **1.326 m² float64 vs 51.614 m² float32**; final signed error
(`e = true − estimate`, M-1 corrected) **[-2.25, -0.62, 3.49] m vs [-29.72, 0.54, 3.72] m**.
K_init-like constant policy: 0.193 vs 2.466 m².  The historical estimate−truth vectors
(`[2.25, 0.62, -3.49]` / `[29.72, -0.54, -3.72]`) are preserved only in the M-1 errata
archive. MPS cannot run float64 and was much slower. Training/inference
therefore use **CPU float64 only**; config validation rejects other dtypes/devices.

## D035 coverage confirmation

1. **Initialisation parity / OOD**: all training windows are 60 s simulated at
   `start_time_s=0`; initial state from production data-only `align_gnss_aided` at t=0
   (GNSS at t=0 + instantaneous IMU sample 0), same FilterConfig P0 as verification;
   biases zero; no reference. Validation uses the same protocol at 120 s (seeds
   9601–9606/9701–9706; fixed outage [60,90), stride 1). Verification uses 300 s t=0
   trajectories with the same data-only initialisation/P0/generator/profile but seeds
   10000–10004/20000–20049 (untouched). **OOD for the pilot:** 300 s horizon vs 60 s
   training (120 s validation only); **60 s outage vs 10–30 s training**; late
   figure-eight/altitude manoeuvres (≈177 s onward) never seen in any t=0-start 60 s
   training window. The hidden state must extrapolate over 300 s and unseen manoeuvres.
2. **Data-only alignment confirmed; no reference substitution.** `align_oracle_truth`
   is never called by AI training/validation/evaluation; reference PVA is not used for
   initialisation, window selection, normalisation, or features. The truth-mutation test
   shows policy inputs and alignment state are bit-identical when truth arrays change,
   while only the loss changes. Mid-trajectory windows were tested and **dropped**, not
   fixed with truth: with only 1 s of data-only IMU history, a t=226 s figure-eight start
   aligned to roll 0.29 rad vs true 0.077 rad (yaw was fine: 1.103 vs 1.107 rad), and
   feature xpost/innovation standard deviations inflated to ~166 m/~314 m vs ~3 m for
   t=0 windows; mid-drive stops also have an invalid yaw prior and noisy stationary GNSS
   velocity. All shipped configs use `start_mode: zero`.
3. **Interpretation limits**: pilot-scale (1.67 h, 80 epochs; D040 designates the
   paper-consistent 30-D model as primary and retains the 31-D CNN-scalar extension as a
   reported ablation/sensitivity only, with no separate 50-pair run; both pilot results
   in Addendum), OOD verification conditions above, and fully-aided gate marginality
   (E-slope CI on the 6-seed analog for both architectures). Any learned-filter 50-trial
   outage result is a pilot-scale, OOD test of this checkpoint against the final D032
   baseline (D038 closed failed; tuning only, no validation); it cannot support
   the paper's 0.63 m/1.43 m claims. If the formal fully-aided gate fails, outage
   results are not gate-qualified (D019). No covariance/NIS/NEES claim (D026).

## Follow-ups and status (no additional runs launched)

* **D040 role assignment (30-D primary; 31-D ablation/sensitivity).**  D040 supersedes
  D006: the frozen verification candidate is the paper-consistent 30-D checkpoint
  `artifacts/checkpoints/ai/pilot_30d/best.pt` (SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`); the 31-D
  CNN-scalar extension is retained as a reported ablation/sensitivity only
  (`artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
  `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`), with no separate
  50-pair run.  Both task-7 pilot runs are complete (same 100×60 s, 80 epochs, batch 50,
  CPU float64); the controlled comparison showed no meaningful 31-D advantage.  The
  6-seed 300 s fully-aided analog E-slope CI warning applies to both models.  No
  30-D/31-D 50-pair runs have been performed by AI; Gate C (critic audit) is active.  No further
  training is proposed.
* **Unexecuted full-scale configs** `configs/ai_train_30d.yaml` (paper-consistent
  primary candidate) and `configs/ai_train_31d.yaml` (31-D ablation/sensitivity
  candidate); 480 × 60 s = 8 h, 500 epochs, batch 50. Not run; retain D035 deviations,
  so not paper-faithful.
* **Baseline version:** final conventional baseline D032 (D038 closed as a failed
  pre-registered tuning attempt, tuning only with no validation; D032 final and
  unchanged). Training is unaffected.


---

## Addendum (task-7; D040) — 30-D primary and 31-D ablation/sensitivity comparison

The lead authorized task-7 — the paper-consistent 30-D model (D040 primary; previously
called the ablation in D006-era notes) — under the same pilot protocol and dev seeds,
bounded to ≤25 min.  It was run to completion:
`PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train --config
configs/ai_pilot_30d.yaml --run-id pilot_30d --overwrite` (stdout:
`artifacts/logs/ai/pilot_30d_stdout.log`).  Same data seeds (training geometry
2000–2099 / trial 4000–4099; validation 9601–9606 / 9701–9706), same D029 profile/draws,
same optimizer/schedule, CPU float64, 100 × 60 s windows (1.667 h), 80 epochs, 160
steps, batch 50.  Wall 1355.5 s training+validation (22.6 min; within the ≤25 min
budget; machine concurrently loaded).  No verification seeds, no nav edits, no 8 h/500
run.

* **30-D checkpoint — frozen verification candidate (D040 primary)**: `artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`; last
  `2333e5986703717f23a8466882d5d6276007cfac2b96846e12edb65404942356`; initial
  `39938e6ea54b0058b12b85a8f6e7193fd88d0bc1002022a80a50a3290a5701a5`.  D029 draws are
  identical to the 31-D run (same trial seeds; the draw depends only on the trial seed);
  `artifacts/logs/ai/pilot_30d/d029_turn_on_draws.json` is a copy of the shared draw
  manifest.  Run-recorded config hash
  `c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04` (current
  comment-corrected file hash `fe054418...`); same AI code SHA `b1fbb69...`; git HEAD
  `97f8552...` (`git_dirty=true`); logs/curves in `artifacts/logs/ai/pilot_30d/`.
* **Initial (K_init) policies**: behaviourally identical across architectures (maximum
  per-seed validation-loss difference 0.0); both initial validation loss 2.370885, best
  loss 0.828322 (31-D) vs 0.828773 (30-D).
* **Pre-registered 120 s validation best** (outage [60,90), stride 1): 31-D vs 30-D
  loss 0.828322 vs 0.828773; outage 2D RMS 9.11361 vs 9.43244 m; aided 2D RMS 0.67301
  vs 0.67627 m; outage attitude 0.00909 vs 0.01071 rad; aided attitude 0.00954 vs
  0.00902 rad.  Paired over the 6 validation seeds: validation-loss difference
  (31-D−30-D) −0.000451 (31-D better on 3/6; 95% bootstrap CI [−0.0783, 0.0604]);
  outage 2D difference −0.00266 m (3/6; CI [−0.8398, 0.7635]); aided 2D difference
  −0.00291 m (2/6; CI [−0.0152, 0.0058]) — all include zero.
* **300 s validation-seed analog** (6 runs; not the 50-pair gate): 31-D vs 30-D
  fully-aided [60,300) 2D 0.63819 vs 0.63966 m, 3D 0.77475 vs 0.77556 m, velocity
  0.08912 vs 0.08970 m/s, attitude 0.01726 vs 0.02040 rad; 300 s/60 s-outage 2D RMS
  39.843 vs 40.848 m.  Paired aided 2D difference −0.001039 m (6/6 seeds; CI
  [−0.001227, −0.000874]) — ≈1 mm, practically negligible; paired outage 2D
  difference −0.846 m (4/6; CI [−2.146, +0.441], includes 0).  Both best models pass
  the fully-aided magnitude thresholds and both fail the E-slope CI condition on these
  6 validation seeds; formal 50-pair gate remains verification's.  Frozen-convention
  (`e = true − estimate`) slopes: 30-D primary N +8.717e-5 (CI [−1.963e-4, 3.568e-4]),
  E −3.966e-4 (CI [−7.700e-4, −7.125e-5]); 31-D ablation N +8.812e-5 (CI
  [−1.959e-4, 3.573e-4]), E −3.959e-4 (CI [−7.696e-4, −6.954e-5]); historical
  estimate−truth values are in the M-1 errata archive only.  All reported slopes use
  `e=true−estimate`.
* **Conclusion and D040 designation**: the controlled pilot does **not** justify the
  31-D CNN-scalar extension; 30-D and 31-D are statistically indistinguishable on the
  pre-registered validation loss and outage/aided metrics, 31-D's only CI-separated
  difference is a ≈1 mm 300 s aided 2D effect, and it adds 2,593 parameters (≈0.12%) for
  no meaningful gain.  The 30-D input matches the paper's stated 1×30 LSTM input and is
  the simpler, paper-consistent configuration.  **D040 (lead decision; supersedes D006)**
  designates the 30-D model as the **primary verification candidate** (frozen checkpoint
  SHA-256 `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`) and retains
  the 31-D CNN-scalar extension as a **reported ablation/sensitivity only** (SHA-256
  `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`), with no separate
  50-pair run.  Both checkpoints and all results/hashes are preserved.  Caveats: one run
  per architecture, the 6 validation seeds were used for selection for both runs (not
  independent), 60 s t=0 windows, pilot scale (D035); small paper-scale effects cannot be
  ruled out.  **The 6-seed 300 s fully-aided analog E-slope CI warning applies to both
  models.**  No 30-D/31-D 50-pair runs have been performed; Gate C (critic audit) is active.
  Machine-readable evidence: `artifacts/logs/ai/pilot_comparison.json`; concise summary:
  `artifacts/logs/ai/pilot_comparison.md`; per-seed metrics:
  `artifacts/logs/ai/pilot_{30d,31d}/validation_per_seed_120s.json`; hashes:
  `artifacts/logs/ai/pilot_30d/artifact_hashes.txt` and
  `artifacts/logs/ai/final_artifact_hashes.txt`.
