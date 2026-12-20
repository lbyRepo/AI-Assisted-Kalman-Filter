# AI package API, assumptions, and Gate A evidence (`dlkf.nn`)

Owner: `ai-engineer`. Scope: `src/dlkf/nn/**`, AI configs (`configs/ai_*.yaml`),
AI tests (`tests/test_nn_*.py`), AI checkpoints/logs under `artifacts/`, and this file.

This package implements the paper's CNN-LSTM learned-filter policy, its training loop,
and its inference adapter **against the shared navigation API** (`dlkf.nav`).  It does not
re-implement mechanisation, filtering, feature extraction, the simulator, or the outage
schedule; all of those are used through `src/dlkf/nav/**`.  Reference PVA is used only
in the loss and validation metrics; it never enters policy inputs, features, or the
filter.

Gate status: **Gate A implementation and both pilot runs complete; Gate A certified;
critic audit (Gate C) active; D040 applies; M-1 sign erratum corrected.**  Paper-scale
training was not run (see §9–§10).  All reported errors/slopes use `e = true − estimate`
(M-1; all reported slopes use `e=true−estimate`).  **D040 (supersedes D006):** the paper-consistent **30-D** LSTM input is the
**primary verification candidate**; the **31-D** CNN-scalar extension is retained as a
reported **ablation/sensitivity** only, with no separate 50-pair run.  The **frozen
verification candidate** is `artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`; the 31-D ablation
checkpoint is `artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
`1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`.  Both checkpoints
and all results are preserved.  No 30-D/31-D 50-pair runs have been performed by AI;
the 6-seed 300 s fully-aided analog E-slope CI warning applies to both models.

---

## 1. Quick start

### Train (smoke / pilot / unexecuted full-scale configs)

```bash
# Full test suite (nav + AI), from the repository root
MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q

# Tiny end-to-end smoke (3 epochs, 4 x 8 s windows, ~9 s)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train \
  --config configs/ai_smoke.yaml --run-id smoke_31d --overwrite

# Reduced 30-D paper-consistent PRIMARY pilot (D040, task-7; 100 x 60 s, 80 epochs)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train \
  --config configs/ai_pilot_30d.yaml --run-id pilot_30d --overwrite

# Reduced 31-D CNN-scalar ablation/sensitivity pilot (D040; same protocol/data/seeds)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train \
  --config configs/ai_pilot_31d.yaml --run-id pilot_31d --overwrite

# Paired 30-D primary vs 31-D ablation comparison (pilot_comparison.json/.md; D040)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/logs/ai/compare_pilots.py

# Unexecuted full-scale configs (8 h pool, 500 epochs, batch 50); NOT run (see §9).
# They retain the D035 60 s-window/t=0 deviations, so they are not paper-faithful either.
#   configs/ai_train_30d.yaml (paper-consistent primary candidate), configs/ai_train_31d.yaml (31-D ablation/sensitivity candidate)

# Evaluate the frozen verification candidate (30-D primary) on the configured validation pool
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.evaluate \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --config configs/ai_pilot_30d.yaml \
  --out artifacts/logs/ai/pilot_30d/best_validation.json
# (31-D ablation/sensitivity: use artifacts/checkpoints/ai/pilot_31d/best.pt + configs/ai_pilot_31d.yaml.)

# Evaluate a checkpoint on a single simulated dataset (production alignment path; 30-D primary)
PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.evaluate \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --config configs/ai_pilot_30d.yaml --mode sim_dataset \
  --geometry-seed 9601 --trial-seed 9701 --duration-s 300 \
  --outage 120 180 --out artifacts/logs/ai/pilot_30d/validation_9601_300s.json
```

`train_from_config(cfg, ...)` and `load_policy(path)` are the programmatic entry points.

### Verification / inference integration

```python
import torch
from dlkf.nn import load_policy
from dlkf.nav import (FilterConfig, SimConfig, simulate, align_gnss_aided, run_learned)

policy = load_policy("artifacts/checkpoints/ai/pilot_30d/best.pt")  # D040 frozen verification candidate (30-D primary); eval(), CPU float64
# 31-D ablation/sensitivity checkpoint: artifacts/checkpoints/ai/pilot_31d/best.pt
# Dev/validation pair for API illustration only (9601/9701); never use verification
# seeds 10000-10004/20000-20049 for AI development or selection.
ds = simulate(SimConfig.from_yaml("configs/sim_mixed.yaml"), seed=9701, geometry_seed=9601)
flt = FilterConfig.from_yaml("configs/nav_learned.yaml")
init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid,
                        ds.t_gnss, ds.reference, flt)
result = run_learned(
    torch.as_tensor(ds.imu_raw, dtype=torch.float64)[None], ds.dt_imu,
    torch.as_tensor(ds.gnss_pv, dtype=torch.float64)[None],
    torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None],
    None,                      # learned schedule from flt.update_stride_s (1 s) or pass an explicit mask
    policy,
    init.state,
    None,                      # hidden=None -> policy creates zero (h,c) for active samples
    flt, ds.reference,
    t_imu=torch.as_tensor(ds.t_imu, dtype=torch.float64),
    t_gnss=torch.as_tensor(ds.t_gnss, dtype=torch.float64),
    P_init=init.P[None],       # optional diagnostic covariance; not a DLKF output (D026)
    store_features=False,
)
```

The example above uses AI validation seeds (geometry 9601 / trial 9701) **only for
illustration of the API**; no verification seed (geometry 10000–10004 / trial
20000–20049) is used by AI training, validation, normalisation, or model selection, and
none appears in this example.  The loader returns the policy in `eval()` mode with no
random operations; no covariance, NIS, or NEES claim is made for the learned filter
(D026).  Verification uses CPU float64 with `run_learned` as above, but with the frozen
verification manifests/seeds.  The learned filter has no covariance output in the
paper's formulation; any internal covariance in `run_learned` is diagnostic only.

---

## 2. Policy interface and architecture

### 2.1 Policy protocol

The nav runner calls the policy only at active (valid, mapped, scheduled) GNSS updates:

```
policy(cnn_window[B_a, M=50, 15], features30[B_a, 30], hidden)
    -> (gain[B_a, 9, 6], imu_correction[B_a, 6], hidden_new)
```

* Inputs are the raw physical-unit CNN windows and 30-D causal features produced by
  `dlkf.nav` (D009).  The policy owns all normalisation.
* `gain` is row-major `9x6`: rows `[δp, δv, δψ]`, columns `[p, v]`; no softmax/clipping.
* `imu_correction` is `[c_ax, c_ay, c_az, c_gx, c_gy, c_gz]` in FRD; the nav runner
  subtracts it from subsequent raw IMU samples until the next active policy call.
* `hidden` is `None` or `(h, c)` with both tensors shaped `(B, 4, 256)`
  (batch-leading!).  PyTorch's LSTM expects layers first; the policy transposes
  internally to `(4, B, 256)`.  This layout is required by the nav runner's
  `tree_index`/`tree_scatter`, which index/set dimension 0.  Zero initial hidden.
  The runner carries the hidden state across active updates and leaves it untouched
  (frozen) for skipped/inactive/outage epochs; tested with the real policy.
* The same `forward` is used in training and inference.  Dropout is active only in
  `train()` mode; `eval()` disables it.  There are no batch-statistics layers.  The
  model is deterministic in eval mode.
* The **paper-consistent 30-D primary (D040)** is `input_mode="30"`: the CNN is not
  instantiated at all (no CNN parameters) and the LSTM input is the 30 features only.
  The nav runner still passes a window; it is ignored.  The **31-D CNN-scalar
  ablation/sensitivity** (D040; D006 superseded) is `input_mode="31"`:
  `[CNN scalar, 30 features]`.  D040 changes the primary/ablation role labels and the
  verification candidate, not the policy code or the two input modes; the code's
  `PolicyConfig.input_mode` default remains unchanged.

### 2.2 Architecture (frozen by contract §4.4; paper §2; D040 supersedes D006 role labels)

| Component | Implementation |
|---|---|
| CNN encoder (31-D only) | `Conv1d(15→32, kernel 3, stride 1, padding 1, 'same') → LeakyReLU(0.01) → Conv1d(32→1, kernel 3, padding 1) → LeakyReLU(0.01) → global average over M` |
| CNN readout | global average over the 50 time steps to one scalar per sample |
| LSTM | 4 stacked layers, hidden size 256, input 30 (paper-consistent primary per D040) or 31 (CNN-scalar ablation/sensitivity; D006 superseded), zero initial hidden, LSTM dropout 0 |
| FC | `256 → 512 → 256` with LeakyReLU(0.01) |
| Dropout | `0.5` after the FC1 activation (between FC1 and FC2) and after the FC2 activation (between FC2 and the heads); active only in `train()` |
| Heads | three separate linear layers: gain `256→54` (reshaped row-major to `9x6`), accel correction `256→3`, gyro correction `256→3` |
| Outputs | linear, no clipping/normalisation/nonlinearity at inference |
| Parameters | 2,152,252 (30-D primary) / 2,154,845 (31-D ablation/sensitivity), counted in `tests/test_nn_model.py` |

**Assumptions not fixed by the paper** (recorded here, in the config, and in each
checkpoint's `architecture` block):

* CNN kernel size 3 with same padding; LeakyReLU after each conv (including the second);
  global average over time as the pooling/readout (instead of max/gated readout).  The
  paper gives only the channel counts 15→32→1.
* LeakyReLU negative slope 0.01 (PyTorch default; paper does not specify).
* Dropout placement as above; the paper says dropout layers are integrated between
  fully connected layers and reports rate 0.5.  No dropout is placed inside the LSTM or
  CNN (`lstm_dropout=0`).
* LSTM input width: **30-D is the paper-consistent primary per D040** (30 features,
  CNN bypassed); the 31-D `[CNN scalar, 30 features]` input is the earlier D006
  implementation extension, now retained as a reported ablation/sensitivity only
  (D006 superseded by D040).  Both modes remain implemented and tested.
* Head initialisation is an engineering choice (the paper is silent): all head *weights*
  are initialised to zero; the gain-head *bias* is initialised to the one-step
  MBKF-like diagonal gain `K_init = P0 Hᵀ (H P0 Hᵀ + R)^{-1}` with `H=[I6 0]` at the
  configured P0/R (lever arm is zero in the training configs), and the accel/gyro
  correction-head biases are zero.  Other layers use PyTorch default initialisation.
  Consequence: at initialisation the policy outputs exactly `K_init` and zero IMU
  correction (a stable warm start), and the very first optimizer step produces zero
  gradient for upstream CNN/LSTM/FC parameters because the head weights are zero.  From
  the second optimizer step onward all parameters receive finite, nonzero gradients
  (`test_gradients_reach_all_trainable_parameters`).  No inference-time nonlinearity or
  clipping is added by this choice; verification receives the trained weights and bias.
* No gain clipping/normalisation exists at inference.  The only training stability device
  beyond the paper's dropout is global gradient-norm clipping at 1.0
  (`training.gradient_clip_norm`), logged as the pre-clip gradient norm; it does not
  exist in the inference path.

---

## 3. Normalisation buffers

The policy owns four buffers (`cnn_mean`, `cnn_std` shape 15; `features_mean`,
`features_std` shape 30) stored in the checkpoint state dict and repeated in the
checkpoint `normalization` metadata.

Recipe (`compute_normalization_statistics` in `src/dlkf/nn/train.py`):

1. One deterministic pass over **all training windows** at the full training length, with
   the training outage/update-stride distribution drawn from a fixed configured RNG seed
   (`data.normalization.rng_seed`; separate from the epoch seed), through the nav runner
   in `eval()` mode with the **initial policy** (gain = `K_init`, correction = 0).
2. Accumulate the raw CNN windows and 30-D features at active updates only; zero-padded
   CNN rows at sequence starts are included.  Mean and standard deviation per channel /
   feature; standard deviations are floored at `data.normalization.min_std` (0.01 in the
   shipped configs) and the empirical and floored values are both logged.
3. The floor matters for the attitude components of `xpost`: with the initial
   MBKF-like gain the attitude-gain rows are zero, so those six feature channels have
   exactly zero variance in the statistics pass; without a floor later nonzero attitude
   corrections would be divided by ≈1e-6.  The floor is documented and only affects
   degenerate/near-degenerate channels (in the pilot it changes only those six channels
   and a few gyro CNN channels in short smoke data).  It is set before training and is
   frozen in the checkpoint; it is not a data statistic and is not derived from
   validation or verification data.
4. Buffers are computed from the training pool only — never from reference PVA,
   validation seeds, or verification seeds.  They are not updated during training.
5. At inference the same buffers are used, so train/inference parity is exact (state
   dict loading is verified against the metadata in `load_policy`).

---

## 4. Loss and adaptive weighting

Reference PVA is used only here and in validation metrics.

* **Smooth-L1** (PyTorch `smooth_l1_loss`, `beta=1.0`, Girshick 2015) is applied to
  per-axis NED position errors and per-axis NED velocity errors, averaged over batch,
  time, and the three axes.  The attitude loss is smooth-L1 of the **geodesic angle**
  between filtered and reference quaternions `q_nb`, radians, averaged over batch and
  time.  The geodesic angle is `2·atan2(||vec(q_ref⁻¹ q_hat)||, |w(q_ref⁻¹ q_hat)|)`
  (quaternion sign ambiguity handled by `|w|`, range [0,π]).
* **Adaptive weights** (paper: weights chosen relative to component losses and reduced
  as the filter converges; no formula is given):
  * Maintain a detached EMA of the three unweighted component losses, `L̄_i` (decay 0.99
    by default), initialised from the first optimizer step's losses and updated after
    each optimizer step using the current batch's unweighted losses.
  * Weights are inverse to the EMA and normalised to mean one:
    `raw_i = mean_j(L̄_j) / max(L̄_i, 1e-12)`, then clipped per component to
    `[0.05, 50]`, then divided by the mean of the clipped weights.  The weighted total
    is `Σ C_i L_i` (a mean weight of 1 keeps the overall scale comparable across training
    phases).  Thus position-dominant phases give larger weights to velocity and
    attitude, and the ratios contract toward 1 as the losses become comparable.  This
    is the inverse-EMA rule required by contract §8 ("adaptive weights proportional to
    inverse unweighted losses (EMA)"); it is an explicit interpretation of the paper's
    qualitative description.  Weights, unweighted components, and gradient norms are
    logged at every step (`steps.jsonl`) and averaged per epoch (`epochs.jsonl`).
  * The validation metric uses the **unweighted** sum of the three smooth-L1 components
    so it is independent of the training weights.
* **Pre-registered model-selection metric**:
  `validation_total_unweighted_loss` = mean over the fixed validation pool of
  `smooth_l1(position) + smooth_l1(velocity) + smooth_l1(attitude)` (dropout off, no
  grad).  Lower is better.  The initial (untrained) policy is included as a candidate
  (validated at epoch 0 and saved as `initial.pt`), so training cannot silently select a
  checkpoint worse than the K_init-only model.  The metric and the validation seeds
  (9601–9606, 9701–9706, all in 9000–9999) are fixed in the configs before training.
* Manual smoke: the validation metrics also report RMS position (2D/3D) over the outage
  and aided regions, velocity 3D RMS, and geodesic attitude RMS.  Outage intervals are
  half-open `[a,b)`.

---

## 5. Training data, seeds, and protocol

### 5.1 Generator distribution

`configs/ai_sim_train.yaml` references `configs/nav_imu_adis16465.yaml` and is otherwise
the same as `configs/sim_mixed.yaml` (50 Hz IMU, 1 Hz GNSS, same GNSS noise standard
deviations, lever arm zero, same mixed 300 s trajectory family, same datum) except that
`gnss.outages` is empty: outages are applied through the runner's `gnss_valid` mask so
the training loop can draw a random outage per sub-trajectory per epoch, and validation
uses a fixed outage.  The ADIS profile includes the certified D029 stress feature: an
independent per-trial, per-axis uniform constant turn-on bias of ±0.02 m/s² (accel) and
±0.0002 rad/s (gyro) in addition to stationary GM bias, on/off step bias, and white
noise.  The D029 draw is reconstructed from the trial seed by the simulator; per-window
draws are recorded in the data logs (`d029_turn_on_draws.json`; see §9).  It is an
explicit stress assumption, not a datasheet value.

Each **training window** is simulated independently with `dlkf.nav.simulate` from the
mixed template using its own (geometry_seed, trial_seed) pair; the windows are 60 s at
50 Hz (a 1-min sub-trajectory; the paper allows 1–2 min).  The first valid GNSS epoch is
always t=0 and the production data-only `align_gnss_aided` initializer is used (only
IMU/GNSS; no reference).  All training windows start at **t=0** of the mixed template;
validation windows also start at t=0.

**Why not randomly placed 1–2 min sub-trajectories?**  With the frozen D005 data-only
alignment, a window starting mid-motion has only the preceding
`alignment_static_window_s` (1 s) of IMU for accelerometer levelling.  In turns this
biases roll/pitch strongly, and at mid-drive stops the yaw prior (0) is invalid because
the true heading is not zero.  Measurements made while diagnosing this: a window
starting at 226 s (figure-eight turn) aligned to roll 0.29 rad vs true 0.077 rad, and the
resulting xpost/innovation feature standard deviations reached ~166 m / ~314 m compared
with ~3 m for t=0-start windows; alternative yaw handling at low speed is not reliable
with 0.05 m/s GNSS noise.  Using such windows would train on alignment transients that
do not exist at verification (whose 300 s runs start at t=0 with a static initial
period) and could destabilise the filter.  This is an explicit departure from the
paper's "truncate into fixed-length sub-trajectories": our windows are **not** randomly
located within a longer drive; they are the first 60 s of the template.  Consequently
the training distribution covers acceleration, braking, straight driving, turns and a
stop (0–60 s) but not the later figure-eight/altitude-change manoeuvres; this is a
documented limitation and a candidate for a future extension if the alignment/carry-in
question is solved.  The data builder still supports `start_mode="random"/"mixed"` with
history alignment for experiments/tests, but no shipped config uses it.

### 5.2 Training schedule (paper §3; contracts §8)

* **Warm-up / ramp**: epochs 1–20 (0-based 0–19): 20 s windows, no outages; length ramps
  linearly to the full 60 s window by epoch 40; outages are enabled **from epoch 40**
  (see deviation below).  The scheduler is cosine annealing with `eta_min=0`.
* **Outages**: from epoch 40, each sub-trajectory/epoch gets one random outage interval
  of duration U[10,30] s, placed with start margin 10 s and end margin 5 s inside the
  window (same sampler as nav `sample_training_outages`), applied as an invalid GNSS
  mask with NaN measurement rows.  No policy call occurs during an outage; the held
  correction and hidden state are frozen by the nav runner.
* **Update stride**: each sub-trajectory/epoch draws an integer update stride from
  {2,3,4,5} s; the schedule is anchored at t=0 (`build_update_schedule`).  Validation
  uses stride 1 s (every valid GNSS epoch).
* **Deviation — outage start epoch**: the paper says only that outages are not simulated
  during the first 20 warm-up epochs and the length ramps to full by epoch 40.  We keep
  outages disabled for epochs 0–39 (the whole warm-up including the ramp).  Rationale:
  a 10–30 s outage plus start/end margins does not fit 20–40 s windows; enabling it with
  reduced margins would be a different sampler than the paper's 10–30 s design.  This
  delays outage exposure relative to the literal reading by 20 epochs.  The pilot (80
  epochs) still contains 40 epochs with outages (the full-length phase).  A sensitivity
  to enabling outages earlier (with shorter windows/margins) is not yet run; it is
  recorded as an open item for the critic/lead.
* **Optimizer**: Adam, lr 1e-3, weight decay 1e-5, batch size 50 (paper Table 1).
  Cosine annealing per epoch, `T_max = scheduler_epochs` (500 for the unexecuted main
  configs; 80 for the reduced pilot; 3 for the smoke).  Global gradient-norm clipping
  at 1.0 is a training-only stability device, documented in §2/§9.
* **Device/precision**: CPU float64, 4 threads.  Training is not run in float32/MPS; see
  §8 for the non-equivalence evidence.  The learned filter's optional diagnostic
  covariance is disabled (`track_covariance: false`) for speed (D026).
* **Per-epoch resampling**: outage interval and update stride are redrawn each epoch for
  each window (the contract's "per-epoch random 10–30 s outages"); the simulated
  trajectories and noise/bias realizations are fixed for the run.
* **Batch order**: a deterministic per-epoch permutation from `SeedSequence([seed,
  epoch, 1009])`; all randomness is logged/derived from explicit seeds.

### 5.3 Validation and selection

The configs use validation geometry seeds **9601–9606** and trial seeds **9701–9706**
(all in 9000–9999); windows are 120 s, starting at t=0, with a fixed outage
`[60,90)` s and stride 1 s.  These seeds are disjoint from training and from the
navigation baseline's tuning/validation seeds; verification geometry seeds
10000–10004 and trial seeds 20000–20049 are never used.  `validate_seed_policy`
rejects any forbidden seed before a simulator call; the full manifests are written to
`seeds.json` and `data_manifest.json`.  Model selection uses only the validation pool
and the pre-registered metric in §4.  No test/verification seed is used for
normalisation, selection, or stopping.

### 5.4 Seeds

* Training: geometry seeds and trial seeds are expanded from configured
  `geometry_seed_start`/`trial_seed_start` + `num_samples`; the shipped configs use
  seeds < 9000 and log every pair.
* Validation: geometry 9601–9606 / trial 9701–9706 (in 9000–9999).
* Verification: geometry 10000–10004 / trial 20000–20049 are forbidden to AI roles.
* Auxiliary RNG seeds: slice-start RNG (`data.training.slice_rng_seed`, unused in
  shipped zero-start configs but still logged), normalisation RNG
  (`data.normalization.rng_seed`), per-epoch condition/shuffle RNG
  (`SeedSequence([training.seed, epoch, 1009])`), and the model/init/dropout seed
  (`training.seed`).  Every generator seed and RNG seed is in the logs.

---

## 6. Checkpoint format and loader

Checkpoints are plain `torch.save` dictionaries (not pickled modules) with
`format="dlkf_ai_policy_checkpoint"`, `format_version=1`:

* `model_config` (PolicyConfig dict), `state_dict` (parameters + normalisation
  buffers), `normalization` (same buffers explicitly), `architecture` (parameter count,
  layout, output conventions);
* `run_config`, `seeds` (training/validation manifest), `selection_metric`, `training`
  (epoch, global step, device/dtype), `validation` (current), `best_epoch`,
  `best_metric`, `best_validation`, `created_utc`, `environment` (python/torch/platform,
  git commit + dirty flag, AI source SHA-256, argv, threads);
* `last.pt` additionally has `resume` (optimizer, scheduler, EMA losses, torch RNG
  state); `best.pt` and `initial.pt` do not.  Files are written atomically.

`load_policy(path, dtype=torch.float64, device="cpu")` validates the format/version,
loads the policy config and state dict strictly, verifies that the explicit
normalisation metadata matches the buffers in the state dict, and returns the policy in
`eval()` mode.  Loaded-model evaluation reproduces the in-training validation metric to
about 1e-8 relative (float64 kernel-layout differences); two loaded/evaluated models and
two identically seeded training runs are bit-identical (tested).  Checkpoint SHA-256
hashes are reported in the Gate A report.

---

## 7. Tests (Gate A)

Command: `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` from the repository root.
Result at this gate: **114 passed** (71 navigation tests + 43 AI tests; ≈66–76 s across
runs, including the final rerun after documentation/config-comment cleanup).  AI test
files:

| File | Coverage |
|---|---|
| `tests/test_nn_model.py` | 30-D primary/31-D ablation forward shapes; CNN bypass and no CNN parameters in the 30-D primary; zero hidden/batch-leading hidden layout; train/eval parity with dropout disabled; dropout active in train and off in eval; no batch-dependent state/BatchNorm; head initialisation (`K_init`, zero correction); normalisation buffers affect forward and round-trip through state dict; frozen parameter counts; invalid-shape errors; architecture guard rejects deviations; forward signature has no truth/reference arguments |
| `tests/test_nn_losses.py` | smooth-L1 values; known geodesic rotations and quaternion sign; P/V/attitude component losses and gradients; inverse-EMA adaptive weights (balance, clipping, normalisation); EMA detach/decay; outage vs aided RMS metric behavior |
| `tests/test_nn_config.py` | all AI configs validate; seed ranges and forbidden verification seeds; training/validation disjointness; config rejects non-float64/non-CPU and non-paper architectures; final simulator distribution (ADIS profile + D029 bounds + GNSS noise + trajectory family) matches verification config; config hash/seed manifest stability; warm-up/ramp length schedule; deterministic outage/stride sampler ranges; K_init formula; mixed-start history alignment; forbidden seeds rejected before simulation |
| `tests/test_nn_training.py` | end-to-end training through `run_learned`; logs/checkpoints; seed manifest; D029 profile in data manifest; normalisation floor; checkpoint load/eval metric parity; production-path `SimDataset` evaluation; deterministic same-seed training and resume == uninterrupted; small overfit loss decrease; no policy call during outage + hidden freeze across outage with the real policy (B=1 and mixed B=2); gradients reach the gain/IMU-correction heads at step 0 and all CNN/LSTM/FC parameters after one update; finite-difference gradient check through the policy and runner; truth-mutation test showing policy inputs are unchanged while the loss changes; no reference in alignment; verification seeds unused by configs |

The long pilot training is intentionally **not** part of pytest; the smoke invoked by the
test suite uses tiny pools and finishes in ~14 s total for the AI files.  The smoke CLI
(configs/ai_smoke.yaml) is a separate artifact run (`artifacts/logs/ai/smoke_31d`,
`artifacts/checkpoints/ai/smoke_31d`): 3 epochs, 4×8 s windows, complete, best validation
total unweighted loss 0.140887 at epoch 2; checkpoint reload reproduces it (test
coverage).

---

## 8. Numerical precision: float32 is not equivalent to the float64 reference

The navigation core is a CPU float64 reference (D018).  Training/inference in this
package uses **CPU float64 only**; `validate_training_config` rejects other dtypes/device
and MPS lacks float64.  Evidence (recorded in
`artifacts/logs/ai/float32_vs_float64_check.json`): with a zero policy (no updates, no
corrections) on a 20 s simulated ADIS sequence (seed 3001, geometry 1001), the final
signed position error (`e = true − estimate`, M-1 corrected) was
`[-2.25, -0.62, 3.49] m` in float64 versus `[-29.72, 0.54, 3.72] m` in float32, and
mean squared position error 1.326 vs 51.614; with a K_init-like policy the mean squared
position errors were 0.193 vs 2.466.  The historical `estimate − truth` vectors
(`[2.25, 0.62, -3.49]` / `[29.72, -0.54, -3.72]`) are preserved in the M-1 errata
archive only as history.  MPS float32 was also much
slower for the sequential nav loop (~33 s vs ~1 s forward for the 20 s case).  Training
in float32 would therefore optimise a numerically different filter; we do not use it.
The float64 CPU loop is the reference for training and verification.

---

## 9. Achieved scale, pilot results, and limitations

**Sign convention (M-1 erratum).** All reported errors and slopes use the frozen
convention `e = true − estimate` (contracts §3, D003, verification §4.4).  Earlier AI
analog outputs used `estimate − truth`; M-1 corrected the sign in both
`analyze_pilot.py` scripts, `compare_pilots.py`, `float32_vs_float64_check.py`, and the
affected summaries/docs.  Only signs of signed errors/slopes and their mirrored
bootstrap CIs changed; magnitudes, pass/fail checks, and conclusions are unchanged (the
AI analog computes no TOST/equivalence statistic).  Original files and original/corrected
SHA-256 hashes are preserved in `artifacts/logs/ai/errata_M1_estimate_minus_truth/`.
Historical `estimate − truth` signed slopes are retained **only** as clearly labelled
history: 31-D best N −8.81e-5, E +3.96e-4 m/s; 30-D best N −8.72e-5, E +3.97e-4 m/s;
initial N −1.69e-4, E +5.44e-4 m/s.  All reported slopes use `e=true−estimate`.

**D040 m-2 config-comment correction.** Header comments in the four AI pilot/full-scale
configs were corrected to 30-D primary / 31-D ablation (D006 superseded) without changing
any YAML value or behavior (verified by YAML-equality checks).  Run records retain the
original config hashes (30-D pilot `c220...`; 31-D pilot `7e6d...`); current config file
hashes are 30-D pilot `fe0544...`, 31-D pilot `9f6605...`, 30-D train
`1b9b1909...`, 31-D train `88540fa6...`.  Originals and full hashes are in the errata
manifest.

### 9.1 Gate A runs, achieved scale, and checkpoint paths

| run | config | training windows | simulated hours | epochs | optimizer steps | batch | wall time | best validation loss |
|---|---|---|---:|---:|---:|---:|---:|---:|
| smoke (31-D code path; not a verification candidate) | `configs/ai_smoke.yaml` | 4 × 8 s | 0.0089 h | 3 | 6 | 2 | 8.5 s | 0.140887 (epoch 2) |
| pilot 31-D (CNN-scalar ablation/sensitivity; D040) | `configs/ai_pilot_31d.yaml` | 100 × 60 s | 1.667 h | 80 | 160 | 50 | 1171.4 s (≈19.5 min) | 0.828322 (epoch 79) |
| full-scale 30-D primary / 31-D ablation candidate (unexecuted; retains D035 60 s/t=0 deviations, not paper-faithful) | `configs/ai_train_30d.yaml`, `ai_train_31d.yaml` | 480 × 60 s planned | 8 h planned | 500 planned | 5000 planned | 50 | not run | — |
| **pilot 30-D (paper-consistent primary; frozen verification candidate; D040)** | `configs/ai_pilot_30d.yaml` | 100 × 60 s | 1.667 h | 80 | 160 | 50 | 1355.5 s (≈22.6 min) | 0.828773 (epoch 69) |

* Config file basenames are retained from before D040; their header comments were
  corrected under D040 m-2 (comment-only; YAML values and behavior unchanged; see
  `artifacts/logs/ai/errata_M1_estimate_minus_truth/`).  D040 role labels are those used
  in this document and the Gate A report.
* All runs used **CPU float64** (Apple M4, 24 GB; 4 PyTorch threads), data-only
  `align_gnss_aided`, dropout 0.5 in training only, Adam lr 1e-3 / weight decay 1e-5,
  cosine annealing, global gradient-norm clipping 1.0, batch 50 for the pilots and the
  unexecuted paper configs.  Both pilots' `paper_scale` fields are **false**.
* 31-D pilot wall time is the training loop + initial/final validation (1171.4 s); data
  generation took 2.90 s and the normalisation pass 5.0 s.  The 30-D pilot wall was
  1355.5 s (22.6 min) training+validation, plus 4.7 s data generation and 7.1 s
  normalisation; it ran under concurrent machine load (other agents' jobs), so the wall
  difference is not an architectural timing comparison.  The 30-D run met the ≤25 min
  task-7 budget.  The 31-D pilot was run with
  `PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 -m dlkf.nn.train --config
  configs/ai_pilot_31d.yaml --run-id pilot_31d --overwrite` (stdout:
  `artifacts/logs/ai/pilot_31d_stdout.log`).  The smoke run used the same command with
  `configs/ai_smoke.yaml --run-id smoke_31d`.
* **Checkpoint paths and SHA-256 (D040 roles):**
  * **Frozen verification candidate — 30-D paper-consistent primary:**
    `artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
    `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`;
    last/resumable `artifacts/checkpoints/ai/pilot_30d/last.pt`, SHA-256
    `2333e5986703717f23a8466882d5d6276007cfac2b96846e12edb65404942356`;
    initial/K_init comparator `artifacts/checkpoints/ai/pilot_30d/initial.pt`, SHA-256
    `39938e6ea54b0058b12b85a8f6e7193fd88d0bc1002022a80a50a3290a5701a5`.
    Run-recorded config hash `c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04`;
    current config file hash `fe054418ba6af5de5e1b0e49c85ed4719be12d0af2c8eff96cf851b54089cd5c`
    (m-2 comment-only correction; YAML values identical);
    same AI code SHA `b1fbb69b...`; git HEAD `97f8552c...` (`git_dirty=true`).
  * **31-D CNN-scalar ablation/sensitivity:** `artifacts/checkpoints/ai/pilot_31d/best.pt`,
    SHA-256 `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`;
    last `artifacts/checkpoints/ai/pilot_31d/last.pt`, SHA-256
    `1d32e2517bcbc3f8c473f033bb388439ca4c663863770d6f40539c9b795857a8`;
    initial/K_init comparator `artifacts/checkpoints/ai/pilot_31d/initial.pt`, SHA-256
    `3076acbf22db43ec9057b06f4d9e615c3df1cd99a6802d425bd7ba395d218c23`.
    Run-recorded config hash `7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f`;
    current config file hash `9f66056c903fc27c3adf2e5b29db5fcf6bf8ef4c6004f2e07e23364c47df8413`
    (m-2 comment-only correction; YAML values identical);
    git HEAD `f5acd39b...` (`git_dirty=true`).
  * Smoke best (31-D code path; not a verification candidate):
    `artifacts/checkpoints/ai/smoke_31d/best.pt`, SHA-256
    `a531b91963c95115bd546e0ca3ffadcb778db2c7d14504f2489585364890c138`.
  * Artifact hashes: `artifacts/logs/ai/pilot_30d/artifact_hashes.txt`,
    `artifacts/logs/ai/pilot_31d/artifact_hashes.txt`, and
    `artifacts/logs/ai/final_artifact_hashes.txt`.
* Run metadata: 30-D primary run-recorded config hash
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
* Logs/curves: 30-D primary in `artifacts/logs/ai/pilot_30d/`, 31-D ablation in
  `artifacts/logs/ai/pilot_31d/` — `summary.json`, `epochs.jsonl`, `steps.jsonl`,
  `validation.jsonl`, `loss_curves.png`, `validation_metrics.png`, `grad_norm.png`,
  `history_summary.json`, `normalization.json`, `seeds.json`, `data_manifest.json`.
* Seeds: training geometry **2000–2099**, trial **4000–4099**; validation geometry
  **9601–9606**, trial **9701–9706**; slice RNG seed 5151, normalisation RNG seed 6161,
  training seed 4242 (model init/dropout/shuffle), per-epoch condition RNG
  `SeedSequence([4242, epoch, 1009])`.  The same seeds are used by both pilots; every
  seed is listed in each run's `seeds.json`/`data_manifest.json`; no seed in
  10 000–10 004 or 20 000–20 049 was used.  The D029 per-window constant turn-on bias
  draws (bound ±0.02 m/s² accel, ±0.0002 rad/s gyro) are in
  `artifacts/logs/ai/pilot_31d/d029_turn_on_draws.json` (verified against fresh
  simulator runs; constant in time) and identically in
  `artifacts/logs/ai/pilot_30d/d029_turn_on_draws.json` (same trial seeds).

### 9.2 31-D CNN-scalar ablation/sensitivity — pre-registered validation results (120 s windows, fixed outage [60,90) s, stride 1 s)

D040 designates the 30-D model as primary; this subsection preserves the complete 31-D
ablation/sensitivity pilot record (the paper-consistent 30-D primary results and the
controlled comparison are in §9.2A).  The frozen verification candidate is the 30-D
checkpoint.

Selection metric = unweighted smooth-L1 PVA loss over the 6 validation windows
(`validation_total_unweighted_loss`), lower is better; the initial policy (epoch 0) is
included as candidate.  Selected epochs (full history in `validation.jsonl`):

| epoch | validation loss | outage 2D RMS [m] | outage V3D [m/s] | outage attitude [rad] | aided 2D RMS [m] | aided V3D [m/s] | aided attitude [rad] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (K_init) | 2.3709 | 29.27 | 2.554 | 0.0180 | 0.704 | 0.119 | 0.0160 |
| 9 | 1.2111 | 14.71 | 1.420 | 0.0329 | 0.689 | 0.106 | 0.0395 |
| 19 | 0.9856 | 11.18 | 1.112 | 0.0136 | 0.677 | 0.099 | 0.0143 |
| 39 | 0.9123 | 10.72 | 1.091 | 0.0107 | 0.689 | 0.107 | 0.0102 |
| 59 | 0.8320 | 9.59 | 1.008 | 0.0113 | 0.683 | 0.101 | 0.0106 |
| **79 (best)** | **0.8283** | **9.11** | **0.967** | **0.0091** | **0.673** | **0.099** | **0.0095** |

Best validation components: position 0.79155, velocity 0.03673, attitude 4.44e-5;
active validation updates 546; policy calls 91.  The checkpoint loader evaluation
reproduces the same loss to ~1e-9 (`initial_validation_120s.json`,
`best_validation_120s.json`; initial 2.3708845, best 0.828321764).  The best checkpoint
is the final epoch; no early stopping was triggered.

**Learning beyond the initial gain bias (K_init-only comparison).**  The initial policy
has zero head weights, gain bias K_init (position diagonal 0.973, velocity diagonal
0.990), zero correction head biases, and validation loss 2.3709.  The trained checkpoint
has gain bias position diagonal ≈0.900–0.904, velocity diagonal ≈0.939–0.957, attitude
gain bias up to 0.0145; correction head biases accel ≈[-0.00175, -0.00017, 0.00192] m/s²
and gyro ≈[9.2e-5, 4.1e-5, 8.2e-5] rad/s; head-weight Frobenius norms are nonzero
(gain 0.650, accel 0.163, gyro 0.078 vs 0 at initialisation) and CNN/LSTM/FC weights
changed (e.g. fc1 Frobenius 13.09→5.97, LSTM input weight 6.42→0.36, CNN conv0
3.25→1.28).  On validation seeds the trained policy reduces the loss by 65%, the
120 s/30 s-outage 2D RMS from 29.27 m to 9.11 m, and the outage/attitude error too.
The improvement is therefore not confined to the gain bias (weight-level diagnostics:
`checkpoint_learning_diagnostics.json`).

**60 s burn-in metrics (post-pilot analysis, not used for selection).**
`artifacts/logs/ai/pilot_31d/burnin_validation.json` (M-1 corrected, signed slopes use
`e = true − estimate`; original estimate−truth copy archived) adds two diagnostics on
the same validation seeds:

* 120 s validation, post-burn-in window `[60,120)` (contains the outage `[60,90)` and
  its recovery): initial 2D RMS 20.70 m, attitude 0.0216 rad; best 2D RMS **6.46 m**,
  attitude **0.0126 rad**.  Post-outage aided `[90,120)`: initial 2D 0.736 m / attitude
  0.0248 rad; best 2D 0.742 m / attitude 0.0154 rad.
* 300 s fully-aided analog on the 6 validation seeds, scored on `[60,300)` (the
  verification gate's burn-in window; this is a 6-run analog, **not** the 50-pair
  verification gate):

| metric | initial (K_init) | pilot best | verification threshold |
|---|---:|---:|---:|
| aggregate 2D position RMS [m] | 0.692 | **0.638** | ≤ 1.0 |
| aggregate 3D position RMS [m] | 0.838 | **0.775** | ≤ 1.5 |
| aggregate velocity 3D RMS [m/s] | 0.168 | **0.089** | ≤ 0.20 |
| aggregate geodesic attitude RMS [rad] | 0.0340 | **0.0173** | ≤ 0.03 |
| worst per-run 2D RMS [m] | 0.499 | **0.463** | ≤ 2.0 |
| max 2D error after burn-in [m] | 1.761 | **1.576** | ≤ 5.0 |
| drift split `[180,300)` RMS vs bound [m] | 0.692 vs 1.137 | **0.637 vs 1.058** | ≤ 1.5×first+0.1 |
| mean slope N / E [m/s] (`e = true − estimate`) | +1.69e-4 / −5.44e-4 | **+8.81e-5 / −3.96e-4** | abs ≤ 0.002 |
| 95 % bootstrap CI of mean slope contains 0? | N yes, **E no** | N yes, **E no** | required |

  The 31-D best passes all of these indicative fully-aided criteria except the E-axis
  slope CI condition: its mean E slope is −3.96e-4 m/s (well below the 0.002 m/s
  magnitude limit) but the 6-run bootstrap CI is [−7.70e-4, −6.95e-5] and excludes zero.
  The initial model additionally fails the attitude threshold (0.0340 > 0.03 rad).  The
  30-D primary best has the same E-slope CI failure (see §9.2A); the warning applies to
  both models.  The
  actual 50-pair fully-aided gate is the verification engineer's to run; this 6-seed
  analog is a warning that the no-secular-drift CI condition is marginal and must be
  checked on the verification seeds before outage results are interpreted.
* 300 s outage analog (`[120,180)` s, 6 validation seeds): initial vs best 2D RMS
  186.21 → **39.84 m**; 3D RMS 186.70 → **42.37 m**; velocity 3D 8.08 → **2.18 m/s**;
  geodesic attitude 0.0307 → **0.0167 rad**; max 2D error 534.0 → **139.8 m**; pre-outage
  aided 2D RMS 0.658 → **0.609 m**; post-outage aided `[180,300)` 2D RMS 1.261 →
  **1.194 m**.  This 60 s outage is about twice the longest training outage (10–30 s)
  and is out-of-distribution; the 300 s horizon and late manoeuvres are also
  out-of-distribution (D035).  The conventional baseline's validation-seed 2D outage
  RMS was ≈23.5 m on its own seeds (9004–9008; not the same seeds; D032 is the final
  frozen baseline — D038 closed as a failed pre-registered tuning attempt with no
  validation run, so D032 remains final and unchanged), so the learned pilot is not
  claimed to beat the conventional baseline; the
  paired 50-trial verification comparison against the final baseline will be run by
  verification-engineer and reported honestly, with the pilot-scale and OOD caveats.
* Confidence/consistency: the learned filter has no covariance output; no NIS/NEES claim
  (D026).  `track_covariance: false` was used for training and the Gate A evaluations.

### 9.2A 30-D paper-consistent primary and 31-D ablation/sensitivity — comparison (task-7; D040)

The paper-consistent 30-D model (`configs/ai_pilot_30d.yaml`, CNN bypassed/no CNN
parameters) — the **primary verification candidate per D040** (previously called the
ablation in D006-era notes) — was trained on the identical 100×60 s windows, seeds,
validation pool, optimizer/schedule, and CPU float64 path.  Its D029 per-window turn-on draws are
identical to the 31-D run because the trial seeds are identical (the profile draw
depends only on the trial seed); `artifacts/logs/ai/pilot_30d/d029_turn_on_draws.json`
is therefore a copy of the shared draw manifest.  It completed 80 epochs/160 steps in 1355.5 s
(22.6 min; ≤25 min task budget; wall inflated by concurrent machine load) with best
validation loss 0.828773 at epoch 69 versus 0.828322 at epoch 79 for 31-D (a 0.05%
difference).  Both initial policies are behaviourally identical (zero head weights,
K_init, zero correction; maximum per-seed validation-loss difference 0.0).  Best
pre-registered 120 s validation results:

| metric (validation seeds 9601–9606/9701–9706) | 31-D ablation best | 30-D primary best | paired 31-D − 30-D mean | 31-D better | 95% paired bootstrap CI |
|---|---:|---:|---:|---:|---:|
| unweighted validation loss | 0.828322 | 0.828773 | −0.000451 | 3/6 | [−0.078329, 0.060411] |
| outage 2D RMS [m] | 9.11361 | 9.43244 | −0.002662 | 3/6 | [−0.839822, 0.763518] |
| aided 2D RMS [m] | 0.67301 | 0.67627 | −0.00291 | 2/6 | [−0.015228, 0.005835] |
| loss position / velocity / attitude | 0.79155 / 0.03673 / 4.44e-5 | 0.79114 / 0.03759 / 4.48e-5 | +0.000414 / −0.000865 / ≈0 | 3/6 each | all include 0 |

All paired CIs on the primary validation metrics include zero.  Other 120 s metrics: 30-D primary outage 3D 9.82917 m,
velocity 0.98928 m/s, attitude 0.01071 rad; aided 3D 0.81104 m, velocity 0.09933 m/s,
attitude 0.00902 rad (31-D corresponding values: 9.52693 m, 0.96653 m/s, 0.00909 rad,
0.80857 m, 0.09852 m/s, 0.00954 rad).  On the 300 s validation-seed analog, 31-D was
slightly lower on fully-aided [60,300) metrics (2D 0.63819 vs 0.63966 m; 3D 0.77475 vs
0.77556 m; velocity 0.08912 vs 0.08970 m/s; attitude 0.01726 vs 0.02040 rad) and on
the 300 s/60 s-outage 2D RMS (39.843 vs 40.848 m), but paired differences are negligible
or uncertain: aided 2D difference −0.001039 m (6/6 seeds, CI [−0.001227, −0.000874] —
a ≈1 mm effect); outage 2D difference −0.8463 m (4/6 seeds, CI [−2.146, +0.441],
includes 0).  Both best models pass the fully-aided magnitude thresholds and both fail
the E-slope CI condition on these 6 validation seeds.  Under the frozen sign convention
(`e = true − estimate`), drift slopes are: 30-D primary N +8.717e-5 (CI
[−1.963e-4, 3.568e-4]), E −3.966e-4 (CI [−7.700e-4, −7.125e-5]); 31-D ablation
N +8.812e-5 (CI [−1.959e-4, 3.573e-4]), E −3.959e-4 (CI [−7.696e-4, −6.954e-5]).
Both E CIs exclude 0; all reported slopes use `e=true−estimate` (M-1 corrected).

**Conclusion and D040 designation.**  The controlled pilot does **not** justify the
31-D CNN-scalar extension empirically: the 30-D and 31-D models are statistically
indistinguishable on the pre-registered validation loss and the outage/aided metrics
(all paired 95% CIs include zero), the only paired CI excluding zero is a practically
negligible ≈1 mm 300 s aided 2D difference, and 31-D adds 2,593 parameters (≈0.12%) for
no meaningful gain.  The 30-D input matches the paper's stated 1×30 LSTM input and is
the simpler, paper-consistent configuration.  **D040 (lead decision; supersedes D006)**
therefore designates the 30-D model as the **primary verification candidate** and
retains the 31-D CNN-scalar extension as a **reported ablation/sensitivity only**, with
no separate 50-pair run.  The **frozen verification candidate** is
`artifacts/checkpoints/ai/pilot_30d/best.pt` (SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`); the 31-D ablation
checkpoint is `artifacts/checkpoints/ai/pilot_31d/best.pt` (SHA-256
`1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`).  Both checkpoints
and all results are preserved.  This is limited to one run per architecture, six
validation seeds used for selection for both runs (not an independent test), 60 s t=0
windows, and pilot scale (D035); it does not rule out a small paper-scale advantage.
The 6-seed 300 s fully-aided analog E-slope CI warning applies to **both** models.  No
30-D or 31-D 50-pair run has been performed by AI; Gate C (critic audit) is active.  Machine-readable
details: `artifacts/logs/ai/pilot_comparison.json`; concise summary:
`artifacts/logs/ai/pilot_comparison.md`; per-seed 120 s metrics:
`artifacts/logs/ai/pilot_{30d,31d}/validation_per_seed_120s.json`.

### 9.3 What was not achieved / limitations

* **No paper-scale training.**  The 8 h × 500-epoch schedule was not run; the pilot is
  100 × 60 s windows (1.667 h), 80 epochs, 160 optimizer steps, batch 50, CPU float64.
  D040 supersedes D006: the paper-consistent 30-D input is the primary verification
  candidate; the 31-D CNN-scalar extension is retained as a reported ablation/sensitivity
  only (both pilots completed; §9.2A).  No paper numeric claim is made.
* **Pilot deviations (D035).**  60 s windows and t=0-only training starts; outages from
  epoch 40 (warm-up including ramp) rather than the literal first-20 reading; all
  training windows start at the static t=0 template point.  Mid-trajectory windows were
  dropped rather than fixed with reference truth (see D035 block below for evidence and
  the OOD consequences).
* **OOD verification.**  Verification uses 300 s trajectories with a 60 s outage and
  late figure-eight/altitude manoeuvres that the 60 s t=0 training windows never see.
  The pilot 300 s outage analog shows large residual error (31-D ablation 39.8 m, 30-D primary 40.8 m 2D RMS); the 50-run
  comparison is a pilot test of this checkpoint, not a paper-scale verdict.
* **Fully-aided marginality.**  On the 6-seed 300 s analog the pilot bests' E-slope 95%
  CIs exclude 0 for both 31-D and 30-D despite all magnitude thresholds passing; the
  formal gate must be run on the verification seeds.  If it fails, outage results are not gate-qualified (D019).
* **Adaptive-weight/clip issue (reported; not altered mid-run).**  See the
  "Adaptive-weight diagnostic" block: the inverse-EMA raw attitude weight is far above
  the upper clip 50, so the attitude term is underweighted by roughly 60× in the
  early/typical training regime; the pre-registered selection metric is position-
  dominated.  The final 31-D ablation/30-D primary aided attitude was 0.0095/0.0090 rad
  at 120 s and 0.0173/0.0204 rad on the 300 s analog (both below the 0.03 rad threshold);
  a future pre-registered run should still consider a larger/removed upper clip and/or
  a selection constraint including the fully-aided attitude/no-drift gates.  This was
  not changed in the pilots.
* **Both pilots are pilot-scale; D040 selection.**  The paper-consistent 30-D model is
  the primary verification candidate (D040; D006 superseded); the 31-D CNN-scalar
  extension is retained as a reported ablation/sensitivity only, with no separate
  50-pair run.  Each run is 80 epochs/1.667 h/one run; no paper-scale or independent
  architecture claim is made.  No 30-D/31-D 50-pair runs have been performed; Gate C
  is pending.
* **No real-data training** (per repository policy).


### D035 — Pilot deviations accepted only as pilot deviations

The lead's D035 decision accepts 60 s windows and t=0-only training starts **only as
documented pilot deviations, not as the paper-faithful configuration**.  The following
three points are explicit requirements of that decision and are repeated in the Gate A
report.

**(1) Initialisation parity and out-of-distribution verification states.**
*Training windows:* each 60 s window is simulated from the mixed template at
`start_time_s=0`, with its own geometry/trial seed pair.  Its initial state is produced
by the production data-only `align_gnss_aided` at the first valid GNSS epoch (t=0),
using the GNSS PV at t=0 and the instantaneous IMU sample 0 (there is no earlier
history), with P0 from the configured learned/conventional FilterConfig (`p0_diag`
leading 9 entries for the learned filter); biases start at zero.  No reference PVA is
used.  *Validation windows* use the same protocol on 120 s windows (seeds 9601–9606 /
9701–9706), with a fixed outage `[60,90)` s and stride 1 s for selection.
*Verification (50-run) runs:* 300 s trajectories from `start_time_s=0`, the same
data-only `align_gnss_aided` initialisation at t=0 (first valid GNSS at t=0,
instantaneous IMU sample 0) with the same FilterConfig P0, the same ADIS16465/D029
generator and GNSS noise model, and per-trial geometry seeds 10000–10004 / trial seeds
20000–20049, all untouched by AI.  The learned hidden state starts at zero in both
cases, and the same initial-state protocol is therefore in-distribution.  However,
verification states are **out-of-distribution in three ways** for a model trained only
on t=0-start 60 s windows: (i) the 300 s horizon is five times the training window
(only 120 s was used for validation); (ii) the 60 s outage is twice the longest training
outage (10–30 s), and the held IMU correction must bridge 60 s of no GNSS; (iii) the
mixed template's late figure-eight and altitude/descent/manoeuvre segments (from
~177 s onward) are not present in any training or validation window, because every
window starts at t=0 and lasts only 60 s (120 s validation).  The generator profile,
D029 draw distribution, GNSS noise, GNSS outage schedule application, and initial
state procedure match; the state/feature distribution at t>60 s does not.  The hidden
state must extrapolate over 300 s and over manoeuvres it has never seen.  These
limits, not just the reduced data volume, restrict how the learned-filter outage
result may be interpreted.
* D029 draws: each training window uses its own trial seed and therefore its own
per-trial constant turn-on bias draw; verification uses one draw per trial seed.  The
marginal distribution is the same, but the policy must infer the current bias from the
feature/hidden history, not memorise one trial's draw.  The draws are logged
(reconstructed deterministically from the trial seeds; §9.1).

**(2) Data-only alignment used throughout; reference PVA never substituted.**
Every training window, every validation window, every `evaluate_policy_on_dataset`
run, and both smoke/pilot runs use `align_gnss_aided` (or the nav runner's own
data-only initialisation) at the first valid GNSS epoch.  `align_oracle_truth` is never
called by the AI training, validation, normalisation, or inference code, and reference
PVA was **not** substituted to make mid-trajectory windows work.  Tests
(`test_no_reference_values_in_policy_inputs_but_used_in_loss`) mutate the dataset's truth
arrays and show that the alignment state and every policy input (`cnn_window`,
`features30`, hidden) are bit-identical while the loss changes; the policy forward
signature contains only `(cnn_window, features30, hidden)`.
*Failed mid-trajectory evidence and why those windows were dropped:* we built and
diagnosed a random-start pool with the same data-only alignment and 1 s history
(`start_mode="random"/"mixed"`).  At a start inside the figure-eight turn (t=226 s) the
1 s accelerometer-levelling roll was 0.29 rad versus the true 0.077 rad (a ~0.21 rad
bias), with GNSS velocity heading giving yaw 1.103 rad versus true 1.107 rad; at
mid-drive stops the yaw prior (0) is invalid and the speed threshold correctly refuses
to use noisy stationary GNSS velocity.  The resulting `xpost`/innovation feature
standard deviations inflated to ~166 m / ~314 m, versus ~3 m for t=0-start windows, so
such windows would train the policy on alignment transients that do not exist in the
verification start-at-zero protocol.  We did not fix this by supplying truth yaw/attitude
or truth-at-t0 (that would violate D005/leakage rules); the mid-trajectory windows were
dropped from all shipped configs.  The builder option remains for experiments/tests only
and is not used by any shipped config.

**(3) Limits on interpreting the learned-filter outage comparison.**  The learned
checkpoints (30-D primary, 31-D ablation) are **pilot-scale** models: 100 × 60 s
training windows (1.67 h simulated), 80 epochs, batch 50, CPU float64; the paper's
8 h × 500-epoch model is not reproduced and is not run (lead compute decision).  D040
(superseding D006) designates the paper-consistent 30-D model as the primary
verification candidate and retains the 31-D CNN-scalar extension as a reported
ablation/sensitivity only (both pilots in §9.2A).  The comparison must be against the
final conventional baseline D032 (`configs/nav_conventional.yaml`, SHA-256
`62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`), on the same
data/initialisation/outage/gate-off schedule, and both filters remain pilot-labelled.
D038 closed as a failed pre-registered tuning attempt (tuning only, no validation), so
D032 remains final and unchanged; training is unaffected.
Because of the OOD factors in (1), a learned-filter outage result can at most show
whether this pilot model's learned IMU correction/gain adaptation is useful on
out-of-distribution trials; it cannot support the paper's 0.63 m/1.43 m claims or a
paper-scale conclusion.  The learned filter must pass the fully-aided tracking/no-drift
gate (300 s runs, scored after 60 s burn-in, aggregate attitude RMS ≤0.03 rad, 2D RMS
≤1.0 m, 3D RMS ≤1.5 m, velocity RMS ≤0.20 m/s, per-run 2D ≤2.0 m, max 2D error ≤5.0 m)
before the outage comparison is interpreted (D019); if it fails, the failure is
reported and the outage result is labelled not gate-qualified.  On the 6-run
validation-seed analog both 31-D and 30-D best checkpoints pass all fully-aided
magnitude thresholds but both fail the E-slope CI; this is a warning, not the formal
50-pair gate.  No covariance, NIS, or
NEES claim is made for the learned filter (D026).  No retuning on verification seeds is
permitted.

### Adaptive-weight diagnostic (requested by orchestrator)

The unweighted attitude loss is ~1e-4 while position is ~1.4, so the attitude inverse-EMA
raw weight is far above the configured upper clip of 50.  With the upper clip binding,
the attitude term is underweighted relative to the scale-balanced target: for example,
with component EMA losses (P, V, H) ≈ (0.141, 0.0017, 1.5e-5), the raw inverse weights are
≈ (0.34, 27.4, 3165); clipping to [0.05, 50] and normalising to mean one gives
(0.013, 1.06, 1.93), so the weighted contributions are (0.0018, 0.0018, 2.9e-5) — the
attitude contribution is ~60× smaller than position/velocity, not balanced.  The
pre-registered selection metric is the unweighted sum, which is position-dominated and
does not enforce the verification attitude threshold.  This is an explicit engineering
limitation of both pilots' adaptive-weight/clip choice, recorded for the critic; the
pilots' configs and selection rule were not changed mid-run.  See §9 for the burn-in
validation numbers; the final 30-D primary/31-D ablation aided attitudes were
0.0090/0.0095 rad at 120 s and 0.0204/0.0173 rad on the 300 s analog (both below the
0.03 rad threshold).  A future
pre-registered run could raise the upper clip and/or include the fully-aided
attitude/no-drift constraints in selection; no further training is proposed here.

---

## 10. Open items / bounded next steps

* **D040 role assignment — 30-D primary; 31-D ablation/sensitivity.**  D040 supersedes
  D006: the paper-consistent 30-D model is the primary verification candidate with
  **frozen verification candidate** checkpoint
  `artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
  `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`; the 31-D
  CNN-scalar extension is retained as a reported ablation/sensitivity only
  (`artifacts/checkpoints/ai/pilot_31d/best.pt`, SHA-256
  `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`), with no separate
  50-pair run.  Both task-7 pilot runs are complete (same 100×60 s, 80 epochs, batch 50,
  CPU float64); the controlled comparison showed no meaningful 31-D advantage.  The
  6-seed 300 s fully-aided analog E-slope CI warning applies to both models.  No
  30-D/31-D 50-pair runs have been performed by AI; Gate C (critic audit) is active.  No further
  training is proposed here.
* **Full-scale 30-D primary / 31-D ablation configs** (`configs/ai_train_30d.yaml`,
  `configs/ai_train_31d.yaml`) are prepared but unexecuted; the lead's compute decision
  is that the 8 h/500-epoch schedule is GPU-class and is not run in this session.  They
  retain the D035 60 s-window/t=0 deviations and are therefore not paper-faithful even
  if run.  They remain configurations only and are not evidence.
* **Baseline version**: all comparisons use the final conventional baseline D032 (D038
  closed as a failed pre-registered tuning attempt, tuning only with no validation;
  D032 remains final and unchanged).  Training is unaffected.
* **Outage-start sensitivity**: outage augmentation currently starts at epoch 40; an
  earlier-start variant with shorter windows/margins could be tested if the critic
  requests it, but it is a different sampled distribution.
* **Trajectory diversity**: training windows are the first 60 s of the mixed template;
  later figure-eight/altitude segments are not represented.  Extending to 120 s windows
  or carry-in initialised windows would require more compute / a resolution of the
  mid-drive data-only alignment issue; it is not silently changed.
* **Verification coverage**: the Gate A pilot validation uses 120 s windows with a 30 s
  outage, and the post-pilot 300 s/60 s-outage validation-seed analog; final 50-trial
  claims remain the verification engineer's job under Gate C/V, with no covariance
  claim for the learned filter (D026).  If the formal fully-aided gate fails, outage
  results are not gate-qualified (D019).
