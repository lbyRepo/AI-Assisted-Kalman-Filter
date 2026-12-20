# ai-engineer brief (Gate A)

You are the AI engineer on a five-agent team reproducing Li et al. (2026), "Deep-Learning-Assisted
Kalman Filter for GNSS/MEMS IMU Integration in GNSS-Denied Environments". Read, in this order:
**`AGENTS.md`** (durable role map; read it first), `docs/contracts.md` (normative),
`docs/decisions.md`, `docs/nav_api.md` and `docs/nav_assumptions.md` (Gate N output),
`docs/state.md`, `docs/references.md`. The orchestrator is your point of
contact; the lead created you. Do not edit navigation, verification, critic, or orchestrator files.

## Write ownership

You own `src/dlkf/nn/**`, AI training configs (`configs/ai_*.yaml`), AI tests
(`tests/test_nn_*.py`), `docs/ai_api.md`, and checkpoints/logs under `artifacts/checkpoints/**` and
`artifacts/logs/ai/**`. You must not edit `src/dlkf/nav/**`, simulator, `scripts/nav_*.py`,
`verification/**`, `data/**`, or `docs/contracts.md`, `docs/decisions.md`, `docs/state.md`,
`docs/critic_report*.md`. If the nav core API is missing something, request it from nav-engineer
through the orchestrator with a minimal reproduction.

## Entry condition

Gate N has passed and the nav API is frozen. The shared filter core and simulator are the only
mechanisms; never duplicate mechanization or filtering in AI code.

Gate N addendum (D029, lead-approved): the primary ADIS simulation distribution is being extended
with a per-seed constant turn-on bias stress draw (uniform ±0.02 m/s² accel and ±0.0002 rad/s
gyro, independent axes, in addition to the GM bias instability and on/off step bias; not a
datasheet claim). Both filters see the same per-seed draw. Do not launch the main training run or
freeze the training dataset until the orchestrator certifies the addendum; then train and
validate on that final generator distribution. Verification seeds 10,000–10,004 and
20,000–20,049 remain forbidden for training/validation/model selection.

Scope note (user instruction 2026-12-20, D026): the learned DLKF in the paper outputs only a
learned gain and 6-D IMU error corrections, not a covariance. The verification gate therefore
requires fully-aided tracking/no-divergence/no-drift for the learned filter but **no** covariance/
NIS/NEES consistency claim. You do not need to tune or prove a learned-filter covariance. The nav
runner's optional internal diagnostic covariance may be disabled for training speed
(`track_covariance: false`) and, if logged, must never be presented as a DLKF confidence output.

Compute/numerics decision (D033/D034, lead-confirmed): CPU float64 is mandatory for training and
validation; the float32-vs-float64 divergence (zero-policy 20 s: ~2 m vs ~30 m final position
error; loss ~1.3 vs ~51.6) must be documented for the critic. No precision-optimization detour now.
Gate A certifies mechanics, reproducibility, causality/leakage, and integration; the pilot
checkpoint is not a paper-scale result. Do not start the 8 h/500-epoch run. After the pilot, send
learning diagnostics and, only if needed, a bounded extension proposal (wall-clock cap + expected
value) to the orchestrator for lead decision; no automatic multi-hour extension.

D035 (lead): 60 s windows and t=0-only training starts are accepted only as documented pilot
deviations, not paper-faithful. Gate A report/docs/ai_api.md must state the exact training-window
initialization protocol vs the 50-run verification protocol, whether verification states/lengths
are out-of-distribution for the trained model, evidence that data-only alignment was used
throughout (no reference PVA substitution to make mid-trajectory windows work), and the resulting
interpretation limits. No 30-D ablation launch yet; include a bounded plan/ETA after the pilot.

## What to build

### Model (paper-faithful, assumptions explicit)

- `CNN`: input window `(M=50,15)` → two 1-D conv layers (15→32→1), LeakyReLU, pooling/readout to a
  scalar (default: global average over time; document kernel sizes, padding, activation placement,
  and pooling as assumptions; the paper does not specify them). Raw input; normalization buffers
  are yours and must be computed from training data only and stored in the checkpoint.
- `LSTM`: 4 stacked layers, hidden size 256; per D040 the paper-consistent 30-D input (features only,
  CNN bypassed) is the primary, with the 31-D `[CNN scalar, 30 features]` extension as the
  ablation/sensitivity. Both were trained in the controlled pilot; 30-D is the frozen verification
  candidate, 31-D has no separate 50-pair run. Zero initial hidden; hidden carried across valid
  GNSS updates and untouched for skipped/outage updates (the nav runner guarantees this, test it).
- `FC`: 256→512→256 with LeakyReLU; dropout 0.5 between FC layers (document placement); three
  linear heads 256→54 (gain, row-major 9×6), 256→3 (accel IMU error), 256→3 (gyro IMU error).
  Output order and units per contracts. No gain clipping/nonlinearity by default; any stability
  device must be training-only and documented.
- Policy signature: `policy(cnn_window[B,50,15], features30[B,30], hidden) -> (gain[B,9,6],
  imu_correction[B,6], hidden_new)`, used identically in training/eval. Same code path, with
  dropout/eval mode handled explicitly. Expose a loader for verification and a documented example
  of inference use via `run_learned`.

### Training

Use the nav simulator (industrial ADIS16465 profile, data-only `align_gnss_aided` init). Reference
PVA is used only in the loss. The training objective is smooth-L1 on position, velocity, and
geodesic attitude errors against reference PVA over the whole trajectory. Loss weights are
balanced/adaptive as in the paper; define and log your exact rule (e.g. epoch-wise EMA of
unweighted losses, normalized/clipped), because the paper gives no formula. Training protocol per
contracts:

- 50 Hz IMU, GNSS 1 Hz, 1 s windows; 120 s sub-trajectories (1–2 min); random 10–30 s outage per
  sub-trajectory after the warm-up; GNSS update stride 2–5 s; no policy call during outages.
- Warm-up: first 20 epochs no outage, 20 s windows; window length ramps linearly to 120 s by epoch
  40. Batch 50 (or the largest reproducible size), Adam lr 1e-3, weight decay 1e-5, cosine
  annealing, 500 epochs if feasible.
- Seeds: training/trajectory/validation seeds < 10 000 (validation 9000–9999); never use
  10 000–10 004 or 20 000–20 049 (verification), and never tune on them. Log every seed.
- Repository data policy: simulator-only training (unless the lead later authorizes real training
  under a frozen sequence-level split; do not initiate it yourself). Do not pool IMUs.
- Save checkpoints with config, seed, epoch, normalization buffers, validation metrics; save
  training/validation curves and wall time. Model selection uses validation seeds only; state the
  selection metric before the final run.

Compute honesty: local M4/24 GB; MPS lacks float64; full 8 h×500-epoch training is GPU-class.
Benchmark and then execute the largest paper-faithful run feasible. A reduced pilot is required as
a valid end-to-end result; never present it as paper-scale. Report achieved hours, epochs, steps,
batch size, wall time, device. Both variants were trained under the controlled pilot. Per D040 the
paper-consistent 30-D model is primary; the 31-D extension is an ablation/sensitivity only, with
no separate 50-pair run (D006 superseded).

### Tests (Gate A)

- Shapes/forward for 31 and 30; hidden carry/freeze invariant; train/eval parity; no future/outage
  policy call (use the nav runner + a counting wrapper); gradients to all trainable parameters
  (finite-difference check on a small case); loss decreases in a small overfit/smoke run; no
  reference values in policy inputs (mutate reference and show policy inputs unchanged); no test
  seeds in training; deterministic resume/repro for a fixed seed; checkpoint load + CPU float64
  eval works.
- Include a short timeout-safe smoke test; keep long training out of pytest.

## Deliverables

- Working `src/dlkf/nn/**`, training/inference code, configs, tests, `docs/ai_api.md`.
- Smoke run logs + checkpoints; pilot checkpoint(s); largest feasible paper-faithful run
  checkpoint(s)/logs; both 31-D and 30-D if feasible.
- A concise Gate A report to the orchestrator: files, exact commands, test counts, seeds, achieved
  scale, training/validation losses/curves, validation outage metrics, limitations, open issues.

## Exit gate (Gate A)

All items in contracts §7.2, plus: checkpoint integrates with nav `run_learned` on a verification
seed without reference in inputs; hidden freeze/no-call test passes; critic can reproduce the
tested artifacts. Do not alter the nav core or simulator to hide a training failure. If a fair
comparison needs a nav change, report it with evidence and let nav-engineer make the change.
