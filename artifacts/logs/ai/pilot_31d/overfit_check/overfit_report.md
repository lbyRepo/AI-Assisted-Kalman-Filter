# Training-vs-validation overfitting check — primary 30-D DLKF pilot (task-10)

Owner: `ai-engineer`. Date: 2026-12-21 (Asia/Singapore).
Post-release diagnostic using **saved `pilot_30d` logs only** (plus saved `pilot_31d` logs for the optional supplementary figure). No training, retraining, reruns, new seeds, or verification-seed use; no checkpoint, config, frozen result, or Gate V artifact was modified.

## Verdict (short)

**The primary 30-D pilot is not overfitted in the classic sense.** Its best validation checkpoint is late (epoch 69 of 80), the best-to-final validation loss increase is only **+0.004777 (+0.58%)** and is **non-monotonic** (the first post-best validation point is higher; the second is lower than the first), and the late-phase training and validation losses both trend **down**. The train–validation gap is stable/shrinking in the late phase and is structurally driven by the **training/validation protocol mismatch**. The dominant pattern is a **validation plateau plus protocol mismatch** (with some residual underfitting/plateau plausible), not classic overfitting.

A **weak, non-monotonic late-phase signal** is present and is reported honestly: validation is 0.58% higher at the final epoch than at the selected best, all three validation components are slightly higher at epoch 79 than at epoch 69 while the corresponding training components are lower, and the raw endpoint gap increases from 0.1424 to 0.1769. However, this does not survive the noise/protocol checks below (training is epoch-noisy; the trailing-5-epoch training level is actually higher near the final epoch; the late-phase gap slope is negative; and only two validation points exist after the best epoch). It is not a sustained divergence and does not justify replacing `best.pt` at epoch 69; `last.pt` (epoch 79) is only 0.58% worse on validation.

## What was compared (definition alignment)

- **Training total unweighted loss** = sum of the logged `loss_components_mean` position + velocity + attitude in `epochs.jsonl` (unweighted Smooth-L1, beta=1; mean over the epoch's training batches). This is the directly comparable definition to validation; the logged `loss_weighted_mean` (adaptive weighted training objective) is **not** used for comparison.
- **Validation total unweighted loss** = logged `loss_components.total_unweighted` in `validation.jsonl` (= position + velocity + attitude; same unweighted Smooth-L1, beta=1; eval/no-grad).
- `history_summary.json` was verified to match `epochs.jsonl` and `validation.jsonl` exactly. Best epoch/metric (69 / 0.828773) and final epoch (79, 0.833550) come from these saved logs; the best epoch was verified against the validation minimum.
- Validation markers below are the **actual** evaluation epochs in the saved log: **0, 4, 9, 14, ..., 79** (17 points; `val_every_epochs=5`, plus initial evaluation at epoch 0). Lines connect markers for readability only. **Epoch 0 validation is the initial `K_init` policy before training**; training epoch 0 is after the first epoch's 2 optimizer steps, so the epoch-0 gap is not a generalization gap.
- The pre-existing `loss_curves.png` is retained untouched; it plots training P/V/A components alongside validation total, so the series are not directly comparable. The new figure plots the training **sum of components** as total (plus P/V/A separately in panels c-e) so both total curves use the same unweighted definition.

## Protocol mismatch (important for interpretation)

The two loss curves are definition-aligned but **not protocol-matched**:

| | Training (saved run) | Validation (saved run) |
|---|---|---|
| Window length | 20 s warm-up (ep 0-19), length ramp 22→60 s (ep 20-39), 60 s (ep 40-79) | fixed 120 s for all epochs |
| Outage | none through ep 39; random 10-30 s outages from ep 40 | fixed outage [60, 90) s at every validation epoch |
| Update stride | 2-5 s when outages are enabled (ep 40+) | 1 s |
| Start / windows | t=0-start 60 s windows; 100 windows per epoch, 2 batches of 50 | 6 windows on validation seeds 9601-9606 / 9701-9706 (120 s) |
| Mode | optimization mode (dropout 0.5 active) | eval/no-grad mode |

Consequences visible in the logs:

- At **epoch 40** training switches from 60 s windows without outages to 60 s windows **with outages**: training total jumps from **0.1132** (ep 39) to **0.7694** (ep 40), **+579.9%**. Validation is unchanged in protocol and moves from 0.9250 (ep 39) to 0.9186 at its first post-40 evaluation (ep 44), **−0.69%**.
- The validation outage at **[60, 90) s** lies beyond the 60 s training-window horizon; validation windows are twice as long, and outage/stride distributions differ. A training loss on 60 s windows cannot be identical to a 120 s validation loss even at the same weights.
- The raw gap accordingly falls from **0.8118** at epoch 39 (training no-outage) to **0.2344** at epoch 44 (training with outages), and stays in the 0.14-0.26 range thereafter (raw mean 0.2107 ± 0.0385 over epochs 44-79). This is primarily protocol alignment, not a change in generalization.

## Quantified results — primary 30-D

### Best vs final

| quantity | best (ep 69) | final (ep 79) | best → final |
|---|---:|---:|---:|
| validation total unweighted | **0.828773** | 0.833550 | +0.004777 (+0.58%) |
| training raw total unweighted (matched epoch) | 0.686378 | 0.656692 | −0.029686 (−4.33%) |
| training trailing-5-epoch mean | 0.633901 | 0.668064 | +0.034163 (+5.39%) |
| raw gap (val − train) | 0.142395 | 0.176858 | +0.034463 |
| raw ratio (val / train) | 1.207 | 1.269 | +0.062 |
| gap vs trailing-5 training mean | 0.194872 | 0.165485 | −0.029387 |

- Validation best/final: **0.828773 / 0.833550**; initial `K_init` (ep 0) was 2.370885, so the best is **65.0% lower** than the initial policy (epoch-4 transient 3.777248 improved to 1.226944 by epoch 9).
- Post-best validation points: **ep 74 = 0.839264** (+1.27% vs best), **ep 79 = 0.833550** (+0.58% vs best). The sequence is **not monotonic**; final is below epoch 74.
- Raw training at the matched epochs falls 4.33% (best→final), but training is noisy epoch-to-epoch (epoch-69 raw 0.6864 is a local high; epoch 70 is 0.5970, epoch 79 is 0.6567). The trailing-5-epoch training level near final (0.6681) is **higher** than near best (0.6339). The "validation rises while training falls" endpoint pattern is therefore weak/not robust.

### Late-phase trends (training ep 40-79; validation evaluations ep 44-79)

| series | late-phase behaviour |
|---|---|
| training total (raw) | starts 0.7694 (ep 40), ends 0.6567 (ep 79), **−14.65%**; OLS slope **−0.00279/epoch**; range 0.5783–0.8352 |
| training trailing-5 mean (ep 44-79) | 0.7497 → 0.6681; OLS slope **−0.00275/epoch** |
| validation total | mean **0.8754**, std **0.0396**, min **0.8288**, max **0.9347**; OLS slope **−0.00298/epoch** |
| raw gap (val − train) | mean **0.2107**, std **0.0385**, range 0.1424–0.2560; OLS slope **−0.00103/epoch** |
| gap vs trailing-5 mean | mean **0.1979**, std **0.0277**, range 0.1655–0.2316; OLS slope **−0.00019/epoch** |

The late-phase validation and training trends are both downward, and neither gap measure widens over the late phase. Validation's late-phase standard deviation (0.0396) is ~8× the best→final net rise (0.0048), and its observed point-to-point moves are larger (e.g., ep 64→69: −0.0443; ep 69→74: +0.0105; ep 74→79: −0.0057). The best→final uptick is therefore small relative to late-phase validation noise.

### Component breakdown (absolute gap and ratio)

| component | ep 69 train / val / gap (ratio) | ep 79 train / val / gap (ratio) | share of total gap (best / final) |
|---|---|---|---:|
| position | 0.6657 / 0.7911 / **+0.1254** (1.188) | 0.6390 / 0.7955 / **+0.1565** (1.245) | 88.1% / 88.5% |
| velocity | 0.02064 / 0.03759 / **+0.01695** (1.821) | 0.01770 / 0.03801 / **+0.02031** (2.147) | 11.9% / 11.5% |
| attitude | 2.825e-5 / 4.482e-5 / **+1.657e-5** (1.587) | 2.558e-5 / 4.810e-5 / **+2.253e-5** (1.881) | 0.01% / 0.01% |

Position dominates the absolute gap (~88%). Validation/training ratios are higher for velocity and attitude, but their absolute contributions are small. From best→final, validation components all rise slightly (position +0.55%, velocity +1.12%, attitude +7.32%) while training components fall (−4.02%, −14.22%, −9.47%); this is the weak broad late-phase signal noted in the verdict, but its absolute total effect is +0.0048 and it is not accompanied by a widening late-phase gap.

## Classic-overfitting checklist

| criterion | 30-D result |
|---|---|
| best validation far before final (≥10 epochs) | yes (69 vs 79) |
| validation rises best→final | yes (+0.58%), but small and non-monotonic |
| raw training falls best→final | yes (−4.33%), but epoch-noisy and trailing-5 mean rises (+5.39%) |
| post-best validation rise is monotonic | **no** (74 is higher than 79) |
| gap widens over late phase (raw and trailing-5) | **no** (both OLS slopes negative: −0.00103 and −0.00019/epoch) |
| **classic overfitting signature (all required)** | **false** |

## Interpretation: what pattern is this?

- **Not classic overfitting**: no sustained validation deterioration; the selected best is late, final validation is within 0.58% of best, validation overall improved 65% from `K_init`, the late-phase gap slope is negative, and the raw endpoint movement is within noise.
- **Plateau + protocol mismatch**: validation plateaus after the outage-phase transition (44-79: 0.829-0.935, mean 0.875), while training continues a gradual outage-phase decline. The large early gap and its collapse at epoch 40 track the training protocol change, not a validation deterioration.
- **Some residual underfitting/plateau is plausible**: training total is still declining in the outage phase (OLS −0.00279/epoch) while validation has flattened; with only 1.67 h simulated data, 100 windows and 80 epochs, capacity/data limits cannot be separated from protocol mismatch in this pilot. A matched-protocol validation set or longer paper-scale training would be needed to separate them; neither was run.

## Optional 31-D supplementary check

The same analysis on saved `pilot_31d` logs (31-D CNN-scalar ablation/sensitivity; D040 primary remains 30-D) is consistent with no classic overfitting:

- Best validation is the **final epoch 79**: 0.828322 (from 2.370885 at ep 0, −65.1%); there is **no post-best validation point**.
- Training at ep 79 = 0.656826; raw gap 0.171496 (ratio 1.261); trailing-5 training mean 0.668095; gap vs trailing-5 mean 0.160226.
- Late phase: training OLS **−0.00271/epoch** (40-79; 0.7394 → 0.6568, −11.17% raw; trailing-5 mean 0.7388 → 0.6681); validation OLS **−0.00234/epoch** (44-79; mean 0.8648 ± 0.0414); raw gap mean 0.1899 ± 0.0629, OLS +0.00044/epoch; MA5 gap mean 0.1892, slope +0.00042/epoch. The tiny positive gap slopes do not coincide with a post-best rise (there is none) and the overall late gap is flat/noisy; classic-overfitting signature = false.
- 31-D best validation (0.828322) is 0.05% lower than the 30-D best (0.828773), consistent with the D040 equivalence finding; this diagnostic does **not** re-open model selection or change D040.

## Deliverables and figures

Central directory `artifacts/logs/ai/overfit_check/` (mirrored to `artifacts/logs/ai/pilot_30d/overfit_check/` and `artifacts/logs/ai/pilot_31d/overfit_check/`):

- `pilot_30d_overfit_check.png` / `.pdf`: primary 30-D figure, 6 panels:
  - (a) total unweighted loss, full history (log scale), raw training + trailing-5 training mean, actual validation markers, warm-up/length-ramp/outage phase shading and boundaries (ep 20, ep 40), best star/line (ep 69), final marker (ep 79).
  - (b) outage phase (ep 40-79) linear zoom; best/final validation and training values annotated; trailing-5 mean shown from ep 44 (window fully inside outage phase).
  - (c)-(e) position, velocity, attitude components (log scale), training vs actual validation markers, phase shading, best-checkpoint line/star.
  - (f) generalization gap (validation − training) raw and vs trailing-5 mean (log scale), phase shading and best/final guides.
- `overfit_curves_30d.csv`: tidy per-epoch data (training P/V/A/total, trailing-5 mean, validation values at actual eval epochs, gaps, ratio, phase and best/final flags).
- `overfit_curves_30d.json`: plotted data, definitions, phase/validation protocol metadata, source/checkpoint SHA-256s, all quantitative summaries and diagnostic flags.
- `pilot_31d_overfit_supplement.png` / `.pdf`, `overfit_curves_31d.csv`, `overfit_curves_31d.json`: optional 31-D supplementary figure/data, same layout and definitions.
- `overfit_check.py`: deterministic generator (reads saved logs only; no training/reruns). It writes the central outputs and mirrors them to each run's `overfit_check/` directory.
- `README.md`, `commands.txt`, `hashes.txt`: index, exact command, source/output hashes.
- `docs/ai_overfit_check.md`: this report/verdict (copy).
- `overfit_report.md`: this report/verdict.

## Commands, provenance, and caveats

- Reproduce from repo root: `MPLCONFIGDIR=.cache/mpl python3 artifacts/logs/ai/overfit_check/overfit_check.py` (deterministic; repeated runs produced identical PNG/PDF/CSV/JSON hashes).
- Sources: `pilot_30d` and `pilot_31d` saved logs only (`epochs.jsonl`, `validation.jsonl`, `history_summary.json`, `summary.json`, `config_used.yaml`); source SHA-256s are in each JSON (`source_hashes`). Checkpoints were read for hashing only and are unchanged: 30-D best `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`, last `2333e5986703717f23a8466882d5d6276007cfac2b96846e12edb65404942356`; 31-D best `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`, last `1d32e2517bcbc3f8c473f033bb388439ca4c663863770d6f40539c9b795857a8`.
- No training/rerun/new seeds; validation seeds in the saved logs are 9601-9606 / 9701-9706; verification seeds 10000-10004 / 20000-20049 were not used or referenced as data. No frozen checkpoint/config/Gate V artifact was modified; existing artifact hash files are unchanged by this diagnostic.
- Caveats: validation was also the model-selection set (not an independent test); there are only 17 validation points, 8 in the outage phase and 2 after the best epoch; training loss is logged in optimization mode (dropout active) while validation is eval mode; protocols differ as tabulated; the trailing-5-epoch mean is a noisy visual/trend aid; raw best/final gaps use single matched epochs; pilot scale (100 × 60 s windows, 1.67 h simulated, 80 epochs). The verdict is limited to these saved logs and does not alter the D040 primary choice or any frozen result.
