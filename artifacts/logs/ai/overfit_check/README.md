# Overfitting diagnostics — pilot_30d (primary) and pilot_31d (supplementary)

Post-release diagnostic (task-10). The existing `loss_curves.png` is retained untouched; the new figure plots training total as the sum of the logged unweighted P/V/A components so it is directly comparable to validation total. **Verdict: the primary 30-D pilot is not overfitted in the classic sense** — best validation is late (epoch 69/80), best→final validation is only +0.58% and non-monotonic, late-phase training and validation both trend down, and the train–validation gap is protocol-driven/stable rather than widening. The dominant pattern is a validation plateau plus training/validation protocol mismatch, with some residual underfitting/plateau plausible. Full reasoning and numbers: [`overfit_report.md`](overfit_report.md) (also `docs/ai_overfit_check.md`).

## Files (central: `artifacts/logs/ai/overfit_check/`)

- `pilot_30d_overfit_check.png` / `.pdf` — primary 30-D figure: proportional total-unweighted train vs validation (raw + trailing-5 training mean; actual validation markers), phase transitions (ep 20, ep 40), best ep 69 / final ep 79, P/V/A component panels, and generalization-gap panel.
- `pilot_31d_overfit_supplement.png` / `.pdf` — optional 31-D supplementary figure, same layout/definitions.
- `overfit_curves_30d.csv` / `.json` — plotted data and quantitative summaries for 30-D (curve data, definitions, protocol metadata, source/checkpoint hashes, diagnostic flags).
- `overfit_curves_31d.csv` / `.json` — same for the 31-D supplement.
- `overfit_check.py` — deterministic generator reading saved logs only (no training/reruns/new seeds).
- `overfit_report.md` — concise report and verdict.
- `commands.txt`, `hashes.txt` — exact reproduction command and SHA-256 manifest (verify from repo root: `shasum -a 256 -c artifacts/logs/ai/overfit_check/hashes.txt`).

Per-run mirrors:
- `artifacts/logs/ai/pilot_30d/overfit_check/` — 30-D figure/data/report/README/script/commands/hashes.
- `artifacts/logs/ai/pilot_31d/overfit_check/` — 31-D supplement figure/data/report/README/script/commands/hashes.

## Key numbers (primary 30-D; validation = 6 fixed 120 s windows, outage [60,90), stride 1 s)

- Best validation: **epoch 69 = 0.828773**; final epoch 79 = **0.833550** (+0.004777, +0.58%); initial K_init (ep 0) = 2.370885.
- Post-best validation: ep 74 = 0.839264 (+1.27%), ep 79 = 0.833550 (+0.58%) — **non-monotonic**.
- Training raw at best/final: 0.686378 → 0.656692 (−4.33%); trailing-5 mean near best/final: 0.633901 → 0.668064 (+5.39%); late-phase training OLS −0.00279/epoch.
- Late-phase validation (ep 44-79): mean 0.8754 ± 0.0396, range 0.8288-0.9347, OLS −0.00298/epoch.
- Gap (validation − training): raw 0.1424 → 0.1769 (ratio 1.207 → 1.269); late raw gap mean 0.2107 ± 0.0385, OLS −0.00103/epoch; gap vs trailing-5 mean mean 0.1979, OLS −0.00019/epoch.
- At epoch 40 training adds 60 s + outages: training jumps 0.1132 → 0.7694 (+579.9%) while validation moves −0.69% at its next eval; the gap collapses 0.812 → 0.234. This is protocol alignment, not overfitting.
- Classic-overfitting signature (best far before final + validation rises + training falls + sustained gap widening + monotonic post-best rise): **false**.

Supplementary 31-D: best = final epoch 79 = 0.828322; no post-best validation point; late validation OLS −0.00234/epoch, training OLS −0.00271/epoch; gap mean ~0.19; classic signature false (consistent with D040 equivalence; 30-D remains primary).

## Scope and caveats

Saved logs only (`pilot_30d`: `epochs.jsonl`, `validation.jsonl`, `history_summary.json`, `summary.json`, `config_used.yaml`; `pilot_31d` for the optional supplement). No training, retraining, reruns, new seeds, or verification-seed use; no checkpoints, configs, frozen results, or Gate V artifacts were modified. Validation was also the model-selection set, not an independent test; only 17 validation points (8 in the outage phase, 2 after best) and one pilot-scale run are available. Training and validation protocols differ (60 s t=0-start windows with 10-30 s outages/stride 2-5 s, dropout-on training mode vs 120 s windows with fixed 30 s outage [60,90)/stride 1 s, eval mode), so the gap cannot be attributed cleanly to generalization alone.
