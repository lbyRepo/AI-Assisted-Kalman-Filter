
> **D040/Gate A update (2026-12-21).** The cross-checks below used the then-in-progress 31-D
> checkpoint (`pilot_31d/best.pt`). D040 freezes the **30-D** checkpoint
> (`artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256 `611d1e98…`) as the primary verification
> model; Gate A is certified with 30-D as primary and 31-D as ablation/sensitivity only (no
> separate 31-D 50-pair run). The historical 31-D cross-check evidence is retained, and the
> cross-check was repeated with the frozen primary 30-D checkpoint on dev seeds (below); final
> 50-pair runs still wait for Gate C acceptance and protocol/approval activation.

# Batched vs single-trial simulation runner cross-check

Date: 2026-12-20. Owner: verification-engineer. Scope: **runner-equivalence check on dev seeds
only** (<10 000); this is not a Gate V result and must not be interpreted as a learned-filter
performance result.

## What was checked

`verification/scripts/run_sim_verification.py` can either run one trial per call (`--batch-size 1`)
or stack trials that share the same IMU/GNSS time grids, reference frame and data-only init
epoch and run both filters with the nav drivers' leading batch dimension (default
`--batch-size 10`, exactly one geometry's 10 trial seeds per batch). Batching is a runtime
optimisation only. `verification/scripts/check_batch_equivalence.py` compares the per-trial
metrics CSV and the per-trial figure-data NPZ arrays from two runs of the same pairs.

Commands (all dev seeds, no verification seeds):

```bash
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy zero --dev-pairs 9001:9301,9001:9302,9002:9303 \
  --batch-size 3 --outdir artifacts/verification/batch_smoke_b3
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy zero --dev-pairs 9001:9301,9001:9302,9002:9303 \
  --batch-size 1 --outdir artifacts/verification/batch_smoke_b1
# same for --mode outage -> batch_smoke_b3_outage / batch_smoke_b1_outage
# pilot checkpoint snapshot for architecture/LSTM batch equivalence (in-progress, NOT frozen):
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy checkpoint \
  --checkpoint artifacts/checkpoints/ai/pilot_31d/best.pt \
  --dev-pairs 9001:9301,9002:9302 --batch-size 2 --outdir artifacts/verification/batch_ckpt_b2
# same with --batch-size 1 and --mode outage
python3 verification/scripts/check_batch_equivalence.py --dir-a ... --dir-b ... --out ...
```

## Results

| Run | Batch | Trials | Max numeric diff (metrics CSV) | Max abs diff (figure-data arrays) | Result |
|---|---:|---:|---:|---:|---|
| zero policy, fully-aided | 3 vs 1 | 3 dev pairs | 0.0 | 0.0 | bit-identical |
| zero policy, outage | 3 vs 1 | 3 dev pairs | 0.0 | 0.0 | bit-identical |
| pilot checkpoint, fully-aided | 2 vs 1 | 2 dev pairs | 1.55e-14 | 3.55e-15 | floating-point equivalent |
| pilot checkpoint, outage | 2 vs 1 | 2 dev pairs | 3.73e-14 | 1.95e-14 | floating-point equivalent |

The pilot-checkpoint snapshot used for this check was
`artifacts/checkpoints/ai/pilot_31d/best.pt` SHA-256
`303272274a87eefa3047d870047c3df9aebf2f062d1fce9d4712a337952c8461` (an **in-progress**
training snapshot at the time of the check; training was still running, Gate A has not been
certified and the checkpoint is not frozen). The check will be repeated with the frozen Gate A
checkpoint before the final 50-trial runs. No verification seeds (10 000–10 004 / 20 000–20 049)
were used.

Run artifacts: `artifacts/verification/batch_smoke_b{3,1}*`,
`artifacts/verification/batch_ckpt_b{2,1}*`, and comparison JSONs under
`artifacts/verification/batch_crosscheck/`.

## Runtime observation

Per-trial wall time is dominated by the Python loop over 15 001 IMU epochs. On the dev pairs:
zero-policy fully-aided 3 trials ≈ 34 s batched vs ≈ 104 s single; outage 3 trials ≈ 30 s vs
≈ 88 s; pilot-checkpoint fully-aided 2 trials ≈ 31 s batched vs ≈ 59 s single; outage ≈ 33 s vs
≈ 65 s. The planned final batched runs use batch size 10 (one geometry per batch); the
single-trial path remains available as the reference.

## Frozen primary 30-D checkpoint cross-check (dev seeds; Gate A certified)

After D040/Gate A certification, the cross-check was repeated with the frozen primary 30-D
checkpoint (`artifacts/checkpoints/ai/pilot_30d/best.pt`, SHA-256
`611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`) on the same two dev pairs
(9001:9301, 9002:9302), batch size 2 vs 1, both modes:

```bash
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode both --policy checkpoint \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --dev-pairs 9001:9301,9002:9302 --batch-size 2   --outdir artifacts/verification/batch_primary30d_b2
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode both --policy checkpoint \
  --checkpoint artifacts/checkpoints/ai/pilot_30d/best.pt \
  --dev-pairs 9001:9301,9002:9302 --batch-size 1   --outdir artifacts/verification/batch_primary30d_b1
python3 verification/scripts/check_batch_equivalence.py \
  --dir-a artifacts/verification/batch_primary30d_b2 \
  --dir-b artifacts/verification/batch_primary30d_b1 \
  --out artifacts/verification/batch_crosscheck/primary30d_b2_vs_b1.json
```

| Mode | Batch | Trials | Max numeric diff (metrics CSV) | Max abs diff (figure-data arrays) | Result |
|---|---:|---:|---:|---:|---|
| fully-aided | 2 vs 1 | 2 dev pairs | 1.19e-15 | 7.11e-15 | floating-point equivalent |
| outage | 2 vs 1 | 2 dev pairs | 2.58e-14 | 1.07e-14 | floating-point equivalent |

Comparison JSON: `artifacts/verification/batch_crosscheck/primary30d_b2_vs_b1.json` (pass=true).
This is dev-seed runner equivalence only (no verification seeds), not a Gate V performance result.
Final 50-pair runs remain blocked on Gate C acceptance and the protocol/approval activation; the
runner refuses final 50-pair runs with any checkpoint other than this frozen primary 30-D hash.

## Conclusion

Batching does not change per-trial results beyond floating-point round-off and is safe for the
50-trial runs. Final runs remain blocked on critic/Gate C acceptance and the protocol/approval
activation; Gate A is certified with the frozen primary 30-D checkpoint, and the dev-seed
cross-check above confirms the 30-D batched path.
