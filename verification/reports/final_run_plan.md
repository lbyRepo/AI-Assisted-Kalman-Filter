# Final Gate V run plan (after critic/Gate C, v0.6 acceptance and primary 30-D checkpoint freeze; NO runs yet)

Status: preparation only. **Gate A is CERTIFIED (2026-12-21; 30-D primary, 31-D
ablation/sensitivity). Do not execute final 50-pair/DNN or real-pilot outage runs while Gate C is
not accepted, v0.6 is not accepted, or the protocol/approval activation is incomplete.** The
frozen primary 30-D checkpoint is available; the v0.6 acceptance target is frozen (D041). D038 failed at its pre-registered tuning stage; **D032 remains the final
frozen baseline**. **D040: the 30-D checkpoint is the frozen primary learned checkpoint; 31-D is
reported as an ablation/sensitivity only, with no separate 31-D 50-pair run.** The live accepted protocol is v0.5 (SHA-256
`66a56262…`); the v0.6 draft is authorized for critic review but is **not accepted/in force**.
D039 (§4.12) is separate and inactive. No final results exist. **Final-like `--mode both` is
refused (M-2); final 50-pair runs are two-step only: `--mode fully_aided`, review gate, then
`--mode outage --confirm-aided-gate`. Dev pairs must have both geometry/trial seeds <10000; zero
policy is allowed only with dev pairs. D031/M-3 sensitivities S1/S2 are conventional-only and
scheduled below; S3 is omitted per lead-approved D044. Activation follows the approved workflow
(see `verification/protocol_drafts/activation_procedure.md`); no activation until lead approves.

## Preconditions and freezes (record before any run)

1. **Gate A certified (done, 2026-12-21)**; **Gate C accepted** with no unresolved critical
   findings. The v0.6 acceptance target is frozen at
   `verification/protocol_drafts/V06_critic_review_1c4f8064.md` (D041); no target edits after
   freeze without a documented decision + critic recheck.
2. **Frozen primary 30-D checkpoint (D040)** path and SHA-256:
   `artifacts/checkpoints/ai/pilot_30d/best.pt` SHA-256
   `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`; AI config hash
   `c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04`; 2,152,252 params, CNN
   bypass; `docs/ai_api.md` version. Gate A certifies 30-D as primary. 31-D
   (`artifacts/checkpoints/ai/pilot_31d/best.pt` SHA-256
   `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`; config hash
   `7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f`) is reported only as an
   ablation/sensitivity from the completed controlled pilot comparison/validation-seed evidence;
   **NO separate 31-D 50-pair run**. The runner refuses a final 50-pair run with any checkpoint
   other than the frozen primary 30-D (D040).
3. **v0.6 accepted by critic/Gate C and lead before the formal 50-pair data.** Update the live
   protocol from v0.5 to v0.6 and its SHA-256; fill
   `verification/protocol_approvals/V06_protocol_acceptance.json` from the template with
   `approved`, `critic_approved`, `lead_approved`, `gate_c_accepted` true, accepted
   `protocol_version`/`protocol_sha256`, `diagnostic_gate_section: "4.13"`, and the reviewed-
   draft hash `1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c` (archive
   `verification/protocol_drafts/V06_critic_review_1c4f8064.md`); set
   `protocol_constants.V06_PROTOCOL_APPROVED = True` and `PROTOCOL_VERSION = "v0.6"`. The runner
   refuses `--admissibility-rule v0.6` otherwise.
   - D032 final baseline SHA-256 `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`
     (configs unchanged; D038 failed; no retune).
   - Under the v0.6 diagnostic-gate rule, conventional NIS/NEES are mandatory diagnostics, not
     admissibility gates; the original stronger-gate result is still reported and must be
     prominent. No learned-filter covariance/NIS/NEES claim.
4. **D039 no-drift amendment (separate, inactive):** only if critic+lead approve it **before** the
   formal 50-pair data: fill `verification/protocol_approvals/D039_no_drift_equivalence_approval.json`
   from the template with the accepted protocol hash and reviewed-draft hash
   `ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46` (archive
   `verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md`), set
   `D039_NO_DRIFT_EQUIVALENCE_APPROVED = True`, and pass `--no-drift-rule equivalence` to both
   the fully-aided and outage runs. **v0.6 acceptance does not activate D039**; until its own
   approval, the v0.5 no-drift criterion is the gate (original CI/magnitude result always reported
   alongside the equivalence diagnostics). If not approved, run the current v0.5 criterion and
   report honestly. No post-hoc switching. M-1 note: the AI 6-seed positive E value was
   estimate−truth; the frozen convention is `e = true − estimate`, and the critic's independent
   30-D run gives learned E mean −3.966e-4 m/s, CI [−7.70e-4, −7.13e-5] (magnitudes/CI/TOST/
   equivalence unchanged; live v0.5 learned E-axis gate still fails). Evidence:
   `artifacts/critic/d039_analog_30d/` and `verification/reports/d039_sign_convention_note.md`.
   The frozen target has no numeric sign claim and is unchanged.
5. No verification seed (10 000–10 004 / 20 000–20 049) used for training, validation, selection,
   tuning or normalization. No D032/D038 retuning.
6. Record exact commands, config/checkpoint/protocol hashes, environment (Python 3.13.9, torch
   2.10.0, CPU float64), and acceptance records in `run_info_*`/summary artifacts.
7. **AI pilot config hash trace (m-2):** the frozen v0.6 target lists the run-recorded config
   hashes (30-D `c220cb95…`; 31-D `7e6d3717…`). Current files changed only by comments (30-D
   `fe054418…`; 31-D `9f66056c…`; YAML values equal). Run metadata records both run-recorded and
   current-file hashes (`ai_config_hash_trace`) with a comment-only note; do NOT refuse a run on
   the current-file hash difference. The checkpoint SHA-256 (`611d1e98…` primary) is authoritative.
8. **Activation:** only after critic re-audit/full Gate C report, lead approval and activation
   with acceptance records; the frozen target stays byte-identical 1c4f8064… and approval
   records/run metadata are authoritative (see activation procedure). No final runs before Gate C
   acceptance.

## 1. Batch-equivalence check with the frozen primary 30-D checkpoint (dev seeds only)

```bash
# Dev seed pairs (<10 000), e.g. 9001:9301, 9002:9302; not verification seeds.
# D040: primary verification model is 30-D; 31-D is sensitivity only (no separate 50-pair run).
for bs in 1 2; do
  PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
    --mode fully_aided --policy checkpoint --checkpoint <FROZEN_PRIMARY_30D_CKPT> \
    --dev-pairs 9001:9301,9002:9302 --batch-size $bs \
    --outdir artifacts/verification/batch_final_ckpt_b$bs
  PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
    --mode outage --policy checkpoint --checkpoint <FROZEN_PRIMARY_30D_CKPT> \
    --dev-pairs 9001:9301,9002:9302 --batch-size $bs \
    --outdir artifacts/verification/batch_final_ckpt_b${bs}_outage
done
python3 verification/scripts/check_batch_equivalence.py \
  --dir-a artifacts/verification/batch_final_ckpt_b2 \
  --dir-b artifacts/verification/batch_final_ckpt_b1 \
  --out artifacts/verification/batch_crosscheck/final_ckpt_fully_aided_b2_vs_b1.json
python3 verification/scripts/check_batch_equivalence.py \
  --dir-a artifacts/verification/batch_final_ckpt_b2_outage \
  --dir-b artifacts/verification/batch_final_ckpt_b1_outage \
  --out artifacts/verification/batch_crosscheck/final_ckpt_outage_b2_vs_b1.json
```

The dev cross-check with the frozen primary 30-D checkpoint was already run (dev pairs
9001:9301, 9002:9302; B=2 vs B=1; fully-aided max numeric 1.19e-15, outage 2.58e-14; pass=true) —
see `verification/reports/batch_runner_crosscheck.md`. It is a dev runner check, not a
verification result; re-run only if the frozen checkpoint changes.

## 2. Simulation primary — fully-aided 50-pair gate (no outage; primary 30-D model)

Run under the accepted v0.6 protocol (after v0.6 acceptance) with the D038 fallback diagnostic-gate
rule and the frozen primary 30-D checkpoint (D040). Add `--no-drift-rule equivalence` only if D039
was separately approved before the data.

```bash
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy checkpoint --checkpoint <FROZEN_PRIMARY_30D_CKPT> \
  --admissibility-rule v0.6 \
  --batch-size 10 --outdir artifacts/verification/mc
# D039 conditional: add --no-drift-rule equivalence ONLY if separately approved before data.
```

Review `artifacts/verification/mc/fully_aided_sim_summary.json`:

- Admissibility under v0.6: tracking/no-divergence/no-drift gates for **both** filters must pass
  the unchanged thresholds; per-run sanity; no learned covariance/NIS/NEES claim. The
  conventional 15×15 covariance PD/min-eigenvalue check (m-5) is in the gate summary
  (`covariance_check`: full-run and scored min eigenvalue; gate fails on non-PD/non-finite P);
  learned diagnostic covariance is not stored/claimed.
- **S1/S2 schedule (conventional-only; separate outdirs; actual results at Gate V):** after the
  primary fully-aided run, run:
  ```bash
  PYTHONPATH=src python3 verification/scripts/run_real_pilot.py \
    --mode fully_aided --sensitivity s1_diag_r \
    --outdir artifacts/verification/real_pilot_s1_diag_r
  PYTHONPATH=src python3 verification/scripts/run_real_pilot.py \
    --mode fully_aided --sensitivity s2_pos_only \
    --outdir artifacts/verification/real_pilot_s2_pos_only
  ```
  These are conventional-only (learned 9×6 unchanged and **not run**; no outage mode); outputs
  are sensitivity-specific (`real_fully_aided_sensitivity_*`) and are not primary or D037-B gate
  summaries. S3 quality-screened GNSS is **omitted per lead-approved D044** (recorded in
  `s3_quality_screen_omission.md`, approval metadata, run_info/summary and Gate V report).
- Conventional NIS/NEES are **mandatory diagnostics** reported across seeds/window lengths and
  against the original v0.5 criteria; the original stronger-gate pass/fail must be reported
  prominently, not hidden. D032/D038 evidence is preserved; no baseline covariance-consistency
  claim is made.
- If v0.6 were not accepted, the accepted v0.5 stronger gate applies (and D032 fails it; do not
  bypass, do not force a result). Do not run the outage experiment unless the accepted
  admissibility gate passes for both filters and the required acceptance metadata is present.
- Record the original and D039-equivalence no-drift results (if applicable) alongside.

## 3. Simulation primary — 50-pair outage experiment

Only after a passing fully-aided summary for the same config/checkpoint/admissibility rule and
acceptance record (the runner enforces this with `--confirm-aided-gate`):

```bash
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode outage --policy checkpoint --checkpoint <FROZEN_PRIMARY_30D_CKPT> \
  --admissibility-rule v0.6 --confirm-aided-gate \
  --batch-size 10 --outdir artifacts/verification/mc
# D039 conditional: add --no-drift-rule equivalence only if separately approved before data.
```

Then generate diagnostics and plots:

```bash
python3 verification/scripts/consistency_windows.py \
  --mc-dir artifacts/verification/mc --out-dir artifacts/verification/mc
python3 verification/scripts/plot_mc.py \
  --mc-dir artifacts/verification/mc --out-dir artifacts/verification/mc/plots
```

Report: per-trial metrics, paired bootstrap and cluster bootstrap (seeds 20261220/20261221), win
rate, reacquisition, per-geometry results, conventional NIS/NEES diagnostics (mandatory;
original stronger-gate result prominent), D039 original/equivalence if applicable, and the
required learned no-covariance label. Primary endpoint: 2D position RMS over the 60 s outage.

## 4. Real pilot — qualified-five fully-aided (primary 30-D model)

```bash
PYTHONPATH=src python3 verification/scripts/run_real_pilot.py \
  --mode fully_aided --policy checkpoint --checkpoint <FROZEN_PRIMARY_30D_CKPT> \
  --outdir artifacts/verification/real_pilot
```

Report split: (i) tracking/no-divergence/no-drift and (ii) conventional NIS/NEES diagnostics.
Real data cannot support a covariance-validation claim; the early zero-policy consistency failure
and D038/D032 limitations must be prominent. No gate-qualified real-pilot outage analysis (D037
A). D037 B exploratory outage only if Gate C + critic approval, the learned real tracking-only
fully-aided gate passes, and `--confirm-full-aided-pass --confirm-exploratory-approval` are given;
run it in a clearly labelled exploratory outdir and keep it out of the primary claim. D032/D031 R
and frozen checkpoint only; no tuning. **S1/S2 conventional-only sensitivities are scheduled
separately above** (separate outdirs/labels; learned 9×6 unchanged and not run; S3 omitted per
D044).

## 4b. 31-D ablation/sensitivity — reported only; NO separate 50-pair run (D040)

The primary (and only) 50-pair model is the frozen **30-D** checkpoint. Per D040, 31-D (CNN scalar
+ 30 features) is reported only as an ablation/sensitivity using the already-completed
controlled pilot comparison (`artifacts/logs/ai/pilot_comparison.{md,json}`) and 6-seed
validation-seed analog (`artifacts/logs/ai/pilot_31d/burnin_validation.json` and
`pilot_30d/burnin_validation.json`); both pilot results are preserved and D006's 31-D-primary
arrangement is superseded by D040 for verification. **Do not run a separate 31-D 50-pair
comparison**; the runner refuses a final 50-pair run with the 31-D checkpoint. The 31-D
sensitivity does not change primary claims.

## 5. Final report and claim qualification

- `verification/reports/verification_report.md` (after the runs) with exact commands/seeds/
  configs/checkpoint hashes, metrics, plots, per-trial data, limitations, data sufficiency, and
  the claim-qualification table:
  - Gate-qualified simulation primary under accepted v0.6 using the frozen 30-D primary model
    (D040; if admissibility gates pass); original stronger-gate NIS/NEES result and D032→D038
    failure history prominent; no covariance-consistency claim; 31-D reported only as a
    sensitivity from the controlled pilot comparison/validation evidence, with no separate
    50-pair run.
  - Real-pilot tracking-pass + pre-registered consistency-fail (D036/D037) as a labeled partial
    result; no covariance validation.
  - D039 original vs equivalence no-drift results if approved (and original result always).
  - D037 B exploratory label if run.
- Submit to orchestrator/critic; no Gate V claim before Gate C, v0.6 acceptance and frozen inputs.
