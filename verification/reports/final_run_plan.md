# Final Gate V run plan and outcome (Gate C accepted D049; Gate V executed 2026-12-21; no further runs)

Status: **Gate C accepted (D049, commit 11999f0); v0.6 and D039 active; Gate V executed 2026-12-21
under this plan; results frozen in `verification/reports/verification_report.md` and artifacts. No
reruns/tuning/post-hoc changes.** v0.6 target `1c4f8064…` never edited; live is byte-identical;
approval/activation records (V06 2a92858a…, D039 671960ef…, activation 3b15510c…, D037-B 5e2322d1…)
and temporary-gate_c safeguards superseded by D049 final acceptance (order event evidence
`verification/reports/gate_c_ordering_event_evidence.md`). Gate A certified; D038 failed/closed;
D032 final; D040 30-D primary (31-D ablation/sensitivity only, no separate 31-D 50-pair run); D039
equivalence active; S3 omitted per D044; D037-B conditionally approved and **not run** (learned
real tracking-only gate failed). No final-like `--mode both`; final runs two-step only; dev pairs
<10000; zero policy only with dev pairs. **Actual outcome:** simulation fully-aided gate PASS both
filters; 50-pair outage primary conventional mean 19.96 m vs learned 36.14 m (paired diff +16.19 m,
trial CI [10.56, 21.87], 13/50 wins) — negative for the pilot-scale 30-D model under OOD 60 s
outage (D050); real-pilot primary qualified gates FAIL (learned attitude 0/5; conventional
playground00) and consistency FAILS; no gate-qualified real-pilot outage; S1/S2 conventional-only
sensitivities completed (S1 gate fail; S2 gate pass, consistency fail); no learned covariance
claim.

## Preconditions and freezes (record before any run)

1. **Gate A certified (done, 2026-12-21)**; **final Gate C acceptance** with no unresolved
   critical/major findings, recorded separately by the orchestrator after the critic activation
   re-audit. The v0.6 acceptance target is frozen at
   `verification/protocol_drafts/V06_critic_review_1c4f8064.md` (D041); target never edited. The
   temporary `gate_c_accepted` value in the V06 approval is NOT final Gate C acceptance and must
   not be cited as such; wait for the separate Gate C closure record before Gate V runs.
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
3. **v0.6 accepted and ACTIVE (done at clean activation 01:04:00+08:00):** live protocol is the
   byte-identical frozen target `V06_critic_review_1c4f8064.md` (SHA-256 `1c4f8064…`);
   `protocol_constants.PROTOCOL_VERSION="v0.6"`, `V06_PROTOCOL_APPROVED=True`; approval record
   `verification/protocol_approvals/V06_protocol_acceptance.json` and
   `ACTIVATION_RECORD.json` present; target never edited. `gate_c_accepted=true` is a TEMPORARY
   activation-authorization value; final Gate C closure requires the critic activation re-audit.
   - D032 final baseline SHA-256 `62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb`
     (configs unchanged; D038 failed; no retune).
   - Under the v0.6 diagnostic-gate rule, conventional NIS/NEES are mandatory per-window
     conventional-only diagnostics, not admissibility gates; the original stronger-gate result is
     still reported and must be prominent. No learned-filter covariance/NIS/NEES claim.
   - AI config trace: frozen target lists run-recorded hashes (30-D `c220cb95…`; 31-D `7e6d3717…`);
     current files are comment-only different (30-D `fe054418…`; 31-D `9f66056c…`); run metadata
     records both (`ai_config_hash_trace`), checkpoint `611d1e98…` authoritative; no refusal.
4. **D039 no-drift amendment (ACTIVE; separate approval record):** approved pre-data by critic+lead
   and activated with v0.6 (reviewed archive `D039_v0.6draft_reviewed_ae26d1df.md`, SHA-256
   `ae26d1df…`; approval record `D039_no_drift_equivalence_approval.json`;
   `D039_NO_DRIFT_EQUIVALENCE_APPROVED=True`). Pass `--no-drift-rule equivalence` to **both**
   fully-aided and outage runs. Original v0.5 CI/magnitude result is always reported alongside the
   equivalence result; D-axis descriptive only; frozen `e=true−estimate`. M-1: AI 6-seed positive
   E value was estimate−truth; critic independent 30-D run: E mean −3.966e-4 m/s, CI
   [−7.70e-4, −7.13e-5] (magnitudes/CI/TOST/equivalence unchanged; live v0.5 learned E-axis gate
   still fails). Evidence: `artifacts/critic/d039_analog_30d/`,
   `verification/reports/d039_sign_convention_note.md`. Frozen target has no numeric sign claim.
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

Run under the active v0.6 protocol with the D038 fallback diagnostic-gate rule, active D039
equivalence rule and frozen primary 30-D checkpoint (D040) — only after final Gate C acceptance.

```bash
PYTHONPATH=src python3 verification/scripts/run_sim_verification.py \
  --mode fully_aided --policy checkpoint --checkpoint <FROZEN_PRIMARY_30D_CKPT> \
  --admissibility-rule v0.6 --no-drift-rule equivalence \
  --batch-size 10 --outdir artifacts/verification/mc
# Active rules: v0.6 diagnostic gate + D039 equivalence; original v0.5 no-drift result still reported.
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
  --admissibility-rule v0.6 --no-drift-rule equivalence --confirm-aided-gate \
  --batch-size 10 --outdir artifacts/verification/mc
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
and frozen 30-D checkpoint only; no tuning. D037-B conditional lead approval is recorded in
`verification/protocol_approvals/D037B_exploratory_approval.json`; it remains gated on final Gate C
acceptance after the critic activation re-audit and on the learned real tracking-only fully-aided
gate, and has not been run. **S1/S2 conventional-only sensitivities are scheduled separately**
(separate outdirs/labels; learned 9×6 unchanged and not run; S3 omitted per D044).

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

- `verification/reports/verification_report.md` (**written; Gate V complete**) with exact commands/
  seeds/configs/checkpoint hashes, metrics, plots, per-trial data, limitations, data sufficiency,
  and the claim-qualification table:
  - Gate-qualified simulation primary under accepted v0.6 using the frozen 30-D primary model
    (D040; if admissibility gates pass); original stronger-gate NIS/NEES result and D032→D038
    failure history prominent; no covariance-consistency claim; 31-D reported only as a
    sensitivity from the controlled pilot comparison/validation evidence, with no separate
    50-pair run.
  - Real-pilot actual outcome: qualified tracking gates FAIL (learned attitude 0/5; conventional
    playground00 attitude — pre-registered R limitation; S2 sensitivity fixes it but is not
    primary), conventional consistency FAIL (NIS 61.60; NEES 4394.77), building00 descriptive
    stress; **no gate-qualified real-pilot outage; D037-B NOT run** (conditions not met); no
    covariance validation. (The pre-run expectation of a tracking-pass/consistency-fail partial
    result was not met; actual outcome reported unchanged.)
  - D039 original vs equivalence no-drift results if approved (and original result always).
  - D037 B exploratory label if run.
- Submitted to orchestrator/critic for Gate V audit/Gate M; Gate C accepted D049, so Gate V
  claims are authorized. Activation ordering event/safeguards and temporary-gate_c status are
  recorded in the report/evidence and superseded by D049 final acceptance. No further runs.
