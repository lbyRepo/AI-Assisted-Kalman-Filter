# Gate A certification — learned-filter implementation, training, and pilot checkpoints

**Decision:** Gate A **CERTIFIED** by the orchestrator on 2026-12-21 (Asia/Singapore).
**Certifying evidence:** independent test rerun, API/checkpoint load checks, seed audit, and
review of the AI Gate A report, docs/ai_api.md, training logs, and the 31-D/30-D pilot comparison.
**Scope:** Gate A certifies mechanics, reproducibility, causality/leakage controls, and
verification integration. It does **not** certify a paper-scale trained model or any
performance claim; see Limitations.

## 1. Frozen verification candidate and ablation

Per the lead's pre-verification decision D040 (2026-12-21; paper text and Figure 3 both state a
1×30 LSTM input; controlled pilot variants statistically indistinguishable; 31-D adds 2,593
parameters):

| role | checkpoint | SHA-256 | architecture |
|---|---|---|---|
| **Primary verification candidate** | `artifacts/checkpoints/ai/pilot_30d/best.pt` | `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779` | 30-D: features only, CNN bypassed, 2,152,252 params |
| Ablation / sensitivity only | `artifacts/checkpoints/ai/pilot_31d/best.pt` | `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757` | 31-D: `[CNN scalar, 30 features]`, 2,154,845 params |

Both pilots used the same data seeds, validation seeds, protocol, optimizer/schedule, and CPU
float64 path. Selection D040 used only development/validation data; no verification seeds
(10 000–10 004 geometry, 20 000–20 049 trials) were consulted. D006 is superseded by D040; 31-D
must not receive a separate 50-pair run in Gate V (it may be reported as sensitivity only).
Both results and checkpoints are preserved.

## 2. Achieved scale (pilot-scale only)

| run | windows | sim hours | epochs / steps | batch | device/dtype | wall (train+val) | best epoch | best validation loss |
|---|---|---:|---:|---:|---|---|---:|---:|
| 30-D primary | 100 × 60 s | 1.667 | 80 / 160 | 50 | CPU float64 | 1355.5 s (22.6 min) | 69 | 0.828773 |
| 31-D ablation | 100 × 60 s | 1.667 | 80 / 160 | 50 | CPU float64 | 1171.4 s (19.5 min) | 79 | 0.828322 |

The paper-scale 8 h × 500-epoch configs remain unexecuted (`paper_scale=false`); they retain the
D035 deviations and are not paper-faithful. No 8 h/500-epoch or 30-D/31-D 50-pair run was launched.

Pilot K_init-only (untrained, gain = one-step MBKF-like K_init, correction = 0) validation loss
was 2.370885 for both; the trained models reduce it to ~0.828, with nonzero head weights/biases
and changed CNN/LSTM/FC weights (learning beyond K_init confirmed).

30-D primary best validation (120 s windows, fixed outage [60,90), stride 1 s, seeds
9601–9606/9701–9706): aided 2D 0.676 m, aided 3D 0.811 m, aided velocity 0.0985 m/s, geodesic
attitude 0.00902 rad; outage 2D 9.432 m, outage 3D 9.98 m, outage velocity 0.989 m/s. 31-D
ablation corresponding values: aided 2D 0.673 m, aided 3D 0.809 m, attitude 0.00954 rad; outage
2D 9.114 m. The paired 31-D−30-D primary 95% CIs all include zero; the 31-D extension's best
validation loss is 0.05% lower and it adds 2,593 parameters. D040 therefore selects the simpler
paper-consistent 30-D model. The 300 s validation-seed analog fully-aided [60,300) for 30-D: 2D
0.640 m, 3D 0.776 m, velocity 0.0897 m/s, attitude 0.0204 rad; outage 60 s analog 2D 40.85 m;
these are pilot diagnostics, not the formal 50-pair gate.

## 3. Independent checks by the orchestrator

* **Tests:** `MPLCONFIGDIR=.cache/mpl python3 -m pytest tests -q` → **114 passed in 63.57 s**
  (the latest independent run; 71 nav + 43 AI). Verification tests: 47 passed. No production
  code changed after the final AI test run.
* **Checkpoint API:** both best checkpoints loaded through
  `dlkf.nn.checkpoints.load_policy` in eval mode, CPU float64, with finite forwards:
  30-D `input_mode=30`, `cnn=None`, 2,152,252 params; 31-D `input_mode=31`, CNN present,
  2,154,845 params; gain `(B,9,6)`, correction `(B,6)`, hidden `(B,4,256)`.
* **Seeds:** 30-D/31-D training geometry 2000–2099, trial 4000–4099; validation geometry
  9601–9606, trial 9701–9706. No verification seed occurs in training/validation/normalization
  manifests; the ranges 10 000–10 004 / 20 000–20 049 appear only in the explicit
  `forbidden_verification_seeds` metadata list. D029 per-seed constant biases are logged and
  reconstructed from the simulator.
* **Leakage/causality:** AI tests cover no reference in policy inputs (truth-mutation shows
  alignment state and policy inputs unchanged while loss changes), data-only `align_gnss_aided`
  throughout, no policy call during outage/stride skips, hidden freeze, train/eval parity,
  dropout semantics, deterministic/resume parity, and no verification seeds. Mid-trajectory
  windows were tried and dropped (not rescued with reference truth), with failed-alignment
  evidence recorded.
* **Precision:** CPU float64 only; the float32-vs-float64 non-equivalence check is documented
  (zero-policy 20 s test). No MPS/float32 result is presented as equivalent.
* **Docs:** `docs/ai_api.md`, the Gate A report, training logs/curves, hashes, and the
  31-D/30-D comparison are present. D040 relabeling must be complete before the critic's final
  audit (owner notified).

## 4. Accepted limitations (must persist in Gate C/V and the final report)

1. **Pilot scale:** 1.667 h simulated training data, 80 epochs, 100 × 60 s windows; the paper's
   8 h × 500-epoch model is not reproduced. Gate A is not a paper-scale learned-gain result.
2. **D035 deviations:** training windows are 60 s and all start at t=0 (later mid-trajectory
   starts were dropped because 1 s data-only alignment was badly biased); verification uses
   300 s trajectories with 60 s outages at 120–180 s and later figure-eight/altitude manoeuvres
   unseen in training. Verification states are out-of-distribution; no representative claim.
3. **Outage schedule:** training outages start at epoch 40 (warm-up including length ramp), not
   immediately after epoch 20.
4. **Architecture selection:** 30-D is primary (paper-consistent); 31-D is only an
   ablation/sensitivity. The 30-D selection is pre-verification using dev/validation data only.
5. **No covariance claim:** the learned filter has no covariance `P`; no learned NIS/NEES or
   claimed-1σ consistency is asserted. The formal Gate V learned fully-aided gate is
   tracking/no-divergence/no-drift only (subject to critic approval of protocol v0.6 and the
   D039 equivalence amendment, which remains inactive).
6. **Residual gate risks for the critic:** the 6-seed 300 s analog passes tracking magnitude
   but the E-axis slope bootstrap CI excludes zero while the magnitude is tiny (3.96e-4 m/s vs
   2e-3 m/s); D039 pre-data equivalence wording is pending critic/lead approval and inactive.
7. **Baseline/monitor state:** D032 remains the frozen conventional baseline; D038 failed its
   pre-registered consistency regrid (no validation) and is closed; D031 R/stream and D030 data
   caveats stand. NEES failure and D038 evidence stay prominent.

## 5. Gate decision and next step

Gate A is **accepted** for the 30-D primary and 31-D ablation/sensitivity checkpoints under the
above limitations. Request to the lead: create the independent `critic`; assign Gate C task-4
once created. Gate C must audit the D040 selection and both checkpoints, D038 failure/fallback,
protocol v0.6 (including D039 inactive), the no-drift diagnostic, the 6-seed analog, and the
general conventions/leakage/baseline fairness. Gate V waits for Gate C; no final 50-pair or
real-pilot outage runs may start before it.


## Addendum — M-1 sign-convention errata (2026-12-21; critic finding, reporting only)

Critic M-1 found that the AI's 6-seed 300 s analog scripts computed errors as estimate−truth,
opposite the frozen `e = true − estimate` convention. The frozen-convention 6-seed slopes are:
30-D E mean −3.9658e-4 m/s (CI [−7.700e-4, −7.125e-5]), N mean +8.717e-5 (CI [−1.963e-4,
3.568e-4]); 31-D E mean −3.9585e-4 (CI [−7.696e-4, −6.954e-5]), N +8.812e-5. The original positive
AI analog values (+3.97e-4 / +3.96e-4) are retained as estimate−truth history. Magnitudes, CI
containment, TOST/equivalence conclusions, and the live v0.5 learned E-axis gate failure are
unchanged; the proposed D039 equivalence would pass both axes. No production/filter/gate code was
wrong. AI-engineer is correcting scripts/summaries/plots/docs and preserving originals; the critic
re-audits all AI-derived error artifacts. The frozen v0.6 target is unchanged. See D042.
