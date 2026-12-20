# Errata M-1 — AI 300 s analog error sign convention

Date: 2026-12-21 (Asia/Singapore).  Owner: `ai-engineer`.  Status: correction complete; critic re-audit pending.

**Convention:** all reported errors/slopes use **`e = true − estimate`** (contracts §3, D003, verification §4.4); all reported slopes use `e=true−estimate`.

The original AI analog scripts computed `p_err = estimate − truth` (and the float32 check computed `err = estimate − truth`), opposite the frozen convention.  M-1 corrected both `analyze_pilot.py` scripts, `compare_pilots.py`, and `float32_vs_float64_check.py`, regenerated the signed burn-in summaries and float32 evidence, and updated the comparison/docs.  Only the signs of signed errors/slopes and their mirrored bootstrap CIs changed; magnitudes, MSE, pass/fail checks and conclusions are unchanged.  No TOST/equivalence statistic is computed in the AI analog.  No training was run; no checkpoint, verification-code or frozen-target file was changed; `src/dlkf/nn/losses.py` was audited only (internal sign-invariant Smooth-L1/RMS errors) and not modified.  D040 m-2 corrected stale config header comments only (YAML values identical; run-recorded config hashes retained in summaries).

## Corrected frozen-convention slopes (6-seed 300 s fully-aided analog)

| policy | corrected N mean [m/s] (CI) | corrected E mean [m/s] (CI) | historical estimate−truth N / E (archive only) |
|---|---|---|---|
| pilot_30d best | +8.717337e-05 (-1.963357e-04, +3.567607e-04) | -3.965796e-04 (-7.699712e-04, -7.125193e-05) | -8.717337e-05 / +3.965796e-04 |
| pilot_30d initial | +1.692735e-04 (-8.770820e-05, +4.401708e-04) | -5.443439e-04 (-9.473356e-04, -2.011057e-04) | -1.692735e-04 / +5.443439e-04 |
| pilot_31d best | +8.812222e-05 (-1.958638e-04, +3.572832e-04) | -3.958536e-04 (-7.696372e-04, -6.954044e-05) | -8.812222e-05 / +3.958536e-04 |
| pilot_31d initial | +1.692735e-04 (-8.770820e-05, +4.401708e-04) | -5.443439e-04 (-9.473356e-04, -2.011057e-04) | -1.692735e-04 / +5.443439e-04 |

The E-axis CIs still exclude zero for both best models; the live v0.5 learned E-axis gate remains a fail; the frozen v0.6 target is untouched.  Full original numbers remain in the archived `burnin_validation.json` files and in `historical_slopes_estimate_minus_truth_history` in `manifest.json`.

## Original and corrected hashes

Original files are preserved under `originals/`.  Full per-file original/corrected SHA-256 pairs are in `manifest.json`.  Key pairs:

| file | original SHA-256 | corrected SHA-256 | note |
|---|---|---|---|
| `artifacts/logs/ai/pilot_31d/analyze_pilot.py` | `8867d0b52a51b3bfc98c7c3f8bf991541fbefae3ffb9423093a70b32a7ceee75` | `95e30b1cfe3d381530eeb950df8f6ac427db08f18b1e8244cd7108633e6e1a9e` | script |
| `artifacts/logs/ai/pilot_30d/analyze_pilot.py` | `da3c864dae504f47210332a1f49f1ceff001de89f52976f5e34b1f5fc214d4e6` | `53d413adbdb7e15fa8916a00dccd19b3aadc5d23e520af9ad310324478ef0afe` | script |
| `artifacts/logs/ai/compare_pilots.py` | `f1238a759ce1987fb24eddbc8236b611c75ce107a191c090066a7e2859099332` | `13b94c273360b3ae65891aeb3d917e07b8c312484ca27ef0027d2a8e9833712d` | script |
| `artifacts/logs/ai/float32_vs_float64_check.py` | `213a86ce71c3dd7829dc9f6ee62b481becdd35c059521499b19e99c620d501c6` | `b2ec1bd8b07b87ecf00ac5ed200ed54bdaccb00ac4e785d22a0deccce6c60ac9` | script |
| `artifacts/logs/ai/pilot_31d/burnin_validation.json` | `ca05f6cbe7391f020bb06edd2798a2ff92bbe7cf195fe8fd7c827dfa34a1d730` | `b3c186887138355642dd640f5e678c8226d18f1f1733af6520ce5e7c70d1fcdd` | signed_summary |
| `artifacts/logs/ai/pilot_30d/burnin_validation.json` | `180021e227795da11505c1ce0715cb73673e065e28ab4ea28a4d119b3c3e032a` | `4541211ff0f9597e71eab5ef8b305626a0682ca32b6352219b94901475c3f451` | signed_summary |
| `artifacts/logs/ai/float32_vs_float64_check.json` | `99967a131e238e9eb26e821d6f9528d3792f131eec65428b09b1162fb9c4a7e0` | `acea31bb9f847d3e37544939986222b07e198995f70d74897560f9586bea3993` | signed_summary |
| `artifacts/logs/ai/pilot_31d/analyze_pilot_stdout.txt` | `e9b7c7f91f2a7d5a52e87523b84ad49c4ea7cc614989ba5a5b8e69662bd3cc35` | `e9b7c7f91f2a7d5a52e87523b84ad49c4ea7cc614989ba5a5b8e69662bd3cc35` | unchanged (audited) |
| `artifacts/logs/ai/pilot_30d/analyze_pilot_stdout.txt` | `5657784d05314eca06156110b310aae52ad89aa4368e0d3a61983df9eda9bfe9` | `5657784d05314eca06156110b310aae52ad89aa4368e0d3a61983df9eda9bfe9` | unchanged (audited) |
| `artifacts/logs/ai/float32_vs_float64_check_stdout.txt` | `99967a131e238e9eb26e821d6f9528d3792f131eec65428b09b1162fb9c4a7e0` | `acea31bb9f847d3e37544939986222b07e198995f70d74897560f9586bea3993` | log |
| `artifacts/logs/ai/pilot_comparison.json` | `c71ad4f475557cc0ded332bf852e0785a0244d204c64bfbdf069f7426418b3a8` | `b8466ce57c50bebeffbe5d314750c3895beb336cf4066868499420c4c77933d9` | summary |
| `artifacts/logs/ai/pilot_comparison.md` | `667f7ea53ceffa6ca3e51c00b6217b0f986edf1df0079413938ed556b9beddb1` | `af9e2b012fa22610a785dfa5a454847d9f7e3b46018c266368ac8a8dde578943` | summary |
| `docs/ai_api.md` | `9f977b582e62df36a0b87a35f3b47ee33b76ab8d5c658b4a46deb824b0979de9` | `b12bed8db4d8511332dfec64fd167541798ee9a0b70ef1a37bc270fd19165c4d` | doc |
| `artifacts/logs/ai/gate_a_report.md` | `4a3163a474e4251278699063cc75e98bd36f0a5ff55c6305c72c3a26b3aad176` | `2e7a7c8c4c62d7e3f6c6f04c7890742c7010d1ffc4dc454e6fb00ab3f228af39` | doc |
| `configs/ai_pilot_30d.yaml` | `0277ef45d436c55598ea62c42f90c4b6655b0ade3b7755121208c51b8cbbdbb2` | `fe054418ba6af5de5e1b0e49c85ed4719be12d0af2c8eff96cf851b54089cd5c` | config |
| `configs/ai_pilot_31d.yaml` | `11bbd9ef15dee9107ca2e5bef877fe3e2164f9a3fc82e192524685d626043f76` | `9f66056c903fc27c3adf2e5b29db5fcf6bf8ef4c6004f2e07e23364c47df8413` | config |
| `configs/ai_train_30d.yaml` | `424e7724ee8aac9aeae64faf08e41588335a6e6ee2404b83d27be1edc54dd824` | `1b9b19098bb13a0b97562482803e696028babf797aef3fbe10a06a0e3ff6a729` | config |
| `configs/ai_train_31d.yaml` | `a4dfb09b52196407bf943de55b1788b419248bc9d62fa87607ba945d0c12267e` | `88540fa68b1dfcdc697e68091ab983854b77506b07ddba7075a516d6c3908255` | config |
| `src/dlkf/nn/losses.py` | `1578894f31c570ec31e5c9664bd897afb35613baac6b568770fdbee16ef3bc2d` | `1578894f31c570ec31e5c9664bd897afb35613baac6b568770fdbee16ef3bc2d` | unchanged (audited) |

Frozen candidate and ablation checkpoint SHA-256 are unchanged:

- 30-D frozen verification candidate: `artifacts/checkpoints/ai/pilot_30d/best.pt` — `611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779`
- 31-D ablation/sensitivity: `artifacts/checkpoints/ai/pilot_31d/best.pt` — `1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757`

## m-2 config comment hashes (comment-only)

| config | run-recorded / original SHA-256 | current file SHA-256 | YAML values equal |
|---|---|---|---|
| `configs/ai_pilot_30d.yaml` | `0277ef45d436c55598ea62c42f90c4b6655b0ade3b7755121208c51b8cbbdbb2` | `fe054418ba6af5de5e1b0e49c85ed4719be12d0af2c8eff96cf851b54089cd5c` | True |
| `configs/ai_pilot_31d.yaml` | `11bbd9ef15dee9107ca2e5bef877fe3e2164f9a3fc82e192524685d626043f76` | `9f66056c903fc27c3adf2e5b29db5fcf6bf8ef4c6004f2e07e23364c47df8413` | True |
| `configs/ai_train_30d.yaml` | `424e7724ee8aac9aeae64faf08e41588335a6e6ee2404b83d27be1edc54dd824` | `1b9b19098bb13a0b97562482803e696028babf797aef3fbe10a06a0e3ff6a729` | True |
| `configs/ai_train_31d.yaml` | `a4dfb09b52196407bf943de55b1788b419248bc9d62fa87607ba945d0c12267e` | `88540fa68b1dfcdc697e68091ab983854b77506b07ddba7075a516d6c3908255` | True |

Run summaries/checkpoints retain the pre-m-2 config hashes (30-D pilot `c220...`; 31-D pilot `7e6d...`).  No training was run after the comment edits.  See `manifest.json` and `audit_scan.txt` / `regen_checks.txt`.

## Audit (m-8) and reproduction

- Current AI scripts: no estimate−truth sign patterns; all `p_err`/`v_err`/`err` definitions use `truth - estimate` (`audit_scan.txt`).
- `compare_pilots.py` has no signed slope/error output (loss/RMS only); its internal errors are corrected.
- `float32_vs_float64_check.py` signed vectors are corrected; MSE unchanged.
- `checkpoint_learning_diagnostics.py` has no signed trajectory error/slope.
- `src/dlkf/nn/losses.py` internal `p_err`/`v_err` are sign-invariant Smooth-L1/RMS errors; no signed claim/output; production/training code unchanged.
- Originals intentionally retain the historical estimate−truth sign under `originals/`.
- Regeneration commands: see `manifest.json` (`reproduction_commands`).  `regen_checks.txt` verifies sign-only changes, MSE equivalence and YAML equality.
