#!/usr/bin/env python3
"""Independent critic probes: AI checkpoints, D040 selection, training/inference parity,
normalization buffers, seed policy, claim traceability.

Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_ai_d040.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys

import numpy as np
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dlkf.nn import checkpoints as CK  # noqa: E402
from dlkf.nn.config import (  # noqa: E402
    config_hash,
    expand_seed_manifest,
    load_ai_config,
    training_seed_pairs,
    validation_seed_pairs,
)
from dlkf.nn.model import CNNLSTMPolicy, PolicyConfig, count_parameters  # noqa: E402

D = torch.float64
results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


PRIMARY = ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"
ABLATION = ROOT / "artifacts/checkpoints/ai/pilot_31d/best.pt"
PRIMARY_SHA = "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779"
ABLATION_SHA = "1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757"
PRIMARY_CFG = ROOT / "configs/ai_pilot_30d.yaml"
ABLATION_CFG = ROOT / "configs/ai_pilot_31d.yaml"


def probe_checkpoints() -> None:
    check("primary_checkpoint_sha", sha(PRIMARY) == PRIMARY_SHA, sha(PRIMARY))
    check("ablation_checkpoint_sha", sha(ABLATION) == ABLATION_SHA, sha(ABLATION))
    m30, ck30 = CK.load_policy(PRIMARY, return_checkpoint=True)
    m31, ck31 = CK.load_policy(ABLATION, return_checkpoint=True)
    check("primary_30d_no_cnn", m30.cnn is None and m30.config.input_mode == "30")
    check("ablation_31d_has_cnn", m31.cnn is not None and m31.config.input_mode == "31")
    p30, p31 = count_parameters(m30), count_parameters(m31)
    check("param_counts", p30 == 2152252 and p31 == 2154845, f"30d={p30} 31d={p31} delta={p31-p30}")
    check("eval_mode_cpu_float64",
          not m30.training and not m31.training
          and next(m30.parameters()).dtype == torch.float64
          and next(m30.parameters()).device.type == "cpu")
    # Fast forward checks (B=2, M=50)
    torch.manual_seed(1)
    f30 = torch.randn(2, 30, dtype=D) * 10.0
    win = torch.randn(2, 50, 15, dtype=D)
    h = torch.stack([torch.randn(2, 4, 256, dtype=D) * 0.1, torch.randn(2, 4, 256, dtype=D) * 0.1])
    with torch.no_grad():
        g30, c30, h30 = m30(win, f30, (h[0], h[1]))
        g31, c31, h31 = m31(win, f30, (h[0], h[1]))
    check("forward_shapes_finite",
          g30.shape == (2, 9, 6) and c30.shape == (2, 6) and h30[0].shape == (2, 4, 256)
          and bool(torch.isfinite(g30).all()) and bool(torch.isfinite(c30).all())
          and g31.shape == (2, 9, 6) and c31.shape == (2, 6))
    # 30-D CNN bypass: changing the CNN window must not change output; 31-D must change it.
    with torch.no_grad():
        g30b, c30b, _ = m30(win + 100.0, f30, (h[0], h[1]))
        g31b, c31b, _ = m31(win + 100.0, f30, (h[0], h[1]))
    check("30d_bypasses_cnn_window",
          bool(torch.equal(g30, g30b)) and bool(torch.equal(c30, c30b)))
    check("31d_uses_cnn_window",
          not bool(torch.equal(g31, g31b)) or not bool(torch.equal(c31, c31b)))
    # eval determinism / train-mode dropout
    with torch.no_grad():
        ga, ca, _ = m31(win, f30, (h[0], h[1]))
        gb, cb, _ = m31(win, f30, (h[0], h[1]))
    check("eval_deterministic", bool(torch.equal(ga, gb)) and bool(torch.equal(ca, cb)))
    m31.train()
    torch.manual_seed(3)
    with torch.no_grad():
        gt1, ct1, _ = m31(win, f30, (h[0], h[1]))
    torch.manual_seed(4)
    with torch.no_grad():
        gt2, ct2, _ = m31(win, f30, (h[0], h[1]))
    m31.eval()
    check("dropout_active_in_train_only",
          not bool(torch.equal(gt1, gt2)) and bool(torch.equal(ga, gb)))
    # hidden is used and updated
    with torch.no_grad():
        gz, cz, hz = m31(win, f30, (torch.zeros_like(h[0]), torch.zeros_like(h[1])))
    check("hidden_affects_output_and_updates",
          not bool(torch.allclose(ga, gz)) and not bool(torch.allclose(h31[0], hz[0])))
    # batch independence (no batch statistics / state)
    with torch.no_grad():
        g_single, c_single, _ = m30(win[:1], f30[:1], (h[0][:1], h[1][:1]))
        g_batch, c_batch, _ = m30(win, f30, (h[0], h[1]))
    check("batch_independent",
          bool(torch.allclose(g_single, g_batch[:1], atol=1e-13))
          and bool(torch.allclose(c_single, c_batch[:1], atol=1e-13)))
    # no batch-dependent modules
    mods = [type(m).__name__ for m in m31.modules()]
    check("no_batchnorm_or_batchnorm_like",
          not any("BatchNorm" in x or "InstanceNorm" in x or "LayerNorm" in x for x in mods),
          f"modules={sorted(set(mods))}")
    # normalisation buffers stored and used
    n30 = ck30["normalization"]
    check("normalization_buffers_present",
          all(k in n30 for k in ("cnn_mean", "cnn_std", "features_mean", "features_std")))
    check("normalization_identical_30_31", ck30["normalization"] == ck31["normalization"])
    # state dict includes buffers and agrees (loader already checks); tamper check
    tampered = copy.deepcopy(ck31)
    tampered["normalization"]["features_mean"] = [x + 1.0 for x in tampered["normalization"]["features_mean"]]
    try:
        CK.build_policy_from_checkpoint(tampered)
        tamper_rejected = False
    except ValueError:
        tamper_rejected = True
    check("checkpoint_normalization_tamper_rejected", tamper_rejected)
    # checkpoint metadata
    check("checkpoint_metadata_epochs",
          ck30["training"]["epoch"] == 69 and ck31["training"]["epoch"] == 79
          and ck30["best_epoch"] == 69 and ck31["best_epoch"] == 79,
          f"30d epoch={ck30['training']['epoch']} best_epoch={ck30['best_epoch']}; "
          f"31d epoch={ck31['training']['epoch']} best_epoch={ck31['best_epoch']}")
    check("checkpoint_has_seeds_and_config",
          isinstance(ck30.get("seeds"), dict) and isinstance(ck30.get("run_config"), dict))
    # initial/best learning beyond K_init: heads moved
    init30 = CK.load_checkpoint(ROOT / "artifacts/checkpoints/ai/pilot_30d/initial.pt")
    init31 = CK.load_checkpoint(ROOT / "artifacts/checkpoints/ai/pilot_31d/initial.pt")
    for label, init, best, ck in (("30d", init30, ck30, m30), ("31d", init31, ck31, m31)):
        sd_i, sd_b = init["state_dict"], best["state_dict"]
        moved = sum(1 for k in sd_b if k in sd_i and not torch.equal(sd_b[k].double(), sd_i[k].double()))
        head_moved = any(
            not torch.equal(sd_b[k].double(), sd_i[k].double())
            for k in sd_b if "head" in k
        )
        # initial heads: zero weights; gain bias = K_init
        gw = float(sd_i["gain_head.weight"].abs().max())
        aw = float(sd_i["accel_head.weight"].abs().max())
        gyw = float(sd_i["gyro_head.weight"].abs().max())
        check(f"initial_head_weights_zero_{label}", gw == 0.0 and aw == 0.0 and gyw == 0.0)
        check(f"learning_moved_head_params_{label}", head_moved and moved > 10, f"moved tensors={moved}")
    # initial policies identical behaviour (both K_init, zero correction)
    with torch.no_grad():
        gi30, ci30, _ = CK.load_policy(ROOT / "artifacts/checkpoints/ai/pilot_30d/initial.pt")(win, f30, None)
        gi31, ci31, _ = CK.load_policy(ROOT / "artifacts/checkpoints/ai/pilot_31d/initial.pt")(win, f30, None)
    check("initial_policies_identical_gain_correction",
          bool(torch.equal(gi30, gi31)) and bool(torch.equal(ci30, ci31))
          and float(ci30.abs().max()) == 0.0)
    results["numbers"]["checkpoints"] = {
        "params_30d": p30, "params_31d": p31,
        "best_epoch_30d": ck30["best_epoch"], "best_epoch_31d": ck31["best_epoch"],
        "best_metric_30d": ck30["best_metric"], "best_metric_31d": ck31["best_metric"],
        "created_utc_30d": ck30["created_utc"], "created_utc_31d": ck31["created_utc"],
        "initial_gain_bias_max": float(init30["state_dict"]["gain_head.bias"].abs().max()),
        "best_gain_head_weight_max": float(ck30["state_dict"]["gain_head.weight"].abs().max()),
        "best_corr_head_weight_max": float(ck30["state_dict"]["accel_head.weight"].abs().max()),
    }


def probe_training_logs() -> None:
    for run in ("pilot_30d", "pilot_31d"):
        cfg = load_ai_config(ROOT / f"configs/ai_{run}.yaml")
        base = ROOT / f"artifacts/logs/ai/{run}"
        s = load(base / "summary.json")
        ck = CK.load_checkpoint(ROOT / f"artifacts/checkpoints/ai/{run}/best.pt")
        # config hash consistency (config_used.yaml vs computed from frozen config)
        cfg_used = yaml.safe_load((base / "config_used.yaml").read_text())
        h_used = config_hash(cfg_used)
        h_disk = config_hash(cfg)
        check(f"config_hash_stable_{run}", h_used == h_disk == s["config_hash"],
              f"{h_used[:12]} {h_disk[:12]} {s['config_hash'][:12]}")
        check(f"checkpoint_run_config_matches_{run}", ck["run_config"] == cfg,
              "checkpoint run_config == frozen config")
        # best epoch = argmin recorded validation loss
        vals = [json.loads(l) for l in (base / "validation.jsonl").read_text().splitlines() if l.strip()]
        best_rec = min(vals, key=lambda v: v["metric_value"])
        check(f"best_epoch_is_argmin_validation_{run}",
              best_rec["epoch"] == s["best_epoch"] and abs(best_rec["metric_value"] - s["best_metric"]) < 1e-12,
              f"argmin epoch={best_rec['epoch']} metric={best_rec['metric_value']:.6f}")
        ep = [json.loads(l) for l in (base / "epochs.jsonl").read_text().splitlines() if l.strip()]
        steps = [json.loads(l) for l in (base / "steps.jsonl").read_text().splitlines() if l.strip()]
        check(f"scale_claims_match_logs_{run}",
              len(ep) == 80 and len(steps) == 160
              and s["epochs_completed"] == 80 and s["global_steps"] == 160
              and s["batch_size"] == 50 and s["dataset_trajectories"] == 100
              and abs(s["dataset_simulated_hours"] - 100 * 60 / 3600) < 1e-12
              and s["paper_scale"] is False)
        check(f"epochs_outage_schedule_{run}",
              ep[0]["length_s"] == 20.0 and ep[-1]["length_s"] == 60.0
              and all(not e["outages_enabled"] for e in ep[:40])
              and all(e["outages_enabled"] for e in ep[40:]))
        check(f"finite_losses_grads_{run}",
              all(math.isfinite(e["loss_weighted_mean"]) for e in ep)
              and all(math.isfinite(x["loss_weighted"]) for x in steps)
              and max(e["grad_norm_max"] for e in ep) < 1e4,
              f"max grad={max(e['grad_norm_max'] for e in ep):.2f}")
        # seed policy
        seeds = expand_seed_manifest(cfg["data"])
        g_tr, t_tr = training_seed_pairs(cfg["data"])
        g_va, t_va = validation_seed_pairs(cfg["data"])
        check(f"seed_policy_{run}",
              max(g_tr + t_tr) < 9000 and min(g_va + t_va) >= 9000 and max(g_va + t_va) < 10000
              and not (set(g_tr + t_tr) & set(g_va + t_va))
              and seeds["training"]["num_samples"] == 100
              and 2000 not in (g_va + t_va))
        # checkpoint seeds should match
        ck_seeds = ck.get("seeds") or {}
        check(f"checkpoint_seeds_match_{run}",
              ck_seeds.get("training", {}).get("geometry_seeds") == g_tr
              and ck_seeds.get("validation", {}).get("trial_seeds") == t_va)
        # normalization stats recorded in checkpoint and computed on 100 training windows only
        n = load(base / "normalization.json")
        ck_n = ck["normalization"]
        check(f"normalization_counts_{run}",
              n["cnn_rows_counted"] == 50 * n["active_updates_counted"]
              and n["active_updates_counted"] == n["feature_rows_counted"]
              and n["rng_seed"] == 6161
              and ck_n["features_mean"] == n["features_mean"])
        results["numbers"][f"run_{run}"] = {
            "wall_s": s["wall_seconds_total"], "best_epoch": s["best_epoch"],
            "best_metric": s["best_metric"], "active_updates_norm": n["active_updates_counted"],
        }


def probe_d040_evidence() -> None:
    pc = load(ROOT / "artifacts/logs/ai/pilot_comparison.json")
    a = pc["runs"]["pilot_31d"]["validation_120s_per_seed"]["best"]["per_seed"]
    b = pc["runs"]["pilot_30d"]["validation_120s_per_seed"]["best"]["per_seed"]
    rng_seed = 20261220
    for metric, key in (("loss_total_unweighted", "120s_loss_total_unweighted"),
                        ("outage_pos2d_rms_m", "120s_outage_pos2d_rms_m"),
                        ("aided_pos2d_rms_m", "120s_aided_pos2d_rms_m")):
        aa = np.asarray(a[metric]); bb = np.asarray(b[metric])
        diff = aa - bb
        rng = np.random.default_rng(rng_seed)
        boot = np.asarray([diff[rng.integers(0, len(diff), size=len(diff))].mean() for _ in range(10000)])
        ci = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
        rep = pc["paired_best_31_vs_30"][key]
        ok = (abs(rep["mean_diff"] - float(diff.mean())) < 1e-12
              and all(abs(rep["bootstrap_ci95_mean_diff"][i] - ci[i]) < 1e-6 for i in range(2))
              and rep["n_31d_better"] == int((diff < 0).sum()))
        check(f"pilot_pair_reproduced_{metric}", ok,
              f"mean={diff.mean():.6g} CI=[{ci[0]:.6g},{ci[1]:.6g}] 31better={int((diff<0).sum())}/6")
    # 300 s paired diagnostics
    a300 = pc["runs"]["pilot_31d"]["burnin_120s_and_300s"]["best"]
    b300 = pc["runs"]["pilot_30d"]["burnin_120s_and_300s"]["best"]
    for key, metric in (("300s_best_aided_pos2d_rms_m", "per_run_pos2d_rms_m"),
                        ("300s_best_outage_pos2d_rms_m", "per_run_pos2d_rms_m")):
        aa = a300["validation_300s_fully_aided" if "aided" in key else "validation_300s_outage_120_180"]
        bb = b300["validation_300s_fully_aided" if "aided" in key else "validation_300s_outage_120_180"]
        if "aided" in key:
            av = np.asarray(aa[metric]); bv = np.asarray(bb[metric])
        else:
            av = np.asarray(aa["outage"][metric]); bv = np.asarray(bb["outage"][metric])
        diff = av - bv
        rep = pc["paired_best_31_vs_30"][key]
        check(f"pilot_300s_pair_reproduced_{key}",
              abs(rep["mean_diff"] - float(diff.mean())) < 1e-9
              and abs(float(diff.mean())) == abs(float(diff.mean())),
              f"mean diff 31-30 = {diff.mean():.6g}")
    # D040 decision records rationale; verify numbers in decisions/state match evidence
    d = pc.get("d040_decision", {})
    check("d040_decision_recorded", bool(d) and "30-D" in json.dumps(d))
    check("d040_delta_params_2593",
          pc["architecture_delta"]["delta_parameters"] == 2593
          and pc["architecture_delta"]["parameter_count_30d"] == 2152252)
    check("d040_paper_scale_false",
          pc["runs"]["pilot_30d"]["training"]["paper_scale"] is False
          and pc["runs"]["pilot_31d"]["training"]["paper_scale"] is False)
    # 30-D/31-D configs differ only in input_mode + run id/name (same protocol/seeds)
    c30 = load_ai_config(PRIMARY_CFG)
    c31 = load_ai_config(ABLATION_CFG)
    diffs = []
    def walk(a, b, path=""):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                walk(a.get(k), b.get(k), f"{path}.{k}")
        else:
            if a != b:
                diffs.append((path, a, b))
    walk(c30, c31)
    check("pilot_configs_identical_except_input_mode_runid",
          all(any(tag in p for tag in ("input_mode", "run_id", "name")) for p, _, _ in diffs),
          str([(p, x, y) for p, x, y in diffs]))
    results["numbers"]["pilot_config_diffs"] = [(p, x, y) for p, x, y in diffs]

    # 6-seed analog diagnostic numbers quoted in D040/D039 from burnin_validation.json
    # (frozen e = true - estimate convention, M-1 corrected)
    b30 = load(ROOT / "artifacts/logs/ai/pilot_30d/burnin_validation.json")["policies"]["best"]
    b31 = load(ROOT / "artifacts/logs/ai/pilot_31d/burnin_validation.json")["policies"]["best"]
    d30 = b30["validation_300s_fully_aided"]["drift"]
    d31 = b31["validation_300s_fully_aided"]["drift"]
    check("6seed_E_slope_reported_30d_frozen_convention",
          abs(d30["mean_slopes_m_s"][1] + 3.966e-4) < 1e-6
          and abs(d30["bootstrap_ci95_m_s"]["E"][0] + 7.70e-4) < 1e-6
          and abs(d30["bootstrap_ci95_m_s"]["E"][1] + 7.125e-5) < 2e-7,
          f"mean={d30['mean_slopes_m_s']} CI={d30['bootstrap_ci95_m_s']}")
    check("6seed_N_slope_30d_frozen_convention",
          abs(d30["mean_slopes_m_s"][0]) < 0.002 and d30["bootstrap_ci95_m_s"]["N"][0] <= 0 < d30["bootstrap_ci95_m_s"]["N"][1],
          f"N mean={d30['mean_slopes_m_s'][0]:.4e} CI={d30['bootstrap_ci95_m_s']['N']}")
    check("6seed_E_slope_reported_31d_frozen_convention",
          abs(d31["mean_slopes_m_s"][1] + 3.959e-4) < 1e-6
          and abs(d31["bootstrap_ci95_m_s"]["E"][0] + 7.696e-4) < 1e-6
          and abs(d31["bootstrap_ci95_m_s"]["E"][1] + 6.954e-5) < 2e-7,
          f"mean={d31['mean_slopes_m_s']} CI={d31['bootstrap_ci95_m_s']}")
    results["numbers"]["6seed_analog_30d"] = d30
    results["numbers"]["6seed_analog_31d"] = d31


def probe_m1_closure() -> None:
    """M-1 re-audit: sign convention across AI scripts, outputs, errata, docs."""
    import subprocess
    ai = ROOT / "artifacts/logs/ai"
    errata = ai / "errata_M1_estimate_minus_truth"
    # 1) scripts compute truth - estimate; no estimate - truth signed error remains
    wrong_patterns = [
        r"p_err\s*=\s*res\.p_ned\s*-",
        r"err\s*=\s*\(res\.p_ned\[0\]\s*-\s*truth\)",
    ]
    scripts = [ai / "compare_pilots.py", ai / "float32_vs_float64_check.py",
               ai / "pilot_30d/analyze_pilot.py", ai / "pilot_31d/analyze_pilot.py",
               ai / "pilot_30d/checkpoint_learning_diagnostics.py",
               ai / "pilot_31d/checkpoint_learning_diagnostics.py"]
    wrong = []
    for p in scripts:
        txt = p.read_text(encoding="utf-8")
        for pat in wrong_patterns:
            if re.search(pat, txt):
                wrong.append(f"{p.relative_to(ROOT)}:{pat}")
    check("M1_no_estimate_minus_truth_in_ai_scripts", len(wrong) == 0, str(wrong))
    corrected_sites = []
    for p in (ai / "pilot_30d/analyze_pilot.py", ai / "pilot_31d/analyze_pilot.py",
              ai / "compare_pilots.py", ai / "float32_vs_float64_check.py"):
        txt = p.read_text(encoding="utf-8")
        if re.search(r"truth_p\"\]\s*-\s*res\.p_ned|truth\s*-\s*res\.p_ned", txt):
            corrected_sites.append(str(p.relative_to(ROOT)))
    check("M1_corrected_truth_minus_estimate_sites",
          len(corrected_sites) == 4, str(corrected_sites))
    # 2) corrected signed evidence values
    b30 = load(ai / "pilot_30d/burnin_validation.json")
    b31 = load(ai / "pilot_31d/burnin_validation.json")
    f32 = load(ai / "float32_vs_float64_check.json")
    d30 = b30["policies"]["best"]["validation_300s_fully_aided"]["drift"]
    d31 = b31["policies"]["best"]["validation_300s_fully_aided"]["drift"]
    check("M1_burnin_30d_corrected",
          abs(d30["mean_slopes_m_s"][1] + 3.965796e-4) < 1e-9
          and abs(d30["mean_slopes_m_s"][0] - 8.717337e-5) < 1e-9
          and b30.get("sign_convention", "").startswith("e = true - estimate")
          and "errata_M1_archive" in b30)
    check("M1_burnin_31d_corrected",
          abs(d31["mean_slopes_m_s"][1] + 3.958536e-4) < 1e-9
          and abs(d31["mean_slopes_m_s"][0] - 8.812222e-5) < 1e-9
          and b31.get("sign_convention", "").startswith("e = true - estimate"))
    check("M1_float32_corrected_vectors",
          f32["sign_convention"].startswith("e = true - estimate")
          and abs(f32["results"]["zero_policy"]["float64"]["final_position_error_ned_m"][0] + 2.2549216) < 1e-5
          and abs(f32["results"]["zero_policy"]["float32"]["final_position_error_ned_m"][0] + 29.719009) < 1e-4
          and abs(f32["results"]["zero_policy"]["float64"]["mean_squared_position_error_m2"] - 1.325723) < 1e-5
          and abs(f32["results"]["zero_policy"]["float32"]["mean_squared_position_error_m2"] - 51.614174) < 1e-4)
    # 3) errata archive: originals + corrected match manifest; manifest hash recorded
    m = load(errata / "manifest.json")
    bad = []
    for e in m["files"]:
        cur = ROOT / e["path"]; orig = ROOT / e["original_archive"]
        if sha(cur) != e["corrected_sha256"] or sha(orig) != e["original_sha256"]:
            bad.append(e["path"])
    check("M1_errata_manifest_hashes_match", len(m["files"]) >= 15 and not bad, f"n={len(m['files'])} bad={bad}")
    check("M1_errata_manifest_sha_recorded",
          sha(errata / "manifest.json") == "985d73e7de19ac1f925c7f199216ff30108f48a5558b7773761fb7c37b293afa")
    # 4) final_artifact_hashes match current files
    fh = ai / "final_artifact_hashes.txt"
    mism = []
    for line in fh.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("#"):
            p = ROOT / parts[1]
            if not p.exists() or sha(p) != parts[0]:
                mism.append(parts[1])
    check("M1_final_artifact_hashes_match", not mism, f"mismatches={mism[:5]}")
    check("M1_final_artifact_hashes_lists_errata_manifest",
          sha(errata / "manifest.json") in fh.read_text(encoding="utf-8"))
    # 5) old positive signed values only in labelled history/errata contexts (outside errata dir)
    old_pos = re.compile(r"(?<![−\-])0\.0003965796457227487|\+3\.9[67]e-4|\+3\.96e-4|\+3\.97e-4")
    hist_hits = []
    for p in ai.rglob("*"):
        if not p.is_file() or errata in p.parents or p.suffix not in (".md", ".json", ".txt", ".py"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for mm in old_pos.finditer(txt):
            ctx = txt[max(0, mm.start() - 220): mm.end() + 220].replace("\n", " ")
            low = ctx.lower()
            labelled = any(k in low for k in ("historical", "history", "errata", "estimate − truth",
                                              "estimate - truth", "estimate−truth", "pre-fix",
                                              "original"))
            hist_hits.append((str(p.relative_to(ROOT)), labelled, ctx[:200]))
    unlabelled = [h for h in hist_hits if not h[1]]
    results["numbers"]["M1_old_positive_hits"] = len(hist_hits)
    results["numbers"]["M1_unlabelled_old_positive_hits"] = unlabelled
    check("M1_old_positive_values_only_labelled_history", len(unlabelled) == 0,
          f"total={len(hist_hits)} unlabelled={len(unlabelled)}")
    # 6) losses.py unchanged and sign-invariant (no signed claim in AI outputs)
    check("M1_losses_unchanged_sign_invariant",
          sha(ROOT / "src/dlkf/nn/losses.py") == "1578894f31c570ec31e5c9664bd897afb35613baac6b568770fdbee16ef3bc2d"
          and "p_hat - p_ref" in (ROOT / "src/dlkf/nn/losses.py").read_text(encoding="utf-8"))
    # 7) config comment-only edits: YAML equals run config; both hashes documented
    for f, run_cfg, recorded in (
        ("configs/ai_pilot_30d.yaml", "artifacts/logs/ai/pilot_30d/config_used.yaml", "c220cb95"),
        ("configs/ai_pilot_31d.yaml", "artifacts/logs/ai/pilot_31d/config_used.yaml", "7e6d3717"),
    ):
        cur = yaml.safe_load((ROOT / f).read_text())
        run = yaml.safe_load((ROOT / run_cfg).read_text())
        check(f"M1_m2_yaml_equal_{pathlib.Path(f).stem}", cur == run and recorded in (ROOT / "docs/ai_api.md").read_text())
    # 8) m-2 comments + m-1 stale D038 wording clean
    bad_text = []
    for p in [ROOT / "docs/ai_api.md", ai / "gate_a_report.md", ai / "pilot_comparison.md",
              ROOT / "docs/briefs/ai-engineer.md"] + list((ROOT / "configs").glob("ai_*.yaml")):
        txt = p.read_text(encoding="utf-8")
        for pat in (r"31-D primary", r"primary = 31-D", r"D006 extension", r"D038.*pending",
                    r"pending.*D038", r"regrid pending", r"D038 consistency regrid pending"):
            if re.search(pat, txt):
                bad_text.append(f"{p.relative_to(ROOT)}:{pat}")
    check("M1_m2_AI_docs_configs_clean", len(bad_text) == 0, str(bad_text))
    # 9) m-8 audit: no signed slope/error in checkpoint_learning_diagnostics outputs
    diag = load(ai / "pilot_30d/checkpoint_learning_diagnostics.json")
    diag_txt = json.dumps(diag).lower()
    check("M1_m8_diagnostics_no_signed_truth_error",
          "slope" not in diag_txt and "position_error" not in diag_txt
          and "truth_p" not in diag_txt)


def probe_seed_leakage() -> None:
    """Structured scan of AI artifacts/configs for verification-seed usage."""
    forbidden = set(range(10000, 10005)) | set(range(20000, 20050))
    scan_roots = [ROOT / "artifacts/logs/ai", ROOT / "artifacts/checkpoints/ai"]
    structured_uses = []   # forbidden seed used in a non-forbidden seed field
    json_hits = []

    def walk_json(obj, path, file):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "forbidden_verification_seeds":
                    continue  # explicit exclusion metadata, not a use
                walk_json(v, f"{path}.{k}", file)
        elif isinstance(obj, list):
            # If the path is seed-related, check values; also recurse for dict entries.
            seedish = any(tag in path.lower() for tag in ("seed", "pair"))
            for i, v in enumerate(obj):
                if isinstance(v, int) and not isinstance(v, bool) and v in forbidden:
                    rec = f"{file}:{path}[{i}]={v}"
                    (structured_uses if seedish else json_hits).append(rec)
                walk_json(v, f"{path}[{i}]", file)
        elif isinstance(obj, int) and not isinstance(obj, bool) and obj in forbidden:
            rec = f"{file}:{path}={obj}"
            (structured_uses if any(tag in path.lower() for tag in ("seed", "pair")) else json_hits).append(rec)

    for root in scan_roots:
        for p in root.rglob("*.json"):
            try:
                walk_json(json.loads(p.read_text(encoding="utf-8")), "$", str(p.relative_to(ROOT)))
            except Exception:
                pass
    # checkpoints: structured seeds only
    for p in (ROOT / "artifacts/checkpoints/ai").rglob("*.pt"):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        seeds = ck.get("seeds") or {}
        for section in ("training", "validation"):
            for key in ("geometry_seeds", "trial_seeds"):
                vals = set(seeds.get(section, {}).get(key, []) or [])
                bad = vals & forbidden
                if bad:
                    structured_uses.append(f"{p.relative_to(ROOT)}:{section}.{key}={sorted(bad)}")
    # seed-like text logs: only count tokens near explicit seed/trial/geometry words and not
    # within an explicit forbidden-verification-seeds declaration.
    text_hits = []
    for p in scan_roots[0].rglob("*"):
        if not p.is_file() or p.suffix in (".json", ".png", ".pyc", ".pt"):
            continue
        if "errata_M1_estimate_minus_truth" in p.parts:
            continue  # preserved historical originals (audited by M-1 errata)
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for m in re.finditer(r"(?<![0-9])(1000[0-4]|200[0-4][0-9])(?![0-9])", text):
            tok = int(m.group(1))
            if tok not in forbidden:
                continue
            ctx = text[max(0, m.start() - 160): m.end() + 160].replace("\n", " ")
            if any(tag in ctx.lower() for tag in ("forbidden", "never used", "not used", "untouched",
                                                  "verification uses", "verification seeds use")):
                continue
            if any(w in ctx.lower() for w in ("seed", "trial", "geometry")):
                text_hits.append(f"{p.relative_to(ROOT)}: {tok} :: {ctx[:200]}")
    # config YAML seed ranges
    cfg_uses = []
    for p in (ROOT / "configs").glob("ai_*.yaml"):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
        d = cfg.get("data", {})
        tr = d.get("training", {})
        n = int(tr.get("num_samples", 0))
        for key in ("geometry_seed_start", "trial_seed_start"):
            start = int(tr.get(key, -1))
            for s in range(start, start + n):
                if s in forbidden:
                    cfg_uses.append(f"{p.name}:{key} range includes {s}")
        for key in ("geometry_seeds", "trial_seeds"):
            for s in d.get("validation", {}).get(key, []):
                if int(s) in forbidden:
                    cfg_uses.append(f"{p.name}:validation.{key} includes {s}")
    results["numbers"]["verification_seed_structured_uses"] = structured_uses
    results["numbers"]["verification_seed_json_non_seed_hits"] = json_hits[:20]
    results["numbers"]["verification_seed_text_hits"] = text_hits
    results["numbers"]["verification_seed_config_uses"] = cfg_uses
    check("no_verification_seeds_in_ai_training_validation_or_ckpts",
          len(structured_uses) == 0 and len(text_hits) == 0 and len(cfg_uses) == 0,
          f"structured={len(structured_uses)} text={len(text_hits)} config={len(cfg_uses)}")
    # Docs quick-start examples must not use verification seeds (illustrative or otherwise).
    doc_seed_examples = []
    for p in (ROOT / "docs/ai_api.md", ROOT / "artifacts/logs/ai/gate_a_report.md"):
        for ln, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"seed\s*=\s*(?:1000[0-4]|200[0-4][0-9])\b", line) or \
               re.search(r"geometry_seed\s*=\s*1000[0-4]\b", line):
                doc_seed_examples.append(f"{p.relative_to(ROOT)}:{ln}: {line.strip()[:140]}")
    results["numbers"]["doc_verification_seed_examples"] = doc_seed_examples
    check("M1_m12_docs_examples_use_dev_seeds", len(doc_seed_examples) == 0, str(doc_seed_examples))
    # structured audit of seeds.json / data_manifest.json
    for run in ("pilot_30d", "pilot_31d"):
        base = ROOT / f"artifacts/logs/ai/{run}"
        seeds = load(base / "seeds.json")
        used = set(seeds["training"]["geometry_seeds"] + seeds["training"]["trial_seeds"]
                   + seeds["validation"]["geometry_seeds"] + seeds["validation"]["trial_seeds"])
        check(f"structured_seed_lists_clean_{run}",
              len(used & forbidden) == 0 and max(used) < 10000,
              f"n_used={len(used)} max={max(used)}")
        dm = load(base / "data_manifest.json")
        used2 = set(dm["training"]["geometry_seeds"] + dm["training"]["trial_seeds"]
                    + dm["validation"]["geometry_seeds"] + dm["validation"]["trial_seeds"])
        check(f"data_manifest_clean_{run}", len(used2 & forbidden) == 0)
    # verification artifact inventory: no final 50-trial outputs yet
    mc = ROOT / "artifacts/verification/mc"
    check("no_final_50pair_artifact_yet", not mc.exists(),
          f"exists={mc.exists()}")
    # no 31-D 50-pair runs exist
    found_31 = [str(p.relative_to(ROOT)) for p in (ROOT / "artifacts/verification").rglob("*")
                if p.is_file() and "31d" in p.name.lower() and "mc" in p.name.lower()]
    results["numbers"]["31d_mc_artifacts"] = found_31


def probe_model_ood_and_overflow() -> None:
    """Run both models on a dev-seed 30 s window via the runner; inspect normalized inputs and outputs."""
    from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, run_learned, simulate
    from dlkf.nn.config import load_filter_config, load_sim_config_file
    from dlkf.nn.data import build_trajectory_pool, gather_batch
    from dlkf.nn.evaluate import run_batch

    Dt = torch.float64
    for run, ckpt, cfg_path in (("pilot_30d", PRIMARY, PRIMARY_CFG), ("pilot_31d", ABLATION, ABLATION_CFG)):
        cfg = load_ai_config(cfg_path)
        fc = load_filter_config(cfg)
        sc = load_sim_config_file(cfg)
        # dev/validation seeds only, 30 s, no outage -> in-distribution-ish short window
        pool = build_trajectory_pool(sc, fc, role="validation", geometry_seeds=[9601],
                                     trial_seeds=[9701], length_s=30.0, start_mode="zero")
        batch = gather_batch(pool, [0], length_s=30.0)
        model = CK.load_policy(ckpt)
        rec = {"cnn": [], "f": []}
        class Spy:
            training = False
            def eval(self): return self
            def __call__(self, cnn, f30, hidden):
                rec["cnn"].append(cnn.detach().clone())
                rec["f"].append(f30.detach().clone())
                return model(cnn, f30, hidden)
        with torch.no_grad():
            res = run_batch(Spy(), batch, fc, outage_intervals=[], stride_s=1.0)
        cnn = torch.cat(rec["cnn"], 0)
        f = torch.cat(rec["f"], 0)
        n = model.normalization_dict()
        cmean = torch.tensor(n["cnn_mean"], dtype=Dt); cstd = torch.tensor(n["cnn_std"], dtype=Dt)
        fmean = torch.tensor(n["features_mean"], dtype=Dt); fstd = torch.tensor(n["features_std"], dtype=Dt)
        zc = (cnn - cmean) / cstd
        zf = (f - fmean) / fstd
        # gain/correction distributions on active events
        gains = res.updates["gain_used"]
        corr = res.updates["correction"]
        act = res.updates["active"][0]
        g = gains[0][act]
        c = corr[0][act]
        results["numbers"][f"ood_{run}"] = {
            "window_s": 30.0, "calls": len(rec["cnn"]),
            "cnn_max_abs_z": float(zc.abs().max()), "feat_max_abs_z": float(zf.abs().max()),
            "feat_p999_abs_z": float(zf.abs().quantile(0.999)),
            "cnn_p999_abs_z": float(zc.abs().quantile(0.999)),
            "gain_abs_max": float(g.abs().max()), "gain_abs_p50": float(g.abs().median()),
            "corr_abs_max": float(c.abs().max()),
            "finite": bool(torch.isfinite(res.p_ned).all()),
        }
        check(f"policy_dev_rollout_finite_no_overflow_{run}",
              bool(torch.isfinite(res.p_ned).all()) and bool(torch.isfinite(g).all())
              and float(zc.abs().max()) < 1e4 and float(zf.abs().max()) < 1e4,
              f"max|z_cnn|={float(zc.abs().max()):.2f} max|z_feat|={float(zf.abs().max()):.2f} "
              f"max|gain|={float(g.abs().max()):.3f} max|corr|={float(c.abs().max()):.4f}")
        # restored eval mode after run
        check(f"model_eval_after_rollout_{run}", not model.training)


def probe_relabel() -> None:
    """D040 relabel grep checks on AI/nav/verification docs (current files)."""
    targets = [
        "docs/ai_api.md", "artifacts/logs/ai/gate_a_report.md",
        "artifacts/logs/ai/pilot_comparison.md", "docs/nav_api.md",
        "docs/nav_assumptions.md", "docs/reports/gate_a_certification.md",
        "verification/reports/data_preparation_status.md", "verification/reports/final_run_plan.md",
        "verification/reports/v06_gate_and_d039_guard.md", "README.md", "AGENTS.md",
    ]
    stale_patterns = [
        r"31-D remains the approved primary", r"primary = 31", r"31-D primary pilot",
        r"31-D primary candidate", r"31-D input is the approved D006 extension",
        r"primary 31-D", r"pilot 31-D \(primary\)", r"the primary 31-D",
    ]
    hits = []
    for t in targets:
        p = ROOT / t
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        for pat in stale_patterns:
            for m in re.finditer(pat, text):
                line = text[:m.start()].count("\n") + 1
                ctx = text[max(0, m.start() - 100): m.end() + 100].replace("\n", " ")
                hits.append({"file": t, "line": line, "pattern": pat, "context": ctx[:220]})
    # config comments are not docs; check separately
    cfg_hits = []
    for t in ("configs/ai_pilot_30d.yaml", "configs/ai_train_30d.yaml", "configs/ai_pilot_31d.yaml",
              "configs/ai_train_31d.yaml", "docs/briefs/ai-engineer.md"):
        p = ROOT / t
        text = p.read_text(encoding="utf-8")
        for pat in (r"primary 31-D", r"31-D primary", r"primary = 31-D", r"31-D primary pilot",
                    r"31-D primary candidate", r"D006"):
            for m in re.finditer(pat, text):
                line = text[:m.start()].count("\n") + 1
                ctx = text[max(0, m.start() - 100): m.end() + 100].replace("\n", " ")
                cfg_hits.append({"file": t, "line": line, "pattern": pat, "context": ctx[:200]})
    results["numbers"]["relabel_stale_hits_docs"] = hits
    results["numbers"]["relabel_stale_hits_configs_brief"] = cfg_hits
    check("D040_relabel_docs_clean", len(hits) == 0, f"hits={len(hits)}")
    # D040 statements present
    text_all = "\n".join((ROOT / t).read_text(encoding="utf-8") for t in targets if (ROOT / t).exists())
    check("D040_30d_primary_31d_ablation_stated",
          "30-D" in text_all and "31-D" in text_all and "ablation" in text_all and "D040" in text_all)


def probe_claims() -> None:
    # Key traceable numbers in docs vs artifacts
    ga = (ROOT / "artifacts/logs/ai/gate_a_report.md").read_text(encoding="utf-8")
    api = (ROOT / "docs/ai_api.md").read_text(encoding="utf-8")
    cert = (ROOT / "docs/reports/gate_a_certification.md").read_text(encoding="utf-8")
    fin = (ROOT / "docs/final_report.md").read_text(encoding="utf-8")
    all_txt = ga + api + cert + fin
    required = ["2,152,252", "2,154,845", "611d1e98", "1042e59d", "0.828773", "0.828322",
                "1.667", "80 epochs", "160"]
    missing = [x for x in required if x not in all_txt]
    check("key_ai_numbers_traceable_in_docs", len(missing) == 0, f"missing={missing}")
    # claims of paper scale must be absent / flagged false
    check("paper_scale_not_claimed",
          "paper_scale=false" in all_txt or "not paper scale" in all_txt.lower() or "pilot-scale" in all_txt)
    # pilot loop comparison numbers in gate A cert / ai docs match evidence
    b30 = load(ROOT / "artifacts/logs/ai/pilot_30d/best_validation_120s.json")
    b31 = load(ROOT / "artifacts/logs/ai/pilot_31d/best_validation_120s.json")
    check("aided_outage_120s_numbers_match",
          abs(b30["metrics"]["aided"]["pos2d_rms_m"] - 0.67627) < 1e-5
          and abs(b31["metrics"]["aided"]["pos2d_rms_m"] - 0.67301) < 1e-5
          and abs(b30["metrics"]["outage"]["pos2d_rms_m"] - 9.43244) < 1e-5
          and abs(b31["metrics"]["outage"]["pos2d_rms_m"] - 9.11361) < 1e-5,
          f"30d aided={b30['metrics']['aided']['pos2d_rms_m']:.5f} outage={b30['metrics']['outage']['pos2d_rms_m']:.5f}; "
          f"31d aided={b31['metrics']['aided']['pos2d_rms_m']:.5f} outage={b31['metrics']['outage']['pos2d_rms_m']:.5f}")
    # K_init loss claim
    ini = load(ROOT / "artifacts/logs/ai/pilot_30d/initial_validation_120s.json")
    check("kinit_loss_2p3709", abs(ini["loss_total_unweighted"] - 2.370884502218155) < 1e-9,
          f"{ini['loss_total_unweighted']}")
    # "6-seed analog K_init outage 29.27 -> 9.43" in final report
    k_out = ini["metrics"]["outage"]["pos2d_rms_m"]
    check("final_report_kinit_outage_claim",
          29.0 < k_out < 29.5 and "29.27" in fin,
          f"k_init post-burnin outage 2D={k_out:.3f} m")


if __name__ == "__main__":
    probe_checkpoints()
    probe_training_logs()
    probe_d040_evidence()
    probe_seed_leakage()
    probe_model_ood_and_overflow()
    probe_relabel()
    probe_claims()
    probe_m1_closure()
    out = ROOT / "artifacts/critic/probe_ai_d040_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
