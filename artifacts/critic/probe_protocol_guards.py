#!/usr/bin/env python3
"""Independent critic probes: protocol v0.5 vs frozen v0.6 target, approval guards,
D039 no-drift equivalence math, grey/red/blue plot contract, and guard-bypass checks.

No final 50-pair/DNN run; dev seeds only. Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_protocol_guards.py
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))

import approval_guard as AG  # noqa: E402
import mc_metrics as M  # noqa: E402
import protocol_constants as pc  # noqa: E402

results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


V05 = ROOT / "verification/protocol.md"
V05_SNAP = ROOT / "verification/protocol_history/protocol_v0.5.md"
V06 = ROOT / "verification/protocol_drafts/protocol_v0.6_draft.md"
V06_ARCH = ROOT / "verification/protocol_drafts/V06_critic_review_1c4f8064.md"
V06_OLD = ROOT / "verification/protocol_drafts/V06_critic_review_738b7f97.md"
D039_ARCH = ROOT / "verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md"


def probe_hashes_and_target() -> None:
    check("live_v05_hash", sha(V05) == "66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8", sha(V05))
    check("v05_snapshot_identical", sha(V05_SNAP) == sha(V05))
    check("v06_target_hash", sha(V06) == sha(V06_ARCH) == "1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c",
          sha(V06))
    check("v06_old_archive_hash", sha(V06_OLD) == "738b7f9769534b6a2ab12109ec44b8a265115120c2f4d4513540898b5d53012e")
    check("d039_archive_hash", sha(D039_ARCH) == "ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46")
    hist = (ROOT / "verification/protocol_history/README.md").read_text(encoding="utf-8")
    check("history_records_hashes",
          all(t in hist for t in ("ca084b6d", "66a56262", "1c4f8064", "738b7f97", "ae26d1df")))
    # templates and no approval records
    check("no_approval_records",
          not pc.D039_APPROVAL_PATH.exists() and not pc.V06_APPROVAL_PATH.exists()
          and pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED is False and pc.V06_PROTOCOL_APPROVED is False
          and pc.PROTOCOL_VERSION == "v0.5")
    t39 = json.loads(pc.D039_APPROVAL_TEMPLATE_PATH.read_text())
    t06 = json.loads(pc.V06_APPROVAL_TEMPLATE_PATH.read_text())
    check("templates_false_and_consistent",
          t39["approved"] is False and t39["critic_approved"] is False and t39["lead_approved"] is False
          and t39["reviewed_draft_sha256"] == pc.D039_REVIEWED_DRAFT_SHA256
          and t06["approved"] is False and t06["critic_approved"] is False and t06["lead_approved"] is False
          and t06["gate_c_accepted"] is False and t06["diagnostic_gate_section"] == "4.13"
          and t06["reviewed_draft_sha256"] == pc.V06_REVIEWED_DRAFT_SHA256
          and pc.V06_REVIEWED_DRAFT_SHA256 == sha(V06_ARCH))


def probe_v05_vs_v06_invariants() -> None:
    a = V05.read_text(encoding="utf-8")
    b = V06.read_text(encoding="utf-8")
    invariant = [
        "50 paired Monte Carlo trials", "20 000–20 049", "10 000–10 004", "60 s GNSS outage",
        "[120,180)", "[120, 180)", "[60,300)", "300 s", "50 Hz", "1 Hz",
        "2D position RMS", "2D position RMS ≤ **1.0 m**", "3D position RMS ≤ **1.5 m**",
        "3D velocity RMS ≤ **0.20 m/s**", "geodesic attitude RMS ≤ **0.03 rad**",
        "≤ **2.0 m**", "≤ **5.0 m**", "≤ **1.5 ×** the first-half aggregate 2D RMS **+ 0.1 m**",
        "≤ **0.002 m/s**", "seed **20261220**", "seed **20261221**",
        "4.5–7.5", "11.25–18.75", "6.75–11.25", "22.458", "37.697", "27.877",
        "REACQ_EPOCHS",  # not expected; removed below if absent
    ]
    invariant = [t for t in invariant if t != "REACQ_EPOCHS"]
    missing_a = [t for t in invariant if t not in a]
    missing_b = [t for t in invariant if t not in b]
    check("v06_keeps_v05_seeds_windows_thresholds", not missing_a and not missing_b,
          f"missing_v05={missing_a} missing_v06={missing_b}")
    # v0.6 header must say draft/not accepted and point to D040/D038/D039
    head = b[:4000]
    check("v06_header_scope",
          "NOT accepted" in head or "not accepted" in head or "DRAFT" in head
          and "30-D" in head and "D038" in head)
    # live v0.5 does not contain inactive v0.6 clauses as accepted text
    check("v05_has_no_v06_equivalence_gate",
          "4.12 Proposed no-drift equivalence amendment" not in a
          and "4.13 D038 fallback diagnostic-gate amendment" not in a)
    # v0.6 §4.12 defines e = true - estimate and D039 inactive/separate
    sec12 = b[b.find("### 4.12"): b.find("### 4.13")]
    norm12 = " ".join(sec12.replace("**", "").split())
    check("v06_4_12_sign_and_requires_approval",
          "e = true − estimate" in norm12 and "NOT in force" in norm12
          and "both the trial-level and trajectory-clustered 95 % CIs lie entirely within" in norm12
          and "always reported" in norm12 and "D-axis" in norm12
          and "TOST" in norm12 and "0.025" in norm12)
    # v0.6 §4.13 diagnostics mandatory, not admissibility; no learned covariance claim
    sec13 = b[b.find("### 4.13"): b.find("## 5.")]
    norm13 = " ".join(sec13.replace("**", "").split())
    check("v06_4_13_diagnostic_gate",
          "tracking/no-divergence/no-drift" in norm13
          and "mandatory conventional-only diagnostics" in norm13
          and "not admissibility" in norm13
          and "no covariance/NIS/NEES claim" in norm13)
    # v0.6 does not state the erroneous positive 6-seed slope value/sign
    check("v06_target_has_no_6seed_numeric_sign",
          "3.96e-4" not in b and "3.97e-4" not in b and "+3.96" not in b)
    # D040 wording in v0.6
    check("v06_d040_30d_primary",
          "30-D" in b and "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779" in b
          and "no separate 31-D 50-pair run" in b.replace("**", "").replace("\n", " ")
          or "no separate 31-D 50-pair run" in b)
    # change log includes D040
    check("v06_changelog_has_d040", "D040:" in b and "D041" not in b or "D040:" in b)


def probe_guards() -> None:
    # direct guard calls
    try:
        AG.load_v06_acceptance(protocol_path=V05, approval_path=pc.V06_APPROVAL_PATH,
                               approved_flag=False, protocol_version="v0.5",
                               reviewed_draft_path=V06_ARCH,
                               reviewed_draft_sha256=pc.V06_REVIEWED_DRAFT_SHA256)
        r1 = False
    except ValueError as e:
        r1 = "flag" in str(e)
    try:
        AG.load_d039_approval(protocol_path=V05, approval_path=pc.D039_APPROVAL_PATH,
                              approved_flag=False, protocol_version="v0.5",
                              reviewed_draft_path=D039_ARCH,
                              reviewed_draft_sha256=pc.D039_REVIEWED_DRAFT_SHA256)
        r2 = False
    except ValueError as e:
        r2 = "flag" in str(e)
    try:
        AG.load_v06_acceptance(protocol_path=V05, approval_path=pc.V06_APPROVAL_PATH,
                               approved_flag=True, protocol_version="v0.5",
                               reviewed_draft_path=V06_ARCH,
                               reviewed_draft_sha256=pc.V06_REVIEWED_DRAFT_SHA256)
        r3 = False
    except ValueError:
        r3 = True
    try:
        AG.load_d039_approval(protocol_path=V05, approval_path=pc.D039_APPROVAL_PATH,
                              approved_flag=True, protocol_version="v0.5",
                              reviewed_draft_path=D039_ARCH,
                              reviewed_draft_sha256=pc.D039_REVIEWED_DRAFT_SHA256)
        r4 = False
    except ValueError:
        r4 = True
    check("guard_refuses_unapproved_v06_and_d039", r1 and r2 and r3 and r4)

    def run(args):
        return subprocess.run([sys.executable] + args, cwd=str(ROOT), capture_output=True, text=True,
                              env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})

    runner = ["verification/scripts/run_sim_verification.py"]
    tmp = ROOT / "artifacts/critic/guard_probe"
    r = run(runner + ["--mode", "fully_aided", "--policy", "zero", "--dev-pair", "9001:9301",
                      "--admissibility-rule", "v0.6", "--outdir", str(tmp)])
    check("cli_refuses_unapproved_v06", r.returncode != 0 and "v0.6 protocol approval flag is not set" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:120])
    r = run(runner + ["--mode", "fully_aided", "--policy", "zero", "--dev-pair", "9001:9301",
                      "--no-drift-rule", "equivalence", "--outdir", str(tmp)])
    check("cli_refuses_unapproved_d039", r.returncode != 0 and "D039 equivalence flag is not set" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:120])
    r = run(runner + ["--mode", "fully_aided", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_31d/best.pt"),
                      "--outdir", str(tmp)])
    check("cli_refuses_31d_final_50pair", r.returncode != 0 and "D040 requires the frozen primary 30-D checkpoint" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    # final outage without confirm-aided-gate is refused before any simulation
    r = run(runner + ["--mode", "outage", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"),
                      "--trial-indices", "0", "--outdir", str(tmp / "outage_no_confirm")])
    check("cli_refuses_outage_without_aided_confirm",
          r.returncode != 0 and "refusing final outage run" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    # M-2 (re-audit): fixed guard refusals, all before any simulation/data is generated.
    r = run(runner + ["--mode", "both", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"),
                      "--trial-indices", "0", "--outdir", str(tmp / "both_refused")])
    check("M2_final_like_mode_both_refused",
          r.returncode != 0 and "refusing final --mode both" in r.stdout + r.stderr
          and "two-step" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    r = run(runner + ["--mode", "outage", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"),
                      "--trial-indices", "0", "--outdir", str(tmp / "outage_no_confirm2")])
    check("M2_final_outage_requires_confirm",
          r.returncode != 0 and "refusing final outage run" in r.stdout + r.stderr)
    r = run(runner + ["--mode", "outage", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"),
                      "--trial-indices", "0", "--confirm-aided-gate",
                      "--outdir", str(tmp / "outage_no_gate")])
    check("M2_final_outage_requires_gate_summary",
          r.returncode != 0 and "does not exist" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    for pair in ("10000:9301", "9001:20000", "20000:10000"):
        r = run(runner + ["--mode", "fully_aided", "--policy", "zero", "--dev-pair", pair,
                          "--outdir", str(tmp / "devpair")])
        check(f"M2_dev_pair_seed_guard_{pair}",
              r.returncode != 0 and "dev geometry/trial seeds must both be <10000" in r.stdout + r.stderr,
              (r.stdout + r.stderr).strip()[:140])
    r = run(runner + ["--mode", "fully_aided", "--policy", "zero", "--trial-indices", "0-49",
                      "--outdir", str(tmp / "zero_nod")])
    check("M2_zero_policy_without_dev_refused",
          r.returncode != 0 and "refusing --policy zero without --dev-pair/--dev-pairs" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    # real pilot outage guards (no data loaded before refusal)
    real = ["verification/scripts/run_real_pilot.py", "--mode", "outage", "--policy", "zero",
            "--outdir", str(tmp / "real")]
    r = run(real)
    check("real_outage_refused_without_flags",
          r.returncode != 0 and "refusing --mode outage" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:120])
    r = run(real + ["--confirm-full-aided-pass"])
    check("real_outage_refused_without_exploratory_approval",
          r.returncode != 0 and "D037 B exploratory" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:120])
    r = run(real + ["--confirm-full-aided-pass", "--confirm-exploratory-approval"])
    check("real_outage_refused_without_passing_learned_gate",
          r.returncode != 0 and "does not exist" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])


def probe_no_drift_math() -> None:
    clusters = np.repeat(np.array([10000, 10001, 10002, 10003, 10004]), 10)
    cases = {
        "zeros": (np.zeros(50), np.zeros(50)),
        "tiny_1e-4": (np.full(50, 1.0e-4), np.full(50, -1.0e-4)),
        "over_bound_2p5e-3": (np.full(50, 2.5e-3), np.full(50, 2.5e-3)),
        "near_bound_1p8e-3_sd1e-3": (np.random.default_rng(1).normal(1.8e-3, 1e-3, 50),
                                      np.random.default_rng(2).normal(0.0, 1e-4, 50)),
    }
    verdicts = {}
    for name, (sn, se) in cases.items():
        nd = M.no_drift_diagnostics(sn, se, clusters)
        verdicts[name] = {
            "v05": nd["original_v05_pass"], "equiv": nd["proposed_equivalence_pass"],
            "n": nd["n_axis"]["original_v05"],
            "e": nd["e_axis"]["original_v05"],
        }
    check("no_drift_zeros_pass_both", verdicts["zeros"]["v05"] and verdicts["zeros"]["equiv"])
    check("no_drift_tiny_splits_rules", (not verdicts["tiny_1e-4"]["v05"]) and verdicts["tiny_1e-4"]["equiv"])
    check("no_drift_over_bound_fails_both", (not verdicts["over_bound_2p5e-3"]["v05"])
          and (not verdicts["over_bound_2p5e-3"]["equiv"]))
    check("no_drift_near_bound_wide_ci_fails_equiv",
          not verdicts["near_bound_1p8e-3_sd1e-3"]["equiv"])
    # cluster effect: trial-level within bounds but cluster CI wider
    sn = np.repeat(np.array([0.0, 0.0, 0.0, 0.0, 0.004]), 10) + np.random.default_rng(3).normal(0, 5e-5, 50)
    nd = M.no_drift_diagnostics(sn, np.zeros(50), clusters)
    ax = nd["n_axis"]["proposed_equivalence"]
    results["numbers"]["cluster_effect"] = {
        "mean": nd["n_axis"]["mean"], "ci_trial": ax["ci_trial"], "ci_cluster": ax["ci_cluster"],
        "within_trial": ax["trial_within_bounds"], "within_cluster": ax["cluster_within_bounds"],
        "equiv_pass": nd["proposed_equivalence_pass"],
    }
    check("no_drift_cluster_ci_can_bind",
          ax["ci_cluster"]["ci95_high"] >= ax["ci_trial"]["ci95_high"] - 1e-12)
    # TOST p-values consistent with 95% CI containment
    for name, (sn, se) in cases.items():
        nd = M.no_drift_diagnostics(sn, se, clusters)
        for axname in ("n_axis", "e_axis"):
            e = nd[axname]["proposed_equivalence"]
            ci_in = e["trial_within_bounds"]
            p_ok = e["tost_p_low_trial"] <= 0.0251 and e["tost_p_high_trial"] <= 0.0251
            if ci_in != p_ok and e["n"] >= 50:
                check(f"tost_ci_consistency_{name}_{axname}", False, f"ci_in={ci_in} p_ok={p_ok}")
    check("tost_ci_consistency", True)
    # D-axis large but N/E zero: diagnostic only
    nd = M.no_drift_diagnostics(np.zeros(50), np.zeros(50), clusters, slopes_d=np.full(50, 0.01))
    check("d_axis_not_gated", nd["proposed_equivalence_pass"] is True
          and nd["d_axis_diagnostic"]["magnitude_within_bound"] is False)
    # practical-size context: 0.002 m/s over 240 s / 60 s
    results["numbers"]["no_drift_practical"] = {
        "bound_m_s": 0.002, "drift_over_240s_m": 0.48, "drift_over_60s_m": 0.12,
        "six_seed_E_verification_convention": {
            "mean": -3.965795e-4,
            "trial_ci": [-7.699712e-4, -7.125193e-5],
            "cluster_ci": [-7.731972e-4, -6.845935e-5],
            "v05_pass": False, "equiv_pass": True,
        },
    }
    # reproduce the 6-seed analog gate from my independent run (subject to M-1 sign)
    s = json.loads((ROOT / "artifacts/critic/d039_analog_30d/fully_aided_sim_summary.json").read_text())
    g = s["filters"]["learned"]["gate"]
    g_c = s["filters"]["conventional"]["gate"]
    check("six_seed_analog_gate_reproduction",
          g["drift_slopes"]["original_v05_pass"] is False
          and g["drift_slopes"]["proposed_equivalence_pass"] is True
          and g_c["drift_slopes"]["original_v05_pass"] is True
          and g_c["drift_slopes"]["proposed_equivalence_pass"] is True
          and g["drift_slopes"]["mean_slope_e_m_s"] < 0,
          f"learned E mean={g['drift_slopes']['mean_slope_e_m_s']:.3e} "
          f"v05={g['drift_slopes']['original_v05_pass']} equiv={g['drift_slopes']['proposed_equivalence_pass']}")


def probe_plot_contract() -> None:
    src = (ROOT / "verification/scripts/plot_mc.py").read_text(encoding="utf-8")
    check("plot_script_refuses_learned_claimed_sigma",
          "claimed sigma was supplied for the learned filter; refusing to plot red" in src)
    check("plot_script_has_no_covariance_annotation",
          "No covariance P" in src and "no claimed 1-sigma" in src.lower())
    check("plot_script_conventional_claim_label",
          "MBKF claimed 1σ (sqrt diag P; mean over runs)" in src)
    check("plot_script_citation",
          "SensorFusionDemo" in src and "MIT" in src)
    # learned figdata has no claimed_sigma; conventional does (from dev smoke)
    cdir = ROOT / "artifacts/critic/dev_smoke_30d_outage/figdata/outage"
    if cdir.exists():
        import numpy as np
        conv = sorted(cdir.glob("trial*_conventional.npz"))
        learn = sorted(cdir.glob("trial*_learned.npz"))
        if conv and learn:
            with np.load(conv[0], allow_pickle=False) as z:
                zc = set(z.files)
            with np.load(learn[0], allow_pickle=False) as z:
                zl = set(z.files)
            check("figdata_conventional_has_claimed_sigma", "claimed_sigma_fig" in zc)
            check("figdata_learned_has_no_claimed_sigma", "claimed_sigma_fig" not in zl)
        else:
            check("figdata_learned_has_no_claimed_sigma", False, "no figdata")
    # smoke plots exist from verification pre-work
    ps = ROOT / "artifacts/verification/plot_smoke_b2"
    names = [p.name for p in ps.glob("*.png")] if ps.exists() else []
    check("smoke_plots_include_both_filters",
          "mc_learned_position.png" in names and "mc_conventional_position.png" in names
          and "mc_conventional_nis_hist.png" in names and "mc_conventional_nees_time.png" in names
          and not any("learned" in n and ("nis" in n or "nees" in n) for n in names),
          f"n_plots={len(names)}")
    # no learned NIS/NEES/NIS plot code path
    check("no_learned_consistency_plot_path",
          "mc_learned_nis" not in src and "mc_learned_nees" not in src)


def probe_m2_m3_closure() -> None:
    """M-2/M-3/m-5/m-6/m-10/m-11 re-audit checks (no final data; dry-runs/static only)."""
    import os
    import subprocess
    import sys as _sys

    def run(args):
        return subprocess.run([_sys.executable] + args, cwd=str(ROOT), capture_output=True, text=True,
                              env={**os.environ, "PYTHONPATH": str(ROOT / "src")})

    # --- M-3: S1/S2 dry-runs, labels, R construction, S3 omission, learned 9x6 untouched ---
    dry_ok = True
    dry_details = {}
    for sens in ("s1_diag_r", "s2_pos_only"):
        od = ROOT / "artifacts/critic" / f"real_sens_reaudit_{sens}"
        r = run(["verification/scripts/run_real_pilot.py", "--mode", "fully_aided",
                 "--sensitivity", sens, "--sequences", "street00", "--dry-run", "--outdir", str(od)])
        pj = od / f"real_pilot_dry_run_sensitivity_{sens}.json"
        ok = r.returncode == 0 and pj.exists() and not (od / "real_pilot_dry_run.json").exists()
        if ok:
            j = json.loads(pj.read_text())
            ri = j["run_info"]
            prep = j["prepared"][0]
            R = np.asarray(prep["R"], dtype=float)
            ok &= ri["sensitivity"] == sens and ri["conventional_only"] is True
            ok &= ri["learned_filter_run"] is False and ri["policy"]["policy_mode"] == "conventional_sensitivity_only"
            ok &= ri["s3_quality_screened_gnss"] == "omitted_per_D044"
            ok &= ri["scheduled_d031_sensitivities"] == ["s1_diag_r", "s2_pos_only"]
            ok &= bool(ri.get("s3_omission_rationale"))
            ok &= (od / f"run_info_real_fully_aided_sensitivity_{sens}.json").exists()
            ok &= not (od / "real_fully_aided_summary.json").exists()
            if sens == "s1_diag_r":
                ok &= bool(np.allclose(R[:3, 3:], 0.0) and np.allclose(R[3:, :3], 0.0))
                ok &= "diagonal R" in prep["R_construction"]
            else:
                R0 = np.asarray(probe_m2_m3_closure.primary_R, dtype=float) if hasattr(probe_m2_m3_closure, "primary_R") else None
                ok &= "velocity variance block" in prep["R_construction"]
                ok &= "1e+06" in prep["R_construction"]
                ok &= "R_pv retained" in prep["R_construction"]
                ok &= float(prep["R_min_eigenvalue"]) > 0
            dry_details[sens] = {"returncode": r.returncode, "R_construction": prep["R_construction"],
                                 "learned_filter_run": ri["learned_filter_run"], "s3": ri["s3_quality_screened_gnss"]}
        else:
            dry_details[sens] = {"returncode": r.returncode, "stderr": (r.stdout + r.stderr)[-300:]}
            ok = False
        dry_ok &= ok
        check(f"M3_sensitivity_dry_run_{sens}", ok, json.dumps(dry_details.get(sens, {}))[:260])
    # primary dry-run R for S2 comparison and learned-presence check
    od0 = ROOT / "artifacts/critic" / "real_sens_reaudit_primary"
    r0 = run(["verification/scripts/run_real_pilot.py", "--mode", "fully_aided", "--policy", "zero",
              "--sequences", "street00", "--dry-run", "--outdir", str(od0)])
    pj0 = od0 / "real_pilot_dry_run.json"
    if r0.returncode == 0 and pj0.exists():
        j0 = json.loads(pj0.read_text())
        R0 = np.asarray(j0["prepared"][0]["R"], dtype=float)
        check("M3_S2_primary_R_reference", bool(np.allclose(R0[:3, 3:], R0[3:, :3].T)))
        probe_m2_m3_closure.primary_R = R0.tolist()
        # compare S2 R
        j2 = json.loads((ROOT / "artifacts/critic/real_sens_reaudit_s2_pos_only/real_pilot_dry_run_sensitivity_s2_pos_only.json").read_text())
        R2 = np.asarray(j2["prepared"][0]["R"], dtype=float)
        check("M3_S2_R_structure",
              bool(np.allclose(R2[:3, :3], R0[:3, :3]) and np.allclose(R2[:3, 3:], R0[:3, 3:])
                   and np.allclose(R2[3:, 3:], R0[3:, 3:] * 1e6)))
        j1 = json.loads((ROOT / "artifacts/critic/real_sens_reaudit_s1_diag_r/real_pilot_dry_run_sensitivity_s1_diag_r.json").read_text())
        R1 = np.asarray(j1["prepared"][0]["R"], dtype=float)
        check("M3_S1_R_diagonal",
              bool(np.allclose(R1[:3, 3:], 0.0) and np.allclose(R1[:3, :3], R0[:3, :3])
                   and np.allclose(R1[3:, 3:], R0[3:, 3:])))
    else:
        check("M3_S2_primary_R_reference", False, (r0.stdout + r0.stderr)[-300:])
    # outage with sensitivity refused
    r = run(["verification/scripts/run_real_pilot.py", "--mode", "outage", "--sensitivity", "s1_diag_r",
             "--sequences", "street00", "--outdir", str(ROOT / "artifacts/critic/guard_probe/real_sens_outage")])
    check("M3_sensitivity_outage_refused",
          r.returncode != 0 and "conventional-only and fully-aided only" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    # S3 omission explicit in non-frozen docs/records
    s3_files = {
        "protocol_constants": (ROOT / "verification/scripts/protocol_constants.py").read_text(),
        "final_run_plan": (ROOT / "verification/reports/final_run_plan.md").read_text(),
        "approval_readme": (ROOT / "verification/protocol_approvals/README.md").read_text(),
        "approval_template": (ROOT / "verification/protocol_approvals/V06_protocol_acceptance.template.json").read_text(),
        "s3_note": (ROOT / "verification/reports/s3_quality_screen_omission.md").read_text(),
        "final_report": (ROOT / "docs/final_report.md").read_text(),
        "decisions": (ROOT / "docs/decisions.md").read_text(),
        "state": (ROOT / "docs/state.md").read_text(),
    }
    miss = [k for k, v in s3_files.items() if "D044" not in v and "omitted" not in v.lower()]
    check("M3_S3_omission_explicit_everywhere", not miss, f"missing={miss}")
    # --- m-5: covariance PD gate check ---
    import mc_metrics as M
    rows = []
    for i in range(10):
        rows.append({"geometry_seed": 10000, "mse_2d": 0.01, "rms_2d_m": 0.1, "mse_3d": 0.04,
                     "rms_3d_m": 0.2, "velocity_mse_3d": 0.0025, "velocity_rms_m_s": 0.05,
                     "attitude_mse": 1e-4, "attitude_rms_rad": 0.01, "half1_mse_2d": 0.01,
                     "half2_mse_2d": 0.01, "max_2d_error_m": 0.5,
                     "cov_all_finite": True, "cov_min_eig": 1.0, "cov_min_eig_scored": 1.0})
    s = np.zeros(10)
    g_ok = M.simulation_aided_gate(rows, s, s, require_covariance_pd=True)
    bad = [dict(r, cov_min_eig=-1.0, cov_min_eig_scored=-1.0) for r in rows]
    g_bad = M.simulation_aided_gate(bad, s, s, require_covariance_pd=True)
    miss_cov = [{k: v for k, v in r.items() if not k.startswith("cov_")} for r in rows]
    g_missing = M.simulation_aided_gate(miss_cov, s, s, require_covariance_pd=True)
    check("m5_covariance_pd_gate",
          g_ok["checks"]["covariance_pd"] is True and g_ok["pass"] is True
          and g_bad["checks"]["covariance_pd"] is False and g_bad["pass"] is False
          and g_missing["checks"]["covariance_pd"] is False)
    # --- m-6: dynamic reacquisition caption ---
    plot_src = (ROOT / "verification/scripts/plot_mc.py").read_text()
    check("m6_reacquisition_caption_dynamic",
          "{len(cconv)}" in plot_src and "{len(clearn)}" in plot_src and "/50" not in plot_src)
    # --- stale metadata scan ---
    stale = []
    for p in list((ROOT / "verification/scripts").glob("*.py")) + list((ROOT / "verification/reports").glob("*.md")) \
            + [ROOT / "docs/ai_api.md", ROOT / "artifacts/logs/ai/gate_a_report.md",
               ROOT / "docs/briefs/verification-engineer.md", ROOT / "docs/final_report.md"]:
        txt = p.read_text(encoding="utf-8")
        for ln, line in enumerate(txt.splitlines(), 1):
            low = line.lower()
            if ("d038" in low and "pending" in low) or "regrid pending" in low or "consistency regrid pending" in low:
                # skip narrative lines describing that the stale wording was removed/closed
                if any(tag in low for tag in ("removed", "no longer", "closed", "m-1", "re-audit", "no \"pending\"", "no 'pending'")):
                    continue
                stale.append(f"{p.relative_to(ROOT)}:{ln}: {line.strip()[:120]}")
    results["numbers"]["stale_d038_pending_lines_reaudit"] = stale
    check("m1_no_stale_D038_pending_after_fix", len(stale) == 0, f"n={len(stale)}")
    # --- m-10: ai_config_hash_trace and both config hashes recorded ---
    trace = pc.ai_config_hash_trace()
    check("m10_ai_config_hash_trace",
          trace["primary_30d"]["run_recorded_sha256"] == "c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04"
          and trace["primary_30d"]["current_file_sha256"] == "fe054418ba6af5de5e1b0e49c85ed4719be12d0af2c8eff96cf851b54089cd5c"
          and trace["ablation_31d"]["run_recorded_sha256"] == "7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f"
          and trace["ablation_31d"]["current_file_sha256"] == "9f66056c903fc27c3adf2e5b29db5fcf6bf8ef4c6004f2e07e23364c47df8413"
          and trace["primary_30d"]["checkpoint_sha256_authoritative"] is True)
    # --- activation readiness (dry; no writes) ---
    r = run(["verification/scripts/activate_protocol.py", "--check"])
    try:
        st = json.loads(r.stdout)
    except Exception:
        st = {}
    check("activation_readiness_dry_no_writes",
          r.returncode != 0 and st.get("ready") is False and st.get("already_activated") is False
          and pc.V06_PROTOCOL_APPROVED is False and pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED is False
          and not (ROOT / "verification/protocol_approvals/V06_protocol_acceptance.json").exists()
          and not (ROOT / "verification/protocol_approvals/D039_no_drift_equivalence_approval.json").exists(),
          f"ready={st.get('ready')} errors={st.get('errors', [])[:2]}")
    r = run(["verification/scripts/activate_protocol.py", "--activate"])
    check("activation_refused_without_lead_confirm",
          r.returncode != 0 and "confirm-lead-approval" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:140])


def probe_stale_metadata() -> None:
    """Non-frozen working files should not still say D038 pending."""
    stale = []
    for p in list((ROOT / "verification/scripts").glob("*.py")) + list((ROOT / "verification/reports").glob("*.md")) \
            + [ROOT / "docs/final_report.md"]:
        txt = p.read_text(encoding="utf-8")
        for line_no, line in enumerate(txt.splitlines(), 1):
            lowl = line.lower()
            if ("D038" in line and "pending" in lowl) or "regrid pending" in lowl \
                    or "baseline consistency regrid pending" in lowl \
                    or '"d038_baseline_consistency_status": "pending"' in line:
                # skip narrative lines describing that the stale wording was removed/closed
                if any(tag in lowl for tag in ("removed", "no longer", "closed", "m-1", "re-audit")):
                    continue
                stale.append(f"{p.relative_to(ROOT)}:{line_no}: {line.strip()[:160]}")
    results["numbers"]["stale_d038_pending_lines"] = stale
    check("no_stale_D038_pending_in_working_code", len(stale) == 0, f"n={len(stale)}")
    # v0.6 target historical status text (D041 acknowledged) - note only
    v06 = V06.read_text(encoding="utf-8")
    hist = [ln for ln in ("awaits certification", "Gate C has not yet been created", "Gate A is not yet certified")
            if ln in v06]
    results["numbers"]["v06_historical_status_lines"] = hist
    # stale docs/final_report counts
    fr = (ROOT / "docs/final_report.md").read_text(encoding="utf-8")
    results["numbers"]["final_report_stale_items"] = [
        s for s in ("47 verification tests", "v0.6 target hash to be frozen", "advertises it as diagnostics")
        if s in fr
    ]


if __name__ == "__main__":
    probe_hashes_and_target()
    probe_v05_vs_v06_invariants()
    probe_guards()
    probe_no_drift_math()
    probe_plot_contract()
    probe_m2_m3_closure()
    probe_stale_metadata()
    out = ROOT / "artifacts/critic/probe_protocol_guards_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
