#!/usr/bin/env python3
"""Critic Gate V independent audit (simulation MC + consistency + plots + real pilot).

Read-only with respect to verification artifacts; writes only its summary under
artifacts/critic/.  Designed to cover the final Gate V evidence after Gate C (D049).

Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_gate_v_audit.py
Optional: --mc-only to audit simulation MC before real-pilot artifacts exist.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))

import mc_metrics as M  # noqa: E402
import protocol_constants as pc  # noqa: E402
from scipy.stats import chi2  # noqa: E402

MC = ROOT / "artifacts" / "verification" / "mc"
PLOTS = MC / "plots"
REAL = ROOT / "artifacts" / "verification" / "real_pilot"
REAL_S1 = ROOT / "artifacts" / "verification" / "real_pilot_s1_diag_r"
REAL_S2 = ROOT / "artifacts" / "verification" / "real_pilot_s2_pos_only"

TARGET = "1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c"
CKPT30 = "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779"
D032 = "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb"
D049_COMMIT_TIME = dt.datetime(2026, 12, 21, 1, 10, 18).timestamp()  # D049 commit 11999f0

results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: pathlib.Path):
    return json.loads(p.read_text(encoding="utf-8"))


def csv_rows(p: pathlib.Path):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def as_ts(s: str) -> float:
    return dt.datetime.fromisoformat(s).timestamp()


def run(args):
    return subprocess.run([sys.executable] + args, cwd=str(ROOT), capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})


def pairs_check(run_info: dict) -> tuple[bool, str]:
    pairs = run_info.get("pairs", [])
    seeds = [p.get("trial_seed") for p in pairs]
    geoms = [p.get("geometry_seed") for p in pairs]
    ok = (len(pairs) == 50 and sorted(seeds) == list(range(20000, 20050))
          and all(g in (10000, 10001, 10002, 10003, 10004) for g in geoms)
          and all(geoms.count(g) == 10 for g in (10000, 10001, 10002, 10003, 10004))
          and all(p.get("dev_smoke") is False for p in pairs)
          and sorted(p.get("trial_index") for p in pairs) == list(range(50)))
    return ok, f"n={len(pairs)} seeds={seeds[:2]}..{seeds[-2:]}"


def probe_mc_metadata() -> None:
    fa = load(MC / "run_info_fully_aided.json")
    ou = load(MC / "run_info_outage.json")
    fa_sum = load(MC / "fully_aided_sim_summary.json")
    ou_sum = load(MC / "mc_outage_summary.json")

    check("D049_after_gate_c_acceptance",
          as_ts(fa["created_local"]) >= D049_COMMIT_TIME and as_ts(ou["created_local"]) >= D049_COMMIT_TIME,
          f"fully={fa['created_local']} outage={ou['created_local']}")
    for label, ri in (("fully_aided", fa), ("outage", ou)):
        check(f"{label}_run_protocol",
              ri["protocol_version"] == "v0.6" and ri["protocol_sha256"] == TARGET
              and ri["admissibility_rule"] == "v0.6" and ri["no_drift_rule"] == "equivalence"
              and ri["checkpoint_role"] == "primary_30d"
              and ri["primary_model_checkpoint_sha256"] == CKPT30
              and ri["config_hashes"]["configs/nav_conventional.yaml"] == D032
              and ri["no_separate_31d_50pair_run"] is True
              and ri["v06_acceptance"]["approved"] is True
              and ri["no_drift_approval"]["approved"] is True
              and ri["conventional_consistency_gate_required"] is False
              and "--admissibility-rule v0.6" in ri["command"]
              and "--no-drift-rule equivalence" in ri["command"],
              ri["command"][:120])
        ok, det = pairs_check(ri)
        check(f"{label}_run_50_frozen_pairs", ok, det)
        check(f"{label}_run_no_31d_path",
              "pilot_31d" not in ri["command"] and ri["policy"]["checkpoint_sha256"] == CKPT30)
    # two-step gate compliance
    check("outage_run_two_step",
          "--mode outage" in ou["command"] and "--confirm-aided-gate" in ou["command"]
          and ou["fully_aided_gate_summary"] == "artifacts/verification/mc/fully_aided_sim_summary.json"
          and ou["fully_aided_gate_summary_sha256"] == sha(MC / "fully_aided_sim_summary.json")
          and ou["fully_aided_admissibility_rule"] == "v0.6"
          and ou["fully_aided_no_drift_rule"] == "equivalence"
          and ou["fully_aided_conventional_consistency_pass"] is False,
          f"gate_sha={ou['fully_aided_gate_summary_sha256'][:12]}")
    check("outage_after_fully_aided_summary",
          as_ts(ou["created_local"]) > (MC / "fully_aided_sim_summary.json").stat().st_mtime - 5
          and (MC / "fully_aided_sim_summary.json").stat().st_mtime < (MC / "mc_outage_summary.json").stat().st_mtime)
    check("both_summaries_flags",
          fa_sum["mode"] == "fully_aided" and ou_sum["mode"] == "outage"
          and fa_sum["n_trials"] == 50 and ou_sum["n_trials"] == 50
          and fa_sum["dev_smoke"] is False and ou_sum["dev_smoke"] is False
          and fa_sum["admissibility_rule"] == "v0.6" and ou_sum["admissibility_rule"] == "v0.6"
          and fa_sum["no_drift_rule"] == "equivalence" and ou_sum["no_drift_rule"] == "equivalence"
          and fa_sum["primary_model_checkpoint_sha256"] == CKPT30
          and ou_sum["primary_model_checkpoint_sha256"] == CKPT30)
    check("no_other_final_like_mc_artifacts",
          not (ROOT / "artifacts/verification/pilot_31d").exists()
          and not list(MC.rglob("*31d*")))


def probe_fully_aided() -> None:
    s = load(MC / "fully_aided_sim_summary.json")
    rows = csv_rows(MC / "fully_aided_trials.csv")
    check("fully_aided_summary_gate",
          all(s["filters"][f]["gate"]["pass"] is True for f in ("conventional", "learned"))
          and all(all(v is True for k, v in s["filters"][f]["gate"]["checks"].items()) for f in ("conventional", "learned")))
    check("fully_aided_original_and_equivalence_reported",
          all(s["filters"][f]["gate"]["drift_slopes"]["original_v05_pass"] is True
              and s["filters"][f]["gate"]["drift_slopes"]["proposed_equivalence_pass"] is True
              and s["filters"][f]["gate"]["drift_slopes"]["rule"] == "equivalence"
              and "original_v05" in s["filters"][f]["gate"]["drift_slopes"]["no_drift_diagnostics"]["n_axis"]
              for f in ("conventional", "learned")))
    check("covariance_PD_check",
          s["filters"]["conventional"]["gate"]["covariance_check"]["required"] is True
          and s["filters"]["conventional"]["gate"]["covariance_check"]["pass"] is True
          and s["filters"]["conventional"]["gate"]["covariance_check"]["min_eigenvalue"] > 0
          and s["filters"]["conventional"]["gate"]["covariance_check"]["all_finite"] is True
          and s["filters"]["conventional"]["gate"]["covariance_check"]["non_pd_runs"] == 0
          and s["filters"]["learned"]["gate"]["covariance_check"]["required"] is False)
    check("no_learned_covariance_claim",
          s["filters"]["learned"]["gate"]["covariance_check"]["required"] is False
          and "no covariance/nis/nees claim" in s["filters"]["learned"]["gate"]["covariance_check"]["note"].lower())
    check("conventional_consistency_reported_original",
          s["conventional_consistency"]["nis_mean"] > 0
          and s["conventional_consistency"]["nees_mean"] > 0
          and s["conventional_consistency"]["nees_pass_mean"] is False
          and s["conventional_consistency"]["nees_pass_tail"] is False
          and s["conventional_consistency_gate_required"] is False)
    check("interface_policy_calls_inside_outage_zero",
          s["interface_checks"]["policy_calls_inside_outage_total"] == 0)

    # per-trial CSV independent recompute
    check("fully_aided_csv_counts", len(rows) == 100 and {r["filter"] for r in rows} == {"conventional", "learned"})
    by = {}
    for r in rows:
        by.setdefault(int(r["trial_index"]), {})[r["filter"]] = r
    bad = []
    for ti, d in by.items():
        if set(d) != {"conventional", "learned"}:
            bad.append((ti, "filters")); continue
        c, l = d["conventional"], d["learned"]
        if c["dataset_sha256"] != l["dataset_sha256"] or c["init_sha256"] != l["init_sha256"]:
            bad.append((ti, "hash"))
        if int(l["policy_calls"]) != 301 or int(c["policy_calls_inside_outage"]) != 0 or int(l["policy_calls_inside_outage"]) != 0:
            bad.append((ti, "calls"))
        if int(c["trial_seed"]) != 20000 + ti or int(l["trial_seed"]) != 20000 + ti:
            bad.append((ti, "seed"))
    check("fully_aided_pair_integrity", not bad, str(bad[:4]))
    for f in ("conventional", "learned"):
        rr = sorted([r for r in rows if r["filter"] == f], key=lambda r: int(r["trial_index"]))
        g = s["filters"][f]["gate"]
        agg2 = math.sqrt(sum(float(r["mse_2d"]) for r in rr) / len(rr))
        agg3 = math.sqrt(sum(float(r["mse_3d"]) for r in rr) / len(rr))
        aggv = math.sqrt(sum(float(r["velocity_mse_3d"]) for r in rr) / len(rr))
        agga = math.sqrt(sum(float(r["attitude_mse"]) for r in rr) / len(rr))
        h1 = math.sqrt(sum(float(r["half1_mse_2d"]) for r in rr) / len(rr))
        h2 = math.sqrt(sum(float(r["half2_mse_2d"]) for r in rr) / len(rr))
        ok = (abs(agg2 - g["aggregate_position_2d"]["aggregate_rms"]) < 1e-12
              and abs(agg3 - g["aggregate_position_3d"]["aggregate_rms"]) < 1e-12
              and abs(aggv - g["aggregate_velocity_3d"]["aggregate_rms"]) < 1e-12
              and abs(agga - g["aggregate_attitude"]["aggregate_rms"]) < 1e-12
              and abs(h1 - g["drift_half_split"]["half1_aggregate_2d_rms_m"]) < 1e-12
              and abs(h2 - g["drift_half_split"]["half2_aggregate_2d_rms_m"]) < 1e-12)
        check(f"fully_aided_aggregates_recomputed_{f}", ok,
              f"2D={agg2:.6f} 3D={agg3:.6f} vel={aggv:.6f} att={agga:.6f}")
        # slopes and bootstrap
        sn = np.array([float(r["slope_n_m_s"]) for r in rr])
        se = np.array([float(r["slope_e_m_s"]) for r in rr])
        sd = np.array([float(r["slope_d_m_s"]) for r in rr])
        cl = np.array([int(r["geometry_seed"]) for r in rr])
        mine = M.no_drift_diagnostics(sn, se, cl, sd, bound_m_s=0.002,
                                      seed_trial=20261220, seed_cluster=20261221, n_boot=10000)
        theirs = g["drift_slopes"]["no_drift_diagnostics"]
        keyok = True
        for ax in ("n_axis", "e_axis"):
            for key in ("original_v05", "proposed_equivalence"):
                a, b = mine[ax][key], theirs[ax][key]
                keyok &= (a["pass"] == b["pass"] and abs(a["mean"] - b["mean"]) < 1e-15)
                cks = ("ci_trial", "ci_cluster") if key == "proposed_equivalence" else ("ci_trial",)
                for ck in cks:
                    keyok &= (abs(a[ck]["ci95_low"] - b[ck]["ci95_low"]) < 1e-12
                              and abs(a[ck]["ci95_high"] - b[ck]["ci95_high"]) < 1e-12)
        check(f"fully_aided_no_drift_recomputed_{f}", keyok,
              f"orig={mine['original_v05_pass']} equiv={mine['proposed_equivalence_pass']} E={mine['e_axis']['mean']:.4e}")
        # figdata sample consistency (10 Hz vs 50 Hz within 3%)
        rms_err = []
        for r in rr:
            ti = int(r["trial_index"]); seed = int(r["trial_seed"])
            z = np.load(MC / "figdata" / "fully_aided" / f"trial{ti:02d}_{seed}_{f}.npz")
            t = z["t_fig"]; dp = z["dp_fig"]; m = (t >= 60 - 1e-9) & (t < 300 - 1e-9)
            rms10 = math.sqrt(np.mean(np.sum(dp[m, :2] ** 2, axis=1)))
            rms_err.append(abs(rms10 - float(r["rms_2d_m"])) / float(r["rms_2d_m"]))
        check(f"fully_aided_figdata_matches_csv_{f}", max(rms_err) < 0.03, f"max_rel={max(rms_err):.4f}")
        # no learned claimed sigma; conventional has
        z0 = np.load(MC / "figdata" / "fully_aided" / f"trial00_20000_{f}.npz")
        if f == "learned":
            check("learned_figdata_no_claimed_sigma", "claimed_sigma_fig" not in z0.files and "nees" not in z0.files and "nis" not in z0.files)
        else:
            check("conventional_figdata_has_claimed_sigma", "claimed_sigma_fig" in z0.files and "nees" in z0.files and "nis" in z0.files)
    # family CSV boundaries vs summary
    check("no_failed_fully_aided_runs",
          all(math.isfinite(float(r["rms_2d_m"])) and float(r["max_2d_error_m"]) <= 5.0 for r in rows))


def probe_outage() -> None:
    s = load(MC / "mc_outage_summary.json")
    rows = csv_rows(MC / "outage_trials.csv")
    mcp = csv_rows(MC / "mc_paired_trials.csv")
    check("outage_summary_counts", len(rows) == 100 and len(mcp) == 50
          and {r["filter"] for r in rows} == {"conventional", "learned"})
    by = {}
    for r in rows:
        by.setdefault(int(r["trial_index"]), {})[r["filter"]] = r
    bad = []
    for ti, d in by.items():
        c, l = d["conventional"], d["learned"]
        if c["dataset_sha256"] != l["dataset_sha256"] or c["init_sha256"] != l["init_sha256"]:
            bad.append((ti, "hash"))
        if int(c["policy_calls_inside_outage"]) != 0 or int(l["policy_calls_inside_outage"]) != 0:
            bad.append((ti, "inside_outage_policy"))
        if int(c["policy_calls"]) != 241 or int(l["policy_calls"]) != 241:
            bad.append((ti, "policy_calls", c["policy_calls"], l["policy_calls"]))
        for f, r in (("c", c), ("l", l)):
            if int(r["n_outage_samples"]) != 3000:
                bad.append((ti, f, "n_outage_samples", r["n_outage_samples"]))
            if abs(float(r["first_post_gnss_time_s"]) - 180.0) > 1e-9:
                bad.append((ti, f, "first_post", r["first_post_gnss_time_s"]))
            if not all(math.isfinite(float(r[k])) for k in ("rms_2d_m", "rms_3d_m", "velocity_rms_m_s", "attitude_rms_rad", "max_2d_error_m", "final_2d_error_m")):
                bad.append((ti, f, "nonfinite"))
            if float(r["max_2d_error_m"]) > 1e6:
                bad.append((ti, f, "divergence"))
    check("outage_pair_fairness_and_interface", not bad, str(bad[:5]))
    check("outage_no_failed_runs",
          all(r["reacquisition_censored"] == "False" for r in rows)
          and s["censoring"]["learned_reacquisition_censored"] == 0
          and s["censoring"]["conventional_reacquisition_censored"] == 0)
    # paired primary recompute
    diffs = np.array([float(r["difference_learned_minus_conventional"]) for r in mcp])
    wins = np.array([r["win_learned"] == "True" for r in mcp])
    clusters = np.array([int(r["geometry_seed"]) for r in mcp])
    check("mc_paired_win_and_diff_definitions",
          all((r["win_learned"] == "True") == (float(r["learned_2d_rms_m"]) < float(r["conventional_2d_rms_m"])) for r in mcp)
          and all(abs(float(r["difference_learned_minus_conventional"]) - (float(r["learned_2d_rms_m"]) - float(r["conventional_2d_rms_m"]))) < 1e-12 for r in mcp)
          and sum(1 for r in mcp if float(r["difference_learned_minus_conventional"]) == 0.0) == 0)
    pb = M.paired_bootstrap(diffs, wins, seed=20261220, n_boot=10000)
    cb = M.cluster_bootstrap(diffs, wins, clusters, seed=20261221, n_boot=10000)
    check("outage_paired_bootstrap_recomputed",
          all((abs(pb[k] - s["paired_primary"][k]) < 1e-12 if isinstance(pb[k], float) else pb[k] == s["paired_primary"][k]) for k in pb)
          and all((abs(cb[k] - s["paired_primary_clustered"][k]) < 1e-12 if isinstance(cb[k], float) else cb[k] == s["paired_primary_clustered"][k]) for k in cb),
          f"mean={pb['mean_difference']:.4f} CI=[{pb['mean_ci95_low']:.4f},{pb['mean_ci95_high']:.4f}] clusterCI=[{cb['mean_ci95_low']:.4f},{cb['mean_ci95_high']:.4f}] win={pb['win_rate']:.2f}")
    # per-filter means
    for f in ("conventional", "learned"):
        rr = [r for r in rows if r["filter"] == f]
        mean = float(np.mean([float(r["rms_2d_m"]) for r in rr]))
        med = float(np.median([float(r["rms_2d_m"]) for r in rr]))
        check(f"outage_filter_means_{f}",
              abs(mean - s["filters"][f]["mean_primary_2d_rms_m"]) < 1e-12
              and abs(med - s["filters"][f]["median_primary_2d_rms_m"]) < 1e-12,
              f"mean={mean:.4f} median={med:.4f}")
    # secondary paired recompute for one metric
    sec = s["paired_secondary"]
    sec_ok = True
    for metric in ("rms_3d_m", "final_2d_error_m", "peak_2d_error_m", "velocity_rms_m_s", "attitude_rms_rad"):
        dd = np.array([float(by[i]["learned"][metric]) - float(by[i]["conventional"][metric]) for i in range(50)])
        ww = dd < 0
        pp = M.paired_bootstrap(dd, ww, seed=20261220, n_boot=10000)
        b = sec[metric]
        sec_ok &= abs(pp["mean_difference"] - b["mean_difference"]) < 1e-12 and abs(pp["win_rate"] - b["win_rate"]) < 1e-12
    check("outage_secondary_paired_recomputed", sec_ok)
    # figdata checks
    files = sorted((MC / "figdata" / "outage").glob("trial*_*.npz"))
    check("outage_figdata_count", len(files) == 100)
    rms_err = []
    reacq_err = []
    for ti, d in by.items():
        seed = int(d["conventional"]["trial_seed"])
        for f in ("conventional", "learned"):
            z = np.load(MC / "figdata" / "outage" / f"trial{ti:02d}_{seed}_{f}.npz")
            t = z["t_fig"]; dp = z["dp_fig"]; m = (t >= 120 - 1e-9) & (t < 180 - 1e-9)
            rms10 = math.sqrt(np.mean(np.sum(dp[m, :2] ** 2, axis=1)))
            rms_err.append(abs(rms10 - float(d[f]["rms_2d_m"])) / float(d[f]["rms_2d_m"]))
            reacq_err.append(abs(float(z["reacquisition_time_s"][0]) - float(d[f]["reacquisition_time_s"])))
            if f == "learned":
                if "claimed_sigma_fig" in z.files or "nees" in z.files or "nis" in z.files:
                    rms_err.append(99)
            else:
                if "claimed_sigma_fig" not in z.files or "nees" not in z.files or "nis" not in z.files:
                    rms_err.append(99)
                # GNSS outage is represented as NaN rows: no used update inside [120,180)
                tg = z["t_gnss"]
                in_out = (tg >= 120.0) & (tg < 180.0)
                if int(z["nis_used"][in_out].sum()) != 0 or not bool(np.all(~np.isfinite(z["nis"][in_out]))):
                    reacq_err.append(99)
    check("outage_figdata_recompute_matches_csv", max(rms_err) < 0.03 and max(reacq_err) < 1e-9,
          f"max_rel_rms={max(rms_err):.4f} max_reacq_err={max(reacq_err):.3g}")
    check("outage_interface_checks_zero", s["interface_checks"]["policy_calls_inside_outage_total"] == 0)
    check("outage_conventional_consistency_reported",
          s["conventional_consistency"]["nis_pass_mean"] is True
          and s["conventional_consistency"]["nis_pass_tail"] is False
          and s["conventional_consistency"]["nees_pass_mean"] is False
          and s["conventional_consistency"]["nees_pass_tail"] is False
          and s["conventional_consistency_gate_required"] is False)
    check("no_learned_consistency_claim",
          "claimed_sigma" not in json.dumps(s["filters"]["learned"])
          and "nees" not in json.dumps(s["filters"]["learned"]).lower()
          and "nis" not in json.dumps(s["filters"]["learned"]).lower())
    # verify win/negative direction interpretation: positive mean diff means learned worse
    check("outage_result_direction_negative_for_learned",
          pb["mean_difference"] > 0 and pb["mean_ci95_low"] > 0 and pb["win_rate"] < 0.5,
          f"learned mean {s['filters']['learned']['mean_primary_2d_rms_m']:.3f} vs conv {s['filters']['conventional']['mean_primary_2d_rms_m']:.3f}")
    # store numbers for report
    results["numbers"]["outage"] = {
        "conv_mean_2d": s["filters"]["conventional"]["mean_primary_2d_rms_m"],
        "learned_mean_2d": s["filters"]["learned"]["mean_primary_2d_rms_m"],
        "paired_mean_diff": pb["mean_difference"], "paired_ci": [pb["mean_ci95_low"], pb["mean_ci95_high"]],
        "cluster_ci": [cb["mean_ci95_low"], cb["mean_ci95_high"]],
        "win_rate": pb["win_rate"], "win_count": pb["win_count"],
        "cluster_win_rate_ci": [cb["win_ci95_low"], cb["win_ci95_high"]],
        "conv_reacq_median": float(np.median([float(r["reacquisition_time_s"]) for r in rows if r["filter"] == "conventional"])),
        "learned_reacq_median": float(np.median([float(r["reacquisition_time_s"]) for r in rows if r["filter"] == "learned"])),
        "conv_pre_outage_mean": float(np.mean([float(r["pre_outage_aided_2d_rms_m"]) for r in rows if r["filter"] == "conventional"])),
        "learned_pre_outage_mean": float(np.mean([float(r["pre_outage_aided_2d_rms_m"]) for r in rows if r["filter"] == "learned"])),
        "max_error_conv": max(float(r["max_2d_error_m"]) for r in rows if r["filter"] == "conventional"),
        "max_error_learned": max(float(r["max_2d_error_m"]) for r in rows if r["filter"] == "learned"),
    }


def probe_consistency() -> None:
    W = [("aided_60_120", 60, 120), ("outage_120_180", 120, 180), ("post_180_300", 180, 300),
         ("aided_60_180", 60, 180), ("aided_120_300", 120, 300), ("full_60_300", 60, 300)]
    for mode in ("fully_aided", "outage"):
        p = MC / f"consistency_windows_{mode}.json"
        if not p.exists():
            check(f"consistency_{mode}_present", False, "missing"); continue
        cw = load(p)
        check(f"consistency_{mode}_structure",
              cw["n_trials"] == 50 and list(cw["windows"].keys()) == [w[0] for w in W]
              and len(cw["per_trial"]) == 300 and "active v0.6" in cw["note"]
              and "original v0.5" in cw["note"] and "D049" in cw["note"])
        # recompute all windows independently from NPZ
        files = sorted((MC / "figdata" / mode).glob("trial*_conventional.npz"))
        buckets = {w[0]: {"nis": [], "nees": []} for w in W}
        for f in files:
            z = np.load(f)
            nis, used, tg, nees, ti = z["nis"], z["nis_used"], z["t_gnss"], z["nees"], z["t_imu_full"]
            for name, a, b in W:
                mn = used.astype(bool) & np.isfinite(nis) & (tg >= a) & (tg < b)
                buckets[name]["nis"].append(nis[mn])
                me = np.isfinite(nees) & (ti >= a) & (ti < b)
                buckets[name]["nees"].append(nees[me])
        ok = True; bad = []
        for name, _, _ in W:
            v = np.concatenate(buckets[name]["nis"]) if buckets[name]["nis"] else np.array([])
            nv = np.concatenate(buckets[name]["nees"])
            a = cw["aggregate"][name]
            good = len(v) == a["nis_n"] and len(nv) == a["nees_n"] and abs(nv.mean() - a["nees_mean"]) < 1e-9
            if len(v):
                good &= abs(v.mean() - a["nis_mean"]) < 1e-9 and abs((v > chi2.ppf(0.999, 6)).mean() - a["nis_fraction_above_0p999"]) < 1e-12
            else:
                good &= "nis_mean" not in a
            ok &= good
            if not good:
                bad.append(name)
            if mode == "outage" and name == "outage_120_180":
                good &= len(v) == 0
        check(f"consistency_{mode}_recomputed", ok, f"bad={bad}")
        a = cw["aggregate"]
        check(f"consistency_{mode}_original_failure_prominent",
              a["full_60_300"]["nees_in_pre_registered_band"] is False
              and a["full_60_300"]["nees_fraction_above_0p999"] > 0.005
              and a["outage_120_180"]["nees_in_pre_registered_band"] is False
              and cw["pre_registered_bands"]["tail_max"] == 0.005)
        check(f"consistency_{mode}_nis_interpretation",
              a["full_60_300"]["nis_in_pre_registered_band"] is True
              and (a["full_60_300"]["nis_fraction_above_0p999"] > 0.005) == (mode == "outage"))
        results["numbers"][f"consistency_{mode}"] = {
            "full_60_300": a["full_60_300"], "outage_120_180": a.get("outage_120_180"),
            "aided_60_120": a["aided_60_120"]}


def probe_plots() -> None:
    expected = [
        "mc_conventional_position.png", "mc_conventional_velocity.png", "mc_conventional_attitude.png",
        "mc_learned_position.png", "mc_learned_velocity.png", "mc_learned_attitude.png",
        "mc_conventional_position_fully_aided.png", "mc_conventional_velocity_fully_aided.png",
        "mc_conventional_attitude_fully_aided.png", "mc_learned_position_fully_aided.png",
        "mc_learned_velocity_fully_aided.png", "mc_learned_attitude_fully_aided.png",
        "mc_conventional_nis_hist.png", "mc_conventional_nees_time.png", "mc_conventional_nees_hist.png",
        "mc_primary_endpoint_boxplot.png", "mc_paired_differences.png", "mc_reacquisition.png",
    ]
    missing = [e for e in expected if not (PLOTS / e).exists()]
    small = [e for e in expected if (PLOTS / e).exists() and (PLOTS / e).stat().st_size < 5000]
    check("plots_all_present", not missing and not small, f"missing={missing} small={small}")
    present = [p.name for p in PLOTS.glob("*.png")]
    check("no_learned_nis_nees_plots", not any("learned" in n and ("nis" in n or "nees" in n) for n in present), str(present))
    src = (ROOT / "verification/scripts/plot_mc.py").read_text()
    check("plot_contract_no_learned_claimed_sigma",
          "claimed_sigma_fig" in src and 'filter_name == "learned"' in src
          and "No covariance P" in src and "empirical" in src.lower())
    check("plot_caption_dynamic_reacquisition",
          "{len(cconv)}" in src and "{len(clearn)}" in src and "/50" not in src)
    results["numbers"]["plots"] = sorted(present)


def probe_real_pilot(mc_only: bool) -> None:
    if not (REAL / "real_fully_aided_summary.json").exists():
        if not mc_only:
            check("real_pilot_primary_present", False, "missing real_fully_aided_summary.json")
        else:
            results["numbers"]["real_pilot"] = "not yet run (mc-only audit)"
        return
    s = load(REAL / "real_fully_aided_summary.json")
    ri = load(REAL / "run_info_real_fully_aided.json")
    rows = csv_rows(REAL / "real_fully_aided_metrics.csv")
    check("real_primary_metadata",
          ri["analysis_status"] == "real_pilot_fully_aided_primary_Gate_C_accepted_D049"
          and ri["mode"] == "fully_aided" and ri["primary_claim"] is True
          and ri["learned_filter_run"] is True and ri["conventional_only"] is False
          and ri["sensitivity"] == "none" and ri["protocol_version"] == "v0.6"
          and ri["protocol_sha256"] == TARGET
          and ri["policy"]["checkpoint_sha256"] == CKPT30
          and ri["config_hashes"]["configs/nav_conventional.yaml"] == D032
          and ri["gate_qualified_real_pilot_outage_under_current_protocol"] is False
          and ri["exploratory_d037_b"] is False
          and ri["s3_quality_screened_gnss"] == "omitted_per_D044"
          and ri["scheduled_d031_sensitivities"] == ["s1_diag_r", "s2_pos_only"]
          and ri["ai_config_hash_trace"]["primary_30d"]["run_recorded_sha256"].startswith("c220cb95")
          and ri["d038_baseline_consistency_status"].startswith("D038 failed/closed"))
    check("real_primary_sequences",
          len(s["per_sequence"]) == 6
          and s["qualified_sequences"] == ["building02", "playground00", "street00", "street01", "street02"]
          and s["stress_sequences"] == ["building00"]
          and len(rows) == 12 and {r["filter"] for r in rows} == {"conventional", "learned"}
          and all(abs(float(r["rms_2d_m"]) - float(next(x for x in s["per_sequence"] if x["sequence"] == r["sequence"])["filters"][r["filter"]]["rms_2d_m"])) < 1e-12 for r in rows))
    gmism = []
    for r in s["per_sequence"]:
        for f in ("conventional", "learned"):
            fr = r["filters"][f]
            g = M.real_aided_gate(fr)
            if g["pass"] != fr["gate"]["pass"] or g["checks"] != fr["gate"]["checks"]:
                gmism.append((r["sequence"], f))
    check("real_primary_gates_recomputed", not gmism, str(gmism[:3]))
    conv_qual = [r["filters"]["conventional"]["gate"]["pass"] for r in s["per_sequence"] if r["qualified"]]
    learn_qual = [r["filters"]["learned"]["gate"]["pass"] for r in s["per_sequence"] if r["qualified"]]
    check("real_primary_gate_results",
          conv_qual == [True, False, True, True, True] and learn_qual == [False] * 5
          and s["qualified_conventional_gate_pass"] is False and s["qualified_learned_gate_pass"] is False
          and s["conventional_consistency_pass"] is False
          and s["primary_independent_evidence"] is False,
          f"conv={conv_qual} learned={learn_qual}")
    lfail = {}
    for r in s["per_sequence"]:
        if r["qualified"]:
            lfail[r["sequence"]] = [k for k, v in r["filters"]["learned"]["gate"]["checks"].items() if not v]
    check("learned_real_fails_attitude_only", all(v == ["attitude_rms_rad"] for v in lfail.values()), str(lfail))
    check("conventional_real_playground_fails_attitude_only",
          [k for k, v in next(r for r in s["per_sequence"] if r["sequence"] == "playground00")["filters"]["conventional"]["gate"]["checks"].items() if not v] == ["attitude_rms_rad"])
    b00 = next(r for r in s["per_sequence"] if r["sequence"] == "building00")
    check("real_stress_descriptive_only",
          b00["qualified"] is False and b00["descriptive_only"] is True
          and b00["truth_type"] == "MM/INS"
          and b00["filters"]["conventional"]["gate"]["pass"] is False
          and b00["filters"]["learned"]["gate"]["pass"] is False
          and s["all_conventional_gates"]["building00"]["pass"] is False
          and s["all_learned_gates"]["building00"]["pass"] is False)
    qual = [r for r in s["per_sequence"] if r["qualified"]]
    nis_n = sum(r["filters"]["conventional"]["nis_stats"]["n"] for r in qual)
    nees_n = sum(r["filters"]["conventional"]["nees_stats"]["n"] for r in qual)
    nis_mean = sum(r["filters"]["conventional"]["nis_stats"]["mean"] * r["filters"]["conventional"]["nis_stats"]["n"] for r in qual) / nis_n
    nees_mean = sum(r["filters"]["conventional"]["nees_stats"]["mean"] * r["filters"]["conventional"]["nees_stats"]["n"] for r in qual) / nees_n
    c = s["conventional_consistency"]
    check("real_consistency_recomputed_and_fails",
          nis_n == c["nis_n"] and nees_n == c["nees_n"]
          and abs(nis_mean - c["nis_mean"]) < 1e-9 and abs(nees_mean - c["nees_mean"]) < 1e-9
          and c["nees_dim"] == 9 and c["nees_mean_range"] == [6.75, 11.25]
          and c["nis_pass_mean"] is False and c["nis_pass_tail"] is False
          and c["nees_pass_mean"] is False and c["nees_pass_tail"] is False,
          f"nis={nis_mean:.3f} nees={nees_mean:.2f}")
    check("real_consistency_bands_and_limitations",
          "no covariance" in s["note"].lower() and "correlated-reference" in s["note"].lower()
          and "no gate-qualified real-pilot outage" in s["note"].lower()
          and "original v0.5 stronger-gate failure" in s["note"].lower())
    d037 = load(ROOT / "verification/protocol_approvals/D037B_exploratory_approval.json")
    check("d037b_not_run_conditions_unmet",
          not list((ROOT / "artifacts/verification").rglob("real_outage_summary.json"))
          and not any("real_pilot_outage" in str(p) for p in (ROOT / "artifacts/verification").glob("*"))
          and s["gate_qualified_real_pilot_outage_under_current_protocol"] is False
          and s["exploratory_d037_b"] is False
          and "conditional" in d037.get("status", "").lower() and "not yet run" in d037.get("status", "").lower())
    win_ok = all(r["window_counts"]["n_imu_50hz_scored"] in (12000, 12002, 12003) and r["window_counts"]["n_gnss_scored"] == 240 for r in s["per_sequence"])
    check("real_windows_300s_burnin_scored", win_ok and all(r["window_counts"]["pilot_window_duration_s"] == 300.0 for r in s["per_sequence"]))
    check("real_stream_R_lever_metadata",
          all(r["lever_arm_body"] == [0.0, -0.07, -0.365] for r in s["per_sequence"])
          and all("R_pp=diag(sigma^2)" in r["R_construction"] and "R_pv=diag(sigma^2)/dt" in r["R_construction"] for r in s["per_sequence"])
          and all(r["R_min_eigenvalue"] > 0 for r in s["per_sequence"])
          and s["per_sequence"][0]["R_quantile"] == 95.0)
    check("real_zero_shot_frozen_checkpoint",
          ri["policy"]["checkpoint_sha256"] == CKPT30
          and ri["learned_config_overrides"] == {"track_covariance": False}
          and "no real-data training" in " ".join(ri["notes"]).lower()
          and s["primary_model_context_sha256"] == CKPT30)
    results["numbers"]["real_pilot"] = {
        "qualified_conventional": conv_qual, "qualified_learned": learn_qual,
        "qualified_conv_pass": s["qualified_conventional_gate_pass"],
        "qualified_learned_pass": s["qualified_learned_gate_pass"],
        "conv_rms2d": {r["sequence"]: r["filters"]["conventional"]["rms_2d_m"] for r in s["per_sequence"]},
        "learned_rms2d": {r["sequence"]: r["filters"]["learned"]["rms_2d_m"] for r in s["per_sequence"]},
        "conv_att": {r["sequence"]: r["filters"]["conventional"]["attitude_rms_rad"] for r in s["per_sequence"]},
        "learned_att": {r["sequence"]: r["filters"]["learned"]["attitude_rms_rad"] for r in s["per_sequence"]},
        "consistency": c, "d037b_run": False,
    }
    prim_R = {r["sequence"]: np.asarray(r["R"], dtype=float) for r in s["per_sequence"]}
    for label, sens_dir, sens in (("s1", REAL_S1, "s1_diag_r"), ("s2", REAL_S2, "s2_pos_only")):
        sp = sens_dir / f"real_fully_aided_sensitivity_{sens}_summary.json"
        rp = sens_dir / f"run_info_real_fully_aided_sensitivity_{sens}.json"
        mp = sens_dir / f"real_fully_aided_sensitivity_{sens}_metrics.csv"
        if not sp.exists():
            check(f"sensitivity_{label}_present", False, "missing"); continue
        ss = load(sp); sr = load(rp); srows = csv_rows(mp)
        sens_R = {r["sequence"]: np.asarray(r["R"], dtype=float) for r in ss["per_sequence"]}
        structure_ok = True
        for seq, R in sens_R.items():
            R0 = prim_R[seq]
            if sens == "s1_diag_r":
                structure_ok &= bool(np.allclose(R[:3, 3:], 0.0) and np.allclose(R[3:, :3], 0.0)
                                     and np.allclose(R[:3, :3], R0[:3, :3]) and np.allclose(R[3:, 3:], R0[3:, 3:]))
            else:
                structure_ok &= bool(np.allclose(R[:3, :3], R0[:3, :3]) and np.allclose(R[:3, 3:], R0[:3, 3:])
                                     and np.allclose(R[3:, 3:], R0[3:, 3:] * 1e6) and float(np.linalg.eigvalsh(R).min()) > 0)
        check(f"sensitivity_{label}_run_info_compliance",
              sr["sensitivity"] == sens and sr["learned_filter_run"] is False
              and sr["conventional_only"] is True and sr["primary_claim"] is False
              and sr["analysis_status"] == f"real_pilot_conventional_sensitivity_{sens}_NOT_PRIMARY"
              and sr["s3_quality_screened_gnss"] == "omitted_per_D044"
              and sr["scheduled_d031_sensitivities"] == ["s1_diag_r", "s2_pos_only"]
              and sr["policy"]["policy_mode"] == "conventional_sensitivity_only"
              and sr["policy"]["learned_filter_run"] is False
              and sr["qualified_sequences"] == ["building02", "playground00", "street00", "street01", "street02"]
              and sr["stress_sequence"] == "building00",
              f"policy={sr['policy']['policy_mode']} learned={sr['learned_filter_run']}")
        check(f"sensitivity_{label}_summary_labels_and_structure",
              ss["analysis_status"].endswith("NOT_PRIMARY") and ss["learned_filter_run"] is False
              and ss["conventional_only"] is True and ss["primary_claim"] is False
              and ss["s3_quality_screened_gnss"] == "omitted_per_D044"
              and len(ss["per_sequence"]) == 6 and len(srows) == 6
              and all(list(r["filters"].keys()) == ["conventional"] for r in ss["per_sequence"])
              and all(abs(float(cr["rms_2d_m"]) - float(r["filters"]["conventional"]["rms_2d_m"])) < 1e-12 for r in ss["per_sequence"] for cr in srows if cr["sequence"] == r["sequence"]))
        check(f"sensitivity_{label}_R_structure", structure_ok)
        check(f"sensitivity_{label}_no_primary_or_learned_outputs",
              not (sens_dir / "real_fully_aided_summary.json").exists()
              and not (sens_dir / "real_fully_aided_metrics.csv").exists()
              and "learned" not in [f for r in ss["per_sequence"] for f in r["filters"]])
        gates = {r["sequence"]: r["filters"]["conventional"]["gate"]["pass"] for r in ss["per_sequence"]}
        gm = []
        for r in ss["per_sequence"]:
            g = M.real_aided_gate(r["filters"]["conventional"])
            if g["pass"] != r["filters"]["conventional"]["gate"]["pass"] or g["checks"] != r["filters"]["conventional"]["gate"]["checks"]:
                gm.append(r["sequence"])
        check(f"sensitivity_{label}_gates_recomputed", not gm, str(gm))
        if label == "s1":
            check("sensitivity_s1_results", gates == {"building00": False, "building02": True, "playground00": False, "street00": True, "street01": True, "street02": True}
                  and ss["qualified_conventional_gate_pass"] is False and ss["conventional_consistency_pass"] is False)
        else:
            check("sensitivity_s2_results", gates == {"building00": False, "building02": True, "playground00": True, "street00": True, "street01": True, "street02": True}
                  and ss["qualified_conventional_gate_pass"] is True and ss["conventional_consistency_pass"] is False)
        results["numbers"][f"sensitivity_{label}"] = {"gates": gates, "qualified_pass": ss["qualified_conventional_gate_pass"],
                                                       "rms2d": {r["sequence"]: r["filters"]["conventional"]["rms_2d_m"] for r in ss["per_sequence"]}}
    check("sensitivity_no_learned_or_s3_artifacts",
          not any("learned" in str(p) for p in list(REAL_S1.rglob("*.npz")) + list(REAL_S2.rglob("*.npz")))
          and not any("s3" in p.name.lower() for p in (ROOT / "artifacts/verification").glob("*s3*")))
    check("sensitivity_dirs_do_not_overwrite_primary_hashes",
          sha(REAL / "real_fully_aided_summary.json") == "602b15815af512654eb9bd4b71a88e8ed08c7f74ac1c927ab6b9f9a897c36ac5"
          and sha(REAL / "real_fully_aided_metrics.csv") == "7c15add20e94efb4143ab449945a506016ff90ca63fe8e450766f701f0662369"
          and sha(REAL / "run_info_real_fully_aided.json") == "bb7bbda967bcdbd0d1d349f956aafbf5a5cefdb8d47cc153c06402ac8f23f89d")


def probe_m13_closure() -> None:
    rp = (ROOT / "verification/scripts/run_real_pilot.py").read_text()
    cw = (ROOT / "verification/scripts/consistency_windows.py").read_text()
    mm = (ROOT / "verification/scripts/mc_metrics.py").read_text()
    check("m13_code_notes_active",
          "pending_Gate_C" not in rp and "D049" in rp
          and "not in force" not in cw and "active v0.6" in cw
          and "proposed D039" not in mm and "D039 equivalence rule is active" in mm)
    check("m13_legacy_note_documented_for_supersession",
          "superseded" in mm and "671960ef" in mm and "D049" in mm
          and "no result values " in mm and "were changed" in mm)
    s = load(REAL / "real_fully_aided_summary.json")
    check("m13_new_real_metadata_active", s["analysis_status"] == "real_pilot_fully_aided_primary_Gate_C_accepted_D049")
    r = subprocess.run([sys.executable, "-m", "pytest", "verification/tests", "-q", "-rs"], cwd=str(ROOT),
                       capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLCONFIGDIR": str(ROOT / ".cache/mpl")})
    out = r.stdout + r.stderr
    m_pass = re.search(r"(\d+) passed", out); m_skip = re.search(r"(\d+) skipped", out)
    np_ = int(m_pass.group(1)) if m_pass else -1; ns_ = int(m_skip.group(1)) if m_skip else 0
    check("gate_v_verification_tests", r.returncode == 0 and np_ >= 68 and ns_ == 1,
          f"passed={np_} skipped={ns_} :: {out.strip().splitlines()[-1] if out.strip() else ''}")
    results["numbers"]["gate_v_tests"] = {"passed": np_, "skipped": ns_}


def probe_report_accuracy() -> None:
    """m-14 closure: Gate V report text accuracy (report-only corrections, commit 62c5358)."""
    rp = ROOT / "verification/reports/verification_report.md"
    txt = rp.read_text(encoding="utf-8")
    norm = " ".join(txt.split())
    check("m14_report_hash_current",
          sha(rp) == "727975f1dea0ef3957bf170fdefe7a63100cd6d62884a95206e408b13891f33a",
          sha(rp)[:12])
    check("m14_plots_count_18", "18 PNGs" in txt and "25 PNGs" not in txt)
    check("m14_s2_attitude_0159",
          "0.0159 rad" in txt and "0.0162" not in txt
          and "0.0159" in norm)
    check("m14_nis_mean_tail_split",
          "NIS mean pass (4.5–7.5)" in txt and "NIS tail pass (≤0.005)" in txt
          and "outage full window (0.0057)" in norm and "post-outage window (0.0062)" in norm
          and "original v0.5 stronger-gate failure therefore includes this NIS-tail failure" in norm)
    check("m14_nees_factor_wording", "~2.0–3.5× above the upper" in norm and "2.3–2.6×" not in txt)
    check("m14_real_consistency_scope",
          "computed over the **qualified five only**" in norm
          and "`building00` descriptive stress is **excluded** from these aggregates" in norm
          and "`playground00` drives the NEES maximum 21420.6" in norm)
    check("m14_no_result_files_changed",
          sha(MC / "fully_aided_sim_summary.json") == "7fd58c1492d36dffd214ed438c2c82236543240cc88b6ec640a4199fe07f6ec6"
          and sha(MC / "mc_outage_summary.json") == "5135b0d56051313f52e1e2520134184d8080ae73576c6d9cdb9138008fa119b0"
          and sha(ROOT / "artifacts/verification/gate_v_summary.json") == "355a67a435b63adf6c1dfcc30a48daf10ec5ca5d5fb42483b7a5676a729b5c44")
    # only the two report md files changed in 62c5358
    files = subprocess.run(["git", "show", "--name-only", "--format=", "62c5358"], cwd=str(ROOT),
                           capture_output=True, text=True).stdout.split()
    check("m14_commit_report_only",
          set(files) == {"verification/reports/verification_report.md", "verification/reports/data_preparation_status.md"},
          str(files))


if __name__ == "__main__":
    mc_only = "--mc-only" in sys.argv
    probe_mc_metadata()
    probe_fully_aided()
    probe_outage()
    probe_consistency()
    probe_plots()
    probe_real_pilot(mc_only)
    probe_m13_closure()
    probe_report_accuracy()
    out = ROOT / "artifacts/critic/probe_gate_v_audit_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
