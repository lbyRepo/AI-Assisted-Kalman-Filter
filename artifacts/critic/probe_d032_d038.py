#!/usr/bin/env python3
"""Independent critic probes: D032 baseline fairness, D038 pre-registered regrid
(failure/fallback), preserved NEES failure, and independent NEES/NIS recomputation.

Dev seeds only (<10,000; no verification seeds). Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_d032_d038.py
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, run_conventional, simulate  # noqa: E402
from dlkf.nav.frames import quat_to_dcm, rotvec_from_quat, quat_mul, quat_conj  # noqa: E402
from dlkf.nav.state import ReferenceFrame  # noqa: E402

D = torch.float64
results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def sha(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p: pathlib.Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


LOG = ROOT / "artifacts/logs"
FORBIDDEN = set(range(10000, 10005)) | set(range(20000, 20050))


def probe_hashes() -> None:
    cfg = ROOT / "configs/nav_conventional.yaml"
    check("d032_config_sha", sha(cfg) == "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb",
          sha(cfg))
    expected = {
        "nav_baseline_regrid_prereg.json": "21ff8a6962c4434a2089a271f5497e019fd1065ad52c473769d0ccd866ffc854",
        "nav_baseline_regrid_tuning.json": "8b5b6e3dd5347b21ee56b5670196df35edb4d3ecdf38a2a94a2ca52e94e89365",
        "nav_baseline_regrid_validation.json": "8b09e2d9a31a476ab19d82b974cd582051bc2e8e10ffd3a60b35359c0f0733cf",
        "nav_baseline_regrid_frozen.json": "358ed1f979605bbe5c9c1e2895058a729931c427aad3f54dca4029d8480e758d",
        "nav_d038_prereg.json": "0ca9f2e31b0786e2c5475cff24843ed57848fecd4ca941e5081329fbaec37bc9",
        "nav_d038_tuning.json": "3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334",
        "nav_d038_result.json": "2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab",
        "nav_nees_nis_evidence.json": "91a576d34be28c04e2b1d55a3b17312df39ea8d9b0b8aec7bf6f62c3fe212bc8",
        "nav_nees_diagnostic_frozen.json": "e9e5c128a66f17df3dc5e329832ffb15521228ee380fa4a129ff79e44253080e",
        "nav_nees_diagnostic_ablation.json": "f74535c97ae9fa249c3149f166b8d9aabc25fd3d34be6ced85051967ff0f77cf",
        "nav_nees_diagnostic_white_matched.json": "187fb8f734235b33c931e8dec093876213974bce279d128331f9a44a4bae8d75",
    }
    for fname, h in expected.items():
        p = LOG / fname
        check(f"sha_{fname}", p.exists() and sha(p) == h, sha(p)[:16] if p.exists() else "MISSING")
    check("d038_no_validation_artifact", not (LOG / "nav_d038_validation.json").exists())
    check("d032_prereg_sidecar", (LOG / "nav_baseline_regrid_prereg.sha256").exists())
    check("d038_prereg_sidecar", (LOG / "nav_d038_prereg.sha256").exists())
    # sidecar content matches file hash
    for side, target in (("nav_baseline_regrid_prereg.sha256", "nav_baseline_regrid_prereg.json"),
                         ("nav_d038_prereg.sha256", "nav_d038_prereg.json")):
        sp = LOG / side
        h = sha(LOG / target)
        check(f"sidecar_{side}", h in sp.read_text(encoding="utf-8"), f"file={h[:16]}")


def probe_d038() -> None:
    pr = load(LOG / "nav_d038_prereg.json")
    tu = load(LOG / "nav_d038_tuning.json")
    re = load(LOG / "nav_d038_result.json")
    # hashes of candidate grid
    grid_hash = hashlib.sha256(json.dumps(pr["candidates"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check("d038_grid_hash", grid_hash == pr["candidate_grid_sha256"] == "c288bb626889e6d7c1836158e380f3956d26ab7d422fd1a75d749a991847a222",
          grid_hash[:16])
    check("d038_prereg_created_before_tuning",
          pr["created_utc"] < tu["created_utc"] < re["record_created_utc"],
          f"{pr['created_utc']} < {tu['created_utc']} < {re['record_created_utc']}")
    # seed policy: dev only
    seeds = pr["seeds"]
    allseeds = [s for pair in seeds["tuning"] + seeds["validation"] for s in pair]
    check("d038_dev_seeds_only", all(s < 10000 and s not in FORBIDDEN for s in allseeds),
          f"tuning={seeds['tuning']} validation={seeds['validation']}")
    check("d038_12_candidates_15state", len(pr["candidates"]) == 12 and all(
        "state" not in c or "15" in str(c.get("state", "15")) for c in pr["candidates"]))
    # pre-registered rules present
    sel = pr["selection"]
    check("d038_prereg_rules_present",
          all(k in sel for k in ("stage1_tuning", "incumbent_protection", "tie_break", "stage2_validation_set", "final_freeze", "fallback")))
    # recompute pooled consistency from per-seed rows
    rows = tu["per_seed_rows"]
    labels = [c["label"] for c in pr["candidates"]]
    for lab in labels:
        rr = [r for r in rows if r["candidate"] == lab]
        if not rr:
            check(f"d038_rows_{lab}", False, "no rows")
            continue
        nis_n = sum(r["consistency"]["nis_n"] for r in rr)
        nis_mean = sum(r["consistency"]["nis_mean"] * r["consistency"]["nis_n"] for r in rr) / nis_n
        nis_tail = sum(r["consistency"]["nis_tail_fraction"] * r["consistency"]["nis_n"] for r in rr) / nis_n
        n15 = sum(r["consistency"]["nees15_n"] for r in rr)
        n15_mean = sum(r["consistency"]["nees15_mean"] * r["consistency"]["nees15_n"] for r in rr) / n15
        n15_tail = sum(r["consistency"]["nees15_tail_fraction"] * r["consistency"]["nees15_n"] for r in rr) / n15
        agg = tu["aggregate"]["consistency"][lab]
        ok = (abs(agg["nis"]["mean"] - nis_mean) < 1e-9 and abs(agg["nis"]["tail_fraction"] - nis_tail) < 1e-9
              and abs(agg["nees15"]["mean"] - n15_mean) < 1e-9 and abs(agg["nees15"]["tail_fraction"] - n15_tail) < 1e-9)
        if not ok:
            check(f"d038_pool_recompute_{lab}", False,
                  f"recomp={nis_mean:.4f}/{nis_tail:.5f}/{n15_mean:.4f}/{n15_tail:.5f} "
                  f"json={agg['nis']['mean']:.4f}/{agg['nis']['tail_fraction']:.5f}/{agg['nees15']['mean']:.4f}/{agg['nees15']['tail_fraction']:.5f}")
    check("d038_pool_recompute_all", True)
    # eligibility per pre-registered bands, recomputed from raw per-seed rows
    nis_lo, nis_hi = pr["consistency_gate"]["nis"]["mean_range"]
    nees_lo, nees_hi = pr["consistency_gate"]["nees15"]["mean_range"]
    tail_max = pr["consistency_gate"]["nis"]["tail_fraction_max"]
    recomputed_eligible = []
    for lab in labels:
        rr = [r for r in rows if r["candidate"] == lab]
        nis_n = sum(r["consistency"]["nis_n"] for r in rr)
        nis_mean = sum(r["consistency"]["nis_mean"] * r["consistency"]["nis_n"] for r in rr) / nis_n
        nis_tail = sum(r["consistency"]["nis_tail_fraction"] * r["consistency"]["nis_n"] for r in rr) / nis_n
        n15 = sum(r["consistency"]["nees15_n"] for r in rr)
        n15_mean = sum(r["consistency"]["nees15_mean"] * r["consistency"]["nees15_n"] for r in rr) / n15
        n15_tail = sum(r["consistency"]["nees15_tail_fraction"] * r["consistency"]["nees15_n"] for r in rr) / n15
        if (nis_lo <= nis_mean <= nis_hi and nis_tail <= tail_max
                and nees_lo <= n15_mean <= nees_hi and n15_tail <= tail_max):
            recomputed_eligible.append(lab)
    check("d038_no_candidate_eligible", len(recomputed_eligible) == 0 and tu["selection"]["eligible"] == []
          and tu["selection"]["tuning_finalist"] is None and tu["selection"]["validation_candidates"] == [],
          f"recomputed_eligible={recomputed_eligible}")
    check("d038_pd_and_finite_all_rows",
          all(r["consistency"].get("P_min_eigenvalue", 0) > 0 and r["consistency"].get("P_finite", False) for r in rows))
    # result record flags
    check("d038_no_validation_and_d032_preserved",
          re["validation_run"] is False and re["validation_artifact_exists"] is False
          and re["validation_candidates"] == []
          and re["verification_seeds_used"] is False and re["real_pilot_or_dnn_used"] is False
          and re["fifty_run_outage_results_used"] is False
          and re["final_baseline"]["sha256"] == "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb")
    # preserved ablation numbers
    abl = re["implementation_diagnosis"]["ablation_9601_300s"]
    check("d038_ablation_numbers_preserved",
          abs(abl["full"]["nees15"] - 41.397) < 1e-3 and abs(abl["step_only"]["nees15"] - 41.105) < 1e-3
          and abs(abl["no_step"]["nees15"] - 7.151) < 1e-3)
    # tuning outage degradation numbers quoted in decisions
    agg_out = tu["aggregate"]["outage"]
    means = {lab: agg_out[lab]["mean_outage_2d_rms_m"] for lab in labels}
    check("d038_outage_means_quoted",
          abs(means["d032_incumbent"] - 14.693) < 2e-3 and abs(means["q_bias_x10_both"] - 21.529) < 2e-3
          and abs(means["q_bias_x30_both"] - 27.559) < 2e-3 and abs(means["q_bias_a15_g3"] - 16.447) < 2e-3,
          f"inc={means['d032_incumbent']:.3f} a15g3={means['q_bias_a15_g3']:.3f} "
          f"x10={means['q_bias_x10_both']:.3f} x30={means['q_bias_x30_both']:.3f}")
    results["numbers"]["d038_outage_means_tuning"] = {k: float(v) for k, v in means.items()}
    # git order: pre-reg approval commit is ancestor of tuning failure commit
    def git(args):
        return subprocess.run(["git"] + args, cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", "c5edc32", "31f900c"], cwd=str(ROOT))
    check("d038_git_order_approval_before_failure", anc.returncode == 0)
    # source has no verification-seed constants
    src = (ROOT / "scripts/nav_d038_regrid.py").read_text(encoding="utf-8")
    check("d038_script_no_verification_seed_use",
          "20000" not in src and "10000" not in src and "FORBIDDEN" not in src)


def probe_d032() -> None:
    pr = load(LOG / "nav_baseline_regrid_prereg.json")
    tu = load(LOG / "nav_baseline_regrid_tuning.json")
    va = load(LOG / "nav_baseline_regrid_validation.json")
    fr = load(LOG / "nav_baseline_regrid_frozen.json")
    grid_hash = hashlib.sha256(json.dumps(pr["candidates"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check("d032_grid_hash", grid_hash == pr["candidate_grid_sha256"] == "2e72f9338e6a44351a31688dca3f501bb302ca2bc93424a1fdc2cf7daad20b29",
          grid_hash[:16])
    check("d032_timestamps_order",
          pr["created_utc"] < tu["created_utc"] < va["created_utc"] < fr["frozen_utc"],
          f"{pr['created_utc']} < {tu['created_utc']} < {va['created_utc']} < {fr['frozen_utc']}")
    allseeds = [s for pair in pr["seeds"]["tuning"] + pr["seeds"]["validation"] for s in pair]
    check("d032_dev_seeds_only", all(s < 10000 and s not in FORBIDDEN for s in allseeds),
          f"tuning={pr['seeds']['tuning']} validation={pr['seeds']['validation']}")
    # recompute tuning eligibility and selection
    agg = tu["selection"]["per_candidate_aggregate"]
    band = tu["selection"]["eligibility_band"]
    eligible = [lab for lab, a in agg.items()
                if band[0] <= a["nis_mean_used_mean"] <= band[1]]
    check("d032_eligible_matches", set(eligible) == set(tu["selection"]["eligible"]),
          f"recomputed={sorted(eligible)} json={tu['selection']['eligible']}")
    m_star = min(agg[l]["outage_2d_rms_m_mean"] for l in eligible)
    inc_m = agg["q_incumbent_a1e4_g30"]["outage_2d_rms_m_mean"]
    p0 = agg["p0_x4"]["outage_2d_rms_m_mean"]
    top = [l for l in eligible if agg[l]["outage_2d_rms_m_mean"] <= 1.02 * m_star]
    check("d032_p0x4_tuning_selection",
          abs(p0 - 11.882) < 0.01 and abs(inc_m - 14.693) < 0.01 and p0 <= 1.02 * m_star and inc_m > 1.02 * m_star
          and "p0_x4" in top and abs(m_star - p0) < 1e-9,
          f"m_star={m_star:.3f} p0_x4={p0:.3f} incumbent={inc_m:.3f} top={top}")
    # validation confirmation failure
    cc = va["confirmation_checks"]
    check("d032_validation_confirmation_failed",
          cc["validation_mean_2d_outage_lower"] is False
          and cc["at_least_4_of_5_seeds_2d_outage_lower"] is False
          and va["final_candidate"] == "q_incumbent_a1e4_g30"
          and "incumbent retained" in va["outcome"],
          f"checks={cc} final={va['final_candidate']}")
    # quoted validation numbers
    check("d032_validation_numbers_quoted",
          abs(va["aggregate"]["p0_x4"]["outage_2d_rms_m_mean"] - 24.544) < 0.01
          and abs(va["aggregate"]["q_incumbent_a1e4_g30"]["outage_2d_rms_m_mean"] - 23.525) < 0.01,
          f"p0_x4={va['aggregate']['p0_x4']['outage_2d_rms_m_mean']:.3f} "
          f"inc={va['aggregate']['q_incumbent_a1e4_g30']['outage_2d_rms_m_mean']:.3f}")
    check("d032_frozen_config_unchanged",
          fr["final_selected_candidate"] == "q_incumbent_a1e4_g30"
          and fr["final_config"]["sha256"] == "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb"
          and fr["final_config"]["unchanged_since_prereg"] is True)
    src = (ROOT / "scripts/nav_baseline_regrid_d029.py").read_text(encoding="utf-8")
    check("d032_script_no_verification_seed_use",
          "20000" not in src and "10000" not in src and "FORBIDDEN" not in src)
    results["numbers"]["d032"] = {"incumbent_outage": inc_m, "p0_x4_tuning_outage": p0,
                                  "p0_x4_validation_outage": va["aggregate"]["p0_x4"]["outage_2d_rms_m_mean"],
                                  "incumbent_validation_outage": va["aggregate"]["q_incumbent_a1e4_g30"]["outage_2d_rms_m_mean"]}


# ---------------------------------------------------------------------------
# Independent NEES/NIS recomputation (conventional only; dev seeds)
# ---------------------------------------------------------------------------
def recompute_consistency(geom: int, seed: int, duration: float, start_s: float = 60.0,
                          end_s: float | None = None, subsample: float | None = None):
    sc = SimConfig.from_yaml(ROOT / "configs/sim_mixed.yaml")
    sc.trajectory.duration_s = duration
    sc.trajectory.start_time_s = 0.0
    sc.gnss.outages = []  # fully aided
    ds = simulate(sc, seed=seed, geometry_seed=geom)
    fc = FilterConfig.from_yaml(ROOT / "configs/nav_conventional.yaml")
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    rc = run_conventional(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu,
        torch.as_tensor(ds.gnss_pv, dtype=D)[None], torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None],
        torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None], init.state, fc, ds.reference,
        t_imu=torch.as_tensor(ds.t_imu, dtype=D), t_gnss=torch.as_tensor(ds.t_gnss, dtype=D),
        P_init=init.P[None], start_imu_index=init.imu_index, store_features=False,
        store_covariance=True,
    )
    start = int(init.imu_index)
    t = rc.t_imu.double()
    # errors true - estimate (frozen convention)
    truth_p = torch.as_tensor(ds.truth_p_ned_imu, dtype=D)[start:]
    truth_v = torch.as_tensor(ds.truth_v_ned_imu, dtype=D)[start:]
    truth_q = torch.as_tensor(ds.truth_q_imu, dtype=D)[start:]
    dp = truth_p - rc.p_ned[0]
    dv = truth_v - rc.v_ned[0]
    R_t = quat_to_dcm(truth_q); R_h = quat_to_dcm(rc.q_nb[0])
    dpsi = rotvec_from_quat(quat_mul(truth_q, quat_conj(rc.q_nb[0])))
    dba = torch.as_tensor(ds.bias_a_total, dtype=D)[start:] - rc.b_a[0]
    dbg = torch.as_tensor(ds.bias_g_total, dtype=D)[start:] - rc.b_g[0]
    x = torch.cat([dp, dv, dpsi, dba, dbg], dim=-1)
    P = rc.P_hist[0][:, :15, :15].double()
    P = 0.5 * (P + P.transpose(-1, -2))
    nees = torch.sum(x * torch.linalg.solve(P, x.unsqueeze(-1)).squeeze(-1), dim=-1).numpy()
    x9 = x[:, :9]
    P9 = P[:, :9, :9]
    nees9 = torch.sum(x9 * torch.linalg.solve(P9, x9.unsqueeze(-1)).squeeze(-1), dim=-1).numpy()
    t_np = t.numpy()
    end_s = float(duration) if end_s is None else float(end_s)
    m = (t_np >= start_s) & (t_np < end_s)
    if subsample is not None:
        # sample the exact grid t = start_s + k*subsample within [start_s, end_s)
        grid = np.arange(start_s, end_s - 1e-9, subsample)
        sel = np.array([int(np.argmin(np.abs(t_np - g))) for g in grid])
        mask = np.zeros_like(m); mask[sel] = True
        m = mask
    nis = rc.updates["nis"][0].cpu().numpy()
    used = rc.updates["used"][0].cpu().numpy()
    m_nis = used & (torch.as_tensor(ds.t_gnss, dtype=D).numpy() >= start_s) & np.isfinite(nis)
    nis_vals = nis[m_nis]
    m_nis_all = used & np.isfinite(nis)
    nis_all = nis[m_nis_all]
    Pmin = float(torch.linalg.eigvalsh(P).min())
    return {
        "geom": geom, "seed": seed, "duration": duration,
        "nees15_n": int(m.sum()), "nees15_mean": float(nees[m].mean()),
        "nees15_tail": float((nees[m] > 37.697).mean()),
        "nees9_n": int(m.sum()), "nees9_mean": float(nees9[m].mean()),
        "nees9_tail": float((nees9[m] > 27.877).mean()),
        "nis_n": int(nis_vals.size), "nis_mean": float(nis_vals.mean()),
        "nis_n_all": int(nis_all.size), "nis_mean_all": float(nis_all.mean()),
        "nis_tail": float((nis_vals > 22.458).mean()),
        "P_min_eig": Pmin,
    }


def probe_nees_recompute() -> None:
    # 120 s method check: seed 9601/9601, 30-110 s at 0.5 s sampling.
    # nav evidence: 160 samples (30.0..109.5, excludes 110.0) -> 15.50; verification:
    # 161 samples (30.0..110.0 inclusive) -> 15.67; both use NIS over all 121 used updates -> 5.688.
    r120 = recompute_consistency(9601, 9601, 120.0, start_s=30.0, end_s=110.0, subsample=0.5)
    r120i = recompute_consistency(9601, 9601, 120.0, start_s=30.0, end_s=110.5, subsample=0.5)
    check("nees_120s_9601_method_reconciled",
          r120["nees15_n"] == 160 and r120i["nees15_n"] == 161
          and abs(r120["nees15_mean"] - 15.50) < 0.05 and abs(r120i["nees15_mean"] - 15.67) < 0.05
          and abs(r120["nis_mean_all"] - 5.688) < 0.01 and abs(r120i["nis_mean_all"] - 5.688) < 0.01
          and r120["nis_n_all"] == 121,
          f"160-sample NEES={r120['nees15_mean']:.3f} (nav 15.50); 161-sample={r120i['nees15_mean']:.3f} "
          f"(verif 15.67); NIS(all 121)={r120['nis_mean_all']:.3f}")
    results["numbers"]["nees_120s_9601"] = {"excl_110_160": r120, "incl_110_161": r120i}
    # 300 s fully aided dev seeds matching D038 diagnostic
    r9601 = recompute_consistency(9601, 9601, 300.0)
    r9004 = recompute_consistency(9004, 9304, 300.0)
    r9005 = recompute_consistency(9005, 9305, 300.0)
    results["numbers"]["nees_300s"] = {"9601": r9601, "9004": r9004, "9005": r9005}
    check("nees_300s_9601_matches_D038",
          abs(r9601["nees15_mean"] - 41.40) < 0.3 and abs(r9601["nees9_mean"] - 17.23) < 0.2
          and abs(r9601["nis_mean"] - 6.34) < 0.05,
          f"NEES15={r9601['nees15_mean']:.3f} NEES9={r9601['nees9_mean']:.3f} NIS={r9601['nis_mean']:.3f}")
    check("nees_300s_9004_matches_D038",
          abs(r9004["nees15_mean"] - 62.21) < 0.4 and abs(r9004["nees9_mean"] - 28.60) < 0.25
          and abs(r9004["nis_mean"] - 7.26) < 0.05,
          f"NEES15={r9004['nees15_mean']:.3f} NEES9={r9004['nees9_mean']:.3f} NIS={r9004['nis_mean']:.3f}")
    check("nees_300s_9005_matches_D038",
          abs(r9005["nees15_mean"] - 31.44) < 0.3 and abs(r9005["nees9_mean"] - 14.02) < 0.2
          and abs(r9005["nis_mean"] - 6.51) < 0.05,
          f"NEES15={r9005['nees15_mean']:.3f} NEES9={r9005['nees9_mean']:.3f} NIS={r9005['nis_mean']:.3f}")
    check("nees_all_PD",
          min(r9601["P_min_eig"], r9004["P_min_eig"], r9005["P_min_eig"]) > 0)
    # compare with nav_nees_diagnostic_frozen.json
    nav = load(LOG / "nav_nees_diagnostic_frozen.json")
    by = {(r["geometry_seed"], r["trial_seed"]): r for r in nav["results"] if r["ablation"] == "full" and r["duration_s"] == 300.0}
    check("nav_nees_json_matches_recompute",
          abs(by[(9601, 9601)]["nees15"]["mean"] - r9601["nees15_mean"]) < 0.1
          and abs(by[(9004, 9304)]["nees15"]["mean"] - r9004["nees15_mean"]) < 0.1,
          f"nav9601={by[(9601,9601)]['nees15']['mean']:.3f} recomp={r9601['nees15_mean']:.3f}")


if __name__ == "__main__":
    probe_hashes()
    probe_d038()
    probe_d032()
    probe_nees_recompute()
    out = ROOT / "artifacts/critic/probe_d032_d038_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
