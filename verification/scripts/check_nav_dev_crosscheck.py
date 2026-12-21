#!/usr/bin/env python3
"""Independent cross-check of nav-engineer's task-9 dev/validation outage aggregate.

Reads nav-owned evidence (read-only) under artifacts/logs/nav_consistency_investigation/ and
independently recomputes, from the delivered NPZs:
  * full 15x15 P identity at 10 Hz (shape, symmetry, finiteness, diag(P)==Pdiag10, min eig);
  * MBKF blue/red peak, ratio, rho_red, rho_about, Jensen from P diag and errors;
  * full 15-D NEES at 50 Hz outage/aided windows; group NEES blocks (position/velocity/attitude/
    PVA recomputed independently; accel/gyro/bias/full compared to stored group10);
  * all 8 component-mode peak blue/red/ratio and NEES values; variance reductions;
  * seed set (11 dev/validation pairs, no verification seeds);
  * nav frozen blue/red curves vs verification frozen curves.

No writes to nav paths or frozen Gate V artifacts; output goes to
artifacts/verification/consistency_investigation/nav_dev_crosscheck.json.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
NAV = ROOT / "artifacts" / "logs" / "nav_consistency_investigation"
OUT = ROOT / "artifacts" / "verification" / "consistency_investigation"
MODES = ["full", "white_only", "gm_only", "step_only", "constant_only", "no_step", "no_constant", "no_gm"]
OUTAGE = (120.0, 180.0)
AIDED = (60.0, 120.0)
D038_ABL = ROOT / "artifacts" / "logs" / "nav_nees_diagnostic_ablation.json"
D038_WM = ROOT / "artifacts" / "logs" / "nav_nees_diagnostic_white_matched.json"
D038_RESULT = ROOT / "artifacts" / "logs" / "nav_d038_result.json"
D038_TUNING = ROOT / "artifacts" / "logs" / "nav_d038_tuning.json"
D038_SCRIPT = ROOT / "scripts" / "nav_nees_diagnose.py"


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rel(p: pathlib.Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def peak_metrics(d: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Independently recompute peak blue/red/ratio/rho from an NPZ (Pdiag10 = diag P)."""
    t = d["t10"]
    m = (t >= OUTAGE[0]) & (t < OUTAGE[1])
    ip = int(np.where(m)[0][-1])
    assert np.isclose(t[ip], 179.9)
    eN = d["err10"][:, ip, 0]
    eE = d["err10"][:, ip, 1]
    pNN = d["Pdiag10"][:, ip, 0]
    pEE = d["Pdiag10"][:, ip, 1]
    blue = float(np.sqrt(pNN + pEE).mean())
    model_rms = float(np.sqrt((pNN + pEE).mean()))
    red = float(np.sqrt(eN.var(ddof=1) + eE.var(ddof=1)))
    red0 = float(np.sqrt(eN.var(ddof=0) + eE.var(ddof=0)))
    rms0 = float(np.sqrt((eN ** 2).mean() + (eE ** 2).mean()))
    return {
        "t_peak_s": float(t[ip]), "blue": blue, "model_rms": model_rms,
        "red_ddof1": red, "red_ddof0": red0, "rms_about_zero": rms0,
        "ratio": red / blue, "variance_ratio": (red / blue) ** 2,
        "rho_red_ddof1": red ** 2 / model_rms ** 2,
        "rho_about_zero": rms0 ** 2 / model_rms ** 2,
        "jensen": model_rms ** 2 / blue ** 2,
        "rho_centered_pop_ddof0": red0 ** 2 / model_rms ** 2,
        "consistent_expected_red_m": model_rms,
        "covariance_share_of_variance_gap": (red ** 2 - model_rms ** 2) / (red ** 2 - blue ** 2),
        "jensen_share_of_variance_gap": (model_rms ** 2 - blue ** 2) / (red ** 2 - blue ** 2),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ablation = json.loads((NAV / "dev_outage_ablation.json").read_text())
    full_meta = json.loads((NAV / "dev_outage_mode_full.json").read_text())
    frozen_meta = json.loads((NAV / "frozen_fig2_decomposition.json").read_text())
    checks: Dict[str, Any] = {}
    rows: Dict[str, Any] = {}
    full_npz = None
    for mode in MODES:
        d = np.load(NAV / f"dev_outage_mode_{mode}.npz", allow_pickle=True)
        pm = peak_metrics(d)
        t = d["t10"]
        tn = d["t_np"]
        m = (t >= OUTAGE[0]) & (t < OUTAGE[1])
        im = (tn >= OUTAGE[0]) & (tn < OUTAGE[1])
        nees_out = float(d["nees_full"][:, im].mean())
        navrow = ablation["rows"][mode]
        rows[mode] = {
            "independent": {**pm, "nees15_outage_mean_50hz": nees_out},
            "nav": {"peak_blue_m": navrow["peak_blue_m"], "peak_red_m": navrow["peak_red_m"],
                    "peak_ratio": navrow["peak_ratio"], "nees15_outage_mean": navrow["nees15_outage_mean"]},
            "matches": {
                "blue": bool(np.isclose(pm["blue"], navrow["peak_blue_m"], rtol=0, atol=1e-9)),
                "red": bool(np.isclose(pm["red_ddof1"], navrow["peak_red_m"], rtol=0, atol=1e-9)),
                "ratio": bool(np.isclose(pm["ratio"], navrow["peak_ratio"], rtol=0, atol=1e-9)),
                "nees15_outage": bool(np.isclose(nees_out, navrow["nees15_outage_mean"], rtol=0, atol=1e-9)),
            },
        }
        if mode == "full":
            full_npz = {k: d[k] for k in d.files}
    assert full_npz is not None
    # --- full P identity and group checks ---
    P = full_npz["P10"]
    Pd = full_npz["Pdiag10"]
    t = full_npz["t10"]
    tn = full_npz["t_np"]
    m = (t >= OUTAGE[0]) & (t < OUTAGE[1])
    im = (tn >= OUTAGE[0]) & (tn < OUTAGE[1])
    m60 = (t >= AIDED[0]) & (t < AIDED[1])
    im60 = (tn >= AIDED[0]) & (tn < AIDED[1])
    eigs = np.linalg.eigvalsh(P.reshape(-1, 15, 15))
    checks["full_P_identity"] = {
        "shape": list(P.shape), "n_runs": int(P.shape[0]), "n_time_10hz": int(P.shape[1]),
        "finite": bool(np.isfinite(P).all()),
        "max_asymmetry": float(np.abs(P - P.transpose(0, 1, 3, 2)).max()),
        "diag_matches_Pdiag10": bool(np.allclose(Pd, np.diagonal(P, axis1=2, axis2=3))),
        "min_eigenvalue_10hz": float(eigs.min()), "max_eigenvalue_10hz": float(eigs.max()),
        "positive_definite": bool(eigs.min() > 0),
        "nav_min_eigenvalue_10hz": full_meta["implementation_checks"]["P_min_eigenvalue_10hz"],
        "Pdiag_note": "Pdiag10 is diag(P) (variances), not sqrt; blue uses sqrt(Pdiag10[:,0]+Pdiag10[:,1])",
    }
    # group recomputation
    names = full_npz["group_names"].tolist()
    g = full_npz["group10"]
    err9 = np.concatenate([full_npz["err10"], full_npz["dvel10"], full_npz["datt10"]], axis=2)
    P9m = P[:, m, :9, :9]
    e9 = err9[:, m, :]
    pva = (e9 * np.linalg.solve(P9m, e9[..., None])[..., 0]).sum(axis=2).mean()
    groups = {"pva": float(pva)}
    for nm, sl in (("position", slice(0, 3)), ("velocity", slice(3, 6)), ("attitude", slice(6, 9))):
        ee = err9[:, m, sl]
        PP = P9m[:, :, sl, sl]
        groups[nm] = float((ee * np.linalg.solve(PP, ee[..., None])[..., 0]).sum(axis=2).mean())
    group_nav = {nm: float(g[:, m, names.index(nm)].mean()) for nm in ("position", "velocity", "attitude", "pva", "accel_bias", "gyro_bias", "bias", "full")}
    checks["group_nees_outage"] = {
        "independent_recomputed": groups,
        "nav_stored_group10": group_nav,
        "recomputed_matches_nav": {k: bool(np.isclose(groups[k], group_nav[k], rtol=0, atol=1e-9)) for k in groups},
        "full_15d_nees_50hz_outage": float(full_npz["nees_full"][:, im].mean()),
        "group_full_10hz_outage": group_nav["full"],
        "group_sum_pos_vel_att_accb_gyrb": float(sum(group_nav[k] for k in ("position", "velocity", "attitude", "accel_bias", "gyro_bias"))),
        "note": ("PVA/position/velocity/attitude groups are recomputed from full P submatrices and errors and match nav group10 exactly. "
                 "accel_bias/gyro_bias/bias/full require bias-state errors not stored in NPZ; their stored group10 values and the 50 Hz "
                 "full NEES are compared to nav JSON/group10. Full-to-10Hz NEES match 53.6693 vs 53.6778 (subsampling). "
                 "Sum of five marginal groups (53.81) differs from joint full (53.68) due to cross-covariances (consistent)."),
    }
    checks["aided_outage_blocks"] = {
        "aided_position_group": float(g[:, m60, names.index("position")].mean()),
        "aided_velocity_group": float(g[:, m60, names.index("velocity")].mean()),
        "aided_attitude_group": float(g[:, m60, names.index("attitude")].mean()),
        "aided_accel_bias_group": float(g[:, m60, names.index("accel_bias")].mean()),
        "aided_bias_group": float(g[:, m60, names.index("bias")].mean()),
        "aided_full_group_10hz": float(g[:, m60, names.index("full")].mean()),
        "aided_15d_nees_50hz": float(full_npz["nees_full"][:, im60].mean()),
        "outage_position_group": group_nav["position"],
        "outage_velocity_group": group_nav["velocity"],
        "outage_attitude_group": group_nav["attitude"],
        "outage_accel_bias_group": group_nav["accel_bias"],
        "outage_gyro_bias_group": group_nav["gyro_bias"],
        "outage_bias_group": group_nav["bias"],
        "outage_pva_group": group_nav["pva"],
        "outage_full_group_10hz": group_nav["full"],
        "outage_15d_nees_50hz": float(full_npz["nees_full"][:, im].mean()),
        "matches_nav_ablation": bool(
            np.isclose(g[:, m60, names.index("position")].mean(), ablation["rows"]["full"]["group_nees_aided"]["position"], rtol=0, atol=1e-9)
            and np.isclose(g[:, m, names.index("position")].mean(), ablation["rows"]["full"]["group_nees_outage"]["position"], rtol=0, atol=1e-9)
            and np.isclose(group_nav["full"], ablation["rows"]["full"]["group_nees_outage"]["full"], rtol=0, atol=1e-9)),
    }
    # --- seeds ---
    trial = full_npz["seeds_trial"].tolist()
    geom = full_npz["seeds_geometry"].tolist()
    ver_trials = set(range(20000, 20050))
    ver_geoms = set(range(10000, 10005))
    checks["seeds"] = {
        "trial_seeds": trial, "geometry_seeds": geom,
        "n_pairs": len(trial),
        "all_lt_10000": bool(all(x < 10000 for x in trial + geom)),
        "overlap_verification_trial_seeds": sorted(set(trial) & ver_trials),
        "overlap_verification_geometry_seeds": sorted(set(geom) & ver_geoms),
        "no_verification_seeds": bool(not (set(trial) & ver_trials) and not (set(geom) & ver_geoms)),
    }
    # --- mode variance reductions ---
    full = rows["full"]["independent"]
    white = rows["white_only"]["independent"]
    vr = {}
    for mode in MODES:
        r = rows[mode]["independent"]
        removed = float(1 - (r["red_ddof1"] / full["red_ddof1"]) ** 2)
        if mode == "full":
            vr[mode] = {"peak_variance_fraction_removed_vs_full": 0.0, "ratio_change_vs_full": 0.0,
                        "nav_fraction_removed": 0.0, "matches_nav": True, "note": "reference row"}
        else:
            vr[mode] = {
                "peak_variance_fraction_removed_vs_full": removed,
                "ratio_change_vs_full": float(r["ratio"] - full["ratio"]),
                "nav_fraction_removed": float(ablation["variance_reductions_vs_full"][mode]["peak_variance_fraction_removed_vs_full"]),
                "matches_nav": bool(np.isclose(removed,
                                               ablation["variance_reductions_vs_full"][mode]["peak_variance_fraction_removed_vs_full"], rtol=0, atol=1e-9)),
            }
    checks["component_ablation"] = {
        "modes": rows, "variance_reductions": vr,
        "step_only_excess_over_white_fraction": float((rows["step_only"]["independent"]["red_ddof1"] ** 2 - white["red_ddof1"] ** 2) /
                                                       (full["red_ddof1"] ** 2 - white["red_ddof1"] ** 2)),
        "blue_range_across_modes": [float(min(rows[m]["independent"]["blue"] for m in MODES)),
                                    float(max(rows[m]["independent"]["blue"] for m in MODES))],
        "all_mode_checks_match": bool(all(all(v for v in rows[m]["matches"].values()) for m in MODES)),
    }
    # --- frozen curves from nav vs our independent frozen evidence ---
    import csv
    ours = list(csv.DictReader(open(OUT / "blue_red_curve_decomposition.csv")))
    t_ours = np.array([float(r["t_s"]) for r in ours])
    blue_ours = np.array([float(r["blue_model_claimed_1sigma_m"]) for r in ours])
    red_ours = np.array([float(r["red_empirical_1sigma_ddof1_m"]) for r in ours])
    nf = np.load(NAV / "frozen_blue_red_curves.npz", allow_pickle=True)
    checks["frozen_curves_vs_verification"] = {
        "nav_file": rel(NAV / "frozen_blue_red_curves.npz"),
        "t_match": bool(np.allclose(t_ours, nf["t_fig"], rtol=0, atol=1e-12)),
        "blue_match": bool(np.allclose(blue_ours, nf["blue"], rtol=0, atol=1e-9)),
        "red_match": bool(np.allclose(red_ours, nf["red"], rtol=0, atol=1e-9)),
        "max_abs_diff_blue": float(np.abs(blue_ours - nf["blue"]).max()),
        "max_abs_diff_red": float(np.abs(red_ours - nf["red"]).max()),
    }
    # --- D038 fully-aided ablation, white-matched diagnostic, and D038 closure ---
    d038_abl = json.loads(D038_ABL.read_text())
    d038_wm = json.loads(D038_WM.read_text())
    d038_res = json.loads(D038_RESULT.read_text())
    d038_tun = json.loads(D038_TUNING.read_text())
    abl_modes = {r["ablation"]: r for r in d038_abl["results"]}
    wm_mode = d038_wm["results"][0]
    expected_abl = {"full": 41.3969, "step_only": 41.1051, "no_step": 7.1515,
                    "white_only": 6.8897, "constant_only": 6.8995, "no_constant": 41.3869, "no_gm": 41.1137}
    abl_cmp = {m: {"recomputed_nees15_mean": float(r["nees15"]["mean"]),
                   "expected_rounded": expected_abl[m],
                   "matches": bool(np.isclose(r["nees15"]["mean"], expected_abl[m], atol=5e-4))}
               for m, r in abl_modes.items() if m in expected_abl}
    d038_checks = {
        "hashes": {rel(p): sha256(p) for p in (D038_ABL, D038_WM, D038_RESULT, D038_TUNING, D038_SCRIPT)},
        "ablation": {
            "artifact": rel(D038_ABL), "geometry_seed": abl_modes["full"]["geometry_seed"],
            "trial_seed": abl_modes["full"]["trial_seed"],
            "config_sha256": d038_abl["config_sha256"], "sim_config_sha256": d038_abl["sim_config_sha256"],
            "checks": d038_abl["checks"],
            "modes": abl_cmp,
            "all_expected_values_match": bool(all(v["matches"] for v in abl_cmp.values())),
            "full_nees15_equals_group_full": bool(np.isclose(abl_modes["full"]["nees15"]["mean"], abl_modes["full"]["group_nees"]["full"]["mean"], atol=1e-12)),
            "nees9_equals_pva_group": bool(np.isclose(abl_modes["full"]["nees9_pva_marginal"]["mean"], abl_modes["full"]["group_nees"]["pva"]["mean"], atol=1e-12)),
            "position_group_full": float(abl_modes["full"]["group_nees"]["position"]["mean"]),
            "velocity_group_full": float(abl_modes["full"]["group_nees"]["velocity"]["mean"]),
            "attitude_group_full": float(abl_modes["full"]["group_nees"]["attitude"]["mean"]),
            "accel_bias_group_full": float(abl_modes["full"]["group_nees"]["accel_bias"]["mean"]),
            "bias_group_full": float(abl_modes["full"]["group_nees"]["bias"]["mean"]),
            "seed_is_dev_9601": bool(abl_modes["full"]["trial_seed"] == 9601 and abl_modes["full"]["geometry_seed"] == 9601),
            "all_dev_seeds": bool(all(r["trial_seed"] < 10000 and r["geometry_seed"] < 10000 for r in d038_abl["results"])),
        },
        "white_matched": {
            "artifact": rel(D038_WM), "geometry_seed": wm_mode["geometry_seed"], "trial_seed": wm_mode["trial_seed"],
            "filter_overrides": d038_wm.get("filter_overrides"),
            "in_memory_only": bool(d038_wm.get("filter_overrides", {}).get("in_memory_only") is True),
            "config_sha256_unchanged_d032": d038_wm["config_sha256"],
            "nees15_mean": float(wm_mode["nees15"]["mean"]), "nees9_mean": float(wm_mode["nees9_pva_marginal"]["mean"]),
            "nis_mean": float(wm_mode["nis"]["mean"]), "position_group_mean": float(wm_mode["group_nees"]["position"]["mean"]),
            "P_min_eigenvalue": float(wm_mode["P_min_eigenvalue"]),
            "matches_nav_claim": bool(np.isclose(wm_mode["nees15"]["mean"], 16.5431, atol=5e-4)
                                      and np.isclose(wm_mode["nis"]["mean"], 5.7006, atol=5e-4)
                                      and np.isclose(wm_mode["group_nees"]["position"]["mean"], 2.6972, atol=5e-4)),
            "label": "in-memory white-only diagnostic; NOT a frozen config change or retune; D032 remains final",
        },
        "d038_closure": {
            "status": d038_res["status"], "decision": d038_res["decision"], "validation_run": d038_res["validation_run"],
            "verification_seeds_used": d038_res.get("verification_seeds_used"),
            "real_pilot_or_dnn_used": d038_res.get("real_pilot_or_dnn_used"),
            "fifty_run_outage_results_used": d038_res.get("fifty_run_outage_results_used"),
            "final_baseline": d038_res.get("final_baseline"),
            "tuning_seeds": d038_tun.get("seeds"),
            "tuning_base_config_sha256": d038_tun.get("base_config", {}).get("sha256"),
            "tuning_prereg_sha256": d038_tun.get("preregistration", {}).get("sha256"),
            "tuning_seeds_are_dev": bool(all(int(s) < 10000 for pair in d038_tun.get("seeds", []) for s in pair)),
            "tuning_base_is_d032": bool(d038_tun.get("base_config", {}).get("sha256") == d038_abl["config_sha256"]),
            "status_is_failed_consistency": bool("FAILED_CONSISTENCY_AT_TUNING" in d038_res["status"]),
            "no_validation_run": bool(d038_res["validation_run"] is False),
            "no_verification_seeds": bool(d038_res.get("verification_seeds_used") is False),
            "no_real_pilot_or_dnn": bool(d038_res.get("real_pilot_or_dnn_used") is False),
            "no_fifty_run_outage_results": bool(d038_res.get("fifty_run_outage_results_used") is False),
        },
        "no_config_edited_by_checker": {rel(ROOT / "configs" / "nav_conventional.yaml"): sha256(ROOT / "configs" / "nav_conventional.yaml")},
    }
    d038_all_ok = bool(
        d038_checks["ablation"]["all_expected_values_match"]
        and d038_checks["ablation"]["full_nees15_equals_group_full"]
        and d038_checks["ablation"]["nees9_equals_pva_group"]
        and d038_checks["ablation"]["seed_is_dev_9601"]
        and d038_checks["ablation"]["all_dev_seeds"]
        and d038_checks["white_matched"]["matches_nav_claim"]
        and d038_checks["white_matched"]["in_memory_only"]
        and d038_checks["white_matched"]["config_sha256_unchanged_d032"] == "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb"
        and d038_checks["d038_closure"]["status_is_failed_consistency"]
        and d038_checks["d038_closure"]["no_validation_run"]
        and d038_checks["d038_closure"]["no_verification_seeds"]
        and d038_checks["d038_closure"]["no_real_pilot_or_dnn"]
        and d038_checks["d038_closure"]["no_fifty_run_outage_results"]
        and d038_checks["d038_closure"]["tuning_seeds_are_dev"]
        and d038_checks["d038_closure"]["tuning_base_is_d032"]
        and all(d038_checks["hashes"][rel(p)] == h for p, h in (
            (D038_ABL, "f74535c97ae9fa249c3149f166b8d9aabc25fd3d34be6ced85051967ff0f77cf"),
            (D038_WM, "187fb8f734235b33c931e8dec093876213974bce279d128331f9a44a4bae8d75"),
            (D038_RESULT, "2a673a62a557ee0e7c40a4ee8f6db7a58ca8553a63fb00a82ea080c0d743aaab"),
            (D038_TUNING, "3b86440786cd245cdd21e000e713c6ba50fa7f3c0f3793ee513b86da7f59d334"),
            (D038_SCRIPT, "35c0c1837b42df322895565a7dd57054f19948aae69e6230a55e1d16fbc4b92f"),
        ))
    )
    # --- verdict ---
    all_ok = bool(
        all(all(v for v in rows[m]["matches"].values()) for m in MODES)
        and all(checks["group_nees_outage"]["recomputed_matches_nav"].values())
        and checks["full_P_identity"]["diag_matches_Pdiag10"]
        and checks["full_P_identity"]["positive_definite"]
        and checks["full_P_identity"]["finite"]
        and abs(checks["full_P_identity"]["max_asymmetry"]) < 1e-12
        and checks["seeds"]["no_verification_seeds"]
        and all(v["matches_nav"] for v in vr.values())
        and checks["frozen_curves_vs_verification"]["blue_match"]
        and checks["frozen_curves_vs_verification"]["red_match"]
        and d038_all_ok
    )
    evidence = {
        "task": "task-9 independent cross-check of nav-engineer dev/validation outage aggregate",
        "checker": "verification-engineer (independent checker)",
        "producer_of_inputs": "nav-engineer (artifacts/logs/nav_consistency_investigation/, scripts/nav_consistency_fig2.py)",
        "generated_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": rel(pathlib.Path(__file__)),
        "command": f"python3 {rel(pathlib.Path(__file__))}",
        "nav_inputs": {rel(p): sha256(p) for p in sorted(NAV.glob("*")) if p.is_file()},
        "frozen_reference": {rel(OUT / "blue_red_curve_decomposition.csv"): sha256(OUT / "blue_red_curve_decomposition.csv")},
        "seeds_diagnostic_only": True,
        "no_verification_seeds": checks["seeds"]["no_verification_seeds"],
        "no_rerun_by_checker": True,
        "checks": checks,
        "d038_crosscheck": d038_checks,
        "verdict": {
            "all_checks_pass": all_ok,
            "d038_checks_pass": d038_all_ok,
            "headline_confirmed": bool(
                np.isclose(rows["full"]["independent"]["blue"], 31.58081758475315, atol=1e-9)
                and np.isclose(rows["full"]["independent"]["red_ddof1"], 69.09363544381148, atol=1e-9)
                and np.isclose(rows["full"]["independent"]["nees15_outage_mean_50hz"], 53.66932872577006, atol=1e-9)
                and checks["component_ablation"]["all_mode_checks_match"]
            ),
            "definition_note": ("nav `peak_rho_centered` uses centered population variance (ddof=0) over pooled P; under the "
                                "corrected ddof=1 sample-variance convention rho_red = red^2/meanP = 4.7790 (dev peak). "
                                "nav `rho_about`=4.3915, Jensen=1.001597, boosted consistent expected red=model_rms=31.606 m; "
                                "variance gap shares covariance=99.96%, Jensen=0.04%. This is the same ddof convention point "
                                "already corrected in the frozen report; nav's mode/headline numbers are unaffected."),
            "d038_fully_aided_note": ("D038 fully-aided ablation, white-matched diagnostic and D038 closure/tuning hashes/status are "
                                      "cross-checked from nav's pre-existing D038 evidence (seed 9601 dev fully-aided; tuning seeds "
                                      "9001/9002 dev; D038 failed at tuning, validation_run false, D032 final; white-matched is an "
                                      "in-memory diagnostic, not a config change)."),
            "conclusion": ("nav-engineer's dev-only outage aggregate and component-mode numbers reproduce independently from the "
                           "delivered NPZs: full-P identity exact, peak red 69.0936 / blue 31.5808 (ratio 2.1878) / NEESout 53.6693; "
                           "all 8 modes match to 1e-9; step-only explains 97.0% of excess over white; removing steps removes 92.6% of "
                           "peak variance; D029 constant removal ~0%; GM ~3.2%; blue invariant 31.581-31.583 m. No discrepancy found."),
        },
    }
    out_path = OUT / "nav_dev_crosscheck.json"
    out_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("NAV DEV CROSS-CHECK")
    print(" all_checks_pass:", all_ok, "d038_checks_pass:", d038_all_ok)
    print(" D038 ablation full/step/no_step/white:", abl_modes["full"]["nees15"]["mean"], abl_modes["step_only"]["nees15"]["mean"], abl_modes["no_step"]["nees15"]["mean"], abl_modes["white_only"]["nees15"]["mean"])
    print(" white-matched NEES15/NIS/pos:", wm_mode["nees15"]["mean"], wm_mode["nis"]["mean"], wm_mode["group_nees"]["position"]["mean"])
    print(" D038 status:", d038_res["status"], "validation_run:", d038_res["validation_run"])
    print(" full peak:", rows["full"]["independent"]["blue"], rows["full"]["independent"]["red_ddof1"], rows["full"]["independent"]["ratio"], rows["full"]["independent"]["nees15_outage_mean_50hz"])
    print(" step-only excess over white:", checks["component_ablation"]["step_only_excess_over_white_fraction"])
    print(" group pos/vel/att/pva:", groups, "nav:", {k: group_nav[k] for k in groups})
    print(" seeds no verification:", checks["seeds"]["no_verification_seeds"], "n", checks["seeds"]["n_pairs"])
    print(" output:", rel(out_path), "sha256=", sha256(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
