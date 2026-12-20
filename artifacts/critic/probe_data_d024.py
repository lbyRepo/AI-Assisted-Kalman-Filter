#!/usr/bin/env python3
"""Independent critic probes: D024/D030/D031/D036/D037 real-pilot data handling.

Checks manifest provenance/checksums, causal position-only GNSS velocity, full 6x6 R
with within-epoch p-v covariance, lever-arm sign, frame alignment, same stream for both
filters, real smoke reproduction and D037 guards/labels.

Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_data_d024.py
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))

import i2nav_prep as P  # noqa: E402
import protocol_constants as pc  # noqa: E402
from dlkf.nav.frames import dcm_to_quat, euler_zyx_to_dcm  # noqa: E402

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


MANIFEST = ROOT / "data/manifests/i2nav_robot_manifest.json"
PREP_META = ROOT / "artifacts/verification/i2nav_pilot_prepared_metadata.json"
RAW = ROOT / "data/raw/i2nav_robot"


def probe_manifest_and_checksums() -> None:
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    check("manifest_mirror_provenance",
          "hsuhernandez/Robust-MHE-Huber" in m["acquisition_source"]["repo"]
          and m["acquisition_source"]["commit"] == "a37d9815b17c517b7acbed122339d0bb27d98dbb"
          and "GNU GPL v3" in m["license"]["name"] and "academic" in m["license"]["name"].lower())
    check("manifest_official_portal_limitation",
          "access failed" in m["official_portal_status"] or "login" in m["official_portal_status"].lower())
    check("manifest_six_sequences",
          set(m["sequences_available"]) == {"building00", "building02", "playground00",
                                            "street00", "street01", "street02"}
          and "building01" in m["sequences_not_available"] and "parking00" in m["sequences_not_available"])
    check("manifest_not_downloaded",
          "F9P .pos" in m["not_downloaded"] and "ROS bags" in m["not_downloaded"])
    # verify every raw file checksum recorded in the manifest
    files = m["files"]
    entries = list(files.items()) if isinstance(files, dict) else [(e.get("path"), e) for e in files]
    checked = 0
    bad = []
    for rel, entry in entries:
        h = entry.get("sha256")
        cand = RAW / rel
        if not cand.exists():
            bad.append(f"missing {rel}")
            continue
        if sha(cand) != h:
            bad.append(f"hash {rel}")
        checked += 1
    results["numbers"]["manifest_files_checked"] = checked
    check("manifest_raw_checksums_verified", checked == 24 and not bad,
          f"checked={checked} bad={bad[:5]}")
    # raw data not tracked in git; manifest tracked
    tracked = subprocess.run(["git", "ls-files", "data/raw"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    tracked_man = subprocess.run(["git", "ls-files", "data/manifests"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    check("raw_data_gitignored_not_redistributed", tracked == "", f"tracked_raw={tracked[:80]!r}")
    check("manifests_committed", "i2nav_robot_manifest.json" in tracked_man)
    data_files = [p for p in RAW.glob("*/*") if p.suffix in (".txt", ".pos", ".nav") and "_upstream" not in str(p)]
    check("raw_data_present_for_audit", len(data_files) == 18, f"n_data_files={len(data_files)}")
    # six-sequence total duration ~9377 s
    total = sum(v["duration_s"] for v in m["sequences_available"].values())
    check("six_sequence_duration_9377s", total == 9377, f"total={total} s = {total/3600:.2f} h")


def probe_stream_and_R() -> None:
    meta = json.loads(PREP_META.read_text(encoding="utf-8"))
    seqs = meta["sequences"]
    check("six_pilots_prepared",
          set(seqs) == {"building00", "building02", "playground00", "street00", "street01", "street02"})
    check("qualified_five_and_stress",
          pc.QUALIFIED_REAL_SEQUENCES == ("building02", "playground00", "street00", "street01", "street02")
          and pc.STRESS_REAL_SEQUENCE == "building00")
    # protocol sigma table values
    expected_sigma = {
        "building00": [0.386, 0.130, 0.732], "building02": [0.076, 0.084, 0.222],
        "playground00": [0.009, 0.009, 0.027], "street00": [0.061, 0.055, 0.130],
        "street01": [0.063, 0.054, 0.159], "street02": [0.075, 0.061, 0.211],
    }
    ok_sig = True
    for s, exp in expected_sigma.items():
        got = seqs[s]["R_metadata"]["sigma_pos_ned_m"]
        ok_sig &= all(abs(got[i] - exp[i]) < 0.002 for i in range(3))
    check("protocol_R_sigma_values_match_metadata", ok_sig)
    # full 6x6 R structure: p-v within-epoch cross-covariance, PD; diagonal variant has zero cross
    R = np.asarray(seqs["street00"]["R_metadata"]["R"], dtype=float)
    Rd = np.asarray(seqs["street00"]["R_metadata_diagonal"]["R"], dtype=float)
    sig = np.asarray(seqs["street00"]["R_metadata"]["sigma_pos_ned_m"], dtype=float)
    exp_pp = np.diag(sig ** 2)
    exp_pv = np.diag(sig ** 2) / 1.0
    exp_vv = np.diag(2 * sig ** 2)
    check("R_full_within_epoch_pv",
          np.allclose(R[:3, :3], exp_pp) and np.allclose(R[:3, 3:], exp_pv)
          and np.allclose(R[3:, :3], exp_pv.T) and np.allclose(R[3:, 3:], exp_vv)
          and np.allclose(R, R.T) and np.linalg.eigvalsh(R).min() > 0)
    check("R_diagonal_sensitivity_zero_cross",
          np.allclose(Rd[:3, 3:], 0.0) and np.allclose(Rd[3:, :3], 0.0)
          and np.allclose(Rd[:3, :3], exp_pp) and np.allclose(Rd[3:, 3:], exp_vv))
    # R metadata records cross-time limitation
    check("R_cross_time_limitation_documented",
          "cross-time" in seqs["street00"]["R_metadata"]["limitation"].lower())
    # causal stream properties on the prepared metadata: epoch 0 invalid; no reference velocity input
    sig_fn = inspect.signature(P.build_gnss_stream)
    check("build_gnss_stream_has_no_truth_argument",
          not any(t in inspect.signature(P.build_gnss_stream).parameters for t in ("truth", "reference", "ref")))
    check("build_gnss_stream_docstring_no_future",
          "backward difference" in P.build_gnss_stream.__doc__)

    # recompute one real sequence independently (street00): causal velocity, decimation, lever arm
    p = P.prepare_sequence("street00")
    gs = p["gnss"]
    valid = gs["gnss_valid"]
    check("gnss_epoch0_invalid_no_velocity",
          valid[0] is False or valid[0] == np.False_ and np.isnan(gs["gnss_pv"][0, 3:]).all())
    # independently rebuild p_ned from raw GNSS and verify causal backward difference
    raw_g = p["gnss_raw"]
    ref = gs["ref"]
    lat = torch.tensor(np.deg2rad(raw_g[:, 1]), dtype=torch.float64)
    lon = torch.tensor(np.deg2rad(raw_g[:, 2]), dtype=torch.float64)
    h = torch.tensor(raw_g[:, 3], dtype=torch.float64)
    p_ned = ref.geodetic_to_ned(lat, lon, h).numpy()
    t = gs["t_gnss"]
    v_expected = np.full_like(p_ned, np.nan)
    v_expected[1:] = np.diff(p_ned, axis=0) / np.diff(t)[:, None]
    check("gnss_position_and_causal_velocity_recomputed",
          np.allclose(gs["gnss_pv"][:, :3], p_ned)
          and np.allclose(gs["gnss_pv"][1:, 3:], v_expected[1:]))
    # causality: truncating all future GNSS epochs leaves v_k for k <= cut unchanged
    k_cut = 400
    gs_cut = P.build_gnss_stream(raw_g[: k_cut + 1], p["anchor_sow_s"])
    check("gnss_velocity_causal_under_future_truncation",
          np.allclose(gs_cut["gnss_pv"][: k_cut + 1, 3:], gs["gnss_pv"][: k_cut + 1, 3:], equal_nan=True))
    # per-epoch p-v covariance is exactly what the metadata-R formula assumes
    check("velocity_noise_from_differencing",
          seqs["street00"]["R_metadata"]["construction"] == "R_pp=diag(sigma^2), R_pv=diag(sigma^2)/dt, R_vv=2*diag(sigma^2)/dt^2")
    # 200 Hz -> 50 Hz decimation: four increments summed / 20 ms
    imu = p["imu"]
    raw_imu = p["raw_imu200"] if "raw_imu200" in p else None
    # recompute directly from raw file
    raw200 = np.loadtxt(RAW / "street00/street00_ADIS16465_IMU.txt")
    t200 = raw200[:, 0]
    dt200 = np.median(np.diff(t200))
    # first 50 Hz sample 0 is instantaneous; group g uses increments (4g-3..4g)
    g = 5
    dts = t200[4 * g] - t200[4 * g - 4]
    acc_g = raw200[4 * g - 3: 4 * g + 1, 4:7].sum(axis=0) / dts
    gyr_g = raw200[4 * g - 3: 4 * g + 1, 1:4].sum(axis=0) / dts
    check("imu_decimation_200_to_50",
          np.allclose(imu["imu_rates"][g, :3], acc_g, atol=1e-12)
          and np.allclose(imu["imu_rates"][g, 3:], gyr_g, atol=1e-12)
          and abs(imu["t_imu"][g] - t200[4 * g]) < 1e-9
          and abs(imu["dt_imu"] - 0.02) < 1e-4)
    # pilot start rule: first causal GNSS epoch with speed > 1 m/s
    speed = np.hypot(gs["gnss_pv"][:, 3], gs["gnss_pv"][:, 4])
    first = int(np.argmax((speed > 1.0) & gs["gnss_valid"]))
    check("pilot_start_first_moving_epoch",
          first == p["first_valid_gnss_index"] and p["first_valid_gnss_time_rel"] == gs["t_gnss"][first])
    counts = p["window_counts"]
    check("pilot_window_and_counts",
          abs(counts["pilot_window_duration_s"] - 300.0) < 1e-9
          and abs(counts["scoring_window_duration_s"] - 240.0) < 1e-9
          and counts["n_gnss_used_in_pilot_window"] == 300
          and counts["truth_covers_scored_window"] is True,
          f"gnss_used={counts['n_gnss_used_in_pilot_window']} scored_imu={counts['n_imu_50hz_scored']}")


def probe_lever_arm_sign() -> None:
    """Verify the calibrated lever arm sign/axes against clean RTK data (building02)."""
    p = P.prepare_sequence("building02")
    gs = p["gnss"]
    align = p["frame_alignment"]
    # truth at GNSS epochs in the filter NED frame (constant evaluation offset)
    tr = P.truth_at_times(p["truth_rel"], gs["t_gnss"], np.asarray(align["offset_ned_m"]))
    valid = gs["gnss_valid"] & tr["valid"]
    gnss_p = gs["p_ned_antenna"]
    truth_p = tr["pos_ned"]
    R = tr["rot_nb"]
    lever = np.asarray(p["lever_arm_body"])
    # residual = gnss - truth_imu - R l_b ; should be ~0 for the calibrated sign
    r_cal = gnss_p - truth_p - np.einsum("nij,j->ni", R, lever)
    r_zero = gnss_p - truth_p
    r_neg = gnss_p - truth_p + np.einsum("nij,j->ni", R, lever)
    med = lambda a: float(np.median(a[valid, 2]))
    results["numbers"]["lever_arm_median_down_residual_m"] = {
        "calibrated": med(r_cal), "zero": med(r_zero), "negated": med(r_neg),
    }
    check("lever_arm_sign_and_axes_supported",
          abs(med(r_cal)) < 0.02 and abs(med(r_zero) + 0.368) < 0.05 and abs(med(r_neg) + 0.733) < 0.08,
          f"cal={med(r_cal):.3f} zero={med(r_zero):.3f} neg={med(r_neg):.3f} m")
    check("lever_arm_config_value",
          p["lever_arm_body"] == [0.0, -0.07, -0.365])


def probe_real_smoke_and_labels() -> None:
    # reproduce the D036 zero-policy smoke summary from my independent run
    outdir = ROOT / "artifacts/critic/real_smoke_street00"
    s = json.loads((outdir / "real_fully_aided_summary.json").read_text())
    conv = s["per_sequence"][0]["filters"]["conventional"]
    learn = s["per_sequence"][0]["filters"]["learned"]
    check("d036_smoke_tracking_numbers_reproduced",
          abs(conv["rms_2d_m"] - 0.119) < 0.005 and abs(conv["rms_3d_m"] - 0.203) < 0.01
          and abs(conv["velocity_rms_m_s"] - 0.043) < 0.003
          and abs(conv["attitude_rms_rad"] - 0.0325) < 0.003,
          f"2D={conv['rms_2d_m']:.4f} 3D={conv['rms_3d_m']:.4f} vel={conv['velocity_rms_m_s']:.4f} "
          f"att={conv['attitude_rms_rad']:.4f}")
    nis = conv["nis_stats"]; nees = conv["nees_stats"]
    check("d036_smoke_consistency_failure_reproduced",
          abs(nis["mean"] - 2.9449) < 0.01 and abs(nees["mean"] - 112.815) < 0.2
          and nees["fraction_above_0p999"] > 0.80,
          f"NIS={nis['mean']:.4f} NEES9={nees['mean']:.3f} tail999={nees['fraction_above_0p999']:.3f}")
    check("d036_smoke_labelled_not_gate_v",
          s["zero_policy_smoke"] is True
          and s.get("NOT_A_GATE_V_RESULT", "").startswith("zero dummy policy smoke")
          and "NOT_A_GATE_V_RESULT" in s["analysis_status"]
          and s["gate_qualified_real_pilot_outage_under_current_protocol"] is False
          and s["primary_independent_evidence"] is False)
    check("real_smoke_learned_zero_policy_diverged_not_learned_result",
          learn["rms_2d_m"] > 1000.0)
    check("real_smoke_split_gates",
          s["qualified_conventional_gate_pass"] is True
          and s["qualified_learned_gate_pass"] is False
          and s["conventional_consistency_pass"] is False
          and "correlated-reference" in s["note"])
    check("real_smoke_uses_d031_R_lever_and_d032_baseline",
          np.allclose(np.asarray(s["per_sequence"][0]["R"])[:3, 3:], np.asarray(s["per_sequence"][0]["R"])[:3, 3:].T)
          and s["per_sequence"][0]["lever_arm_body"] == [0.0, -0.07, -0.365]
          and np.allclose(np.asarray(s["per_sequence"][0]["R"])[:3, 3:],
                          (np.diag(np.asarray(s["per_sequence"][0]["R_sigma_pos_ned_m"]) ** 2))))
    # D037 labels/notes in run_info
    ri = json.loads((outdir / "run_info_real_fully_aided.json").read_text())
    check("real_run_info_d037_labels",
          ri["gate_qualified_real_pilot_outage_under_current_protocol"] is False
          and ri["exploratory_d037_b"] is False
          and "D037: no gate-qualified real-pilot outage" in " ".join(ri["notes"])
          and "correlated-reference" in " ".join(ri["notes"]))
    # D030/D031 caveats in protocol text
    proto = (ROOT / "verification/protocol.md").read_text(encoding="utf-8")
    check("protocol_real_caveats",
          "correlated-reference caveat" in proto and "building00" in proto
          and "backward difference" in proto and "within-epoch p–v cross-covariance" in proto)


def probe_same_stream_for_filters() -> None:
    src = (ROOT / "verification/scripts/run_real_pilot.py").read_text(encoding="utf-8")
    # both filters receive the same arrays, same init, same R/lever
    check("real_runner_same_stream_init",
          "run_conventional(\n        imu_t, p[\"imu\"][\"dt_imu\"], gnss_t, valid_t, valid_t, init.state, d[\"conv_cfg\"]" in src
          and "run_learned(\n            imu_t, p[\"imu\"][\"dt_imu\"], gnss_t, valid_t, valid_t, policy, init.state, None" in src)
    check("real_runner_R_lever_override_identical",
          'conv_cfg = dataclasses.replace(\n        conv_base, R=R.tolist(), lever_arm_body=lever\n    )' in src
          and 'learned_cfg = dataclasses.replace(\n        learned_base, R=R.tolist(), lever_arm_body=lever, track_covariance=False\n    )' in src)
    check("real_runner_no_reference_velocity_in_stream",
          "truth" not in inspect.signature(P.build_gnss_stream).parameters
          and "gnss_pv" in src and "v_ned_antenna" in (ROOT / "verification/scripts/i2nav_prep.py").read_text())
    # no position-only / interface change in learned path: same 6-D measurement
    check("real_runner_learned_6D_interface_unchanged",
          "run_learned(" in src and "valid_t, valid_t" in src)


if __name__ == "__main__":
    probe_manifest_and_checksums()
    probe_stream_and_R()
    probe_lever_arm_sign()
    probe_real_smoke_and_labels()
    probe_same_stream_for_filters()
    out = ROOT / "artifacts/critic/probe_data_d024_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
