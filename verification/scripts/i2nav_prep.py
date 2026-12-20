#!/usr/bin/env python3
"""i2Nav-Robot real-pilot data preparation (reference-free filter inputs).

This module implements the D024/D031 measurement stream and the D023 constant
evaluation-frame alignment for the accessible six-sequence mirror subset
(D030).  It is verification code; it never modifies the navigation core.

Key rules implemented here
--------------------------
* GNSS is the OEM7 `.pos` position solution (1 Hz, positions + std only).
* Velocity is a causal backward difference of the *antenna* position:
  ``v_k = (p_k - p_{k-1}) / (t_k - t_{k-1})`` for ``k >= 1``; epoch 0 has no
  velocity and is marked invalid.  No future GNSS epoch and no reference
  velocity is ever used.  The same stream is passed to both filters.
* Lever arm ``[0, -0.07, -0.365] m`` (antenna from the ADIS16465 IMU, FRD) comes
  from the upstream ``calibration/calibration.yaml`` and is applied by the
  common filter core through ``FilterConfig.lever_arm_body``.
* A constant 6x6 R is derived from the reported `.pos` std metadata and the
  differencing geometry.  It *includes* the within-epoch position-velocity
  cross-covariance ``Cov(p_k, v_k) = diag(sigma_p^2)/dt``; the residual
  cross-time correlation (v_k shares p_{k-1} with the previous epoch) cannot be
  represented by a static R and is documented as a limitation.
* The NED origin is the first valid GNSS epoch.  The reference truth local NED
  frame is aligned by one constant translation fixed at the first common
  GNSS/truth epoch using the calibrated lever arm.  Reference truth enters only
  this evaluation-frame offset and scoring, never filter inputs or
  initialization.
* The 200 Hz incremental ADIS16465 series is decimated to 50 Hz by summing four
  consecutive increments (0.02 s) and dividing by the group interval, matching
  the 50 Hz primary model/feature configuration (M=50 = 1 s window).
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dlkf.nav.state import ReferenceFrame  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "i2nav_robot"
MANIFEST = ROOT / "data" / "manifests" / "i2nav_robot_manifest.json"
SEQUENCES = ["building00", "building02", "playground00", "street00", "street01", "street02"]
TRUTH_TYPE = {
    "building00": "MM/INS",
    "building02": "GNSS/INS",
    "playground00": "GNSS/INS",
    "street00": "GNSS/INS",
    "street01": "GNSS/INS",
    "street02": "GNSS/INS",
}
LEVER_ARM_BODY = np.array([0.0, -0.07, -0.365], dtype=float)
DOWN_SAMPLE_FACTOR = 4
PILOT_BURN_IN_S = 60.0
PILOT_DURATION_S = 300.0
R_QUANTILE = 95.0


def sha256_file(path: pathlib.Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dedupe_truth(truth: np.ndarray) -> Tuple[np.ndarray, int]:
    """Keep the last row for duplicate timestamps (street00/02 have two at t0)."""
    truth = np.asarray(truth, dtype=float)
    keep = np.ones(len(truth), dtype=bool)
    keep[:-1] &= truth[1:, 0] != truth[:-1, 0]
    return truth[keep], int((~keep).sum())


def load_raw(seq: str, raw_dir: pathlib.Path = RAW_DIR) -> Dict[str, np.ndarray]:
    root = pathlib.Path(raw_dir) / seq
    imu = np.loadtxt(root / f"{seq}_ADIS16465_IMU.txt")
    gnss = np.loadtxt(root / f"{seq}_OEM7_GNSS.pos")
    truth, n_dupes = dedupe_truth(np.loadtxt(root / f"{seq}_groundtruth.nav"))
    return {"imu": imu, "gnss": gnss, "truth": truth, "truth_duplicates_removed": n_dupes}


def downsample_imu(imu: np.ndarray, factor: int = DOWN_SAMPLE_FACTOR) -> Dict[str, Any]:
    """Decimate 200 Hz incremental ADIS16465 data to 50 Hz rates.

    Original sample k>=1 is the increment over (t_{k-1}, t_k].  A 50 Hz sample
    g>=1 is the sum of the four original increments ending at index factor*g,
    divided by that 20 ms interval, timestamped at the last original sample.
    Sample 0 is an instantaneous rate estimate using the median 200 Hz interval
    (it only ever feeds the first CNN row).
    """
    imu = np.asarray(imu, dtype=float)
    n = len(imu)
    t = imu[:, 0]
    dtheta = imu[:, 1:4]
    dvel = imu[:, 4:7]
    dt200 = float(np.median(np.diff(t)))
    n_groups = (n - 1) // factor
    T = 1 + n_groups
    t50 = np.empty(T, dtype=float)
    rates = np.empty((T, 6), dtype=float)
    # accel then gyro (FRD) for the nav API
    rates[0, 0:3] = dvel[0] / dt200
    rates[0, 3:6] = dtheta[0] / dt200
    t50[0] = t[0]
    group_dts = np.empty(n_groups, dtype=float)
    for g in range(1, T):
        end = factor * g
        prev = end - factor
        dts = t[end] - t[prev]
        group_dts[g - 1] = dts
        t50[g] = t[end]
        rates[g, 0:3] = dvel[end - factor + 1 : end + 1].sum(axis=0) / dts
        rates[g, 3:6] = dtheta[end - factor + 1 : end + 1].sum(axis=0) / dts
    dt50 = float(np.median(np.diff(t50)))
    return {
        "imu_rates": rates,
        "t_imu": t50,
        "dt_imu": dt50,
        "dt_imu_200_median": dt200,
        "rate_hz": 1.0 / dt50,
        "tt_200_leftover_samples": int(n - 1 - factor * n_groups),
        "n_200": int(n),
        "n_50": int(T),
    }


def _now_relative(t: np.ndarray, anchor: float) -> np.ndarray:
    return np.asarray(t, dtype=float) - float(anchor)


def build_gnss_stream(gnss: np.ndarray, anchor_s: float) -> Dict[str, Any]:
    """Convert geodetic GNSS positions to a causal NED PV stream.

    Reference frame origin = first GNSS epoch's geodetic position.  Velocity is
    the backward difference of the antenna positions.  No reference truth is
    accepted by this function.
    """
    gnss = np.asarray(gnss, dtype=float)
    lat_deg, lon_deg, h_m = float(gnss[0, 1]), float(gnss[0, 2]), float(gnss[0, 3])
    ref = ReferenceFrame.from_geodetic(lat_deg, lon_deg, h_m)
    lat = torch.tensor(np.deg2rad(gnss[:, 1]), dtype=torch.float64)
    lon = torch.tensor(np.deg2rad(gnss[:, 2]), dtype=torch.float64)
    h = torch.tensor(gnss[:, 3], dtype=torch.float64)
    p_ned = ref.geodetic_to_ned(lat, lon, h).numpy()
    t = _now_relative(gnss[:, 0], anchor_s)
    v_ned = np.full_like(p_ned, np.nan)
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("GNSS timestamps must be strictly increasing")
    v_ned[1:] = np.diff(p_ned, axis=0) / dt[:, None]
    pv = np.column_stack([p_ned, v_ned])
    valid = np.isfinite(pv).all(axis=1)
    valid[0] = False  # no previous GNSS epoch -> no causal velocity
    std_ned = gnss[:, 4:7].copy()  # lat/lon/alt std interpreted as local N/E/D metres
    return {
        "ref": ref,
        "origin_geodetic_deg_m": (lat_deg, lon_deg, h_m),
        "t_gnss": t,
        "gnss_pv": pv,
        "gnss_valid": valid,
        "gnss_std_ned": std_ned,
        "dt_gnss": dt,
        "p_ned_antenna": p_ned,
        "v_ned_antenna": v_ned,
        "first_valid_index": int(np.argmax(valid)),
        "sow_gnss": gnss[:, 0].copy(),
    }


def truth_at_times(
    truth: np.ndarray, t_query: np.ndarray, offset_ned: np.ndarray
) -> Dict[str, np.ndarray]:
    """Interpolate aligned reference PVA at query times (scoring only).

    Position uses the constant evaluation-frame offset; velocity and attitude
    need no translation.  Attitude uses Slerp on the ZYX (roll,pitch,yaw)
    convention R_nb = Rz(yaw) Ry(pitch) Rx(roll).
    """
    truth = np.asarray(truth, dtype=float)
    t = truth[:, 0]
    tq = np.asarray(t_query, dtype=float)
    valid = (tq >= t[0]) & (tq <= t[-1])
    tqc = np.clip(tq, t[0], t[-1])
    pos = np.column_stack([np.interp(tqc, t, truth[:, 1 + i]) for i in range(3)]) + offset_ned[None, :]
    vel = np.column_stack([np.interp(tqc, t, truth[:, 4 + i]) for i in range(3)])
    q_xyzw = Rotation.from_euler("xyz", truth[:, 7:10], degrees=True).as_quat()
    slerp = Slerp(t, Rotation.from_quat(q_xyzw))
    rot = slerp(tqc).as_matrix()
    eul = Rotation.from_matrix(rot).as_euler("xyz")  # roll, pitch, yaw [rad]
    return {
        "valid": valid,
        "t": tq,
        "pos_ned": pos,
        "vel_ned": vel,
        "rot_nb": rot,
        "euler_zyx": eul,
    }


def truth_frame_offset(
    truth: np.ndarray, gnss_t_abs: np.ndarray, p_gnss_ned: np.ndarray,
    lever_body: np.ndarray = LEVER_ARM_BODY,
) -> Dict[str, Any]:
    """Constant evaluation-frame translation from one common epoch (D023)."""
    truth = np.asarray(truth, dtype=float)
    t = truth[:, 0]
    # first GNSS epoch with truth available, at/after truth start, within 0.5 s
    cand = np.where((gnss_t_abs >= t[0] - 0.5) & (gnss_t_abs <= t[-1]))[0]
    if len(cand) == 0:
        raise ValueError("no common GNSS/truth epoch")
    j = int(cand[0])
    # ensure nearest to truth t0 if one just before is closer
    jn = int(np.argmin(np.abs(gnss_t_abs - t[0])))
    if abs(gnss_t_abs[jn] - t[0]) <= 0.5 and jn < j:
        j = jn
    t0 = float(truth[0, 0])
    rot0 = Rotation.from_euler("xyz", truth[0, 7:10], degrees=True).as_matrix()
    # truth local position at the alignment epoch
    jt = int(np.argmin(np.abs(t - float(gnss_t_abs[j]))))
    if abs(t[jt] - float(gnss_t_abs[j])) > 0.02:
        raise ValueError("no truth sample near alignment epoch")
    p_truth_local = truth[jt, 1:4]
    rot_align = Rotation.from_euler("xyz", truth[jt, 7:10], degrees=True).as_matrix()
    offset = p_gnss_ned[j] - rot_align @ np.asarray(lever_body) - p_truth_local
    return {
        "gnss_index": j,
        "gnss_time_sow": float(gnss_t_abs[j]),
        "truth_index": jt,
        "truth_time_sow": float(t[jt]),
        "truth_local_pos_at_alignment": [float(x) for x in p_truth_local],
        "truth_rot_at_alignment": rot_align.tolist(),
        "offset_ned_m": offset,
        "note": "constant evaluation-frame alignment; truth enters scoring only",
    }


def metadata_R(
    std_ned: np.ndarray, *, dt: float = 1.0, quantile: float = R_QUANTILE,
    include_cross: bool = True,
) -> Dict[str, Any]:
    """Constant 6x6 R from reported GNSS std metadata and differencing geometry.

    The within-epoch covariance of [p_k; v_k] with v_k=(p_k-p_{k-1})/dt is
    included: R_pv = diag(sigma^2)/dt and R_vv = 2 diag(sigma^2)/dt^2.  The
    cross-time correlation (v_k uses p_{k-1}) remains unmodelled.
    """
    std = np.asarray(std_ned, dtype=float)
    if std.ndim != 2 or std.shape[1] != 3:
        raise ValueError("std_ned must be (n,3)")
    sig = np.percentile(std, quantile, axis=0)
    s2 = sig ** 2
    Rpp = np.diag(s2)
    Rpv = np.diag(s2) / dt
    Rvv = np.diag(2.0 * s2 / dt ** 2)
    R = np.block([[Rpp, Rpv if include_cross else np.zeros((3, 3))],
                  [Rpv if include_cross else np.zeros((3, 3)), Rvv]])
    # symmetrise and check positive definiteness
    R = 0.5 * (R + R.T)
    eig = np.linalg.eigvalsh(R)
    if eig.min() <= 0:
        raise ValueError(f"R is not positive definite (min eig {eig.min():.3e})")
    return {
        "R": R.tolist(),
        "sigma_pos_ned_m": [float(x) for x in sig],
        "sigma_vel_ned_m_s": [float(x) for x in np.sqrt(2.0) * sig / dt],
        "dt_s": float(dt),
        "quantile": float(quantile),
        "include_within_epoch_pv_cross": bool(include_cross),
        "min_eigenvalue": float(eig.min()),
        "construction": "R_pp=diag(sigma^2), R_pv=diag(sigma^2)/dt, R_vv=2*diag(sigma^2)/dt^2",
        "limitation": "cross-time correlation of successive differenced velocities is not represented by a static R",
    }


def prepare_sequence(
    seq: str,
    *,
    pilot_duration_s: float = PILOT_DURATION_S,
    burnin_s: float = PILOT_BURN_IN_S,
    r_quantile: float = R_QUANTILE,
    raw_dir: pathlib.Path = RAW_DIR,
) -> Dict[str, Any]:
    """Load and prepare one sequence plus metadata for the real pilot."""
    raw = load_raw(seq, raw_dir=raw_dir)
    imu200 = raw["imu"]
    gnss_raw = raw["gnss"]
    truth = raw["truth"]
    anchor = float(imu200[0, 0])  # continuous GPS-time axis anchored per sequence
    ds = downsample_imu(imu200)
    t_imu = _now_relative(ds["t_imu"], anchor)
    gs = build_gnss_stream(gnss_raw, anchor)
    align = truth_frame_offset(truth, gnss_raw[:, 0], gs["p_ned_antenna"])
    truth_t = _now_relative(truth[:, 0], anchor)
    truth_rel = truth.copy()
    truth_rel[:, 0] = truth_t
    # Start the pilot at the first causal GNSS epoch whose horizontal speed
    # exceeds the data-only alignment yaw threshold (1 m/s).  Starting while the
    # robot is stationary would force an arbitrary yaw prior; starting at the
    # first moving epoch lets align_gnss_aided use the GNSS velocity heading.
    speed = np.hypot(gs["gnss_pv"][:, 3], gs["gnss_pv"][:, 4])
    moving = np.isfinite(speed) & (speed > 1.0) & gs["gnss_valid"]
    first_valid = int(np.argmax(moving)) if bool(moving.any()) else int(gs["first_valid_index"])
    gnss_valid_pilot = gs["gnss_valid"] & (np.arange(len(gs["gnss_valid"])) >= first_valid)
    gs["gnss_valid_raw"] = gs["gnss_valid"].copy()
    gs["gnss_valid"] = gnss_valid_pilot
    gs["first_valid_index_raw"] = int(gs["first_valid_index"])
    gs["first_valid_index"] = first_valid
    t_window_start = float(gs["t_gnss"][first_valid])
    t_window_end = t_window_start + float(pilot_duration_s)
    # metadata R from the pilot evaluation window (all raw GNSS epochs there)
    wmask = (gs["t_gnss"] >= t_window_start) & (gs["t_gnss"] < t_window_end)
    Rinfo = metadata_R(gs["gnss_std_ned"][wmask], dt=float(np.median(np.diff(gs["t_gnss"]))),
                       quantile=r_quantile)
    Rinfo_diag = metadata_R(gs["gnss_std_ned"][wmask], dt=float(np.median(np.diff(gs["t_gnss"]))),
                            quantile=r_quantile, include_cross=False)
    # truth at 50 Hz IMU epochs (scoring only)
    tr = truth_at_times(truth_rel, t_imu, align["offset_ned_m"])
    # analysis window intersection with truth coverage
    scoring_start = max(t_window_start + burnin_s, float(truth_t[0]))
    scoring_end = min(t_window_end, float(truth_t[-1]))
    # exact usable-window counts (after moving-start/GNSS/truth overlap)
    in_pilot = (gs["t_gnss"] >= t_window_start) & (gs["t_gnss"] < t_window_end)
    in_score_gnss = (gs["t_gnss"] >= scoring_start) & (gs["t_gnss"] < scoring_end)
    in_score_imu = (t_imu >= scoring_start) & (t_imu < scoring_end)
    in_score_truth = (truth_t >= scoring_start) & (truth_t < scoring_end)
    counts = {
        "pilot_start_abs_sow_s": float(anchor) + float(t_window_start),
        "pilot_end_abs_sow_s": float(anchor) + float(t_window_end),
        "pilot_window_duration_s": float(t_window_end - t_window_start),
        "n_gnss_in_pilot_window": int(in_pilot.sum()),
        "n_gnss_used_in_pilot_window": int((in_pilot & gs["gnss_valid"]).sum()),
        "n_truth_in_pilot_window": int(((truth_t >= t_window_start) & (truth_t < t_window_end)).sum()),
        "scoring_window_duration_s": float(scoring_end - scoring_start),
        "n_imu_50hz_scored": int(in_score_imu.sum()),
        "n_gnss_scored": int((in_score_gnss & gs["gnss_valid"]).sum()),
        "n_truth_200hz_scored": int(in_score_truth.sum()),
        "truth_covers_scored_window": bool(
            truth_t[0] <= scoring_start + 1e-9 and truth_t[-1] >= scoring_end - 1e-9
        ),
        "n_gnss_total": int(len(gs["t_gnss"])),
        "n_truth_total": int(len(truth_t)),
        "n_imu50_total": int(len(t_imu)),
        "full_common_overlap_s": float(
            max(
                0.0,
                min(float(truth_t[-1]), float(gs["t_gnss"][-1]), float(t_imu[-1]))
                - max(float(truth_t[0]), float(gs["t_gnss"][0]), float(t_imu[0])),
            )
        ),
    }
    return {
        "seq": seq,
        "truth_type": TRUTH_TYPE[seq],
        "gnss_reference_independence": (
            "MM/INS truth (LiDAR map matching + navigation-grade INS); GNSS is independent of truth"
            if TRUTH_TYPE[seq] == "MM/INS"
            else "GNSS/INS truth uses the OEM7 receiver and a navigation-grade IMU; the test GNSS .pos is from the same receiver"
        ),
        "anchor_sow_s": anchor,
        "imu": ds,
        "t_imu": t_imu,
        "gnss": gs,
        "gnss_raw": gnss_raw,
        "truth_raw": truth,
        "truth_rel": truth_rel,
        "truth_at_imu": tr,
        "frame_alignment": align,
        "first_valid_gnss_index": first_valid,
        "first_valid_gnss_index_raw": int(gs["first_valid_index_raw"]),
        "first_valid_gnss_time_rel": t_window_start,
        "pilot_window_rel": (t_window_start, t_window_end),
        "scoring_window_rel": (scoring_start, scoring_end),
        "pilot_burnin_s": float(burnin_s),
        "window_counts": counts,
        "R_metadata": Rinfo,
        "R_metadata_diagonal": Rinfo_diag,
        "lever_arm_body": LEVER_ARM_BODY.tolist(),
        "notes": [
            "GNSS velocity is a causal backward difference of antenna positions; epoch 0 has no velocity and is invalid.",
            "Filter NED origin = first raw GNSS epoch; truth local NED aligned by one constant translation at the first common epoch.",
            "Truth attitude uses ZYX Euler (roll,pitch,yaw) with R_nb=Rz(yaw)Ry(pitch)Rx(roll); i2Nav truth files are in degrees.",
            "Reference truth is used only for evaluation; it is not passed to build_gnss_stream or align_gnss_aided.",
        ],
    }


def save_pilot_metadata(seqs=SEQUENCES, out_path: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    out = {
        "description": "i2Nav real-pilot prepared metadata (data-only pre-work)",
        "protocol": {
            "lever_arm_body_frd_m": LEVER_ARM_BODY.tolist(),
            "imu_downsample_factor_200_to_50": DOWN_SAMPLE_FACTOR,
            "pilot_window": "first 300 s after the first causal GNSS epoch with horizontal speed > 1.0 m/s (so data-only alignment uses GNSS velocity heading)",
            "scoring_burnin_s": PILOT_BURN_IN_S,
            "R_quantile_percent": R_QUANTILE,
            "R_construction": "full 6x6 with within-epoch p-v cross-covariance; see i2nav_prep.metadata_R",
        },
        "sequences": {},
    }
    for seq in seqs:
        p = prepare_sequence(seq)
        out["sequences"][seq] = {
            "truth_type": p["truth_type"],
            "gnss_reference_independence": p["gnss_reference_independence"],
            "anchor_sow_s": p["anchor_sow_s"],
            "n_imu_200": p["imu"]["n_200"],
            "n_imu_50": p["imu"]["n_50"],
            "dt_imu_50_s": p["imu"]["dt_imu"],
            "n_gnss": int(len(p["gnss"]["t_gnss"])),
            "first_valid_gnss_index_raw_after_velocity": p["first_valid_gnss_index_raw"],
            "pilot_start_gnss_index": p["first_valid_gnss_index"],
            "pilot_start_gnss_time_rel_s": p["first_valid_gnss_time_rel"],
            "pilot_start_rule": "first causal GNSS epoch with horizontal speed > 1.0 m/s (data-only alignment yaw threshold)",
            "pilot_window_rel_s": list(p["pilot_window_rel"]),
            "scoring_window_rel_s": list(p["scoring_window_rel"]),
            "window_counts": p["window_counts"],
            "frame_alignment": {
                "gnss_index": int(p["frame_alignment"]["gnss_index"]),
                "gnss_time_sow": float(p["frame_alignment"]["gnss_time_sow"]),
                "truth_index": int(p["frame_alignment"]["truth_index"]),
                "truth_time_sow": float(p["frame_alignment"]["truth_time_sow"]),
                "truth_local_pos_at_alignment": [
                    float(x) for x in p["frame_alignment"]["truth_local_pos_at_alignment"]
                ],
                "offset_ned_m": [float(x) for x in p["frame_alignment"]["offset_ned_m"]],
            },
            "R_metadata": p["R_metadata"],
            "R_metadata_diagonal": p["R_metadata_diagonal"],
            "first_prepared_gnss_pv": p["gnss"]["gnss_pv"][p["first_valid_gnss_index"]].tolist(),
        }
    if out_path is not None:
        out_path = pathlib.Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "verification" / "i2nav_pilot_prepared_metadata.json"))
    args = ap.parse_args()
    meta = save_pilot_metadata(out_path=pathlib.Path(args.out))
    for seq, s in meta["sequences"].items():
        print(seq, "50Hz", s["n_imu_50"], "window", s["pilot_window_rel_s"],
              "sigma_pos", [round(x, 3) for x in s["R_metadata"]["sigma_pos_ned_m"]])
