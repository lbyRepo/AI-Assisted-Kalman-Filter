#!/usr/bin/env python3
"""Data sanity audit for the i2Nav-Robot mirror subset (verification pre-work).

Audits, per available sequence:
  * raw file formats, row/column counts, time ranges, sampling rates and gaps;
  * IMU incremental units -> rates, axis/gravity check against reference PVA;
  * GNSS position quality fields, availability gaps, outlier incidence against
    the reference (audit only; never used as filter input);
  * reference PVA consistency (position vs velocity, attitude/heading), truth
    type (MM/INS vs GNSS/INS) and GNSS/reference independence;
  * constant frame alignment (D023): first valid GNSS epoch as NED origin, first
    common GNSS/truth epoch for the single translation constant, lever arm from
    the upstream calibration file, and residual/trend diagnostics;
  * candidate fully-aided pilot windows selected from measurement metadata only.

Writes `data/manifests/i2nav_robot_audit.json` and a compact CSV summary.  No
filter results are produced here; this is data-only pre-work.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dlkf.nav.frames import normal_gravity_ned  # noqa: E402
from dlkf.nav.state import ReferenceFrame  # noqa: E402

RAW = ROOT / "data" / "raw" / "i2nav_robot"
MANIFEST = ROOT / "data" / "manifests" / "i2nav_robot_manifest.json"
OUT = ROOT / "data" / "manifests" / "i2nav_robot_audit.json"

# Calibration (upstream calibration/calibration.yaml): GNSS antenna position in
# ADIS16465 FRD body axes.
LEVER_BODY = np.array([0.0, -0.07, -0.365], dtype=float)
SEQUENCES = ["building00", "building02", "playground00", "street00", "street01", "street02"]
TRUTH_TYPE = {
    "building00": "MM/INS",
    "building02": "GNSS/INS",
    "playground00": "GNSS/INS",
    "street00": "GNSS/INS",
    "street01": "GNSS/INS",
    "street02": "GNSS/INS",
}


def pct(x, qs):
    return [float(v) for v in np.percentile(np.asarray(x, dtype=float), qs)]


def timing_stats(t):
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    med = float(np.median(dt))
    gaps = []
    if len(dt):
        idx = np.where(dt > 1.5 * med)[0]
        # merge consecutive large gaps into intervals
        if len(idx):
            start = idx[0]
            prev = idx[0]
            for k in idx[1:]:
                if k == prev + 1:
                    prev = k
                else:
                    gaps.append([float(t[start]), float(t[prev + 1]), float(t[prev + 1] - t[start])])
                    start = k
                    prev = k
            gaps.append([float(t[start]), float(t[prev + 1]), float(t[prev + 1] - t[start])])
    return {
        "n": int(len(t)),
        "t0": float(t[0]),
        "t1": float(t[-1]),
        "duration_s": float(t[-1] - t[0]),
        "dt_median": med,
        "dt_mean": float(np.mean(dt)) if len(dt) else None,
        "dt_p01_p50_p99": pct(dt, [1, 50, 99]),
        "dt_min": float(dt.min()) if len(dt) else None,
        "dt_max": float(dt.max()) if len(dt) else None,
        "rate_hz_from_median": 1.0 / med if med > 0 else None,
        "n_gaps_gt_1.5x": int(len(np.where(dt > 1.5 * med)[0])) if len(dt) else 0,
        "gaps": gaps[:50],
        "n_gaps": len(gaps),
        "monotonic": bool(np.all(dt > 0)) if len(dt) else True,
    }


def load_seq(seq):
    root = RAW / seq
    imu = np.loadtxt(root / f"{seq}_ADIS16465_IMU.txt")
    gnss = np.loadtxt(root / f"{seq}_OEM7_GNSS.pos")
    truth = np.loadtxt(root / f"{seq}_groundtruth.nav")
    return imu, gnss, truth


def dedupe_truth(truth):
    """Drop earlier rows that share a timestamp (keep the last at that time).

    street00/street02 contain two reference rows at their first timestamp (the
    first is the zero origin marker).  Slerp requires strict time ordering; the
    physical trajectory is the last row per timestamp.
    """
    truth = np.asarray(truth, dtype=float)
    keep = np.ones(len(truth), dtype=bool)
    keep[:-1] &= truth[1:, 0] != truth[:-1, 0]
    return truth[keep], (~keep).sum()


def truth_rotation(truth, t_query):
    q = Rotation.from_euler("xyz", truth[:, 7:10], degrees=True).as_quat()
    sl = Slerp(truth[:, 0], Rotation.from_quat(q))
    tq = np.clip(np.asarray(t_query, dtype=float), truth[0, 0], truth[-1, 0])
    return sl(tq)


def interp_truth(truth, tq):
    t = truth[:, 0]
    tq = np.asarray(tq, dtype=float)
    pos = np.column_stack([np.interp(tq, t, truth[:, 1 + i]) for i in range(3)])
    vel = np.column_stack([np.interp(tq, t, truth[:, 4 + i]) for i in range(3)])
    return pos, vel


def align_and_residual(gnss, truth):
    """NED origin = first valid GNSS epoch; truth frame offset from first truth epoch."""
    lat_deg, lon_deg, h_m = gnss[0, 1], gnss[0, 2], gnss[0, 3]
    ref = ReferenceFrame.from_geodetic(lat_deg, lon_deg, h_m)
    lat = torch.tensor(np.deg2rad(gnss[:, 1]), dtype=torch.float64)
    lon = torch.tensor(np.deg2rad(gnss[:, 2]), dtype=torch.float64)
    h = torch.tensor(gnss[:, 3], dtype=torch.float64)
    p_gnss = ref.geodetic_to_ned(lat, lon, h).numpy()

    t = truth[:, 0]
    # first common GNSS epoch (nearest raw GNSS epoch at/after truth start)
    j0 = int(np.searchsorted(gnss[:, 0], t[0] - 1e-9))
    j0 = min(j0, len(gnss) - 1)
    first_gnss_t = float(gnss[j0, 0])
    rot0 = truth_rotation(truth, np.array([t[0]]))[0].as_matrix()
    truth_origin_ant_est = p_gnss[j0] - rot0 @ LEVER_BODY
    # truth local frame origin (truth IMU at t[0]) expressed in our NED frame
    offset = truth_origin_ant_est  # truth pos at t0 is the origin (0,0,0)
    return {
        "ref": ref,
        "p_gnss": p_gnss,
        "t_truth0": float(t[0]),
        "j0": j0,
        "first_common_gnss_time": first_gnss_t,
        "truth_frame_offset_ned_m": offset.tolist(),
        "truth_offset_rot0": rot0.tolist(),
    }


def gnss_residual_stats(gnss, truth, p_gnss, offset, lever=LEVER_BODY):
    t = truth[:, 0]
    tg = gnss[:, 0]
    m = (tg >= t[0]) & (tg <= t[-1])
    tgm = tg[m]
    pg = p_gnss[m]
    rot = truth_rotation(truth, tgm).as_matrix()
    pt, vt = interp_truth(truth, tgm)
    p_ant = pt + offset[None, :] + np.einsum("nij,j->ni", rot, lever)
    res = pg - p_ant
    # robust center and scale; gross outlier flag
    med = np.median(res, axis=0)
    mad = 1.4826 * np.median(np.abs(res - med), axis=0)
    sig = np.sqrt((mad ** 2).sum())
    d = np.linalg.norm(res - med, axis=1)
    out = d > 5 * max(sig, 1e-6)
    clean = ~out
    # residual after constant median alignment (diagnostic only)
    res_c = res - med
    out2 = clean.copy()
    stats = {
        "n_common": int(m.sum()),
        "median_residual_ned_m": med.tolist(),
        "robust_mad_axis_m": mad.tolist(),
        "outlier_5sigma_count": int(out.sum()),
        "outlier_5sigma_fraction": float(out.mean()),
        "outlier_time_intervals": _intervals(tgm[out])[:30],
        "median_2d_residual_m": float(np.median(np.linalg.norm(res_c, axis=1))),
        "p75_2d_residual_m": float(np.percentile(np.linalg.norm(res_c, axis=1), 75)),
        "clean_rms_ned_m": [float(x) for x in np.sqrt((res_c[clean] ** 2).mean(axis=0))],
        "clean_std_ned_m": [float(x) for x in res_c[clean].std(axis=0)],
        "clean_count": int(clean.sum()),
        "clean_median_residual_ned_m": [float(x) for x in np.median(res[clean], axis=0)],
        "pos_slope_vs_truth_clean": [],
    }
    # constant-translation adequacy: residual trend vs local NED displacement
    if clean.sum() > 10:
        A = np.column_stack([np.ones(clean.sum()), pt[clean] + offset[None, :]])
        for k in range(3):
            coef, *_ = np.linalg.lstsq(A, res[clean, k], rcond=None)
            stats["pos_slope_vs_truth_clean"].append([float(x) for x in coef])
    # lever-arm variants
    stats["lever_variants_clean_median_ned"] = {}
    for name, lv in [
        ("calibrated", LEVER_BODY),
        ("zero", np.zeros(3)),
        ("negated", -LEVER_BODY),
    ]:
        pant = pt + offset[None, :] + np.einsum("nij,j->ni", rot, lv)
        rr = pg - pant
        stats["lever_variants_clean_median_ned"][name] = [
            float(x) for x in np.median(rr[clean], axis=0)
        ]
    # GNSS quality metadata
    std = gnss[m, 4:7]
    snorm = np.linalg.norm(std, axis=1)
    stats["gnss_std"] = {
        "median_ned_m": [float(x) for x in np.median(std, axis=0)],
        "p95_ned_m": [float(x) for x in np.percentile(std, 95, axis=0)],
        "max_ned_m": [float(x) for x in std.max(axis=0)],
        "frac_below_0.05": float((snorm < 0.05).mean()),
        "frac_below_0.1": float((snorm < 0.1).mean()),
        "frac_below_0.2": float((snorm < 0.2).mean()),
        "frac_below_0.5": float((snorm < 0.5).mean()),
        "frac_below_1.0": float((snorm < 1.0).mean()),
        "outlier_rate_below_0.1": float(out[snorm < 0.1].mean()) if (snorm < 0.1).any() else None,
        "outlier_rate_below_0.5": float(out[snorm < 0.5].mean()) if (snorm < 0.5).any() else None,
    }
    # time lag diagnostic (truth/gps clock / solution latency)
    lags = [-0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.5]
    lag_stats = {}
    for lag in lags:
        tq = tgm + lag
        ok = (tq >= t[0]) & (tq <= t[-1])
        if ok.sum() < 10:
            continue
        rotq = truth_rotation(truth, tq[ok]).as_matrix()
        ptq, _ = interp_truth(truth, tq[ok])
        pant = ptq + offset[None, :] + np.einsum("nij,j->ni", rotq, lever)
        rr = pg[ok] - pant
        dd = np.linalg.norm(rr - np.median(rr, axis=0), axis=1)
        keep = dd < np.percentile(dd, 80)
        lag_stats[f"{lag:+.2f}"] = float(np.sqrt((rr[keep] ** 2).mean()))
    stats["lag_trimmed_rms_m"] = lag_stats
    return stats, (tgm, pg, pt + offset[None, :], out, med)


def _intervals(t):
    t = np.asarray(t, dtype=float)
    if not len(t):
        return []
    out = []
    s = t[0]
    p = t[0]
    for x in t[1:]:
        if x - p > 1.5:
            out.append([float(s), float(p)])
            s = x
        p = x
    out.append([float(s), float(p)])
    return out


def candidate_windows(gnss, truth):
    """Longest contiguous spans with both truth and GNSS and low metadata std.

    Measurement-only rule (reference truth is used only to know where the
    truth exists, not to assess accuracy): valid GNSS epochs with reported 3-D
    std norm < 0.5 m and no time gap > 2 s; require truth coverage.  Also
    report 0.1 m and 0.2 m thresholds.  A causal GNSS-only jump screen is
    deliberately not applied here; it is a protocol decision.
    """
    t = truth[:, 0]
    tg = gnss[:, 0]
    snorm = np.linalg.norm(gnss[:, 4:7], axis=1)
    truth_ok = (tg >= t[0]) & (tg <= t[-1])
    res = {}
    for thr in (0.1, 0.2, 0.5):
        good = (snorm < thr) & truth_ok
        # split by gaps > 2 s in GNSS time or large truth-time gaps
        idx = np.where(good)[0]
        runs = []
        if len(idx):
            start = idx[0]
            prev = idx[0]
            for k in idx[1:]:
                if k == prev + 1 and tg[k] - tg[prev] <= 2.0:
                    prev = k
                else:
                    runs.append((start, prev))
                    start = k
                    prev = k
            runs.append((start, prev))
        runs = sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[:8]
        res[str(thr)] = [
            {
                "t_start": float(tg[a]),
                "t_end": float(tg[b]),
                "n": int(b - a + 1),
                "duration_s": float(tg[b] - tg[a]),
            }
            for a, b in runs
        ]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="*", default=SEQUENCES)
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    audit = {
        "description": "i2Nav-Robot mirror subset data audit (data-only pre-work)",
        "notes": [
            "GNSS is the OEM7 RTK .pos file (positions + std only, no velocity).",
            "All raw text timestamps are GPS seconds of week (README and upstream gpstime.py).",
            "Reference PVA is at the ADIS16465 IMU centre; GNSS is at the antenna with lever arm [0,-0.07,-0.365] FRD.",
            "Truth local NED is relative to its own origin (first truth epoch); alignment is a constant translation fixed at the first common epoch.",
            "Residual statistics use the reference for audit only and are NOT filter inputs.",
        ],
        "lever_body_frd_m": LEVER_BODY.tolist(),
        "sequences": {},
    }
    summary_rows = []
    for seq in args.seq:
        imu, gnss, truth_raw = load_seq(seq)
        truth, n_dupes = dedupe_truth(truth_raw)
        al = align_and_residual(gnss, truth)
        res_stats, _res_arrays = gnss_residual_stats(
            gnss, truth, al["p_gnss"], np.asarray(al["truth_frame_offset_ned_m"])
        )
        # truth sanity
        t = truth[:, 0]
        dt_truth = np.diff(t)
        pos_deriv = np.gradient(truth[:, 1:4], t, axis=0)
        pv_err = pos_deriv - truth[:, 4:7]
        speed = np.linalg.norm(truth[:, 4:7], axis=1)
        heading = np.arctan2(truth[:, 5], truth[:, 4])
        yaw = np.deg2rad(truth[:, 9])
        moving = speed > 0.5
        hd = (heading[moving] - yaw[moving] + np.pi) % (2 * np.pi) - np.pi
        # IMU units and axes
        dt_i = np.diff(imu[:, 0])
        f_mean = (imu[:, 4:7] / np.median(dt_i)).mean(axis=0)
        w_mean = (imu[:, 1:4] / np.median(dt_i)).mean(axis=0)
        f_norm = float(np.linalg.norm(f_mean))
        # truth kinematics vs IMU specific force at ~10 Hz.
        # The truth timestamps have occasional split intervals (e.g. 1.3 ms +
        # 3.7 ms); resample truth onto a uniform 200 Hz grid before
        # differentiating so the Savitzky-Golay derivatives are valid.
        tk = imu[1:, 0]
        dt_kk = dt_i
        w_imu = imu[1:, 1:4] / dt_kk[:, None]
        f_imu = imu[1:, 4:7] / dt_kk[:, None]
        v_ned = truth[:, 4:7]
        dt_t = float(np.median(np.diff(t)))
        tu = np.arange(t[0], t[-1], dt_t)
        vel_u = np.column_stack([np.interp(tu, t, truth[:, 4 + i]) for i in range(3)])
        win = max(5, (int(round(0.2 / dt_t)) | 1))
        acc_u = savgol_filter(vel_u, win, 2, deriv=1, delta=dt_t, axis=0)
        acc = np.column_stack([np.interp(t, tu, acc_u[:, i]) for i in range(3)])
        m = (tk >= t[0] + 0.2) & (tk <= t[-1] - 0.2)
        idx = np.where(m)[0][::20]
        tq = tk[idx]
        rot = truth_rotation(truth, tq).as_matrix()
        at = np.column_stack([np.interp(tq, t, acc[:, i]) for i in range(3)])
        # gravity (NED) at the sequence latitude; use truth origin (lat is not in
        # truth NED, so use the GNSS geodetic latitude of the sequence)
        lat0 = np.deg2rad(float(gnss[0, 1]))
        g_ned = normal_gravity_ned(
            torch.tensor([lat0], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64)
        ).numpy()[0]
        f_pred = np.einsum("nji,nj->ni", rot, at - g_ned[None, :])
        f_meas = f_imu[idx]
        # per-axis affine check
        f_fit = []
        for k in range(3):
            A = np.column_stack([f_pred[:, k], np.ones(len(f_pred))])
            coef, *_ = np.linalg.lstsq(A, f_meas[:, k], rcond=None)
            corr = float(np.corrcoef(f_pred[:, k], f_meas[:, k])[0, 1])
            resid = f_meas[:, k] - A @ coef
            f_fit.append(
                {
                    "slope": float(coef[0]),
                    "offset": float(coef[1]),
                    "corr": corr,
                    "rms_resid_m_s2": float(np.sqrt((resid ** 2).mean())),
                    "meas_std_m_s2": float(f_meas[:, k].std()),
                    "pred_std_m_s2": float(f_pred[:, k].std()),
                }
            )
        # 1 s centered moving average of the raw 200 Hz IMU before comparing
        # with smooth truth kinematics (suppresses wheel/chassis vibration).
        lp_win = max(5, int(round(1.0 / float(np.median(dt_kk)))))
        f_imu_lp = uniform_filter1d(f_imu, size=lp_win, axis=0, mode="nearest")
        f_meas_lp = f_imu_lp[idx]
        f_fit_lp = []
        for k in range(3):
            A = np.column_stack([f_pred[:, k], np.ones(len(f_pred))])
            coef, *_ = np.linalg.lstsq(A, f_meas_lp[:, k], rcond=None)
            corr = float(np.corrcoef(f_pred[:, k], f_meas_lp[:, k])[0, 1])
            resid = f_meas_lp[:, k] - A @ coef
            f_fit_lp.append(
                {
                    "slope": float(coef[0]),
                    "offset": float(coef[1]),
                    "corr": corr,
                    "rms_resid_m_s2": float(np.sqrt((resid ** 2).mean())),
                    "meas_std_m_s2": float(f_meas_lp[:, k].std()),
                    "pred_std_m_s2": float(f_pred[:, k].std()),
                }
            )
        # gyro: truth body rate from Euler rates + Earth rate
        # uniform-grid truth attitude -> Euler rates -> body rate
        q_t = Rotation.from_euler("xyz", truth[:, 7:10], degrees=True).as_quat()
        sl_t = Slerp(t, Rotation.from_quat(q_t))
        R_u = sl_t(tu).as_matrix()
        eul_u = Rotation.from_matrix(R_u).as_euler("xyz")  # roll, pitch, yaw (rad)
        roll = eul_u[:, 0]; pitch = eul_u[:, 1]; yaw_t = np.unwrap(eul_u[:, 2])
        roll_d = savgol_filter(roll, win, 2, deriv=1, delta=dt_t)
        pitch_d = savgol_filter(pitch, win, 2, deriv=1, delta=dt_t)
        yaw_d = savgol_filter(yaw_t, win, 2, deriv=1, delta=dt_t)
        tu_interp = np.column_stack([roll_d, pitch_d, yaw_d, roll, pitch, yaw_t])
        # interpolate body rate at query times
        roll_dq = np.interp(tq, tu, roll_d); pitch_dq = np.interp(tq, tu, pitch_d); yaw_dq = np.interp(tq, tu, yaw_d)
        roll_q = np.interp(tq, tu, roll); pitch_q = np.interp(tq, tu, pitch); yaw_q = np.interp(tq, tu, yaw_t)
        sr, cr = np.sin(roll_q), np.cos(roll_q)
        sp, cp = np.sin(pitch_q), np.cos(pitch_q)
        wx = roll_dq - sp * yaw_dq
        wy = cr * pitch_dq + sr * cp * yaw_dq
        wz = -sr * pitch_dq + cr * cp * yaw_dq
        w_nb_q = np.column_stack([wx, wy, wz])
        R_full = truth_rotation(truth, t).as_matrix()
        # Earth rate in NED at sequence latitude, rotate to body
        omega_ie = np.array([0.0, 7.292115e-5 * np.cos(lat0), -7.292115e-5 * np.sin(lat0)])
        R_full_q = truth_rotation(truth, tq).as_matrix()
        omega_ib = w_nb_q + np.einsum("nji,j->ni", R_full_q, omega_ie)
        w_pred = omega_ib
        w_meas = w_imu[idx]
        w_fit = []
        for k in range(3):
            A = np.column_stack([w_pred[:, k], np.ones(len(w_pred))])
            coef, *_ = np.linalg.lstsq(A, w_meas[:, k], rcond=None)
            corr = float(np.corrcoef(w_pred[:, k], w_meas[:, k])[0, 1])
            resid = w_meas[:, k] - A @ coef
            w_fit.append(
                {
                    "slope": float(coef[0]),
                    "offset": float(coef[1]),
                    "corr": corr,
                    "rms_resid_rad_s": float(np.sqrt((resid ** 2).mean())),
                    "meas_std_rad_s": float(w_meas[:, k].std()),
                    "pred_std_rad_s": float(w_pred[:, k].std()),
                }
            )
        w_imu_lp = uniform_filter1d(w_imu, size=lp_win, axis=0, mode="nearest")
        w_meas_lp = w_imu_lp[idx]
        w_fit_lp = []
        for k in range(3):
            A = np.column_stack([w_pred[:, k], np.ones(len(w_pred))])
            coef, *_ = np.linalg.lstsq(A, w_meas_lp[:, k], rcond=None)
            corr = float(np.corrcoef(w_pred[:, k], w_meas_lp[:, k])[0, 1])
            resid = w_meas_lp[:, k] - A @ coef
            w_fit_lp.append(
                {
                    "slope": float(coef[0]),
                    "offset": float(coef[1]),
                    "corr": corr,
                    "rms_resid_rad_s": float(np.sqrt((resid ** 2).mean())),
                    "meas_std_rad_s": float(w_meas_lp[:, k].std()),
                    "pred_std_rad_s": float(w_pred[:, k].std()),
                }
            )
        # static gravity-direction check: low-pass specific force vs R_bn^T(-g)
        sp_t = np.interp(tq, t, speed)
        wn = np.linalg.norm(w_imu[idx], axis=1)
        st = (sp_t < 0.05) & (wn < 0.05)
        static_check = {"n_static_samples": int(st.sum()), "condition": "speed<0.05 m/s and |gyro|<0.05 rad/s (10 Hz query samples)"}
        if st.sum() > 20:
            fned = np.tile(-g_ned, (int(st.sum()), 1))
            gp = np.einsum("nji,nj->ni", rot[st], fned)
            res = f_meas_lp[st] - gp
            static_check.update(
                {
                    "truth_roll_pitch_yaw_mean_deg": [
                        float(x) for x in np.rad2deg(Rotation.from_matrix(rot[st]).as_euler("xyz")).mean(axis=0)
                    ],
                    "predicted_f_body_mean_m_s2": [float(x) for x in gp.mean(axis=0)],
                    "measured_f_body_lp_mean_m_s2": [float(x) for x in f_meas_lp[st].mean(axis=0)],
                    "residual_mean_m_s2": [float(x) for x in res.mean(axis=0)],
                    "residual_std_m_s2": [float(x) for x in res.std(axis=0)],
                }
            )
        seq_out = {
            "truth_type": TRUTH_TYPE[seq],
            "gnss_reference_independence": (
                "MM/INS truth (LiDAR map matching + navigation-grade INS); GNSS is independent of truth"
                if TRUTH_TYPE[seq] == "MM/INS"
                else "GNSS/INS truth uses the OEM7 receiver and a navigation-grade IMU; the test GNSS .pos comes from the same receiver, so GNSS is not fully independent of truth"
            ),
            "imu": {
                "timing": timing_stats(imu[:, 0]),
                "ncols": int(imu.shape[1]),
                "mean_specific_force_frd_m_s2": [float(x) for x in f_mean],
                "gravity_norm_mean_frd_m_s2": f_norm,
                "mean_gyro_frd_rad_s": [float(x) for x in w_mean],
                "dtheta_std_rad": [float(x) for x in imu[:, 1:4].std(axis=0)],
                "dvel_std_m_s": [float(x) for x in imu[:, 4:7].std(axis=0)],
                "units": "t [GPS SOW s], dtheta [rad] (x,y,z FRD), dvel [m/s] (x,y,z FRD); rates = increments / dt",
                "frame": "ADIS16465 FRD (calibration file: front-right-down)",
            },
            "gnss": {
                "timing": timing_stats(gnss[:, 0]),
                "ncols": int(gnss.shape[1]),
                "format": "t, lat [deg], lon [deg], alt [m], std_lat [m], std_lon [m], std_alt [m]",
                "lat_lon_alt_range": {
                    "lat_deg": [float(gnss[:, 1].min()), float(gnss[:, 1].max())],
                    "lon_deg": [float(gnss[:, 2].min()), float(gnss[:, 2].max())],
                    "alt_m": [float(gnss[:, 3].min()), float(gnss[:, 3].max())],
                },
                "truth_type_available": True,
                "note": "OEM7 RTK positions only; no velocity; F9P not present in mirror",
            },
            "truth": {
                "duplicate_timestamps_removed": int(n_dupes),
                "timing": timing_stats(truth[:, 0]),
                "ncols": int(truth.shape[1]),
                "format": "t, pos_NED [m], vel_NED [m/s], roll,pitch,yaw [deg]",
                "position_ned_range": {
                    "min": [float(x) for x in truth[:, 1:4].min(axis=0)],
                    "max": [float(x) for x in truth[:, 1:4].max(axis=0)],
                },
                "speed_m_s": {
                    "min": float(speed.min()), "mean": float(speed.mean()), "max": float(speed.max())
                },
                "attitude_deg_range": {
                    "roll": [float(truth[:, 7].min()), float(truth[:, 7].max())],
                    "pitch": [float(truth[:, 8].min()), float(truth[:, 8].max())],
                    "yaw": [float(truth[:, 9].min()), float(truth[:, 9].max())],
                },
                "position_derivative_vs_velocity_rms_m_s": [
                    float(x) for x in np.sqrt((pv_err ** 2).mean(axis=0))
                ],
                "heading_minus_yaw_median_deg": float(np.rad2deg(np.median(hd))),
                "heading_minus_yaw_p10_p90_deg": [float(x) for x in np.rad2deg(np.percentile(hd, [10, 90]))],
                "truth_first_position_ned": [float(x) for x in truth[0, 1:4]],
            },
            "frame_alignment": {
                "ned_origin": "first valid OEM7 GNSS epoch",
                "origin_geodetic_deg_m": [float(gnss[0, 1]), float(gnss[0, 2]), float(gnss[0, 3])],
                "first_truth_time": al["t_truth0"],
                "first_common_gnss_index": al["j0"],
                "first_common_gnss_time": al["first_common_gnss_time"],
                "truth_frame_offset_ned_m": al["truth_frame_offset_ned_m"],
                "note": "constant translation fixed at the first common GNSS/truth epoch; uses the truth attitude at that single epoch, never filter inputs; truth positions are NOT used in initialization/features",
            },
            "gnss_vs_truth_audit": res_stats,
            "imu_vs_truth_audit": {
                "specific_force_affine_fit": f_fit,
                "specific_force_lowpass_1s_affine_fit": f_fit_lp,
                "gyro_affine_fit": w_fit,
                "gyro_lowpass_1s_affine_fit": w_fit_lp,
                "static_gravity_check": static_check,
                "gravity_ned_m_s2": [float(x) for x in g_ned],
                "note": "truth used only for audit; earth/transport/Coriolis terms approximated; slopes~1 and high correlations indicate correct axes/units",
            },
            "candidate_windows_metadata_only": candidate_windows(gnss, truth),
        }
        audit["sequences"][seq] = seq_out
        summary_rows.append(
            {
                "sequence": seq,
                "truth_type": TRUTH_TYPE[seq],
                "duration_s": seq_out["imu"]["timing"]["duration_s"],
                "imu_rate_hz": seq_out["imu"]["timing"]["rate_hz_from_median"],
                "gnss_rate_hz": seq_out["gnss"]["timing"]["rate_hz_from_median"],
                "gnss_rows": seq_out["gnss"]["timing"]["n"],
                "truth_rows": seq_out["truth"]["timing"]["n"],
                "gnss_frac_std_lt_0.1": res_stats["gnss_std"]["frac_below_0.1"],
                "gnss_frac_std_lt_0.5": res_stats["gnss_std"]["frac_below_0.5"],
                "gnss_outlier_frac_5sigma": res_stats["outlier_5sigma_fraction"],
                "gnss_clean_median_2d_m": res_stats["median_2d_residual_m"],
                "imu_sf_z_mean": f_mean[2],
                "truth_type_offset": res_stats["clean_median_residual_ned_m"],
            }
        )
    OUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    csv_path = OUT.with_suffix(".csv")
    import csv

    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"wrote {OUT}")
    print(f"wrote {csv_path}")
    for row in summary_rows:
        print(row["sequence"], "gnss<0.5:", round(row["gnss_frac_std_lt_0.5"], 3),
              "outliers:", round(row["gnss_outlier_frac_5sigma"], 3),
              "median2D:", round(row["gnss_clean_median_2d_m"], 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
