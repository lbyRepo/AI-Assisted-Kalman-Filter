"""Simulate truth PVA, IMU (ideal + raw) and loose GNSS PV measurements.

Seed streams (documented in docs/nav_api.md):

* geometry: ``SeedSequence([geometry_seed, 1])`` -> analytic trajectory shape
  and timing;
* IMU/GNSS noise: ``SeedSequence([seed, 2]).spawn(11)`` in the order
  [accel-white, accel-GM, accel-step, gyro-white, gyro-GM, gyro-step,
   GNSS-white, GNSS-correlated, GNSS-outlier, accel-turn-on, gyro-turn-on].
  The first nine streams are unchanged from Gate N (spawn order is stable);
  the last two are the D029 per-trial constant turn-on bias streams.
  Naming: ``accel_white`` etc. in metadata ``noise_streams``.

The same trial ``seed`` therefore gives identical IMU/GNSS noise and H-invariant
bias realisations (including the D029 constant turn-on draw) for every geometry
(paired trials); the geometry seed only changes the trajectory.  The turn-on
draws are independent of the GM/white/step/GNSS streams.  No hidden
initial-error draw is applied: the initial navigation error is the result of the
data-only alignment consuming the first valid GNSS and static IMU samples
(production runs).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import SimConfig
from .data import SimDataset
from .frames import lever_arm_pv
from .imu import draw_random_turn_on_bias, generate_axis_error_components
from .state import ReferenceFrame
from .trajectory import AnalyticTrajectory

NOISE_STREAM_NAMES = (
    "accel_white",
    "accel_gm",
    "accel_step",
    "gyro_white",
    "gyro_gm",
    "gyro_step",
    "gnss_white",
    "gnss_correlated",
    "gnss_outlier",
    "accel_turn_on",
    "gyro_turn_on",
)
_ACCEL_TURN_ON_STREAM = NOISE_STREAM_NAMES.index("accel_turn_on")
_GYRO_TURN_ON_STREAM = NOISE_STREAM_NAMES.index("gyro_turn_on")


def _noise_rngs(seed: int):
    ss = np.random.SeedSequence([int(seed), 2])
    return [np.random.default_rng(child) for child in ss.spawn(len(NOISE_STREAM_NAMES))]


def _draw_turn_on_biases(profile, rngs) -> Dict[str, Any]:
    """D029 per-trial constant turn-on bias draw (fixed + optional uniform draw)."""
    accel_draw = draw_random_turn_on_bias(profile.accel, rngs[_ACCEL_TURN_ON_STREAM])
    gyro_draw = draw_random_turn_on_bias(profile.gyro, rngs[_GYRO_TURN_ON_STREAM])
    accel_fixed = np.asarray(profile.accel.turn_on_bias, dtype=float)
    gyro_fixed = np.asarray(profile.gyro.turn_on_bias, dtype=float)
    return {
        "accel_fixed": accel_fixed,
        "gyro_fixed": gyro_fixed,
        "accel_random_draw": accel_draw,
        "gyro_random_draw": gyro_draw,
        "accel_total_constant": accel_fixed + accel_draw,
        "gyro_total_constant": gyro_fixed + gyro_draw,
    }


def sample_turn_on_bias(profile, seed: int) -> Dict[str, np.ndarray]:
    """Return the deterministic D029 constant turn-on bias realization for a
    trial seed and an ImuProfile, without simulating data.

    The draw depends only on the trial ``seed`` and the profile bounds; the
    geometry seed never enters it.  Keys: fixed, random draw and total constant
    vectors for accel and gyro.
    """
    rngs = _noise_rngs(seed)
    out = _draw_turn_on_biases(profile, rngs)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def _times(duration_s: float, rate_hz: float, label: str) -> np.ndarray:
    n = duration_s * rate_hz
    n_int = int(round(n))
    if abs(n - n_int) > 1e-9:
        raise ValueError(
            f"{label}: duration_s * rate_hz = {n} is not an integer; "
            "choose duration/rate combinations that align exactly"
        )
    return np.arange(n_int + 1, dtype=float) / float(rate_hz)


def _gnss_correlated_noise(
    rng: np.random.Generator, n: int, dt: float, sigma: np.ndarray, tau: float
) -> np.ndarray:
    if tau <= 0.0 or n == 0:
        return np.zeros((n, 6))
    phi = float(np.exp(-dt / tau))
    q = np.sqrt(np.maximum(0.0, 1.0 - phi * phi))
    out = np.zeros((n, 6))
    out[0] = rng.normal(0.0, sigma)
    w = rng.normal(0.0, 1.0, size=(n - 1, 6))
    for k in range(1, n):
        out[k] = phi * out[k - 1] + sigma * q * w[k - 1]
    return out


def simulate(
    cfg: SimConfig, seed: int, geometry_seed: Optional[int] = None
) -> SimDataset:
    """Generate one simulated sequence.

    Parameters
    ----------
    cfg : SimConfig
    seed : int
        Trial/noise seed (all IMU and GNSS noise streams).
    geometry_seed : int, optional
        Overrides ``cfg.trajectory.geometry_seed``; if neither is given the
        trial seed is used for geometry as well.
    """
    gc = cfg.trajectory
    duration = float(gc.duration_s)
    start = float(gc.start_time_s)
    if duration <= 0:
        raise ValueError("duration_s must be positive")
    if start < 0:
        raise ValueError("start_time_s must be non-negative")
    if cfg.imu_rate_hz <= 0 or gc.truth_rate_hz <= 0 or cfg.gnss.rate_hz <= 0:
        raise ValueError("rates must be positive")
    if cfg.gnss.rate_hz > cfg.imu_rate_hz:
        raise ValueError("GNSS rate must not exceed IMU rate for this simulator")

    geo_seed = (
        int(geometry_seed)
        if geometry_seed is not None
        else int(gc.geometry_seed)
        if gc.geometry_seed is not None
        else int(seed)
    )
    if gc.scenario == "mixed":
        if start + duration > 300.0 + 1e-9:
            raise ValueError("mixed trajectory template supports start_time_s + duration_s <= 300 s")
        base_duration = 300.0
    elif gc.scenario == "static":
        base_duration = max(start + duration, 1.0)
    else:
        raise ValueError(f"unknown scenario {gc.scenario!r}")

    traj = AnalyticTrajectory(gc, geometry_seed=geo_seed, base_duration_s=base_duration)

    # Reference origin = the configured trajectory datum (a data-side
    # coordinate definition).  It is deliberately NOT taken from reference truth
    # at t0, so the feature/measurement pipeline never receives a truth-derived
    # origin (D005 strictness).  With start_time_s = 0 the trajectory starts at
    # this datum; slices keep the parent datum.
    ref = ReferenceFrame.from_geodetic(
        gc.origin_lat_deg, gc.origin_lon_deg, gc.origin_h_m
    )

    dt_imu = 1.0 / float(cfg.imu_rate_hz)
    dt_truth = 1.0 / float(gc.truth_rate_hz)
    dt_gnss = 1.0 / float(cfg.gnss.rate_hz)
    t_truth = _times(duration, gc.truth_rate_hz, "truth")
    t_imu = _times(duration, cfg.imu_rate_hz, "imu")
    t_gnss = _times(duration, cfg.gnss.rate_hz, "gnss")

    # ------------------------------------------------------------ truth + IMU
    ev_truth = traj.evaluate(start + t_truth, ref)
    ev_imu = traj.evaluate(start + t_imu, ref)
    ev_gnss = traj.evaluate(start + t_gnss, ref)

    n_imu = t_imu.size
    imu_ideal = np.zeros((n_imu, 6))
    imu_ideal[0, :3] = ev_imu["f_b"][0].numpy()
    imu_ideal[0, 3:] = ev_imu["omega_ib_b"][0].numpy()
    if n_imu > 1:
        f_avg, w_avg = traj.interval_average_imu(start + t_imu[:-1], dt_imu, ref)
        imu_ideal[1:, :3] = f_avg.numpy()
        imu_ideal[1:, 3:] = w_avg.numpy()

    rngs = _noise_rngs(seed)
    turn_on = _draw_turn_on_biases(cfg.imu, rngs)
    accel = generate_axis_error_components(
        cfg.imu.accel, n_imu, dt_imu, rngs[0], rngs[1], rngs[2],
        turn_on_bias=turn_on["accel_total_constant"],
    )
    gyro = generate_axis_error_components(
        cfg.imu.gyro, n_imu, dt_imu, rngs[3], rngs[4], rngs[5],
        turn_on_bias=turn_on["gyro_total_constant"],
    )
    imu_raw = imu_ideal.copy()
    imu_raw[:, :3] += accel["total"]
    imu_raw[:, 3:] += gyro["total"]

    # ------------------------------------------------------------ GNSS
    lever = torch.as_tensor(cfg.gnss.lever_arm_body, dtype=torch.float64)
    with torch.no_grad():
        p_ant_true, v_ant_true = lever_arm_pv(
            ev_gnss["p_ned"], ev_gnss["v_ned"], ev_gnss["dcm_bn"], ev_gnss["omega_eb_b"], lever
        )
    gnss_pv_true = np.concatenate([p_ant_true.numpy(), v_ant_true.numpy()], axis=1)
    pos_std = np.asarray(cfg.gnss.pos_std_vec(), dtype=float)
    vel_std = np.asarray(cfg.gnss.vel_std_vec(), dtype=float)
    sigma6 = np.concatenate([pos_std, vel_std])
    n_gnss = t_gnss.size
    white = rngs[6].normal(0.0, 1.0, size=(n_gnss, 6)) * sigma6
    corr = _gnss_correlated_noise(rngs[7], n_gnss, dt_gnss, sigma6, float(cfg.gnss.corr_time_s))
    noise = white + corr
    outlier = rngs[8].random(n_gnss) < float(cfg.gnss.outlier_probability)
    if outlier.any():
        extra = rngs[8].normal(0.0, 1.0, size=(int(outlier.sum()), 6))
        noise[outlier] += extra * sigma6 * float(cfg.gnss.outlier_scale)
    gnss_pv = gnss_pv_true + noise

    valid = np.ones(n_gnss, dtype=bool)
    for seg in cfg.gnss.outages:
        a, b = float(seg[0]), float(seg[1])
        if b < a:
            raise ValueError("outage interval end before start")
        valid &= ~((t_gnss >= a) & (t_gnss < b))
    gnss_pv = gnss_pv.copy()
    gnss_pv[~valid] = np.nan

    # ------------------------------------------------------------ dataset
    truth_euler = ev_truth["euler"].numpy()
    truth_euler_imu = ev_imu["euler"].numpy()
    truth_euler_gnss = ev_gnss["euler"].numpy()
    tunnel_segments = [[float(a), float(b)] for a, b in cfg.gnss.outages]
    metadata: Dict[str, Any] = {
        "generator": "dlkf.nav.simulator.simulate",
        "noise_streams": list(NOISE_STREAM_NAMES),
        "geometry_seed": geo_seed,
        "trial_seed": int(seed),
        "imu_rate_hz": cfg.imu_rate_hz,
        "gnss_rate_hz": cfg.gnss.rate_hz,
        "truth_rate_hz": gc.truth_rate_hz,
        "scenario": gc.scenario,
        "start_time_s": start,
        "duration_s": duration,
        "outage_intervals": [[float(a), float(b)] for a, b in cfg.gnss.outages],
        "tunnel_like_segments": tunnel_segments,
        "gnss_sigma": sigma6.tolist(),
        "lever_arm_body": [float(x) for x in cfg.gnss.lever_arm_body],
        "imu_profile": cfg.imu.name,
        "turn_on_bias": {
            "d029_stress_feature": True,
            "model": "fixed turn_on_bias + per-trial uniform random constant draw",
            "seed_streams": ["accel_turn_on", "gyro_turn_on"],
            "accel_bounds_uniform_abs_m_s2": float(cfg.imu.accel.random_turn_on_bias_max),
            "gyro_bounds_uniform_abs_rad_s": float(cfg.imu.gyro.random_turn_on_bias_max),
            "accel_fixed": [float(x) for x in turn_on["accel_fixed"]],
            "gyro_fixed": [float(x) for x in turn_on["gyro_fixed"]],
            "accel_random_draw": [float(x) for x in turn_on["accel_random_draw"]],
            "gyro_random_draw": [float(x) for x in turn_on["gyro_random_draw"]],
            "accel_total_constant": [float(x) for x in turn_on["accel_total_constant"]],
            "gyro_total_constant": [float(x) for x in turn_on["gyro_total_constant"]],
        },
        "run_step_bias": {
            "mode": cfg.imu.accel.step_bias.mode,
            "accel_amplitude_max": cfg.imu.accel.step_bias.amplitude_max,
            "gyro_amplitude_max": cfg.imu.gyro.step_bias.amplitude_max,
        },
        "config": cfg.to_dict(),
    }

    return SimDataset(
        t_truth=t_truth,
        t_imu=t_imu,
        t_gnss=t_gnss,
        truth_lat=ev_truth["lat"].numpy(),
        truth_lon=ev_truth["lon"].numpy(),
        truth_h=ev_truth["h"].numpy(),
        truth_p_ned=ev_truth["p_ned"].numpy(),
        truth_v_ned=ev_truth["v_ned"].numpy(),
        truth_euler=truth_euler,
        truth_q=ev_truth["q_nb"].numpy(),
        truth_lat_imu=ev_imu["lat"].numpy(),
        truth_lon_imu=ev_imu["lon"].numpy(),
        truth_h_imu=ev_imu["h"].numpy(),
        truth_p_ned_imu=ev_imu["p_ned"].numpy(),
        truth_v_ned_imu=ev_imu["v_ned"].numpy(),
        truth_euler_imu=truth_euler_imu,
        truth_q_imu=ev_imu["q_nb"].numpy(),
        truth_lat_gnss=ev_gnss["lat"].numpy(),
        truth_lon_gnss=ev_gnss["lon"].numpy(),
        truth_h_gnss=ev_gnss["h"].numpy(),
        truth_p_ned_gnss=ev_gnss["p_ned"].numpy(),
        truth_v_ned_gnss=ev_gnss["v_ned"].numpy(),
        truth_euler_gnss=truth_euler_gnss,
        truth_omega_eb_gnss=ev_gnss["omega_eb_b"].numpy(),
        imu_ideal=imu_ideal,
        imu_raw=imu_raw,
        bias_a_total=accel["bias_total"],
        bias_g_total=gyro["bias_total"],
        bias_a_gm=accel["gm"],
        bias_g_gm=gyro["gm"],
        bias_a_step=accel["step"],
        bias_g_step=gyro["step"],
        bias_a_const=accel["const"],
        bias_g_const=gyro["const"],
        gnss_pv=gnss_pv,
        gnss_pv_true=gnss_pv_true,
        gnss_valid=valid,
        gnss_outlier=outlier,
        gnss_noise=noise,
        reference=ref,
        imu_profile=cfg.imu,
        outage_intervals=[[float(a), float(b)] for a, b in cfg.gnss.outages],
        lever_arm_body=[float(x) for x in cfg.gnss.lever_arm_body],
        imu_rate_hz=float(cfg.imu_rate_hz),
        gnss_rate_hz=float(cfg.gnss.rate_hz),
        truth_rate_hz=float(gc.truth_rate_hz),
        seed=int(seed),
        geometry_seed=geo_seed,
        scenario=gc.scenario,
        metadata=metadata,
    )


__all__ = ["simulate", "NOISE_STREAM_NAMES", "sample_turn_on_bias"]
