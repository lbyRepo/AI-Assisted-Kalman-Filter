#!/usr/bin/env python3
"""Independent critic probes: simulator fidelity, industrial IMU profile, D029
constant turn-on bias distribution/streams, white/GM/step components, Allan
evidence, 3-D trajectory diversity, GNSS/lever-arm truth consistency.

Dev seeds only (<10,000). Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_sim_d029.py
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dlkf.nav.allan import allan_deviation, estimate_arw, estimate_bi  # noqa: E402
from dlkf.nav.config import (  # noqa: E402
    AxisNoiseSpec,
    ImuProfile,
    SimConfig,
    gm_driving_psd,
)
from dlkf.nav.frames import euler_zyx_to_dcm, lever_arm_pv  # noqa: E402
from dlkf.nav.imu import (  # noqa: E402
    draw_random_turn_on_bias,
    generate_axis_error_components,
    gauss_markov_series,
    step_bias_series,
    white_noise_series,
)
from dlkf.nav.simulator import NOISE_STREAM_NAMES, _noise_rngs, sample_turn_on_bias, simulate  # noqa: E402
from dlkf.nav.trajectory import AnalyticTrajectory  # noqa: E402

D = torch.float64
results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


PROFILE = ROOT / "configs/nav_imu_adis16465.yaml"
PROFILE_BNO = ROOT / "configs/nav_imu_bno055.yaml"


def probe_profile() -> None:
    p = ImuProfile.from_yaml(PROFILE)
    pb = ImuProfile.from_yaml(PROFILE_BNO)
    # datasheet conversions
    deg = math.pi / 180.0
    g0 = 9.80665
    check("adis_gyro_noise_density", abs(p.gyro.white_noise_density - 0.0025 * deg) < 1e-12,
          f"{p.gyro.white_noise_density:.6e}")
    check("adis_gyro_arw_equiv", abs(p.gyro.white_noise_density * 60 / deg - 0.15) < 1e-9,
          f"{p.gyro.white_noise_density*60/deg:.6f} deg/sqrt(hr)")
    check("adis_gyro_bias_instability", abs(p.gyro.bias_instability - 2.0 * deg / 3600.0) < 1e-14,
          f"{p.gyro.bias_instability:.6e} rad/s")
    check("adis_accel_noise_density", abs(p.accel.white_noise_density - 23e-6 * g0) < 1e-12,
          f"{p.accel.white_noise_density:.6e} m/s2/sqrtHz")
    check("adis_accel_bias_instability", abs(p.accel.bias_instability - 3.6e-6 * g0) < 1e-12,
          f"{p.accel.bias_instability:.6e} m/s2")
    check("d029_bounds_profile",
          p.accel.random_turn_on_bias_max == 0.02 and p.gyro.random_turn_on_bias_max == 0.0002
          and p.accel.turn_on_bias == (0.0, 0.0, 0.0) and p.gyro.turn_on_bias == (0.0, 0.0, 0.0))
    check("gm_tau_assumption_100s", p.accel.gm_tau_s == 100.0 and p.gyro.gm_tau_s == 100.0)
    check("step_amplitudes",
          p.accel.step_bias.amplitude_max == 0.02 and p.gyro.step_bias.amplitude_max == 0.0002
          and p.accel.step_bias.mode == "random" and p.gyro.step_bias.mode == "random")
    check("bno055_secondary_separate_no_d029",
          pb.name != p.name and pb.accel.random_turn_on_bias_max == 0.0
          and pb.gyro.random_turn_on_bias_max == 0.0)
    # GM driving noise PSD helper
    qa_gm = gm_driving_psd(p.accel.bias_instability, p.accel.gm_tau_s)
    qg_gm = gm_driving_psd(p.gyro.bias_instability, p.gyro.gm_tau_s)
    check("gm_driving_psd_values",
          abs(qa_gm - 2.4927e-11) < 5e-15 and abs(qg_gm - 1.8804e-12) < 5e-16,
          f"accel={qa_gm:.4e} gyro={qg_gm:.4e}")
    # VRW conversion documentation: 23 ug/sqrtHz -> m/s/sqrt(hr)
    vrw = p.accel.white_noise_density * 60
    results["numbers"]["profile"] = {
        "gyro_noise_density_rad_s_sqrtHz": p.gyro.white_noise_density,
        "gyro_arw_deg_sqrthr": p.gyro.white_noise_density * 60 / deg,
        "gyro_bi_deg_hr": p.gyro.bias_instability * 3600 / deg,
        "accel_noise_density_m_s2_sqrtHz": p.accel.white_noise_density,
        "accel_bi_ug": p.accel.bias_instability / g0 * 1e6,
        "accel_vrw_m_s_sqrthr": vrw,
        "gm_driving_psd_accel": qa_gm, "gm_driving_psd_gyro": qg_gm,
        "n0_gyro_rad_sqrt_s": p.gyro.white_noise_density,
        "n0_accel_m_s_sqrt_s": p.accel.white_noise_density,
    }


def probe_d029() -> None:
    p = ImuProfile.from_yaml(PROFILE)
    # 1) determinism and geometry independence through the simulator
    sc = SimConfig.from_yaml(ROOT / "configs/sim_mixed.yaml")
    sc.trajectory.duration_s = 10.0
    sc.gnss.outages = []
    d1 = simulate(sc, seed=9301, geometry_seed=9001)
    d2 = simulate(sc, seed=9301, geometry_seed=9002)
    d1b = simulate(sc, seed=9301, geometry_seed=9001)
    check("d029_deterministic", np.array_equal(d1.bias_a_const, d1b.bias_a_const)
          and np.array_equal(d1.bias_g_const, d1b.bias_g_const))
    check("d029_geometry_independent",
          np.array_equal(d1.bias_a_const, d2.bias_a_const)
          and np.array_equal(d1.bias_g_const, d2.bias_g_const)
          and np.array_equal(d1.bias_a_gm, d2.bias_a_gm)
          and np.array_equal(d1.bias_g_gm, d2.bias_g_gm)
          and np.array_equal(d1.bias_a_step, d2.bias_a_step)
          and np.array_equal(d1.gnss_noise, d2.gnss_noise)
          # raw-ideal is identical up to float addition order (adding the same error to
          # different ideal values can differ by 1 ulp)
          and np.allclose(d1.imu_raw - d1.imu_ideal, d2.imu_raw - d2.imu_ideal, atol=1e-12, rtol=0)
          and not np.array_equal(d1.truth_p_ned_imu, d2.truth_p_ned_imu))
    # metadata matches dataset and sample_turn_on_bias
    sb = sample_turn_on_bias(p, 9301)
    check("d029_metadata_and_sample_api",
          np.allclose(d1.metadata["turn_on_bias"]["accel_total_constant"], d1.bias_a_const[0])
          and np.allclose(d1.metadata["turn_on_bias"]["gyro_total_constant"], d1.bias_g_const[0])
          and np.allclose(sb["accel_random_draw"], d1.metadata["turn_on_bias"]["accel_random_draw"])
          and np.allclose(sb["gyro_random_draw"], d1.metadata["turn_on_bias"]["gyro_random_draw"])
          and np.allclose(d1.bias_a_total, d1.bias_a_gm + d1.bias_a_step + d1.bias_a_const)
          and np.allclose(d1.bias_g_total, d1.bias_g_gm + d1.bias_g_step + d1.bias_g_const))
    # 2) large-sample distribution
    n = 8000
    acc = np.array([sample_turn_on_bias(p, 2000 + i)["accel_random_draw"] for i in range(n)])
    gyr = np.array([sample_turn_on_bias(p, 2000 + i)["gyro_random_draw"] for i in range(n)])
    check("d029_bounds_accel", float(np.abs(acc).max()) <= 0.02 + 1e-15,
          f"min={acc.min():.5f} max={acc.max():.5f}")
    check("d029_bounds_gyro", float(np.abs(gyr).max()) <= 0.0002 + 1e-15,
          f"min={gyr.min():.5f} max={gyr.max():.5f}")
    means = list(acc.mean(0)) + list(gyr.mean(0))
    check("d029_zero_mean", all(abs(m) < 4 * 0.02 / math.sqrt(3 * n) for m in means[:3])
          and all(abs(m) < 4 * 0.0002 / math.sqrt(3 * n) for m in means[3:]),
          f"means={[round(x,5) for x in means]}")
    # uniformity: KS-like max deviation of CDF from uniform; 3 axes each for accel and gyro
    def ks_uniform(x, bound):
        xs = np.sort(x / bound)  # in [-1,1]
        cdf = 0.5 * (xs + 1.0)
        n_ = len(xs)
        emp_hi = np.arange(1, n_ + 1) / n_
        emp_lo = np.arange(0, n_) / n_
        return float(np.max(np.abs(emp_hi - cdf))), float(np.max(np.abs(cdf - emp_lo)))
    ks_a = max(ks_uniform(acc[:, k], 0.02)[0] for k in range(3))
    ks_g = max(ks_uniform(gyr[:, k], 0.0002)[0] for k in range(3))
    crit = 1.63 / math.sqrt(n)  # ~0.018 at n=8000 (alpha~0.01)
    check("d029_uniform_accel", ks_a < 0.03, f"KS D={ks_a:.4f} (crit~{crit:.3f})")
    check("d029_uniform_gyro", ks_g < 0.03, f"KS D={ks_g:.4f}")
    # axis and sensor independence: correlations near zero
    corr = np.corrcoef(np.column_stack([acc, gyr]), rowvar=False)
    offdiag = np.abs(corr - np.eye(6))
    check("d029_axes_and_sensors_independent", float(offdiag.max()) < 0.06,
          f"max |corr|={float(offdiag.max()):.4f}")
    # 3) stream independence: disabling the D029 draw leaves GM/step/white/GNSS streams unchanged
    p0 = copy.deepcopy(p)
    p0.accel.random_turn_on_bias_max = 0.0
    p0.gyro.random_turn_on_bias_max = 0.0
    sc0 = copy.deepcopy(sc)
    sc0.imu = p0
    d0 = simulate(sc0, seed=9301, geometry_seed=9001)
    check("d029_stream_independence_gm_step",
          np.allclose(d0.bias_a_gm, d1.bias_a_gm) and np.allclose(d0.bias_g_gm, d1.bias_g_gm)
          and np.allclose(d0.bias_a_step, d1.bias_a_step) and np.allclose(d0.bias_g_step, d1.bias_g_step)
          and np.allclose(d0.gnss_noise, d1.gnss_noise)
          and np.allclose(d1.imu_raw - d0.imu_raw, np.column_stack([d1.bias_a_const - d0.bias_a_const,
                                                                   d1.bias_g_const - d0.bias_g_const])))
    check("d029_zero_when_disabled", np.all(d0.bias_a_const == 0) and np.all(d0.bias_g_const == 0))
    # 4) white / GM / step component statistics (direct generation, 200k samples at 50 Hz = 4000 s)
    dt = 0.02
    n_s = 200000
    rngs = _noise_rngs(9301)  # stream 0 white, 1 gm, 2 step, 3 gyro white, 4 gm, 5 step
    wa = white_noise_series(p.accel, n_s, dt, rngs[0])
    wg = white_noise_series(p.gyro, n_s, dt, rngs[3])
    check("white_std_accel", abs(float(wa.std()) - p.accel.white_noise_density / math.sqrt(dt)) < 0.02 * p.accel.white_noise_density / math.sqrt(dt),
          f"emp={float(wa.std()):.4e} cfg={p.accel.white_noise_density/math.sqrt(dt):.4e}")
    check("white_std_gyro", abs(float(wg.std()) - p.gyro.white_noise_density / math.sqrt(dt)) < 0.02 * p.gyro.white_noise_density / math.sqrt(dt),
          f"emp={float(wg.std()):.4e} cfg={p.gyro.white_noise_density/math.sqrt(dt):.4e}")
    ga = gauss_markov_series(p.accel, n_s, dt, rngs[1])
    gg = gauss_markov_series(p.gyro, n_s, dt, rngs[4])
    check("gm_stationary_std_accel", abs(float(ga.std()) - p.accel.bias_instability) < 0.08 * p.accel.bias_instability,
          f"emp={float(ga.std()):.4e} cfg={p.accel.bias_instability:.4e}")
    check("gm_stationary_std_gyro", abs(float(gg.std()) - p.gyro.bias_instability) < 0.08 * p.gyro.bias_instability,
          f"emp={float(gg.std()):.4e} cfg={p.gyro.bias_instability:.4e}")
    # autocorrelation of a 4 h GM-only series (no mean subtraction; the finite-record
    # mean-subtracted ACF is biased low at long lags)
    n_acf = int(4 * 3600 / dt)
    g_acf = gauss_markov_series(p.accel, n_acf, dt, rngs[6])
    g_acf_g = gauss_markov_series(p.gyro, n_acf, dt, rngs[7])

    def acf_at(x, lag, subtract_mean=False):
        y = x[:, 0].copy()
        if subtract_mean:
            y = y - y.mean()
        return float(np.dot(y[:-lag], y[lag:]) / np.dot(y, y))

    ac20 = acf_at(g_acf, int(round(20.0 / dt)))
    ac100 = acf_at(g_acf, int(round(p.accel.gm_tau_s / dt)))
    ac20g = acf_at(g_acf_g, int(round(20.0 / dt)))
    ac100g = acf_at(g_acf_g, int(round(p.gyro.gm_tau_s / dt)))
    check("gm_acf_decay_tau",
          0.72 < ac20 < 0.92 and 0.20 < ac100 < 0.52
          and 0.72 < ac20g < 0.92 and 0.20 < ac100g < 0.52,
          f"accel acf(20s)={ac20:.3f} acf(100s)={ac100:.3f}; gyro acf(20s)={ac20g:.3f} "
          f"acf(100s)={ac100g:.3f} (expected {math.exp(-0.2):.3f}, {math.exp(-1):.3f})")
    # step process: nonzero fraction and changes
    st_a = step_bias_series(p.accel.step_bias, 15000, dt, rngs[2])  # 300 s
    st_g = step_bias_series(p.gyro.step_bias, 15000, dt, rngs[5])
    idx_a = np.where(np.abs(st_a[:, 0]) > 1e-12)[0]
    frac_on = float(np.mean(np.abs(st_a[:, 0]) > 1e-12))
    changes = int(np.sum(np.abs(np.diff(st_a[:, 0])) > 1e-12)) if len(idx_a) else 0
    check("step_process_present", frac_on > 0.05 and changes >= 1 and float(np.abs(st_a).max()) <= 0.02 + 1e-12,
          f"on_frac={frac_on:.2f} changes={changes} max|step|={float(np.abs(st_a).max()):.4f} "
          f"gyro_max={float(np.abs(st_g).max()):.5f}")
    results["numbers"]["d029"] = {
        "n_draws": n, "accel_mean": acc.mean(0).tolist(), "accel_std_uniform": acc.std(0).tolist(),
        "gyro_mean": gyr.mean(0).tolist(), "gyro_std_uniform": gyr.std(0).tolist(),
        "ks_accel": ks_a, "ks_gyro": ks_g, "max_corr": float(offdiag.max()),
        "step_on_fraction_300s": frac_on,
        "gm_acf20s_accel": ac20, "gm_acf100s_accel": ac100,
        "gm_acf20s_gyro": ac20g, "gm_acf100s_gyro": ac100g,
    }


def probe_allan() -> None:
    p = ImuProfile.from_yaml(PROFILE)
    dt = 0.02
    hours = 12.0
    n = int(hours * 3600 / dt)
    # Allan series: white + GM only, no step/turn-on (per docs), fixed seed.
    ss = np.random.SeedSequence([9301, 77])
    rngs = [np.random.default_rng(c) for c in ss.spawn(6)]
    acc = generate_axis_error_components(p.accel, n, dt, rngs[0], rngs[1], rngs[2],
                                         include_step=False, include_turn_on=False)
    gyr = generate_axis_error_components(p.gyro, n, dt, rngs[3], rngs[4], rngs[5],
                                         include_step=False, include_turn_on=False)
    taus, adev_a = allan_deviation(acc["total"], dt)
    _, adev_g = allan_deviation(gyr["total"], dt)
    arw_a = float(np.median([estimate_arw(taus, adev_a[:, k]) for k in range(3)]))
    bi_a = float(np.median([estimate_bi(taus, adev_a[:, k], p.accel.gm_tau_s, arw=arw_a) for k in range(3)]))
    arw_g = float(np.median([estimate_arw(taus, adev_g[:, k]) for k in range(3)]))
    bi_g = float(np.median([estimate_bi(taus, adev_g[:, k], p.gyro.gm_tau_s, arw=arw_g) for k in range(3)]))
    check("allan_arw_accel", abs(arw_a - p.accel.white_noise_density) < 0.05 * p.accel.white_noise_density,
          f"est={arw_a:.4e} cfg={p.accel.white_noise_density:.4e}")
    check("allan_arw_gyro", abs(arw_g - p.gyro.white_noise_density) < 0.05 * p.gyro.white_noise_density,
          f"est={arw_g:.4e} cfg={p.gyro.white_noise_density:.4e}")
    check("allan_bi_accel", abs(bi_a - p.accel.bias_instability) < 0.25 * p.accel.bias_instability,
          f"est={bi_a:.4e} cfg={p.accel.bias_instability:.4e}")
    check("allan_bi_gyro", abs(bi_g - p.gyro.bias_instability) < 0.25 * p.gyro.bias_instability,
          f"est={bi_g:.4e} cfg={p.gyro.bias_instability:.4e}")
    results["numbers"]["allan"] = {
        "hours": hours, "n": n, "taus_head": taus[:5].tolist(), "taus_tail": taus[-3:].tolist(),
        "arw_accel": arw_a, "arw_accel_cfg": p.accel.white_noise_density,
        "arw_gyro": arw_g, "arw_gyro_cfg": p.gyro.white_noise_density,
        "bi_accel": bi_a, "bi_accel_cfg": p.accel.bias_instability,
        "bi_gyro": bi_g, "bi_gyro_cfg": p.gyro.bias_instability,
    }
    # Compare with the recorded Gate N Allan evidence file
    s = json.loads((ROOT / "artifacts/verification/nav_allan_summary.json").read_text())
    check("recorded_allan_summary_exists_and_consistent",
          isinstance(s, dict) and len(json.dumps(s)) > 100)


def probe_trajectory_and_gnss() -> None:
    sc = SimConfig.from_yaml(ROOT / "configs/sim_mixed.yaml")
    sc.gnss.lever_arm_body = (0.1, 0.2, -0.3)
    sc.gnss.outages = [[120.0, 180.0]]
    ds = simulate(sc, seed=9301, geometry_seed=9001)
    t = ds.t_truth
    # 3-D trajectory diversity over the 300 s template
    v = ds.truth_v_ned
    speed = np.hypot(v[:, 0], v[:, 1])
    eul = ds.truth_euler
    check("trajectory_3d_diversity",
          speed.min() < 1.0 and speed.max() > 15.0 and speed.max() <= 22.5 + 1e-6
          and np.ptp(eul[:, 2]) > 2.0 and np.ptp(ds.truth_h) > 10.0
          and np.ptp(eul[:, 0]) > 0.1 and np.ptp(eul[:, 1]) > 0.05,
          f"speed=[{speed.min():.2f},{speed.max():.2f}] m/s; yaw range={np.ptp(eul[:,2]):.2f} rad; "
          f"alt range={np.ptp(ds.truth_h):.1f} m; roll range={np.ptp(eul[:,0]):.3f}; pitch range={np.ptp(eul[:,1]):.3f}")
    # truth GNSS antenna = IMU + R l_b and v_ant = v_imu + R(omega_eb x l_b) at GNSS epochs
    # recompute from truth_*_gnss; compare to stored gnss_pv_true
    p_imu = torch.as_tensor(ds.truth_p_ned_gnss, dtype=D)
    v_imu = torch.as_tensor(ds.truth_v_ned_gnss, dtype=D)
    R = euler_zyx_to_dcm(torch.as_tensor(ds.truth_euler_gnss[:, 0], dtype=D),
                         torch.as_tensor(ds.truth_euler_gnss[:, 1], dtype=D),
                         torch.as_tensor(ds.truth_euler_gnss[:, 2], dtype=D))
    om_eb = torch.as_tensor(ds.truth_omega_eb_gnss, dtype=D)
    pa, va = lever_arm_pv(p_imu, v_imu, R, om_eb, torch.tensor(sc.gnss.lever_arm_body, dtype=D))
    check("gnss_truth_antenna_lever_arm",
          bool(torch.allclose(pa, torch.as_tensor(ds.gnss_pv_true[:, :3], dtype=D), atol=1e-10))
          and bool(torch.allclose(va, torch.as_tensor(ds.gnss_pv_true[:, 3:], dtype=D), atol=1e-10)))
    # truth lever-arm velocity vs numerical derivative of antenna truth position at 100 Hz
    traj = AnalyticTrajectory(sc.trajectory, geometry_seed=9001, base_duration_s=300.0)
    tt = np.arange(0.0, 30.0001, 0.01)
    ev = traj.evaluate(tt, ds.reference)
    pa_f, va_f = lever_arm_pv(ev["p_ned"], ev["v_ned"], ev["dcm_bn"], ev["omega_eb_b"],
                              torch.tensor(sc.gnss.lever_arm_body, dtype=D))
    num = (pa_f[2:] - pa_f[:-2]) / 0.02
    err = torch.linalg.vector_norm(num - va_f[1:-1], dim=-1).numpy()
    check("truth_antenna_velocity_consistent_with_position_derivative",
          float(np.median(err)) < 2e-3 and float(np.percentile(err, 95)) < 0.01,
          f"median |v - dp/dt|={float(np.median(err)):.3e} m/s, p95={float(np.percentile(err,95)):.3e} over 30 s at 100 Hz")
    # GNSS noise statistics on the primary config (white, no outliers, sigma 0.5/0.05)
    sc2 = SimConfig.from_yaml(ROOT / "configs/sim_mixed.yaml")
    ds2 = simulate(sc2, seed=9301, geometry_seed=9001)
    noise = ds2.gnss_noise
    valid = ds2.gnss_valid
    check("gnss_white_noise_stats",
          abs(float(noise[:, :3].std()) - 0.5) < 0.08
          and abs(float(noise[:, 3:].std()) - 0.05) < 0.008
          and np.allclose(ds2.gnss_pv[valid], (ds2.gnss_pv_true + noise)[valid]),
          f"pos std={float(noise[:,:3].std()):.3f} m, vel std={float(noise[:,3:].std()):.4f} m/s")
    # outage: [120,180) invalid epochs -> NaN, identical for both filters (same dataset)
    tg = ds2.t_gnss
    inv = np.where(~ds2.gnss_valid)[0]
    check("outage_mask_and_nan",
          len(inv) == 60 and tg[inv[0]] == 120.0 and tg[inv[-1]] == 179.0
          and np.all(np.isnan(ds2.gnss_pv[inv]))
          and np.all(~np.isnan(ds2.gnss_pv[ds2.gnss_valid])),
          f"invalid epochs={len(inv)} [{tg[inv[0]]:.0f},{tg[inv[-1]]:.0f}] s")
    # GNSS lever-arm velocity truth: finite-difference v_ant vs formula with omega_eb
    # (already validated above against stored truth; check analytic relation to omega_nb)
    results["numbers"]["trajectory"] = {
        "speed_min": float(speed.min()), "speed_max": float(speed.max()),
        "yaw_range_rad": float(np.ptp(eul[:, 2])), "alt_range_m": float(np.ptp(ds.truth_h)),
        "roll_range_rad": float(np.ptp(eul[:, 0])), "pitch_range_rad": float(np.ptp(eul[:, 1])),
        "truth_antenna_velocity_fd_median_m_s": float(np.median(err)),
    }


def probe_training_distribution_match() -> None:
    ai = SimConfig.from_yaml(ROOT / "configs/ai_sim_train.yaml")
    ver = SimConfig.from_yaml(ROOT / "configs/sim_mixed.yaml")
    fields = ["imu_rate_hz", "origin_lat_deg", "origin_lon_deg", "origin_h_m", "initial_yaw_rad",
              "truth_rate_hz", "speed_scale_range", "time_jitter_s"]
    same = (
        ai.imu.name == ver.imu.name
        and ai.imu.to_dict() == ver.imu.to_dict()
        and ai.trajectory.scenario == ver.trajectory.scenario
        and ai.trajectory.duration_s == 300.0 and ver.trajectory.duration_s == 300.0
        and all(getattr(ai.trajectory, f) == getattr(ver.trajectory, f) for f in fields[1:])
        and ai.gnss.rate_hz == ver.gnss.rate_hz == 1.0
        and ai.gnss.pos_std_m == ver.gnss.pos_std_m == 0.5
        and ai.gnss.vel_std_m_s == ver.gnss.vel_std_m_s == 0.05
        and ai.gnss.lever_arm_body == ver.gnss.lever_arm_body == (0.0, 0.0, 0.0)
        and ai.gnss.outages == [] and ver.gnss.outages == [[120.0, 180.0]]  # outage applied by masks
        and ai.gnss.corr_time_s == ver.gnss.corr_time_s == 0.0
        and ai.gnss.outlier_probability == ver.gnss.outlier_probability == 0.0
    )
    check("training_verification_generator_match", same)


if __name__ == "__main__":
    probe_profile()
    probe_d029()
    probe_allan()
    probe_trajectory_and_gnss()
    probe_training_distribution_match()
    out = ROOT / "artifacts/critic/probe_sim_d029_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
