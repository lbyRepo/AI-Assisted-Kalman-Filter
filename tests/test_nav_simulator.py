import math
from pathlib import Path

import numpy as np
import pytest
import torch

from dlkf.nav import frames as F
from dlkf.nav.config import SimConfig
from dlkf.nav.mechanization import propagate_state
from dlkf.nav.simulator import simulate
from dlkf.nav.state import NavState

CFG = Path(__file__).resolve().parents[1] / "configs"
D = torch.float64


def mixed_cfg(duration=20.0, outages=(), start=0.0, profile="nav_imu_adis16465.yaml", geometry_seed=None):
    cfg = SimConfig.from_yaml(CFG / "sim_mixed.yaml")
    cfg.trajectory.duration_s = float(duration)
    cfg.trajectory.start_time_s = float(start)
    cfg.trajectory.geometry_seed = geometry_seed
    cfg.gnss.outages = [list(x) for x in outages]
    if profile != "nav_imu_adis16465.yaml":
        from dlkf.nav.config import ImuProfile

        cfg.imu = ImuProfile.from_yaml(CFG / profile)
    return cfg


def test_profile_config_values_and_units():
    from dlkf.nav.config import ImuProfile

    adis = ImuProfile.from_yaml(CFG / "nav_imu_adis16465.yaml")
    g = 9.80665
    assert adis.accel.white_noise_density == pytest.approx(23e-6 * g, rel=1e-12)
    assert adis.accel.bias_instability == pytest.approx(3.6e-6 * g, rel=1e-12)
    assert adis.accel.gm_tau_s == 100.0
    assert adis.gyro.white_noise_density == pytest.approx(0.15 * math.pi / 180.0 / 60.0, rel=1e-12)
    assert adis.gyro.bias_instability == pytest.approx(2.0 * math.pi / 180.0 / 3600.0, rel=1e-12)
    assert adis.gyro.gm_tau_s == 100.0
    assert adis.accel.step_bias.mode == "random"
    assert adis.gyro.turn_on_bias == (0.0, 0.0, 0.0)
    bno = ImuProfile.from_yaml(CFG / "nav_imu_bno055.yaml")
    assert bno.accel.white_noise_density == pytest.approx(150e-6 * g, rel=1e-12)
    assert bno.gyro.white_noise_density == pytest.approx(0.014 * math.pi / 180.0, rel=1e-12)
    assert bno.gyro.white_noise_density > adis.gyro.white_noise_density
    assert bno.accel.bias_instability > adis.accel.bias_instability
    # secondary profile unchanged: fixed turn-on biases, no D029 random draw
    assert bno.accel.random_turn_on_bias_max == 0.0
    assert bno.gyro.random_turn_on_bias_max == 0.0
    assert bno.accel.turn_on_bias == (0.25, -0.18, 0.12)
    assert bno.gyro.turn_on_bias == pytest.approx((0.4 * math.pi / 180.0, -0.2 * math.pi / 180.0, 0.3 * math.pi / 180.0))
    # profile round-trip preserves the D029 field
    adis2 = ImuProfile.from_dict(adis.to_dict())
    assert adis2.accel.random_turn_on_bias_max == pytest.approx(0.02)
    assert adis2.gyro.random_turn_on_bias_max == pytest.approx(0.0002)


def test_simulate_shapes_and_times():
    cfg = mixed_cfg(duration=10.0)
    ds = simulate(cfg, seed=9501, geometry_seed=9001)
    assert ds.imu_rate_hz == 50.0 and ds.gnss_rate_hz == 1.0 and ds.truth_rate_hz == 100.0
    assert ds.t_truth.shape == (1001,) and ds.t_imu.shape == (501,) and ds.t_gnss.shape == (11,)
    assert ds.t_truth[1] - ds.t_truth[0] == pytest.approx(0.01)
    assert ds.t_imu[1] - ds.t_imu[0] == pytest.approx(0.02)
    assert ds.t_gnss[1] - ds.t_gnss[0] == pytest.approx(1.0)
    assert ds.imu_raw.shape == (501, 6) and ds.imu_ideal.shape == (501, 6)
    assert ds.gnss_pv.shape == (11, 6)
    assert ds.truth_p_ned.shape == (1001, 3)
    assert ds.truth_p_ned_imu.shape == (501, 3)
    assert ds.reference.to_dict()["lat0_rad"] == pytest.approx(math.radians(52.0))
    assert ds.reference.to_dict()["lon0_rad"] == pytest.approx(math.radians(9.95))
    assert ds.reference.to_dict()["h0"] == pytest.approx(100.0)
    # starts at rest at the origin
    assert np.allclose(ds.truth_p_ned[0], 0.0)
    assert np.allclose(ds.truth_v_ned[0], 0.0)
    assert np.allclose(ds.truth_euler[0], 0.0)
    # output truth at GNSS epochs is consistent with truth at the nearest truth sample
    for j, t in enumerate(ds.t_gnss):
        k = int(round(t / ds.dt_truth))
        assert np.allclose(ds.truth_p_ned_gnss[j], ds.truth_p_ned[k], atol=1e-10)
        assert np.allclose(ds.truth_v_ned_gnss[j], ds.truth_v_ned[k], atol=1e-10)
    # static first epoch: 50 Hz IMU sample zero is instantaneous ideal at t0
    f0 = torch.tensor(ds.imu_ideal[0, :3])
    assert f0[2].item() == pytest.approx(-F.normal_gravity(torch.tensor(math.radians(52.0)), torch.tensor(100.0)).item(), abs=1e-6)


def test_simulate_determinism_and_seed_streams():
    cfg = mixed_cfg(duration=8.0)
    a = simulate(cfg, seed=9501, geometry_seed=9001)
    b = simulate(cfg, seed=9501, geometry_seed=9001)
    keys = ["imu_raw", "imu_ideal", "gnss_pv", "gnss_pv_true", "truth_p_ned_imu", "bias_a_total", "bias_g_total"]
    for k in keys:
        assert np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True), k
    # same trial seed, different geometry: noise/bias streams identical, geometry differs
    c = simulate(cfg, seed=9501, geometry_seed=9002)
    assert np.array_equal(a.bias_a_total, c.bias_a_total)
    assert np.array_equal(a.bias_g_total, c.bias_g_total)
    assert np.array_equal(a.gnss_noise, c.gnss_noise, equal_nan=True)
    assert not np.allclose(a.truth_p_ned_imu, c.truth_p_ned_imu)
    # different trial seed changes the stochastic errors
    d = simulate(cfg, seed=9502, geometry_seed=9001)
    assert not np.array_equal(a.bias_a_total, d.bias_a_total)
    assert not np.array_equal(a.gnss_noise, d.gnss_noise, equal_nan=True)


def test_outage_mask_nan_and_configurable_timing():
    cfg = mixed_cfg(duration=60.0, outages=[[20.0, 40.0]])
    ds = simulate(cfg, seed=9501, geometry_seed=9003)
    assert ds.gnss_valid.shape == (61,)
    idx = np.where(~ds.gnss_valid)[0]
    assert idx[0] == 20 and idx[-1] == 39 and len(idx) == 20
    assert not ds.gnss_valid[20] and not ds.gnss_valid[39]
    assert ds.gnss_valid[40] and ds.gnss_valid[19] and ds.gnss_valid[0]
    assert np.isnan(ds.gnss_pv[~ds.gnss_valid]).all()
    assert np.isfinite(ds.gnss_pv[ds.gnss_valid]).all()
    assert np.isfinite(ds.gnss_pv_true).all()
    assert ds.outage_intervals == [[20.0, 40.0]]
    # timing is data-side configurable
    cfg2 = mixed_cfg(duration=20.0, outages=[[5.0, 10.0]])
    ds2 = simulate(cfg2, seed=9501, geometry_seed=9003)
    assert not ds2.gnss_valid[5] and ds2.gnss_valid[10]


def test_trajectory_motion_diversity():
    cfg = mixed_cfg(duration=300.0, outages=[[120.0, 180.0]])
    ds = simulate(cfg, seed=9501, geometry_seed=9001)
    speed = np.linalg.norm(ds.truth_v_ned, axis=1)
    assert speed.max() > 18.0 and speed.max() <= 22.6
    assert speed.min() < 0.2  # stops
    assert np.count_nonzero(speed < 0.1) > 50
    # acceleration and braking
    dspeed = np.diff(speed) / ds.dt_truth
    assert dspeed.max() > 0.8 and dspeed.min() < -0.8
    # altitude change
    assert ds.truth_h.max() - ds.truth_h.min() > 3.0
    # left and right turns (both yaw-rate signs) incl. figure-eight
    yaw = np.unwrap(ds.truth_euler[:, 2])
    yaw_rate = np.diff(yaw) / ds.dt_truth
    assert yaw_rate.max() > 0.08 and yaw_rate.min() < -0.08
    assert yaw.max() - yaw.min() > 5.0
    # roll/pitch small and non-trivial
    assert np.abs(ds.truth_euler[:, 0]).max() > 0.02
    assert np.abs(ds.truth_euler[:, 0]).max() < 0.2
    # planar displacement over the trajectory
    disp = ds.truth_p_ned[-1, :2]
    assert np.linalg.norm(disp) > 500.0
    # the 60 s outage is a moving tunnel-like segment
    out = (ds.t_truth >= 120) & (ds.t_truth < 180)
    assert speed[out].mean() > 8.0
    assert ds.gnss_valid[120:180].sum() == 0


def test_gnss_antenna_lever_arm_truth():
    cfg = mixed_cfg(duration=20.0, outages=[])
    lever = [0.7, -0.2, 1.3]
    cfg.gnss.lever_arm_body = tuple(lever)
    cfg.gnss.pos_std_m = 0.0
    cfg.gnss.vel_std_m_s = 0.0
    cfg.imu.accel.white_noise_density = 0.0
    cfg.imu.accel.bias_instability = 0.0
    cfg.imu.accel.step_bias.mode = "none"
    cfg.imu.gyro.white_noise_density = 0.0
    cfg.imu.gyro.bias_instability = 0.0
    cfg.imu.gyro.step_bias.mode = "none"
    cfg.imu.accel.turn_on_bias = (0.0, 0.0, 0.0)
    cfg.imu.gyro.turn_on_bias = (0.0, 0.0, 0.0)
    cfg.imu.accel.random_turn_on_bias_max = 0.0
    cfg.imu.gyro.random_turn_on_bias_max = 0.0
    ds = simulate(cfg, seed=9501, geometry_seed=9004)
    l_b = torch.tensor(lever, dtype=D)
    for j in range(ds.t_gnss.size):
        roll, pitch, yaw = ds.truth_euler_gnss[j]
        C = F.euler_zyx_to_dcm(torch.tensor(roll, dtype=D), torch.tensor(pitch, dtype=D), torch.tensor(yaw, dtype=D))
        p = torch.tensor(ds.truth_p_ned_gnss[j], dtype=D) + C @ l_b
        omega_eb = torch.tensor(ds.truth_omega_eb_gnss[j], dtype=D)
        v = torch.tensor(ds.truth_v_ned_gnss[j], dtype=D) + C @ torch.linalg.cross(omega_eb, l_b, dim=-1)
        assert np.allclose(ds.gnss_pv_true[j, :3], p.numpy(), atol=1e-9)
        assert np.allclose(ds.gnss_pv_true[j, 3:], v.numpy(), atol=1e-9)
        if ds.gnss_valid[j]:
            assert np.allclose(ds.gnss_pv[j], ds.gnss_pv_true[j], atol=1e-9)
    # stationary body lever-arm velocity should vanish when omega_eb is correct
    # (the trajectory starts at rest; check a stationary epoch if present)
    assert np.allclose(ds.truth_v_ned_gnss[0], 0.0, atol=1e-8)


def _truth_state_from_dataset(ds, k):
    def tt(a):
        return torch.as_tensor(a, dtype=D)

    return NavState(
        lat=tt(ds.truth_lat_imu[k]), lon=tt(ds.truth_lon_imu[k]), h=tt(ds.truth_h_imu[k]),
        v=tt(ds.truth_v_ned_imu[k]), q=tt(ds.truth_q_imu[k]),
        b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D),
    )


def test_ideal_imu_truth_replay_60s():
    cfg = mixed_cfg(duration=60.0, outages=[])
    ds = simulate(cfg, seed=9501, geometry_seed=9001)
    state = _truth_state_from_dataset(ds, 0)
    ideal = torch.as_tensor(ds.imu_ideal, dtype=D)
    zero = torch.zeros(6, dtype=D)
    for k in range(1, ds.t_imu.size):
        state = propagate_state(state, ideal[k], ds.dt_imu, zero)
    p_err = (state.position_ned(ds.reference) - torch.tensor(ds.truth_p_ned_imu[-1], dtype=D)).norm().item()
    v_err = (state.v - torch.tensor(ds.truth_v_ned_imu[-1], dtype=D)).norm().item()
    att_err = F.rotvec_from_quat(F.quat_mul(state.q, F.quat_conj(torch.tensor(ds.truth_q_imu[-1], dtype=D))))
    assert p_err < 0.02
    assert v_err < 5e-4
    assert torch.linalg.vector_norm(att_err).item() < 1e-5


def test_reference_origin_is_config_datum_not_truth():
    """The dataset reference comes from configuration, not reference truth."""
    cfg = mixed_cfg(duration=8.0)
    a = simulate(cfg, seed=9501, geometry_seed=9001)
    # different trial seed (different truth/noise) -> identical reference origin
    b = simulate(cfg, seed=9502, geometry_seed=9001)
    assert a.reference.to_dict() == b.reference.to_dict()
    # even a non-zero start keeps the configured datum, not truth-at-start
    cfg2 = mixed_cfg(duration=8.0)
    cfg2.trajectory.start_time_s = 20.0
    c = simulate(cfg2, seed=9501, geometry_seed=9001)
    assert c.reference.to_dict() == a.reference.to_dict()
    assert np.linalg.norm(c.truth_p_ned[0]) > 10.0


def test_imu_rate_configurable_100hz():
    cfg = mixed_cfg(duration=2.0)
    cfg.imu_rate_hz = 100.0
    ds = simulate(cfg, seed=9501, geometry_seed=9001)
    assert ds.t_imu.shape == (201,)
    assert ds.t_imu[1] - ds.t_imu[0] == pytest.approx(0.01)
    assert ds.imu_raw.shape == (201, 6) and ds.imu_ideal.shape == (201, 6)
    assert ds.truth_p_ned_imu.shape == (201, 3)


def test_d029_random_turn_on_bias_determinism_geometry_and_components():
    """D029: trial-seed constant turn-on draw, geometry-independent, recorded."""
    from dlkf.nav.config import ImuProfile
    from dlkf.nav.simulator import NOISE_STREAM_NAMES, sample_turn_on_bias

    profile = ImuProfile.from_yaml(CFG / "nav_imu_adis16465.yaml")
    a = sample_turn_on_bias(profile, 9501)
    b = sample_turn_on_bias(profile, 9501)
    c = sample_turn_on_bias(profile, 9502)
    for k in ("accel_random_draw", "gyro_random_draw", "accel_total_constant", "gyro_total_constant"):
        assert np.array_equal(a[k], b[k])
        assert not np.array_equal(a[k], c[k])
    # within the D029 uniform bounds per axis
    assert np.abs(a["accel_random_draw"]).max() <= 0.02 + 1e-15
    assert np.abs(a["gyro_random_draw"]).max() <= 0.0002 + 1e-15
    assert np.array_equal(a["accel_total_constant"], a["accel_random_draw"])  # fixed ADIS bias = 0
    assert np.allclose(a["accel_fixed"], 0.0) and np.allclose(a["gyro_fixed"], 0.0)

    cfg = mixed_cfg(duration=8.0, outages=[])
    d1 = simulate(cfg, seed=9501, geometry_seed=9001)
    d2 = simulate(cfg, seed=9501, geometry_seed=9002)
    d3 = simulate(cfg, seed=9502, geometry_seed=9001)
    # same trial seed, different geometry: identical constant bias and all
    # GM/step/white realizations; trajectories differ
    for name in ("bias_a_const", "bias_g_const", "bias_a_gm", "bias_g_gm",
                 "bias_a_step", "bias_g_step", "bias_a_total", "bias_g_total"):
        assert np.array_equal(getattr(d1, name), getattr(d2, name)), name
    assert not np.allclose(d1.truth_p_ned_imu, d2.truth_p_ned_imu)
    # constant component is constant in time, equals the sampled draw + metadata
    assert np.allclose(d1.bias_a_const, d1.bias_a_const[0])
    assert np.allclose(d1.bias_g_const, d1.bias_g_const[0])
    assert np.allclose(d1.bias_a_const[0], a["accel_total_constant"])
    assert np.allclose(d1.bias_g_const[0], a["gyro_total_constant"])
    meta = d1.metadata["turn_on_bias"]
    assert np.allclose(meta["accel_random_draw"], a["accel_random_draw"])
    assert meta["accel_bounds_uniform_abs_m_s2"] == 0.02
    assert meta["gyro_bounds_uniform_abs_rad_s"] == 0.0002
    assert meta["d029_stress_feature"] is True
    assert "accel_turn_on" in NOISE_STREAM_NAMES and "gyro_turn_on" in NOISE_STREAM_NAMES
    assert d1.metadata["noise_streams"] == list(NOISE_STREAM_NAMES) and len(NOISE_STREAM_NAMES) == 11
    # different trial seed changes the constant draw
    assert not np.allclose(d1.bias_a_const, d3.bias_a_const)
    assert not np.array_equal(d1.bias_a_gm, d3.bias_a_gm)

    # component sums and raw IMU reconstruction
    for name in ("a", "g"):
        gm = getattr(d1, f"bias_{name}_gm")
        step = getattr(d1, f"bias_{name}_step")
        const = getattr(d1, f"bias_{name}_const")
        total = getattr(d1, f"bias_{name}_total")
        assert np.allclose(total, gm + step + const, atol=1e-15, rtol=0)
    # raw - ideal - total bias is exactly the white-noise component
    # (check its empirical per-sample std against the profile noise density)
    dt = d1.dt_imu
    white_a = d1.imu_raw[:, :3] - d1.imu_ideal[:, :3] - d1.bias_a_total
    white_g = d1.imu_raw[:, 3:] - d1.imu_ideal[:, 3:] - d1.bias_g_total
    assert np.median(white_a.std(axis=0)) == pytest.approx(
        d1.imu_profile.accel.white_noise_density / np.sqrt(dt), rel=0.08
    )
    assert np.median(white_g.std(axis=0)) == pytest.approx(
        d1.imu_profile.gyro.white_noise_density / np.sqrt(dt), rel=0.08
    )
    # two independent generations with the same trial seed are bit-identical
    d4 = simulate(cfg, seed=9501, geometry_seed=9001)
    assert np.array_equal(d1.imu_raw, d4.imu_raw)
    assert np.array_equal(d1.bias_a_const, d4.bias_a_const)
    assert d1.metadata["turn_on_bias"] == d4.metadata["turn_on_bias"]


def test_d029_secondary_profile_has_no_random_turn_on_draw():
    from dlkf.nav.config import ImuProfile

    cfg = mixed_cfg(duration=3.0, outages=[])
    cfg.imu = ImuProfile.from_yaml(CFG / "nav_imu_bno055.yaml")
    ds = simulate(cfg, seed=9501, geometry_seed=9001)
    assert ds.imu_profile.accel.random_turn_on_bias_max == 0.0
    assert np.allclose(ds.bias_a_const, np.asarray(ds.imu_profile.accel.turn_on_bias))
    assert np.allclose(ds.bias_g_const, np.asarray(ds.imu_profile.gyro.turn_on_bias))
    meta = ds.metadata["turn_on_bias"]
    assert np.allclose(meta["accel_random_draw"], 0.0)
    assert np.allclose(meta["gyro_random_draw"], 0.0)
    assert np.allclose(meta["accel_total_constant"], ds.imu_profile.accel.turn_on_bias)
