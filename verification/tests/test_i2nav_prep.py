"""Tests for the i2Nav real-pilot preparation (D023/D024/D031)."""
from __future__ import annotations

import numpy as np
import pytest

from i2nav_prep import (
    DOWN_SAMPLE_FACTOR,
    LEVER_ARM_BODY,
    RAW_DIR,
    build_gnss_stream,
    downsample_imu,
    metadata_R,
    prepare_sequence,
    truth_at_times,
    truth_frame_offset,
)

REAL_BUILDING00 = (RAW_DIR / "building00" / "building00_OEM7_GNSS.pos").exists()


def test_metadata_R_includes_within_epoch_cross_covariance():
    std = np.tile(np.array([[0.1, 0.2, 0.3]]), (20, 1))
    info = metadata_R(std, dt=1.0, quantile=95.0)
    R = np.array(info["R"])
    assert R.shape == (6, 6)
    assert np.allclose(R, R.T)
    assert np.all(np.linalg.eigvalsh(R) > 0)
    # R_pp = sigma^2, R_pv = sigma^2/dt, R_vv = 2 sigma^2 / dt^2
    assert np.allclose(np.diag(R)[:3], [0.01, 0.04, 0.09])
    assert np.allclose(R[:3, 3:], np.diag([0.01, 0.04, 0.09]))
    assert np.allclose(R[3:, 3:], np.diag([0.02, 0.08, 0.18]))
    assert info["include_within_epoch_pv_cross"] is True
    assert info["sigma_pos_ned_m"] == [0.1, 0.2, 0.3]


def test_metadata_R_diagonal_variant_has_zero_cross_block():
    std = np.tile(np.array([[0.1, 0.2, 0.3]]), (20, 1))
    full = np.array(metadata_R(std, dt=1.0)["R"])
    diag = np.array(metadata_R(std, dt=1.0, include_cross=False)["R"])
    assert np.allclose(diag[:3, 3:], 0.0)
    assert np.allclose(diag[3:, :3], 0.0)
    assert np.allclose(np.diag(full), np.diag(diag))  # same marginal variances


def test_metadata_R_uses_quantile_of_metadata():
    std = np.zeros((101, 3))
    std[:, 0] = np.linspace(0.0, 1.0, 101)
    std[:, 1] = 0.2
    std[:, 2] = 0.3
    info = metadata_R(std, dt=0.5, quantile=95.0)
    # 95th percentile of linspace(0,1,101) is 0.95
    assert info["sigma_pos_ned_m"][0] == pytest.approx(0.95)
    assert info["sigma_vel_ned_m_s"][0] == pytest.approx(np.sqrt(2.0) * 0.95 / 0.5)
    R = np.array(info["R"])
    assert R[0, 3] == pytest.approx(0.95 ** 2 / 0.5)


def test_downsample_sums_four_increments():
    n = 21  # 1 + 5 groups of 4 with one leftover
    t = np.arange(n) * 0.005
    dtheta = np.arange(n)[:, None] * 1e-4 + np.array([0.1, 0.2, 0.3])
    dvel = np.arange(n)[:, None] * 1e-3 + np.array([1.0, 2.0, 3.0])
    imu = np.column_stack([t, dtheta, dvel])
    out = downsample_imu(imu, factor=4)
    assert out["n_50"] == 1 + (n - 1) // 4
    assert out["tt_200_leftover_samples"] == 0
    rates = out["imu_rates"]
    t50 = out["t_imu"]
    # group 1 covers original samples 1..4, time t[4]-t[0]
    dt_group = t[4] - t[0]
    expected_acc = dvel[1:5].sum(axis=0) / dt_group
    expected_gyr = dtheta[1:5].sum(axis=0) / dt_group
    assert np.allclose(rates[1, :3], expected_acc)
    assert np.allclose(rates[1, 3:], expected_gyr)
    assert t50[1] == pytest.approx(t[4])
    assert out["dt_imu"] == pytest.approx(0.02)
    # sample 0 is an instantaneous estimate, accel before gyro
    assert np.allclose(rates[0, :3], dvel[0] / 0.005)
    assert np.allclose(rates[0, 3:], dtheta[0] / 0.005)


def test_downsample_leftover_count():
    n = 23  # floor((23-1)/4)=5 groups, 2 leftover samples
    t = np.arange(n) * 0.005
    imu = np.column_stack([t, np.zeros((n, 3)), np.zeros((n, 3))])
    out = downsample_imu(imu, factor=4)
    assert out["n_50"] == 6
    assert out["tt_200_leftover_samples"] == 2


def _fake_gnss(n=6, offset_lat_deg=0.0, jump_index=None):
    lat = 30.0 + np.arange(n) * 1e-6 + offset_lat_deg
    lon = 114.0 + np.arange(n) * 1e-6
    alt = 20.0 + np.arange(n) * 0.01
    std = np.tile([0.02, 0.02, 0.05], (n, 1))
    gnss = np.column_stack([np.arange(n, dtype=float) + 1000.0, lat, lon, alt, std])
    if jump_index is not None:
        gnss[jump_index, 1] += 1e-4
    return gnss


def test_gnss_velocity_is_backward_difference_and_causal():
    gnss = _fake_gnss()
    s = build_gnss_stream(gnss, anchor_s=1000.0)
    p = s["p_ned_antenna"]
    v = s["v_ned_antenna"]
    assert not s["gnss_valid"][0]
    assert np.all(s["gnss_valid"][1:])
    assert np.allclose(v[1:], np.diff(p, axis=0), equal_nan=True)
    assert np.allclose(s["gnss_pv"][1:, :3], p[1:])
    assert s["first_valid_index"] == 1
    # future GNSS position must not affect an earlier derived velocity
    gnss2 = gnss.copy()
    gnss2[4, 1] += 5e-4  # change epoch 4 only
    s2 = build_gnss_stream(gnss2, anchor_s=1000.0)
    assert np.allclose(s["v_ned_antenna"][:4], s2["v_ned_antenna"][:4], equal_nan=True)
    assert not np.allclose(s["v_ned_antenna"][4], s2["v_ned_antenna"][4])
    # changing the previous epoch affects the current velocity (uses current+previous)
    gnss3 = gnss.copy()
    gnss3[2, 1] += 5e-4
    s3 = build_gnss_stream(gnss3, anchor_s=1000.0)
    assert not np.allclose(s["v_ned_antenna"][3], s3["v_ned_antenna"][3])
    assert np.allclose(s["v_ned_antenna"][:2], s3["v_ned_antenna"][:2], equal_nan=True)


def test_gnss_stream_does_not_require_or_read_truth():
    # build_gnss_stream has no truth argument; the signature is the guarantee.
    import inspect

    sig = inspect.signature(build_gnss_stream)
    assert list(sig.parameters) == ["gnss", "anchor_s"]


def test_truth_at_times_uses_zxy_xyz_attitude_convention():
    # A pure yaw of +90 deg maps body x to NED north->east? With R_nb=Rz(yaw)Ry(pitch)Rx(roll),
    # yaw +90 deg means body x (front) points East and body y (right) points South.
    truth = np.array(
        [
            [0.0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 90.0],
            [1.0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 90.0],
        ]
    )
    out = truth_at_times(truth, np.array([0.5]), np.zeros(3))
    R = out["rot_nb"][0]
    # R_nb @ e_x = Rz(90) e_x = [0, 1, 0]
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(out["euler_zyx"][0], [0.0, 0.0, np.pi / 2], atol=1e-12)


@pytest.mark.skipif(not REAL_BUILDING00, reason="raw i2Nav mirror data not downloaded")
def test_prepare_sequence_real_building00_rules():
    p = prepare_sequence("building00")
    gs = p["gnss"]
    sp = np.hypot(gs["gnss_pv"][:, 3], gs["gnss_pv"][:, 4])
    k0 = p["first_valid_gnss_index"]
    assert k0 >= 1
    assert sp[k0] > 1.0
    assert not gs["gnss_valid"][:k0].any()
    assert gs["gnss_valid"][k0]
    assert p["imu"]["n_50"] == 1 + (p["imu"]["n_200"] - 1) // DOWN_SAMPLE_FACTOR
    assert p["imu"]["rate_hz"] == pytest.approx(50.0, abs=0.1)
    R = np.array(p["R_metadata"]["R"])
    assert R.shape == (6, 6)
    assert np.all(np.linalg.eigvalsh(R) > 0)
    assert p["R_metadata"]["include_within_epoch_pv_cross"] is True
    assert list(LEVER_ARM_BODY) == [0.0, -0.07, -0.365]
    start, end = p["pilot_window_rel"]
    assert end - start == pytest.approx(300.0, abs=1e-9)
    s0, s1 = p["scoring_window_rel"]
    assert s0 >= start + 60.0 - 1e-9
    assert s1 <= end + 1e-9
    assert s0 < s1


@pytest.mark.skipif(not REAL_BUILDING00, reason="raw i2Nav mirror data not downloaded")
def test_frame_offset_aligns_first_common_epoch():
    from i2nav_prep import load_raw

    raw = load_raw("building00")
    truth = raw["truth"]
    anchor = float(raw["imu"][0, 0])
    gs = build_gnss_stream(raw["gnss"], anchor)
    align = truth_frame_offset(truth, raw["gnss"][:, 0], gs["p_ned_antenna"])
    j = align["gnss_index"]
    jt = align["truth_index"]
    R = np.array(align["truth_rot_at_alignment"])
    offset = np.asarray(align["offset_ned_m"])
    # truth_imu_at_common + offset should equal measured antenna minus lever arm
    lhs = truth[jt, 1:4] + offset + R @ LEVER_ARM_BODY
    assert np.allclose(lhs, gs["p_ned_antenna"][j], atol=1e-9)
