import math
from pathlib import Path

import numpy as np
import pytest

from dlkf.nav.allan import allan_deviation, estimate_arw, estimate_bi
from dlkf.nav.config import ImuProfile, StepBiasSpec
from dlkf.nav.imu import (
    gauss_markov_series,
    generate_axis_error_components,
    generate_static_error_series,
    step_bias_series,
    white_noise_series,
)

CFG = Path(__file__).resolve().parents[1] / "configs"
PROFILE = ImuProfile.from_yaml(CFG / "nav_imu_adis16465.yaml")


def test_white_noise_sample_std_and_allan_arw():
    dt = 0.02
    spec = PROFILE.gyro
    rng = np.random.default_rng(123)
    n = 200_000
    w = white_noise_series(spec, n, dt, rng)
    expected_std = spec.white_noise_density / np.sqrt(dt)
    assert np.median(w.std(axis=0)) == pytest.approx(expected_std, rel=0.02)
    # Allan deviation of white noise: sigma_A(tau) = N / sqrt(tau)
    taus, adev = allan_deviation(w[:, 0], dt)
    sel = (taus >= 0.2) & (taus <= 20.0)
    est = float(np.median(adev[sel] * np.sqrt(taus[sel])))
    assert est == pytest.approx(spec.white_noise_density, rel=0.03)


def test_gauss_markov_stationary_sigma_and_time_constant():
    dt = 0.02
    spec = PROFILE.gyro
    rng = np.random.default_rng(321)
    n = 1_500_000  # 8.3 hours at 50 Hz
    gm = gauss_markov_series(spec, n, dt, rng)
    # stationary 1-sigma (effective independent samples ~ n*dt/(2*tau_c) ~ 1500)
    for ax in range(3):
        assert gm[:, ax].std() == pytest.approx(spec.bias_instability, rel=0.08)
    # lag-1 correlation close to exp(-dt/tau_c)
    for ax in range(3):
        c = np.corrcoef(gm[:-1, ax], gm[1:, ax])[0, 1]
        assert c == pytest.approx(math.exp(-dt / spec.gm_tau_s), abs=2e-3)


def test_step_bias_events_exact_and_random_mode():
    n, dt = 500, 0.02
    spec = StepBiasSpec(
        mode="events",
        events=[{"t_on": 1.0, "t_off": 3.0, "amplitude": [0.1, -0.2, 0.3]}],
    )
    s = step_bias_series(spec, n, dt, None)
    assert np.allclose(s[:50], 0.0)
    assert np.allclose(s[50:150], [0.1, -0.2, 0.3])
    assert np.allclose(s[150:], 0.0)
    # random on/off: piecewise constant, bounded amplitude, independent axes
    rspec = StepBiasSpec(
        mode="random", amplitude_max=0.5, amplitude_distribution="uniform",
        on_duration_s=(2.0, 5.0), off_duration_s=(2.0, 5.0), initial_on_probability=0.4,
    )
    rng = np.random.default_rng(7)
    r = step_bias_series(rspec, 60_000, 0.02, rng)  # 1200 s
    assert np.abs(r).max() <= 0.5 + 1e-15
    for ax in range(3):
        changes = np.count_nonzero(np.diff(r[:, ax]))
        assert changes >= 10
        assert np.count_nonzero(r[:, ax] != 0) > 100
    assert not np.array_equal(r[:, 0], r[:, 1])


def test_generated_components_sum_and_reproducibility():
    dt, n = 0.02, 5000
    rngs = [np.random.default_rng(i) for i in range(3)]
    comp = generate_axis_error_components(PROFILE.gyro, n, dt, *rngs, include_step=True, include_turn_on=True)
    assert np.allclose(comp["total"], comp["white"] + comp["gm"] + comp["step"] + comp["const"])
    assert np.allclose(comp["bias_total"], comp["gm"] + comp["step"] + comp["const"])
    rngs2 = [np.random.default_rng(i) for i in range(3)]
    comp2 = generate_axis_error_components(PROFILE.gyro, n, dt, *rngs2, include_step=True, include_turn_on=True)
    for k in comp:
        assert np.array_equal(comp[k], comp2[k])


def test_allan_recovers_configured_arw_and_bias_instability():
    dt = 0.02
    hours = 6.0
    n = int(hours * 3600 / dt)
    ser = generate_static_error_series(PROFILE, n, dt, seed=5, include_step=False, include_turn_on=False)
    results = {}
    for which in ("gyro", "accel"):
        spec = getattr(PROFILE, which)
        total = ser[which]["total"]
        taus, adev = allan_deviation(total, dt)
        arws, bis = [], []
        for ax in range(3):
            arws.append(estimate_arw(taus, adev[:, ax], 0.5, 5.0))
            bis.append(estimate_bi(taus, adev[:, ax], spec.gm_tau_s))
        arw_med = float(np.median(arws))
        bi_med = float(np.median(bis))
        results[which] = (arw_med, bi_med)
        assert arw_med == pytest.approx(spec.white_noise_density, rel=0.08)
        assert bi_med == pytest.approx(spec.bias_instability, rel=0.25)
    # sanity: gyro and accel numbers differ by orders of magnitude
    assert results["gyro"][0] < results["accel"][0]
    assert results["gyro"][1] < results["accel"][1]


def test_d029_random_turn_on_bias_distribution_and_stream_independence():
    from dlkf.nav.simulator import _noise_rngs, sample_turn_on_bias

    profile = PROFILE
    bounds = {"accel": profile.accel.random_turn_on_bias_max,
              "gyro": profile.gyro.random_turn_on_bias_max}
    assert bounds["accel"] == pytest.approx(0.02)
    assert bounds["gyro"] == pytest.approx(0.0002)
    n_seeds = 6000
    seeds = np.arange(n_seeds)
    draws = {s: np.array([sample_turn_on_bias(profile, int(seed))[f"{s}_random_draw"] for seed in seeds])
             for s in ("accel", "gyro")}
    for sensor, a in bounds.items():
        x = draws[sensor]
        # every draw is inside the uniform bounds, and the bounds are exercised
        assert np.abs(x).max() <= a + 1e-15
        assert x.max() > 0.98 * a and x.min() < -0.98 * a
        # empirical mean/spread compatible with uniform(-a, a)
        assert abs(x.mean()) < 4.0 * a / np.sqrt(3.0 * n_seeds)
        assert x.std() == pytest.approx(a / np.sqrt(3.0), rel=0.04)
        # both signs present on every axis
        for ax in range(3):
            assert (x[:, ax] > 0).any() and (x[:, ax] < 0).any()
    # seed determinism / distinctness
    assert np.array_equal(sample_turn_on_bias(profile, 9501)["accel_random_draw"],
                          sample_turn_on_bias(profile, 9501)["accel_random_draw"])
    assert not np.array_equal(sample_turn_on_bias(profile, 9501)["accel_random_draw"],
                              sample_turn_on_bias(profile, 9502)["accel_random_draw"])
    # structural independence from the GM and white-noise streams: use the
    # documented stream order and check near-zero correlation across seeds
    gm0 = []
    white0 = []
    step0 = []
    turn = []
    for seed in seeds[:4000]:
        rngs = _noise_rngs(int(seed))
        gm0.append(rngs[1].normal(0.0, profile.accel.bias_instability, 3))
        white0.append(rngs[0].normal(0.0, 1.0, 3))
        step0.append(rngs[2].random(3))
        turn.append(sample_turn_on_bias(profile, int(seed))["accel_random_draw"])
    gm0, white0, step0 = np.asarray(gm0), np.asarray(white0), np.asarray(step0)
    turn = np.asarray(turn)
    for other, name in ((gm0, "GM initial"), (white0, "white"), (step0, "on/off schedule")):
        for ax in range(3):
            corr = np.corrcoef(turn[:, ax], other[:, ax])[0, 1]
            assert abs(corr) < 0.08, (name, ax, corr)
