from pathlib import Path

import numpy as np
import pytest

from dlkf.nav.config import FilterConfig, SimConfig
from dlkf.nav.data import SimDataset, load_dataset, save_dataset
from dlkf.nav.schedule import (
    build_outage_mask,
    build_update_schedule,
    map_gnss_to_imu,
    sample_training_outages,
    slice_subtrajectories,
)
from dlkf.nav.simulator import simulate

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"


def test_map_gnss_to_imu_nearest_ceil_and_tolerance():
    t_imu = np.arange(0.0, 1.0 + 1e-12, 0.02)
    t_gnss = np.array([0.0, 0.031, 0.1, 0.999, 2.0])
    idx, mapped, err = map_gnss_to_imu(t_gnss, t_imu, mode="nearest")
    assert idx.tolist() == [0, 2, 5, 50, -1]
    assert mapped[1] == pytest.approx(0.04)
    assert err[1] == pytest.approx(0.009)
    assert np.isnan(mapped[-1]) and np.isnan(err[-1])
    idx2, _, _ = map_gnss_to_imu(t_gnss, t_imu, mode="ceil")
    assert idx2.tolist() == [0, 2, 5, 50, -1]
    idx3, _, _ = map_gnss_to_imu(t_gnss, t_imu, tolerance_s=0.005, mode="nearest")
    assert idx3[1] == -1  # 9 ms from nearest epoch
    assert idx3[0] == 0


def test_build_outage_mask_half_open():
    t = np.arange(0.0, 10.0, 1.0)
    m = build_outage_mask(t, [[2.0, 5.0]])
    assert (~m).sum() == 3
    assert not m[2] and not m[3] and not m[4] and m[5] and m[1]
    m2 = build_outage_mask(t, [[2.0, 5.0], [7.0, 9.0]])
    assert not m2[2] and not m2[7] and not m2[8] and m2[9]
    assert build_outage_mask(t, []).all()


def test_build_update_schedule_uniform_and_irregular():
    t = np.arange(0.0, 10.0, 1.0)
    valid = np.ones_like(t, dtype=bool)
    valid[4] = False
    s2 = build_update_schedule(t, valid, 2.0)
    assert s2.tolist() == [True, False, True, False, False, False, True, False, True, False]
    s3 = build_update_schedule(t, valid, 3.0)
    assert s3.tolist() == [True, False, False, True, False, False, True, False, False, True]
    assert build_update_schedule(t, valid, None).tolist() == valid.tolist()
    ti = np.array([0.0, 0.5, 1.0, 1.7, 2.0])
    si = build_update_schedule(ti, np.ones_like(ti, dtype=bool), 1.0)
    assert si.tolist() == [True, False, True, False, True]


def test_sample_training_outages():
    rng = np.random.default_rng(11)
    iv = sample_training_outages(rng, 60.0, duration_range=(10.0, 20.0), count=2, start_margin_s=10.0, end_margin_s=5.0)
    assert len(iv) == 2
    assert iv[0][0] >= 10.0 - 1e-9 and iv[-1][1] <= 55.0 + 1e-9
    assert iv[0][1] < iv[1][0]
    assert all(10.0 <= (b - a) <= 20.0 for a, b in iv)
    rng2 = np.random.default_rng(11)
    assert iv == sample_training_outages(rng2, 60.0, duration_range=(10.0, 20.0), count=2, start_margin_s=10.0, end_margin_s=5.0)
    assert sample_training_outages(rng, 60.0, count=0) == []
    with pytest.raises(ValueError):
        sample_training_outages(rng, 20.0, duration_range=(10.0, 20.0), count=1, start_margin_s=10.0, end_margin_s=5.0)


def _sim(duration=30.0, outage=((10.0, 20.0),)):
    cfg = SimConfig.from_yaml(CFG / "sim_mixed.yaml")
    cfg.trajectory.duration_s = duration
    cfg.gnss.outages = [list(x) for x in outage]
    return simulate(cfg, seed=9502, geometry_seed=9005)


def test_slice_subtrajectories_rebases_and_clips_outage():
    ds = _sim(30.0, [[10.0, 20.0]])
    sl = slice_subtrajectories(ds, 15.0, starts_s=[5.0])[0]
    assert sl.t_imu[0] == pytest.approx(0.0)
    assert sl.t_imu[-1] == pytest.approx(15.0)
    assert sl.t_truth[0] == pytest.approx(0.0) and sl.t_truth[-1] == pytest.approx(15.0)
    # truth at the slice start equals the parent truth at t=5
    k = int(round(5.0 / ds.dt_imu))
    assert np.allclose(sl.truth_p_ned_imu[0], ds.truth_p_ned_imu[k])
    assert np.allclose(sl.imu_raw, ds.imu_raw[k : k + sl.imu_raw.shape[0]])
    kt = int(round(5.0 / ds.dt_truth))
    assert np.allclose(sl.truth_p_ned[0], ds.truth_p_ned[kt])
    # outage [10,20) clipped to [5,15) in the new time base
    assert sl.outage_intervals == [[5.0, 15.0]]
    assert not sl.gnss_valid[0] or sl.t_gnss[0] == 0.0
    assert sl.gnss_valid.shape[0] == 16
    assert sl.gnss_valid[sl.gnss_valid.size - 1]  # t=15 is the half-open outage end
    assert sl.metadata["slice"]["start_s"] == 5.0
    # non-overlapping default starts
    slices = slice_subtrajectories(ds, 10.0)
    assert len(slices) == 3
    assert [s.t_imu[-1] for s in slices] == [10.0, 10.0, 10.0]


def test_save_load_roundtrip_and_checksum(tmp_path):
    ds = _sim(8.0, [])
    path = tmp_path / "seq.npz"
    checksum = save_dataset(ds, path)
    assert len(checksum) == 64 and path.exists()
    ds2 = load_dataset(path)
    assert ds2.reference.to_dict() == ds.reference.to_dict()
    assert ds2.imu_profile.to_dict() == ds.imu_profile.to_dict()
    assert ds2.seed == ds.seed and ds2.geometry_seed == ds.geometry_seed
    assert ds2.outage_intervals == ds.outage_intervals
    for name, arr in ds.numeric_arrays().items():
        assert np.array_equal(arr, getattr(ds2, name), equal_nan=True), name
    assert ds2.metadata["trial_seed"] == ds.seed


def test_filter_config_defaults_and_validation():
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    assert fc.gate_threshold > 20.0
    R = fc.R_matrix(dtype=__import__("torch").float64)
    assert R.shape == (6, 6)
    assert float(R[0, 0]) == pytest.approx(0.25)
    assert float(R[3, 3]) == pytest.approx(0.0025)
    P = fc.P0_matrix(15)
    assert P.shape == (15, 15)
    assert float(P[8, 8]) == pytest.approx(0.12187)
    fl = FilterConfig.from_yaml(CFG / "nav_learned.yaml")
    assert fl.gate_enabled is False and fl.track_covariance is True
    with pytest.raises(ValueError):
        FilterConfig.from_dict({"unknown_key": 1})
    with pytest.raises(ValueError):
        FilterConfig.from_dict({"p0_diag": [1.0] * 10})
    with pytest.raises(ValueError):
        FilterConfig.from_dict({"R": [[1.0] * 5] * 5})
