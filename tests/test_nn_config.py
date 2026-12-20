import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from dlkf.nav.config import SimConfig

from dlkf.nn.config import (
    VERIFICATION_GEOMETRY_SEEDS,
    VERIFICATION_TRIAL_SEEDS,
    config_hash,
    expand_seed_manifest,
    load_ai_config,
    validate_seed_policy,
    validate_training_config,
    training_seed_pairs,
    validation_seed_pairs,
)
from dlkf.nn.data import (
    build_trajectory_pool,
    gather_batch,
    sample_start_times,
)
from dlkf.nn.train import epoch_length_s, initial_kalman_gain_bias, sample_training_conditions

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "configs"
AI_CONFIGS = [
    "ai_smoke.yaml",
    "ai_pilot_31d.yaml",
    "ai_train_31d.yaml",
    "ai_pilot_30d.yaml",
    "ai_train_30d.yaml",
]


@pytest.mark.parametrize("name", AI_CONFIGS)
def test_ai_configs_validate_and_use_only_allowed_seeds(name):
    cfg = load_ai_config(CFG / name)
    data_cfg = cfg["data"]
    tg, tt = training_seed_pairs(data_cfg)
    vg, vt = validation_seed_pairs(data_cfg)
    assert len(tg) == len(tt) == int(data_cfg["training"]["num_samples"])
    assert len(vg) == len(vt)
    assert all(0 <= s < 9000 for s in tg + tt)
    assert all(9000 <= s <= 9999 for s in vg + vt)
    forbidden = set(VERIFICATION_GEOMETRY_SEEDS) | set(VERIFICATION_TRIAL_SEEDS)
    assert not (set(tg + tt + vg + vt) & forbidden)
    assert not (set(tg + tt) & set(vg + vt))
    manifest = expand_seed_manifest(data_cfg)
    assert manifest["training"]["geometry_seeds"] == tg
    assert manifest["training"]["trial_seeds"] == tt
    assert manifest["forbidden_verification_seeds"]["geometry"] == list(VERIFICATION_GEOMETRY_SEEDS)
    assert cfg["training"]["device"] == "cpu"
    assert cfg["training"]["dtype"] == "float64"
    assert cfg["training"]["selection_metric"] == "validation_total_unweighted_loss"
    # training windows start at t=0 so data-only alignment matches verification
    assert data_cfg["training"]["start_mode"] == "zero"
    assert data_cfg["validation"]["outage_intervals_s"]


def test_paper_protocol_main_config_scale_and_architecture():
    cfg = load_ai_config(CFG / "ai_train_31d.yaml")
    assert cfg["model"]["input_mode"] == "31"
    assert cfg["training"]["epochs"] == 500
    assert cfg["training"]["scheduler_epochs"] == 500
    assert cfg["training"]["batch_size"] == 50
    hours = int(cfg["data"]["training"]["num_samples"]) * float(cfg["data"]["length_s"]) / 3600.0
    assert hours == pytest.approx(8.0)
    assert cfg["training"]["warmup"]["short_epochs"] == 20
    assert cfg["training"]["warmup"]["ramp_end_epoch"] == 40
    assert cfg["training"]["outages"]["duration_range_s"] == [10.0, 30.0]
    assert cfg["training"]["update_stride_s_range"] == [2, 5]
    assert cfg["training"]["optimizer"]["lr"] == pytest.approx(1e-3)
    assert cfg["training"]["optimizer"]["weight_decay"] == pytest.approx(1e-5)
    ablation = load_ai_config(CFG / "ai_train_30d.yaml")
    assert ablation["model"]["input_mode"] == "30"
    pilot = load_ai_config(CFG / "ai_pilot_31d.yaml")
    assert pilot["training"]["epochs"] < 500
    assert int(pilot["data"]["training"]["num_samples"]) * float(pilot["data"]["length_s"]) / 3600.0 < 8.0


def test_config_rejects_non_float64_or_non_cpu_and_bad_architecture():
    cfg = load_ai_config(CFG / "ai_smoke.yaml")
    c = copy.deepcopy(cfg)
    c["training"]["dtype"] = "float32"
    with pytest.raises(ValueError):
        validate_training_config(c)
    c = copy.deepcopy(cfg)
    c["training"]["device"] = "mps"
    with pytest.raises(ValueError):
        validate_training_config(c)
    c = copy.deepcopy(cfg)
    c["model"]["lstm_hidden"] = 128
    with pytest.raises(ValueError):
        validate_training_config(c)
    c = copy.deepcopy(cfg)
    c["training"]["selection_metric"] = "validation_outage_rms"
    with pytest.raises(ValueError):
        validate_training_config(c)


def test_seed_policy_rejects_verification_and_cross_role_seeds():
    validate_seed_policy("train", [1, 2], [3, 4])
    validate_seed_policy("validation", [9601], [9701])
    validate_seed_policy("unit_test", [101], [201])
    for role in ("train", "validation", "unit_test"):
        for forbidden in (10000, 10004, 20000, 20049):
            with pytest.raises(ValueError):
                validate_seed_policy(role, [forbidden], [1])
    with pytest.raises(ValueError):
        validate_seed_policy("train", [9000], [1])  # validation range
    validate_seed_policy("train", [1], [1])  # geometry/trial seed reuse is allowed
    with pytest.raises(ValueError):
        validate_seed_policy("validation", [8999], [9701])
    with pytest.raises(ValueError):
        validate_seed_policy("validation", [9601], [10000])
    with pytest.raises(ValueError):
        validate_seed_policy("unit_test", [9500], [9700])
    with pytest.raises(ValueError):
        validate_seed_policy("train", [1, 2], [1])
    with pytest.raises(ValueError):
        validate_seed_policy("bogus", [1], [2])


def test_training_and_verification_distributions_match_including_d029():
    ai = SimConfig.from_yaml(CFG / "ai_sim_train.yaml")
    ver = SimConfig.from_yaml(CFG / "sim_mixed.yaml")
    # Same industrial profile and D029 random constant turn-on draw (stress feature)
    assert ai.imu.to_dict() == ver.imu.to_dict()
    assert ai.imu.name == ver.imu.name
    assert ai.imu.accel.random_turn_on_bias_max == pytest.approx(0.02)
    assert ai.imu.gyro.random_turn_on_bias_max == pytest.approx(0.0002)
    # Same GNSS noise model/lever arm; outage is applied through masks for AI, not the simulator
    assert ai.gnss.rate_hz == ver.gnss.rate_hz == 1.0
    assert ai.gnss.pos_std_vec() == ver.gnss.pos_std_vec()
    assert ai.gnss.vel_std_vec() == ver.gnss.vel_std_vec()
    assert tuple(ai.gnss.lever_arm_body) == tuple(ver.gnss.lever_arm_body)
    assert ai.gnss.corr_time_s == ver.gnss.corr_time_s
    assert ai.gnss.outlier_probability == ver.gnss.outlier_probability
    assert ai.gnss.outlier_scale == ver.gnss.outlier_scale
    assert ai.gnss.outages == []  # intentional: training/eval apply outages via masks
    # Same trajectory family, datum and truth rate
    for attr in ("scenario", "origin_lat_deg", "origin_lon_deg", "origin_h_m", "initial_yaw_rad",
                 "truth_rate_hz", "speed_scale_range", "time_jitter_s"):
        assert getattr(ai.trajectory, attr) == getattr(ver.trajectory, attr), attr
    assert ai.imu_rate_hz == ver.imu_rate_hz == 50.0


def test_config_hash_and_expanded_seed_manifest_are_stable():
    cfg = load_ai_config(CFG / "ai_smoke.yaml")
    assert config_hash(cfg) == config_hash(copy.deepcopy(cfg))
    m = expand_seed_manifest(cfg["data"])
    assert m["training"]["geometry_seeds"] == list(range(101, 105))
    assert m["training"]["trial_seeds"] == list(range(201, 205))
    assert m["validation"]["geometry_seeds"] == [9801, 9802]
    assert m["validation"]["trial_seeds"] == [9811, 9812]


def test_epoch_length_warmup_ramp_schedule():
    cfg = load_ai_config(CFG / "ai_train_31d.yaml")
    cfg["data"]["length_s"] = 60.0
    assert epoch_length_s(0, cfg, 1.0) == 20.0
    assert epoch_length_s(19, cfg, 1.0) == 20.0
    lengths = [epoch_length_s(e, cfg, 1.0) for e in range(41)]
    assert lengths[:20] == [20.0] * 20
    assert lengths[20:40] == sorted(lengths[20:40])
    assert lengths[39] == 60.0 and lengths[40] == 60.0
    assert all(20.0 <= x <= 60.0 for x in lengths)
    # a full 120 s schedule ramps 20 -> 120 by epoch 40 and stays full
    cfg2 = copy.deepcopy(cfg)
    cfg2["data"]["length_s"] = 120.0
    assert epoch_length_s(0, cfg2, 1.0) == 20.0
    assert epoch_length_s(39, cfg2, 1.0) == 120.0
    assert epoch_length_s(40, cfg2, 1.0) == 120.0


def test_training_condition_sampling_is_deterministic_and_in_range():
    cfg = load_ai_config(CFG / "ai_train_31d.yaml")
    rng1 = np.random.default_rng(np.random.SeedSequence([4242, 0, 1009]))
    rng2 = np.random.default_rng(np.random.SeedSequence([4242, 0, 1009]))
    o1, s1 = sample_training_conditions(rng1, 5, 60.0, cfg, enable_outage=True)
    o2, s2 = sample_training_conditions(rng2, 5, 60.0, cfg, enable_outage=True)
    assert o1 == o2 and s1 == s2
    assert all(2.0 <= s <= 5.0 and float(s).is_integer() for s in s1)
    for sample_outages in o1:
        assert len(sample_outages) == 1
        a, b = sample_outages[0]
        assert 10.0 - 1e-9 <= b - a <= 30.0 + 1e-9
        assert a >= 10.0 - 1e-9 and b <= 60.0 - 5.0 + 1e-9
    o_none, _ = sample_training_conditions(
        np.random.default_rng(1), 3, 60.0, cfg, enable_outage=False
    )
    assert o_none == [[], [], []]
    # a 20 s warm-up window cannot fit a 10-30 s outage with margins -> explicit error
    with pytest.raises(ValueError):
        sample_training_conditions(np.random.default_rng(1), 1, 20.0, cfg, enable_outage=True)


def test_initial_kalman_gain_bias_is_diagonal_and_zero_attitude_rows():
    from dlkf.nn.config import load_filter_config

    cfg = load_ai_config(CFG / "ai_smoke.yaml")
    fc = load_filter_config(cfg)
    K0 = initial_kalman_gain_bias(fc)
    assert K0.shape == (9, 6)
    # H=[I6 0], P0[p]=9, R[p]=0.25 -> 9/9.25; P0[v]=0.25, R[v]=0.0025 -> 0.25/0.2525
    assert torch.allclose(K0[0:3, 0:3], torch.eye(3, dtype=torch.float64) * (9.0 / 9.25))
    assert torch.allclose(K0[3:6, 3:6], torch.eye(3, dtype=torch.float64) * (0.25 / 0.2525))
    assert torch.count_nonzero(K0[6:9]) == 0
    assert torch.count_nonzero(K0[0:3, 3:6]) == 0
    assert torch.count_nonzero(K0[3:6, 0:3]) == 0


def test_sample_start_times_deterministic_and_bounded():
    a = sample_start_times(8, 60.0, start_mode="random", start0_fraction=0.0, rng_seed=123)
    b = sample_start_times(8, 60.0, start_mode="random", start0_fraction=0.0, rng_seed=123)
    assert a == b
    assert all(float(s).is_integer() and 1.0 <= s <= 240.0 for s in a)
    z = sample_start_times(4, 60.0, start_mode="zero", start0_fraction=1.0, rng_seed=None)
    assert z == [0.0] * 4
    mixed = sample_start_times(200, 60.0, start_mode="mixed", start0_fraction=0.25, rng_seed=7)
    frac_zero = sum(1 for s in mixed if s == 0.0) / len(mixed)
    assert 0.1 < frac_zero < 0.4
    with pytest.raises(ValueError):
        sample_start_times(1, 60.0, start_mode="random", start0_fraction=0.0, rng_seed=None)


def test_mixed_start_window_uses_data_only_history_alignment():
    from dlkf.nn.config import load_filter_config, load_sim_config_file
    from test_nn_helpers import smoke_config

    fc = load_filter_config(smoke_config())
    sim_cfg = load_sim_config_file(smoke_config())
    pool = build_trajectory_pool(
        sim_cfg, fc, role="unit_test", geometry_seeds=[351, 352], trial_seeds=[451, 452],
        length_s=4.0, start_mode="random", start_rng_seed=909,
    )
    assert len(pool) == 2
    for s in pool.samples:
        assert s.start_time_s >= 1.0
        assert s.metadata["alignment_history_s"] == 1.0
        assert s.imu.shape == (201, 6)
        assert s.gnss_pv.shape == (5, 6)
        assert s.t_imu[0] == 0.0 and s.t_imu[-1] == pytest.approx(4.0)
        assert s.t_gnss[0] == 0.0 and s.t_gnss[-1] == pytest.approx(4.0)
        assert s.gnss_valid.all()
        state = s.init_state
        assert torch.isfinite(state.lat) and torch.isfinite(state.v).all()
        # the alignment GNSS epoch was the slice start (relative time 1.0 in the
        # simulated history window); data-only path has oracle=False
        assert s.alignment["oracle"] is False
        assert s.alignment["gnss_time"] == pytest.approx(1.0)
    batch = gather_batch(pool, [0, 1], length_s=3.0)
    assert batch["imu"].shape == (2, 151, 6)
    assert batch["gnss_pv"].shape == (2, 4, 6)
    assert batch["truth_q"].shape == (2, 151, 4)
    assert batch["init_state"].lat.shape == (2,)
    assert batch["reference"].lat0_rad == pytest.approx(pool.samples[0].reference.lat0_rad)


def test_pool_builder_rejects_forbidden_seeds_before_simulating():
    from dlkf.nn.config import load_filter_config, load_sim_config_file
    from test_nn_helpers import smoke_config

    sim_cfg = load_sim_config_file(smoke_config())
    fc = load_filter_config(smoke_config())
    for role, geom, trial in (
        ("train", [10000], [1001]),
        ("validation", [9601], [20000]),
        ("unit_test", [20001], [101]),
    ):
        with pytest.raises(ValueError):
            build_trajectory_pool(
                sim_cfg, fc, role=role, geometry_seeds=geom, trial_seeds=trial,
                length_s=2.0, start_mode="zero",
            )
