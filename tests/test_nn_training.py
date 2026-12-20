import copy
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from dlkf.nav import align_gnss_aided, build_outage_mask, build_update_schedule, run_learned, simulate
from dlkf.nav.config import FilterConfig, SimConfig

from dlkf.nn.checkpoints import load_checkpoint, load_policy
from dlkf.nn.config import (
    load_ai_config,
    load_filter_config,
    load_sim_config_file,
)
from dlkf.nn.data import gather_batch
from dlkf.nn.evaluate import (
    evaluate_policy_on_dataset,
    evaluate_policy_on_pool,
    run_batch,
)
from dlkf.nn.losses import pva_component_losses
from dlkf.nn.model import CNNLSTMPolicy, PolicyConfig
from dlkf.nn.train import build_policy, train_from_config

from test_nn_helpers import (
    RecordingPolicy,
    smoke_config,
    tiny_batch,
    tiny_filter_cfg,
    tiny_sim_cfg,
    unit_pool,
    validation_pool_small,
)

D = torch.float64


def _tiny_train_cfg(epochs: int = 2, **overrides):
    cfg = copy.deepcopy(smoke_config())
    cfg["run_id"] = "unit_smoke"
    data = cfg["data"]
    data["length_s"] = 3.0
    data["training"].update({
        "geometry_seed_start": 351,
        "trial_seed_start": 451,
        "num_samples": 2,
        "start_mode": "zero",
        "start0_fraction": 1.0,
        "slice_rng_seed": 3111,
    })
    data["validation"].update({
        "geometry_seeds": [9511, 9512],
        "trial_seeds": [9521, 9522],
        "length_s": 3.0,
        "outage_intervals_s": [[1.0, 2.0]],
        "stride_s": 1.0,
    })
    data["normalization"] = {"rng_seed": 3112, "apply_outages": True}
    tr = cfg["training"]
    tr.update(epochs=epochs, scheduler_epochs=epochs, batch_size=2, seed=888)
    tr["warmup"].update(short_epochs=0, ramp_end_epoch=0, short_length_s=3.0)
    tr["outages"].update(
        enabled_from_epoch=0, duration_range_s=[0.5, 1.0],
        start_margin_s=0.5, end_margin_s=0.5,
    )
    tr["update_stride_s_range"] = [1, 2]
    tr["evaluation"].update(val_every_epochs=1, evaluate_initial=True)
    tr["save_last_every_epochs"] = 1
    tr["torch_num_threads"] = 2
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(tr.get(k), dict):
            tr[k].update(v)
        else:
            tr[k] = v
    return cfg


def test_training_pipeline_writes_checkpoints_and_loads_for_eval(tmp_path):
    cfg = _tiny_train_cfg(epochs=2)
    summary = train_from_config(
        cfg, run_id="unit_smoke", checkpoint_dir=str(tmp_path / "ckpt"),
        log_dir=str(tmp_path / "log"), overwrite=True, do_plots=False, verbose=False,
    )
    assert summary["status"] == "complete"
    assert summary["epochs_completed"] == 2
    assert summary["global_steps"] == 2
    assert summary["paper_scale"] is False
    assert summary["dataset_simulated_hours"] == pytest.approx(2 * 3.0 / 3600.0)
    assert summary["best_metric"] is not None and math.isfinite(summary["best_metric"])
    assert summary["best_epoch"] is not None
    for name in ("best.pt", "last.pt", "initial.pt"):
        assert (tmp_path / "ckpt" / name).exists()
    for name in ("summary.json", "epochs.jsonl", "steps.jsonl", "validation.jsonl",
                 "seeds.json", "normalization.json", "data_manifest.json",
                 "config_used.yaml", "environment.json", "history_summary.json"):
        assert (tmp_path / "log" / name).exists(), name

    # seeds manifest: training/validation only, never verification seeds
    seeds = json.loads((tmp_path / "log" / "seeds.json").read_text())
    all_ai_seeds = (
        seeds["training"]["geometry_seeds"] + seeds["training"]["trial_seeds"]
        + seeds["validation"]["geometry_seeds"] + seeds["validation"]["trial_seeds"]
    )
    assert all(s < 10000 for s in all_ai_seeds)
    assert not any(s in (10000, 10001, 10002, 10003, 10004) for s in all_ai_seeds)
    assert not any(20000 <= s <= 20049 for s in all_ai_seeds)
    assert seeds["training"]["geometry_seeds"] == [351, 352]
    assert seeds["training"]["trial_seeds"] == [451, 452]

    # data manifest records the final D029 distribution (profile dict with random draw)
    manifest = json.loads((tmp_path / "log" / "data_manifest.json").read_text())
    prof = manifest["imu_profile_dict"]
    assert prof["accel"]["random_turn_on_bias_max"] == pytest.approx(0.02)
    assert prof["gyro"]["random_turn_on_bias_max"] == pytest.approx(0.0002)

    # normalisation buffers are finite/training-derived and persisted in the checkpoint
    norm = json.loads((tmp_path / "log" / "normalization.json").read_text())
    assert len(norm["cnn_mean"]) == 15 and len(norm["features_mean"]) == 30
    assert all(math.isfinite(x) for x in norm["cnn_mean"] + norm["cnn_std"])
    assert all(x > 0 for x in norm["cnn_std"] + norm["features_std"])
    assert norm["std_floor"] == pytest.approx(0.01)
    assert all(x >= 0.01 for x in norm["features_std"])
    # zero-variance attitude xpost channels in the initial-policy pass are floored
    assert norm["features_std_empirical"][6:9] == [0.0, 0.0, 0.0]
    assert all(x == pytest.approx(0.01) for x in norm["features_std"][6:9])
    # all training/validation windows start at t=0 (no mid-motion alignment)
    dm = json.loads((tmp_path / "log" / "data_manifest.json").read_text())
    assert dm["training"]["start_times_s"] == [0.0, 0.0]
    assert dm["validation"]["start_times_s"] == [0.0, 0.0]

    # checkpoint load/eval reproduces the validation metric on the same validation seeds
    policy = load_policy(tmp_path / "ckpt" / "best.pt")
    assert policy.training is False
    assert next(policy.parameters()).dtype == torch.float64
    ckpt = load_checkpoint(tmp_path / "ckpt" / "best.pt")
    assert ckpt["normalization"]["cnn_std"] == pytest.approx(policy.normalization_dict()["cnn_std"])
    val_pool = validation_pool_small(3.0)
    val = evaluate_policy_on_pool(
        policy, val_pool, None, filter_cfg=tiny_filter_cfg(),
        outage_intervals=[[1.0, 2.0]], stride_s=1.0, beta=1.0,
    )
    # checkpoint weights are bit-preserved; evaluation after load agrees with the
    # in-training validation to float64 kernel-layout tolerance (~1e-8 relative)
    assert val["loss_total_unweighted"] == pytest.approx(summary["best_metric"], rel=1e-6, abs=1e-8)
    assert val["policy_call_count"] > 0
    assert math.isfinite(val["metrics"]["outage"]["pos2d_rms_m"])

    # integration with a production-path SimDataset (data-only alignment + nav runner)
    sim_cfg = copy.deepcopy(tiny_sim_cfg())
    sim_cfg.trajectory.duration_s = 3.0
    sim_cfg.gnss.outages = [[1.0, 2.0]]
    ds = simulate(sim_cfg, seed=9521, geometry_seed=9511)
    out = evaluate_policy_on_dataset(
        policy, ds, tiny_filter_cfg(), outage_intervals=None, stride_s=1.0, beta=1.0
    )
    assert out["policy_call_count"] > 0
    assert out["start_imu_index"] == 0
    assert math.isfinite(out["metrics"]["outage"]["pos2d_rms_m"])
    assert math.isfinite(out["metrics"]["aided"]["pos2d_rms_m"])


def test_training_is_deterministic_and_resume_matches_uninterrupted(tmp_path):
    cfg = _tiny_train_cfg(epochs=2)
    a = train_from_config(
        cfg, run_id="det_a", checkpoint_dir=str(tmp_path / "a" / "ckpt"),
        log_dir=str(tmp_path / "a" / "log"), overwrite=True, do_plots=False, verbose=False,
    )
    b1 = train_from_config(
        cfg, run_id="det_b", epochs_override=1,
        checkpoint_dir=str(tmp_path / "b" / "ckpt"), log_dir=str(tmp_path / "b" / "log"),
        overwrite=True, do_plots=False, verbose=False,
    )
    assert b1["epochs_completed"] == 1
    b2 = train_from_config(
        cfg, run_id="det_b", resume=str(tmp_path / "b" / "ckpt" / "last.pt"),
        checkpoint_dir=str(tmp_path / "b" / "ckpt"), log_dir=str(tmp_path / "b" / "log"),
        do_plots=False, verbose=False,
    )
    assert b2["epochs_completed"] == 2
    assert b2["global_steps"] == a["global_steps"] == 2
    assert b2["best_metric"] == pytest.approx(a["best_metric"], rel=0.0, abs=1e-15)
    ck_a = load_checkpoint(tmp_path / "a" / "ckpt" / "best.pt")
    ck_b = load_checkpoint(tmp_path / "b" / "ckpt" / "best.pt")
    assert ck_a["best_epoch"] == ck_b["best_epoch"]
    for k in ck_a["state_dict"]:
        assert torch.equal(ck_a["state_dict"][k], ck_b["state_dict"][k]), k
    # a second independent fresh run with the same seed reproduces A exactly
    c = train_from_config(
        cfg, run_id="det_c", checkpoint_dir=str(tmp_path / "c" / "ckpt"),
        log_dir=str(tmp_path / "c" / "log"), overwrite=True, do_plots=False, verbose=False,
    )
    assert c["best_metric"] == pytest.approx(a["best_metric"], rel=0.0, abs=1e-15)
    ck_c = load_checkpoint(tmp_path / "c" / "ckpt" / "best.pt")
    for k in ck_a["state_dict"]:
        assert torch.equal(ck_a["state_dict"][k], ck_c["state_dict"][k]), k


def test_small_overfit_loss_decreases():
    batch = tiny_batch(3.0, [0, 1])
    policy = build_policy(smoke_config(), tiny_filter_cfg())
    policy.train()
    # deterministic smoke overfit: disable dropout for this single-batch check;
    # dropout semantics are tested separately in test_nn_model.py
    policy.dropout1.p = 0.0
    policy.dropout2.p = 0.0
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3, weight_decay=1e-5)
    history = []
    for _ in range(4):
        res = run_batch(policy, batch, tiny_filter_cfg(), stride_s=1.0)
        losses = pva_component_losses(
            res.p_ned, res.v_ned, res.q_nb,
            batch["truth_p"], batch["truth_v"], batch["truth_q"], beta=1.0,
        )
        loss = losses["position"] + losses["velocity"] + losses["attitude"]
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in policy.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        opt.step()
        history.append(float(loss.detach().item()))
    assert len(history) == 4
    assert all(math.isfinite(x) for x in history)
    assert history[-1] < history[0] * 0.98
    assert min(history) == history[-1]


def test_no_policy_call_during_outage_and_hidden_freeze():
    pool = unit_pool(6.0)
    fc = tiny_filter_cfg()
    model = build_policy(smoke_config(), fc)
    model.eval()
    wrapper = RecordingPolicy(model)
    wrapper.eval()
    # B=1, outage [2,4): active GNSS epochs t=0,1,4,5,6 (5 calls)
    batch = gather_batch(pool, [0], length_s=6.0)
    with torch.no_grad():
        res = run_batch(
            wrapper, batch, fc, per_sample_outages=[[[2.0, 4.0]]],
            per_sample_strides=[1.0],
        )
    assert res.policy_call_count == 5
    assert res.policy_call_times == [0.0, 1.0, 4.0, 5.0, 6.0]
    assert res.updates["active"][0].tolist() == [True, True, False, False, True, True, True]
    assert res.updates["policy_called_event"].tolist() == [True, True, False, False, True, True, True]
    assert res.updates["policy_called"][0].tolist() == [True, True, False, False, True, True, True]
    assert res.policy_calls_per_sample.tolist() == [5]
    assert len(wrapper.calls) == 5
    # hidden is carried across valid updates and untouched across the outage:
    # every next active call receives the previous call's returned hidden
    assert wrapper.calls[0]["hidden"] is None
    for k in range(1, 5):
        for prev, cur in zip(wrapper.outputs[k - 1]["hidden"], wrapper.calls[k]["hidden"]):
            assert torch.equal(prev, cur), k
    # hidden actually evolves on active updates (test is not vacuous)
    assert not torch.equal(wrapper.outputs[0]["hidden"][0], wrapper.outputs[1]["hidden"][0])

    # B=2 mixed outage: sample 1 in outage t=2,3 while sample 0 remains active
    wrapper.reset()
    batch2 = gather_batch(pool, [0, 1], length_s=6.0)
    with torch.no_grad():
        res2 = run_batch(
            wrapper, batch2, fc, per_sample_outages=[[], [[2.0, 4.0]]],
            per_sample_strides=[1.0, 1.0],
        )
    assert res2.updates["active"][0].tolist() == [True] * 7
    assert res2.updates["active"][1].tolist() == [True, True, False, False, True, True, True]
    assert res2.updates["policy_called"][1].tolist() == [True, True, False, False, True, True, True]
    assert res2.policy_calls_per_sample.tolist() == [7, 5]
    assert res2.policy_call_count == 7
    assert [c["batch"] for c in wrapper.calls] == [2, 2, 1, 1, 2, 2, 2]
    # sample 1's hidden at t=4 equals its output at t=1 (frozen across its outage)
    h_frozen = wrapper.outputs[1]["hidden"][0][1]
    h_after = wrapper.calls[4]["hidden"][0][1]
    assert torch.equal(h_frozen, h_after)
    # sample 0 was active at t=2,3 and its hidden keeps evolving
    assert torch.equal(wrapper.calls[2]["hidden"][0][0], wrapper.outputs[1]["hidden"][0][0])


def test_gradients_reach_all_trainable_parameters(tmp_path):
    batch = tiny_batch(3.0, [0, 1])
    fc = tiny_filter_cfg()
    policy = build_policy(smoke_config(), fc)
    policy.train()
    # deterministic graph check: dropout disabled for this gradient-reach test
    policy.dropout1.p = 0.0
    policy.dropout2.p = 0.0
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3, weight_decay=1e-5)

    def one_step():
        res = run_batch(policy, batch, fc, stride_s=1.0)
        losses = pva_component_losses(
            res.p_ned, res.v_ned, res.q_nb,
            batch["truth_p"], batch["truth_v"], batch["truth_q"], beta=1.0,
        )
        loss = losses["position"] + losses["velocity"] + losses["attitude"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        return float(loss.detach().item())

    # Step 0: head weights start at zero (documented warm start), so only the
    # gain/correction/FC-adjacent head parameters receive gradient; this is
    # also the "gradients reach the gain and IMU-correction heads" check.
    one_step()
    params = dict(policy.named_parameters())
    for name in ("gain_head.weight", "gain_head.bias", "accel_head.weight",
                 "accel_head.bias", "gyro_head.weight", "gyro_head.bias"):
        g = params[name].grad
        assert g is not None and torch.isfinite(g).all() and torch.count_nonzero(g) > 0, name
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    opt.step()

    # Step 1: after one update the head weights are nonzero, so all upstream
    # CNN/LSTM/FC parameters receive finite nonzero gradients too.
    one_step()
    for name, p in policy.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert torch.count_nonzero(p.grad) > 0, name
    for prefix in ("cnn.convs.0.weight", "cnn.convs.1.weight", "lstm.weight_ih_l0",
                   "lstm.weight_hh_l3", "fc1.weight", "fc2.weight"):
        assert prefix in params and torch.count_nonzero(params[prefix].grad) > 0, prefix


def test_finite_difference_gradient_through_policy_and_runner():
    batch = tiny_batch(2.0, [0])
    fc = tiny_filter_cfg()
    policy = build_policy(smoke_config(), fc)
    policy.eval()  # deterministic, dropout off

    def loss_scalar():
        res = run_batch(policy, batch, fc, stride_s=1.0)
        losses = pva_component_losses(
            res.p_ned, res.v_ned, res.q_nb,
            batch["truth_p"], batch["truth_v"], batch["truth_q"], beta=1.0,
        )
        return losses["position"] + losses["velocity"] + losses["attitude"]

    selected = [
        ("gain_head.bias", 0),
        ("accel_head.bias", 0),
        ("fc1.weight", (0, 0)),
        ("lstm.weight_ih_l0", (0, 0)),
    ]
    params = dict(policy.named_parameters())
    loss = loss_scalar()
    policy.zero_grad(set_to_none=True)
    loss.backward()
    grads = {}
    for name, idx in selected:
        g = params[name].grad
        g = g[idx] if not isinstance(idx, int) else g[idx]
        grads[name] = float(g.item())
    h = 1e-6
    for name, idx in selected:
        with torch.no_grad():
            p = params[name]
            original = p[idx].item()
            p[idx] = original + h
            with torch.no_grad():
                lp = float(loss_scalar().item())
            p[idx] = original - h
            with torch.no_grad():
                lm = float(loss_scalar().item())
            p[idx] = original
        fd = (lp - lm) / (2.0 * h)
        g = grads[name]
        assert abs(fd - g) <= 5e-3 * max(1.0, abs(fd), abs(g)) + 1e-7, (name, fd, g)


def test_no_reference_values_in_policy_inputs_but_used_in_loss():
    cfg = smoke_config()
    fc = tiny_filter_cfg()
    sim_cfg = copy.deepcopy(tiny_sim_cfg())
    sim_cfg.trajectory.duration_s = 4.0
    sim_cfg.trajectory.start_time_s = 0.0
    sim_cfg.gnss.outages = []
    ds = simulate(sim_cfg, seed=461, geometry_seed=361)
    t_gnss = torch.as_tensor(ds.t_gnss, dtype=D)
    valid_np = np.asarray(ds.gnss_valid, dtype=bool) & build_outage_mask(ds.t_gnss, [[1.5, 2.5]])
    valid = torch.as_tensor(valid_np, dtype=torch.bool)[None]
    gnss = torch.as_tensor(ds.gnss_pv, dtype=D)[None].clone()
    gnss[~valid] = float("nan")
    update_mask = torch.as_tensor(
        build_update_schedule(ds.t_gnss, valid_np, 1.0) & valid_np, dtype=torch.bool
    )[None]
    t_imu = torch.as_tensor(ds.t_imu, dtype=D)
    init = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, ds.gnss_pv, valid_np, ds.t_gnss, ds.reference,
        fc, t_imu=ds.t_imu,
    )
    imu = torch.as_tensor(ds.imu_raw, dtype=D)[None]

    model = build_policy(cfg, fc)
    model.eval()
    wrapper = RecordingPolicy(model)
    wrapper.eval()

    def run_once():
        wrapper.reset()
        with torch.no_grad():
            res = run_learned(
                imu, ds.dt_imu, gnss, valid, update_mask, wrapper, init.state, None,
                fc, ds.reference, t_imu=t_imu, t_gnss=t_gnss, P_init=None,
                store_features=False,
            )
        return res

    res1 = run_once()
    calls1 = [(c["cnn"].clone(), c["features30"].clone()) for c in wrapper.calls]
    assert len(calls1) == int(res1.updates["active"].sum().item()) > 0
    # alignment itself must not read reference truth
    init2 = align_gnss_aided(
        ds.imu_raw, ds.dt_imu, ds.gnss_pv, valid_np, ds.t_gnss, ds.reference,
        fc, t_imu=ds.t_imu,
    )
    for attr in ("lat", "lon", "h", "v", "q"):
        assert torch.equal(getattr(init.state, attr), getattr(init2.state, attr)), attr

    # mutate every reference-truth array of the dataset, then re-run the policy
    original_truth_p = ds.truth_p_ned_imu.copy()
    original_truth_v = ds.truth_v_ned_imu.copy()
    ds.truth_p_ned_imu = ds.truth_p_ned_imu + 1000.0
    ds.truth_v_ned_imu = ds.truth_v_ned_imu + 50.0
    res2 = run_once()
    calls2 = [(c["cnn"].clone(), c["features30"].clone()) for c in wrapper.calls]
    assert len(calls1) == len(calls2)
    for (c1, f1), (c2, f2) in zip(calls1, calls2):
        assert torch.equal(c1, c2)
        assert torch.equal(f1, f2)
    assert torch.equal(res1.p_ned, res2.p_ned)
    assert torch.equal(res1.v_ned, res2.v_ned)

    # reference truth is still used in the loss (and only there)
    truth_p_ref = torch.as_tensor(original_truth_p, dtype=D)[None]
    truth_v_ref = torch.as_tensor(original_truth_v, dtype=D)[None]
    truth_q_ref = torch.as_tensor(ds.truth_q_imu, dtype=D)[None]
    l_before = pva_component_losses(
        res1.p_ned, res1.v_ned, res1.q_nb, truth_p_ref, truth_v_ref, truth_q_ref
    )
    l_after = pva_component_losses(
        res2.p_ned, res2.v_ned, res2.q_nb,
        torch.as_tensor(ds.truth_p_ned_imu, dtype=D)[None],
        torch.as_tensor(ds.truth_v_ned_imu, dtype=D)[None],
        truth_q_ref,
    )
    assert l_after["position"].item() > l_before["position"].item() + 100.0
    assert l_after["velocity"].item() > l_before["velocity"].item() + 10.0


def test_policy_input_interface_has_only_window_features_hidden():
    sig = inspect.signature(CNNLSTMPolicy.forward)
    assert list(sig.parameters) == ["self", "cnn_window", "features30", "hidden"]


def test_declared_verification_seeds_are_unused_by_configs():
    cfg = load_ai_config(Path(__file__).resolve().parents[1] / "configs" / "ai_train_31d.yaml")
    seeds = cfg["data"]["training"]["geometry_seed_start"], cfg["data"]["training"]["trial_seed_start"]
    assert all(s < 10000 for s in seeds)
    assert cfg["data"]["training"]["geometry_seed_start"] + cfg["data"]["training"]["num_samples"] <= 9000
    assert cfg["data"]["training"]["trial_seed_start"] + cfg["data"]["training"]["num_samples"] <= 9000
