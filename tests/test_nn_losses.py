import math

import pytest
import torch

from dlkf.nav.frames import quat_from_rotvec

from dlkf.nn.losses import (
    COMPONENTS,
    adaptive_weights_from_ema,
    geodesic_attitude_angle,
    outage_interval_mask,
    pva_component_losses,
    smooth_l1_mean,
    trajectory_metrics,
    update_ema,
    weighted_total_loss,
)

D = torch.float64


def test_smooth_l1_known_values():
    # beta=1: |x|<=1 -> 0.5 x^2; |x|>1 -> |x|-0.5
    x = torch.tensor([0.0, 0.5, 1.0, 2.0, -2.0], dtype=D, requires_grad=True)
    val = smooth_l1_mean(x, beta=1.0)
    expected = (0.0 + 0.125 + 0.5 + 1.5 + 1.5) / 5
    assert val.item() == pytest.approx(expected, abs=1e-15)
    assert torch.autograd.grad(val, x)[0].shape == x.shape


def test_geodesic_attitude_angle_known_rotations_and_sign():
    q_id = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=D)
    theta = 0.37
    q_rot = quat_from_rotvec(torch.tensor([0.0, 0.0, theta], dtype=D))
    assert geodesic_attitude_angle(q_id, q_id).item() == pytest.approx(0.0, abs=1e-12)
    assert geodesic_attitude_angle(q_id, q_rot).item() == pytest.approx(theta, abs=1e-12)
    assert geodesic_attitude_angle(q_rot, q_id).item() == pytest.approx(theta, abs=1e-12)
    # q and -q represent the same rotation
    assert geodesic_attitude_angle(q_id, -q_rot).item() == pytest.approx(theta, abs=1e-12)
    # composition of rotations: angle between R1 and R2
    q1 = quat_from_rotvec(torch.tensor([0.1, -0.2, 0.3], dtype=D))
    q2 = quat_from_rotvec(torch.tensor([0.0, 0.0, 0.5], dtype=D))
    q12 = torch.tensor(
        [
            q2[0] * q1[0] - (q2[1] * q1[1] + q2[2] * q1[2] + q2[3] * q1[3]),
            q2[0] * q1[1] + q1[0] * q2[1] + q2[2] * q1[3] - q2[3] * q1[2],
            q2[0] * q1[2] + q1[0] * q2[2] + q2[3] * q1[1] - q2[1] * q1[3],
            q2[0] * q1[3] + q1[0] * q2[3] + q2[1] * q1[2] - q2[2] * q1[1],
        ],
        dtype=D,
    )
    assert geodesic_attitude_angle(q1, q12).item() == pytest.approx(0.5, abs=1e-10)
    # symmetry and range
    assert geodesic_attitude_angle(q1, q2).item() == pytest.approx(
        geodesic_attitude_angle(q2, q1).item(), abs=1e-12
    )
    assert 0.0 <= geodesic_attitude_angle(q1, q2).item() <= math.pi + 1e-12


def test_pva_component_losses_values_and_gradients():
    B, T = 2, 4
    p_ref = torch.zeros(B, T, 3, dtype=D)
    v_ref = torch.zeros(B, T, 3, dtype=D)
    q_ref = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=D).expand(B, T, 4).clone()
    p_hat = torch.full((B, T, 3), 2.0, dtype=D, requires_grad=True)
    v_hat = torch.full((B, T, 3), 0.5, dtype=D, requires_grad=True)
    theta = 0.2
    q_hat = quat_from_rotvec(torch.tensor([0.0, 0.0, theta], dtype=D)).expand(B, T, 4).clone()
    losses = pva_component_losses(p_hat, v_hat, q_hat, p_ref, v_ref, q_ref, beta=1.0)
    assert losses["position"].item() == pytest.approx(1.5, abs=1e-12)
    assert losses["velocity"].item() == pytest.approx(0.125, abs=1e-12)
    expected_h = (0.5 * theta * theta) / 1.0  # smooth-L1 beta=1 near zero
    assert losses["attitude"].item() == pytest.approx(expected_h, rel=1e-9)
    assert losses["total_unweighted"].item() == pytest.approx(
        losses["position"].item() + losses["velocity"].item() + losses["attitude"].item(), abs=1e-15
    )
    losses["total_unweighted"].backward()
    assert p_hat.grad is not None and v_hat.grad is not None
    assert torch.isfinite(p_hat.grad).all() and torch.isfinite(v_hat.grad).all()
    # smooth-L1 position gradient at error 2 is +1 per element, averaged over all
    # elements of the (B,T,3) tensor: 1/24
    assert torch.allclose(p_hat.grad, torch.full_like(p_hat, 1.0 / (B * T * 3)), atol=1e-12)


def test_adaptive_weights_balance_unweighted_loss_components():
    ema = {
        "position": torch.tensor(1.0, dtype=D),
        "velocity": torch.tensor(0.1, dtype=D),
        "attitude": torch.tensor(0.01, dtype=D),
    }
    w = adaptive_weights_from_ema(ema, clip=(0.05, 50.0))
    assert set(w) == set(COMPONENTS)
    sum_w = sum(float(w[k]) for k in COMPONENTS)
    assert sum_w == pytest.approx(3.0, rel=1e-12)
    assert w["attitude"] > w["velocity"] > w["position"]
    # with no clipping each weighted contribution is equal
    contributions = [float(w[k]) * float(ema[k]) for k in COMPONENTS]
    assert contributions[0] == pytest.approx(contributions[1], rel=1e-12)
    assert contributions[1] == pytest.approx(contributions[2], rel=1e-12)
    # clipping keeps weights bounded; normalisation still has mean one
    w_clip = adaptive_weights_from_ema(ema, clip=(0.1, 2.0))
    assert all(0.0 < float(v) for v in w_clip.values())
    # extreme scale: position dominates -> velocity/attitude get larger weights
    ema2 = {"position": torch.tensor(100.0, dtype=D), "velocity": torch.tensor(0.01, dtype=D),
            "attitude": torch.tensor(0.001, dtype=D)}
    w2 = adaptive_weights_from_ema(ema2, clip=(0.05, 50.0))
    # with a binding upper clip, velocity and attitude both hit the cap: they are
    # no smaller than position but not strictly ordered relative to each other
    assert w2["velocity"] > w2["position"]
    assert w2["attitude"] >= w2["velocity"]
    total = weighted_total_loss(
        {"position": torch.tensor(1.0, dtype=D), "velocity": torch.tensor(0.1, dtype=D),
         "attitude": torch.tensor(0.01, dtype=D)}, w2
    )
    assert torch.isfinite(total)


def test_ema_update_is_detached_and_decays():
    losses = {k: torch.tensor(2.0, dtype=D, requires_grad=True) for k in COMPONENTS}
    ema = update_ema(None, losses, 0.9)
    assert all(not v.requires_grad for v in ema.values())
    assert all(v.item() == 2.0 for v in ema.values())
    losses2 = {k: torch.tensor(4.0, dtype=D, requires_grad=True) for k in COMPONENTS}
    ema2 = update_ema(ema, losses2, 0.9)
    assert all(abs(v.item() - (0.9 * 2.0 + 0.1 * 4.0)) < 1e-15 for v in ema2.values())
    assert all(not v.requires_grad for v in ema2.values())


def test_trajectory_metrics_outage_versus_aided():
    B, T = 1, 5
    t = torch.arange(T, dtype=D)
    p_ref = torch.zeros(B, T, 3, dtype=D)
    v_ref = torch.zeros(B, T, 3, dtype=D)
    q_ref = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=D).expand(B, T, 4).clone()
    p_hat = p_ref.clone()
    # errors of 3 m N and 4 m E at t=1 and t=2 (2D norm 5 m); zero elsewhere
    p_hat[0, 1, :2] = torch.tensor([3.0, 4.0], dtype=D)
    p_hat[0, 2, :2] = torch.tensor([3.0, 4.0], dtype=D)
    v_hat = v_ref.clone()
    m = trajectory_metrics(
        p_hat, v_hat, q_ref, p_ref, v_ref, q_ref, t, outage_intervals=[[1.0, 3.0]]
    )
    assert m["outage"]["pos2d_rms_m"] == pytest.approx(5.0, rel=1e-12)
    assert m["outage"]["pos3d_rms_m"] == pytest.approx(5.0, rel=1e-12)
    assert m["outage"]["pos2d_final_m"] == pytest.approx(5.0, rel=1e-12)
    assert m["aided"]["pos2d_rms_m"] == pytest.approx(0.0, abs=1e-15)
    assert m["all"]["pos2d_rms_m"] == pytest.approx(math.sqrt((0 + 25 + 25 + 0 + 0) / 5.0), rel=1e-12)
    assert m["outage"]["vel3d_rms_m_s"] == pytest.approx(0.0, abs=1e-15)
    assert m["outage"]["att_geodesic_rms_rad"] == pytest.approx(0.0, abs=1e-15)
    mask = outage_interval_mask(t, [[1.0, 3.0]])
    assert mask.tolist() == [False, True, True, False, False]
    # no outages: outage metrics are NaN, aided equals all
    m2 = trajectory_metrics(p_hat, v_hat, q_ref, p_ref, v_ref, q_ref, t)
    assert math.isnan(m2["outage"]["pos2d_rms_m"])
    assert m2["aided"]["pos2d_rms_m"] == pytest.approx(m2["all"]["pos2d_rms_m"])
