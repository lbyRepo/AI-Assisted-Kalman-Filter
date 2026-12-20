import math

import pytest
import torch

from dlkf.nav import frames as F
from dlkf.nav import mechanization as M
from dlkf.nav.config import FilterConfig
from dlkf.nav.core import gnss_measurement_model
from dlkf.nav.state import NavState, ReferenceFrame

D = torch.float64


def T(x):
    return torch.as_tensor(x, dtype=D)


def _setup():
    lat0, lon0 = math.radians(52.0), math.radians(9.95)
    ref = ReferenceFrame(lat0, lon0, 100.0)
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(T(0.1), T(0.05), T(0.7)))
    state = NavState(
        lat=T(lat0 + 0.0002), lon=T(lon0 + 0.0001), h=T(105.0),
        v=T([10.0, 5.0, -1.0]), q=q,
        b_a=T([0.02, -0.01, 0.005]), b_g=T([0.001, -0.0005, 0.0002]),
    )
    raw = T([0.3, -0.2, -9.7, 0.01, -0.02, 0.3])
    err = torch.cat([state.b_a, state.b_g])
    return ref, state, raw, err


def _max_scaled_error(diff, pred, abs_tol=1e-8, rel_tol=1e-3):
    return diff.abs().max().item() <= abs_tol + rel_tol * pred.abs().max().item()


def test_error_jacobian_finite_difference_15():
    ref, state, raw, err = _setup()
    dt = 0.02
    F_mid, Phi = M.error_transition(state, raw, dt, err, "conventional")
    # Phi must approximate exp(F dt)
    expm = torch.matrix_exp(F_mid * dt)
    assert (Phi - expm).abs().max().item() < 5e-5
    eps = 1e-3
    for j in range(15):
        dx = torch.zeros(15, dtype=D)
        dx[j] = eps
        true = M.inject_errors(state, dx, "conventional")
        true_err = err.clone()
        if j >= 9:
            true_err[j - 9] = err[j - 9] + eps
        est_next = M.propagate_state(state, raw, dt, err)
        true_next = M.propagate_state(true, raw, dt, true_err)
        dx_new = M.state_error(true_next, est_next, ref, "conventional")
        pred = Phi @ dx
        diff = dx_new - pred
        assert _max_scaled_error(diff, pred), (
            f"F FD mismatch column {j}: maxdiff={diff.abs().max().item()} predmax={pred.abs().max().item()}"
        )


def test_error_jacobian_learned_is_pva_block():
    ref, state, raw, err = _setup()
    F15 = M.error_jacobian(state, raw, err, "conventional")
    F9 = M.error_jacobian(state, raw, err, "learned")
    assert F9.shape == (9, 9)
    assert torch.allclose(F9, F15[:9, :9], atol=0.0)
    # FD with PVA perturbations only (held IMU correction fixed)
    dt = 0.02
    _, Phi = M.error_transition(state, raw, dt, err, "learned")
    eps = 1e-3
    for j in range(9):
        dx = torch.zeros(9, dtype=D)
        dx[j] = eps
        true = M.inject_errors(state, dx, "learned")
        est_next = M.propagate_state(state, raw, dt, err)
        true_next = M.propagate_state(true, raw, dt, err)
        # learned error extraction uses the PVA part only
        dp = true_next.position_ned(ref) - est_next.position_ned(ref)
        dv = true_next.v - est_next.v
        dpsi = F.rotvec_from_quat(F.quat_mul(true_next.q, F.quat_conj(est_next.q)))
        dx_new = torch.cat([dp, dv, dpsi])
        pred = Phi @ dx
        assert _max_scaled_error(dx_new - pred, pred)


def _antenna_measurement(state, error6, raw, lever, ref):
    c = state.dcm_bn()
    omega_used = raw[3:] - error6[3:]
    omega_ie = F.earth_rate_ned(state.lat)
    omega_ie_b = torch.einsum("ji,j->i", c, omega_ie)
    omega_eb = omega_used - omega_ie_b
    p = state.position_ned(ref)
    v = state.v
    l_ned = torch.einsum("ij,j->i", c, lever)
    w_l = torch.einsum("ij,j->i", c, torch.linalg.cross(omega_eb, lever, dim=-1))
    return torch.cat([p + l_ned, v + w_l])


def test_measurement_jacobian_finite_difference_and_lever_arm_signs():
    ref, state, raw, err = _setup()
    lever = T([0.7, 0.2, -1.3])
    eps = 1e-4
    y0 = _antenna_measurement(state, err, raw, lever, ref)
    info0 = gnss_measurement_model(state, y0, raw, err, ref, lever, 15)
    H = info0["H"]
    # explicit lever-arm blocks (frozen corrected contract: gyro-bias block is +R[l]x)
    c = state.dcm_bn()
    omega_used = raw[3:] - err[3:]
    omega_ie_b = torch.einsum("ji,j->i", c, F.earth_rate_ned(state.lat))
    omega_eb = omega_used - omega_ie_b
    l_ned = c @ lever
    w_l_ned = c @ torch.linalg.cross(omega_eb, lever, dim=-1)
    assert torch.allclose(H[0:3, 6:9], -F.skew(l_ned), atol=1e-14)
    assert torch.allclose(H[3:6, 6:9], -F.skew(w_l_ned), atol=1e-14)
    assert torch.allclose(H[3:6, 12:15], c @ F.skew(lever), atol=1e-14)
    assert torch.allclose(H[3:6, 9:12], torch.zeros(3, 3, dtype=D), atol=0.0)
    for j in range(15):
        dx = torch.zeros(15, dtype=D)
        dx[j] = eps
        true = M.inject_errors(state, dx, "conventional")
        true_err = err.clone()
        if j >= 9:
            true_err[j - 9] = err[j - 9] + eps
        y = _antenna_measurement(true, true_err, raw, lever, ref)
        info = gnss_measurement_model(state, y, raw, err, ref, lever, 15)
        dnu = info["innovation"] - info0["innovation"]
        pred = H @ dx
        # accel-bias columns are exactly unobservable in the measurement
        assert _max_scaled_error(dnu - pred, pred, abs_tol=1e-8, rel_tol=2e-3), (
            f"H FD mismatch column {j}: maxdiff={(dnu - pred).abs().max().item()}"
        )
    # zero lever arm reduces exactly to H = [I6 0]
    y_imu = torch.cat([state.position_ned(ref), state.v])
    info_z = gnss_measurement_model(state, y_imu, raw, err, ref, torch.zeros(3, dtype=D), 15)
    Hz = info_z["H"]
    assert torch.allclose(Hz[:, :6], torch.eye(6, dtype=D).expand(6, 6), atol=0.0)
    assert torch.allclose(Hz[:, 6:], torch.zeros(6, 9, dtype=D), atol=0.0)
    # learned H is the leading 6x9 block
    info_l = gnss_measurement_model(state, y0, raw, err, ref, lever, 9)
    assert torch.allclose(info_l["H"], H[:, :9], atol=0.0)


def test_measurement_stationary_lever_arm_uses_earth_relative_rate():
    """At rest on Earth, antenna and IMU Earth-referenced velocities are equal."""
    lat = math.radians(52.0)
    ref = ReferenceFrame(lat, math.radians(9.95), 100.0)
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(T(0.2), T(-0.1), T(0.8)))
    c = F.quat_to_dcm(q)
    state = NavState(lat=T(lat), lon=T(math.radians(9.95)), h=T(100.0), v=torch.zeros(3, dtype=D),
                     q=q, b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D))
    omega_ib_b = torch.einsum("ji,j->i", c, F.earth_rate_ned(T(lat)))
    raw = torch.cat([torch.einsum("ji,j->i", c, -F.normal_gravity_ned(T(lat), T(100.0))), omega_ib_b])
    lever = T([0.7, -0.2, 1.3])
    p_ant, v_ant = F.lever_arm_pv(state.position_ned(ref), state.v, c,
                                  omega_ib_b - torch.einsum("ji,j->i", c, F.earth_rate_ned(T(lat))), lever)
    assert torch.allclose(v_ant, torch.zeros(3, dtype=D), atol=1e-18)
    # the filter's predicted antenna velocity with bias-corrected gyro is zero too
    info = gnss_measurement_model(state, torch.cat([p_ant, v_ant]), raw, torch.zeros(6, dtype=D),
                                  ref, lever, 15)
    assert torch.allclose(info["v_ant_pred"], torch.zeros(3, dtype=D), atol=1e-18)
    assert torch.allclose(info["innovation"], torch.zeros(6, dtype=D), atol=1e-10)


def test_process_noise_structure_and_units():
    cfg = FilterConfig()
    dt = 0.02
    Q = M.process_noise(dt, cfg, "conventional")
    assert Q.shape == (15, 15)
    I3 = torch.eye(3, dtype=Q.dtype)
    assert torch.allclose(Q[0:3, 0:3], I3 * cfg.q_accel * dt**3 / 3.0)
    assert torch.allclose(Q[0:3, 3:6], I3 * cfg.q_accel * dt**2 / 2.0)
    assert torch.allclose(Q[3:6, 3:6], I3 * cfg.q_accel * dt)
    assert torch.allclose(Q[6:9, 6:9], I3 * cfg.q_gyro * dt)
    assert torch.allclose(Q[9:12, 9:12], I3 * cfg.q_accel_bias * dt)
    assert torch.allclose(Q[12:15, 12:15], I3 * cfg.q_gyro_bias * dt)
    assert torch.allclose(Q, Q.T, atol=0.0)
    assert torch.linalg.eigvalsh(Q).min().item() >= -1e-30
    Q9 = M.process_noise(dt, cfg, "learned")
    assert Q9.shape == (9, 9)
    assert torch.allclose(Q9, Q[:9, :9], atol=0.0)


def test_covariance_propagation_positive_definite_and_symmetric():
    torch.manual_seed(0)
    cfg = FilterConfig()
    P = torch.eye(15, dtype=D) * 4.0
    for _ in range(50):
        A = torch.randn(15, 15, dtype=D) * 0.01
        P = P + A @ A.T
    P = M.propagate_covariance(P, torch.eye(15, dtype=D), M.process_noise(0.02, cfg, "conventional"))
    assert torch.allclose(P, P.T, atol=1e-14)
    assert torch.linalg.eigvalsh(P).min().item() > 0.0
    Phi = torch.eye(15, dtype=D) + 0.02 * (torch.randn(15, 15, dtype=D) * 0.01)
    P2 = M.propagate_covariance(P, Phi, M.process_noise(0.02, cfg, "conventional"))
    assert torch.linalg.eigvalsh(P2).min().item() > 0.0


def test_inject_errors_roundtrip_all_states():
    ref, state, raw, err = _setup()
    # Small error-state perturbations: position injection is the first-order
    # geodetic mapping dlat=dp_N/(R_M+h), dlon=dp_E/((R_N+h)cos(lat)), dh=-dp_D.
    dx = torch.cat([T([1e-3, -3e-3, 2e-3]), T([0.1, -0.2, 0.05]), T([0.001, -0.002, 0.003]),
                    T([0.004, -0.003, 0.002]), T([0.0002, -0.0001, 0.0003])])
    injected = M.inject_errors(state, dx, "conventional")
    back = M.state_error(injected, state, ref, "conventional")
    # NED chart axes at the current position are rotated relative to the origin
    # frame by O(offset/R); the local geodetic injection is first-order, so the
    # roundtrip error here is ~6e-7 for a 1 mm position perturbation.
    assert torch.allclose(back, dx, atol=2e-6)
    # bias feedback is additive
    assert torch.allclose(injected.b_a, state.b_a + dx[9:12], atol=1e-16)
    assert torch.allclose(injected.b_g, state.b_g + dx[12:15], atol=1e-16)
    # q maps true = Exp(dpsi) R_hat
    assert torch.allclose(F.quat_to_dcm(injected.q), F.so3_exp(dx[6:9]) @ F.quat_to_dcm(state.q), atol=1e-14)
    # learned mode leaves biases untouched
    dx9 = dx[:9]
    inj9 = M.inject_errors(state, dx9, "learned")
    assert torch.allclose(inj9.b_a, state.b_a, atol=0.0)
    assert torch.allclose(inj9.b_g, state.b_g, atol=0.0)


def test_zero_motion_invariant_stationary_imu():
    lat, lon, h = math.radians(52.0), math.radians(9.95), 100.0
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(T(0.0), T(0.0), T(0.0)))
    c = F.quat_to_dcm(q)
    f_b = torch.einsum("ji,j->i", c, -F.normal_gravity_ned(T(lat), T(h)))
    w_b = torch.einsum("ji,j->i", c, F.earth_rate_ned(T(lat)))
    raw = torch.cat([f_b, w_b])
    state = NavState(lat=T(lat), lon=T(lon), h=T(h), v=torch.zeros(3, dtype=D), q=q,
                     b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D))
    for _ in range(2000):
        state = M.propagate_state(state, raw, 0.02, torch.zeros(6, dtype=D))
    assert abs(state.lat.item() - lat) < 1e-12
    assert abs(state.lon.item() - lon) < 1e-12
    assert abs(state.h.item() - h) < 1e-8
    assert torch.linalg.vector_norm(state.v).item() < 1e-9
    assert torch.linalg.vector_norm(F.rotvec_from_quat(F.quat_mul(state.q, F.quat_conj(q)))).item() < 1e-9


def test_constant_velocity_invariant_self_consistent_imu():
    lat, lon, h = math.radians(52.0), math.radians(9.95), 100.0
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(T(0.0), T(0.0), T(0.0)))
    v0 = T([15.0, 0.0, 0.0])
    ref = ReferenceFrame(lat, lon, h)
    state = NavState(lat=T(lat), lon=T(lon), h=T(h), v=v0, q=q,
                     b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D))
    err = torch.zeros(6, dtype=D)
    dt = 0.02
    for _ in range(3000):
        c = state.dcm_bn()
        wie = F.earth_rate_ned(state.lat)
        wen = F.transport_rate_ned(state.lat, state.h, state.v)
        g = F.normal_gravity_ned(state.lat, state.h)
        f_n = torch.linalg.cross(2 * wie + wen, state.v, dim=-1) - g
        f_b = torch.einsum("ji,j->i", c, f_n)
        w_b = torch.einsum("ji,j->i", c, wie + wen)
        state = M.propagate_state(state, torch.cat([f_b, w_b]), dt, err)
    assert torch.allclose(state.v, v0, atol=1e-6)
    att_err = F.rotvec_from_quat(F.quat_mul(state.q, F.quat_conj(q)))
    assert torch.linalg.vector_norm(att_err).item() < 1e-7
    assert abs(state.h.item() - h) < 1e-5
    p = state.position_ned(ref)
    assert abs(p[0].item() - 900.0) < 1e-3
    assert abs(p[1].item()) < 1e-3


def test_earth_rotation_gravity_terms_are_active(monkeypatch):
    lat, lon, h = math.radians(52.0), math.radians(9.95), 100.0
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(T(0.0), T(0.0), T(0.0)))
    c = F.quat_to_dcm(q)
    f_b = torch.einsum("ji,j->i", c, -F.normal_gravity_ned(T(lat), T(h)))
    w_b = torch.einsum("ji,j->i", c, F.earth_rate_ned(T(lat)))
    raw = torch.cat([f_b, w_b])
    initial = NavState(lat=T(lat), lon=T(lon), h=T(h), v=torch.zeros(3, dtype=D), q=q,
                       b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D))
    dt = 0.02
    tol = torch.zeros(6, dtype=D)

    def run(steps=500):
        st = initial
        for _ in range(steps):
            st = M.propagate_state(st, raw, dt, tol)
        return st

    base = run()
    base_err = (base.position_ned(_REF)).norm().item()
    assert base_err < 1e-8

    # zero gravity: stationary specific force is no longer balanced
    monkeypatch.setattr(M, "normal_gravity_ned", lambda la, hh: torch.zeros_like(la.unsqueeze(-1)).expand(la.shape + (3,)))
    st_nog = run()
    assert (st_nog.position_ned(_REF)).norm().item() > 1.0
    monkeypatch.undo()

    # zero Earth rate: raw gyro contains Earth rotation, so attitude drifts
    monkeypatch.setattr(M, "earth_rate_ned", lambda la: torch.zeros(la.shape + (3,), dtype=la.dtype, device=la.device))
    st_noe = run()
    assert (st_noe.position_ned(_REF) - base.position_ned(_REF)).norm().item() > 1e-3
    monkeypatch.undo()

    # zero transport rate: use a moving body and a longer run
    v0 = T([15.0, 0.0, 0.0])
    ref = ReferenceFrame(lat, lon, h)
    wie = F.earth_rate_ned(T(lat))
    wen = F.transport_rate_ned(T(lat), T(h), v0)
    f_n = torch.linalg.cross(2 * wie + wen, v0, dim=-1) - F.normal_gravity_ned(T(lat), T(h))
    raw_v = torch.cat([torch.einsum("ji,j->i", c, f_n), torch.einsum("ji,j->i", c, wie + wen)])
    moving = NavState(lat=T(lat), lon=T(lon), h=T(h), v=v0, q=q,
                      b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D))

    def run_move(steps=1500):
        st = moving
        for _ in range(steps):
            st = M.propagate_state(st, raw_v, dt, tol)
        return st

    base_m = run_move()
    monkeypatch.setattr(M, "transport_rate_ned", lambda la, hh, vv: torch.zeros(vv.shape, dtype=vv.dtype, device=vv.device))
    st_not = run_move()
    assert (st_not.position_ned(ref) - base_m.position_ned(ref)).norm().item() > 1e-3
    monkeypatch.undo()


_REF = ReferenceFrame(math.radians(52.0), math.radians(9.95), 100.0)


def test_error_jacobian_small_transport_coupling_blocks_tight_fd():
    """High-velocity tight finite differences for the v-v and psi-v blocks.

    The nominal finite-difference test above has a detection floor set by the
    position-chart conversion; at terrestrial speeds the O(v/R) terms in A_vv
    are small.  This test uses a high-speed state, velocity-only perturbations
    and a short step to check the transport-rate coupling terms at ~1e-8.
    """
    lat, lon, h = math.radians(52.0), math.radians(9.95), 100.0
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(T(0.1), T(0.05), T(0.7)))
    v = T([800.0, 400.0, -50.0])
    state = NavState(lat=T(lat), lon=T(lon), h=T(h), v=v, q=q,
                     b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D))
    raw = T([0.3, -0.2, -9.7, 0.01, -0.02, 0.3])
    err = torch.zeros(6, dtype=D)
    Fm = M.error_jacobian(state, raw, err, "conventional")
    dt, eps = 1e-3, 1e-2
    for j in range(3, 6):
        dx = torch.zeros(15, dtype=D)
        dx[j] = eps
        true = M.inject_errors(state, dx, "conventional")
        est_n = M.propagate_state(state, raw, dt, err)
        true_n = M.propagate_state(true, raw, dt, err)
        dv_fd = (true_n.v - est_n.v - dx[3:6]) / dt
        pred_v = Fm[3:6, 3:6] @ dx[3:6]
        assert torch.allclose(dv_fd, pred_v, atol=1e-8), (j, dv_fd, pred_v)
        dpsi = F.rotvec_from_quat(F.quat_mul(true_n.q, F.quat_conj(est_n.q)))
        pred_psi = Fm[6:9, 3:6] @ dx[3:6]
        assert torch.allclose(dpsi / dt, pred_psi, atol=1e-11), (j, dpsi / dt, pred_psi)


def test_known_bias_drift_vertical_accelerometer():
    """A known vertical accelerometer bias produces the expected drift."""
    lat, lon, h = math.radians(52.0), math.radians(9.95), 100.0
    ref = ReferenceFrame(lat, lon, h)
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(T(0.0), T(0.0), T(0.0)))
    c = F.quat_to_dcm(q)
    bias = T([0.0, 0.0, 0.05])
    g = F.normal_gravity_ned(T(lat), T(h))
    f_b = torch.einsum("ji,j->i", c, -g) + bias
    w_b = torch.einsum("ji,j->i", c, F.earth_rate_ned(T(lat)))
    raw = torch.cat([f_b, w_b])
    state = NavState(lat=T(lat), lon=T(lon), h=T(h), v=torch.zeros(3, dtype=D), q=q,
                     b_a=torch.zeros(3, dtype=D), b_g=torch.zeros(3, dtype=D))
    dt, t_end = 0.02, 5.0
    for _ in range(int(round(t_end / dt))):
        state = M.propagate_state(state, raw, dt, torch.zeros(6, dtype=D))
    p = state.position_ned(ref)
    assert abs(p[2].item() - 0.5 * 0.05 * t_end**2) < 1e-3
    assert abs(state.v[2].item() - 0.05 * t_end) < 1e-4
    assert abs(p[0].item()) < 0.05 and abs(p[1].item()) < 0.05
    att = F.rotvec_from_quat(F.quat_mul(state.q, F.quat_conj(q)))
    assert torch.linalg.vector_norm(att).item() < 1e-6
