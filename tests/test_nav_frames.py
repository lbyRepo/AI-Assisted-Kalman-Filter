import math

import pytest
import torch

from dlkf.nav import frames as F
from dlkf.nav.state import NavState, ReferenceFrame

torch.set_default_dtype(torch.float64)
D = torch.float64


def T(x):
    return torch.as_tensor(x, dtype=D)


def test_wgs84_known_points():
    lat = T([0.0, math.pi / 2])
    lon = T([0.0, 0.0])
    h = T([0.0, 0.0])
    r = F.geodetic_to_ecef(lat, lon, h)
    assert torch.allclose(r[0], T([F.WGS84_A, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(r[1], T([0.0, 0.0, F.WGS84_B]), atol=1e-6)
    # 45 deg latitude on the ellipsoid: z = N(1-e^2) sin(lat), not b sin(lat)
    r45 = F.geodetic_to_ecef(T(math.pi / 4), T(0.0), T(0.0))
    n45 = F.WGS84_A / math.sqrt(1.0 - F.WGS84_E2 * 0.5)
    assert abs(r45[2].item() - n45 * (1.0 - F.WGS84_E2) * math.sin(math.pi / 4)) < 1e-6
    # canonical known ECEF for Berlin-ish point checked against independent formula
    latb, lonb, hb = math.radians(52.0), math.radians(13.4), 100.0
    rb = F.geodetic_to_ecef(T(latb), T(lonb), T(hb))
    assert torch.allclose(rb, T([3827894.513752664, 911933.106310034, 5002882.146557996]), atol=1e-4)


def test_geodetic_ecef_roundtrip():
    lat = T([0.0, 0.3, math.radians(52.0), math.radians(-33.9), math.radians(89.9)])
    lon = T([0.0, -2.0, math.radians(13.4), math.radians(151.2), 0.5])
    h = T([0.0, 1234.5, 100.0, 25.0, 5000.0])
    r = F.geodetic_to_ecef(lat, lon, h)
    lat2, lon2, h2 = F.ecef_to_geodetic(r)
    assert torch.allclose(lat2, lat, atol=1e-10)
    assert torch.allclose(lon2, lon, atol=1e-10)
    assert torch.allclose(h2, h, atol=1e-6)


def test_dcm_ecef_to_ned_orthonormal_and_rows():
    lat, lon = T(0.7), T(-1.1)
    c = F.dcm_ecef_to_ned(lat, lon)
    assert torch.allclose(c @ c.transpose(-1, -2), torch.eye(3, dtype=D), atol=1e-14)
    assert torch.allclose(torch.linalg.det(c), T(1.0), atol=1e-14)
    # north/east/down directions in ECEF at the equator/prime meridian
    c0 = F.dcm_ecef_to_ned(T(0.0), T(0.0))
    assert torch.allclose(c0[0], T([0.0, 0.0, 1.0]))  # north = +Z
    assert torch.allclose(c0[1], T([0.0, 1.0, 0.0]))  # east = +Y
    assert torch.allclose(c0[2], T([-1.0, 0.0, 0.0]))  # down = -X
    # Earth rotation vector in NED
    assert torch.allclose(F.earth_rate_ned(T(0.0)), T([F.OMEGA_EARTH, 0.0, 0.0]))
    assert torch.allclose(F.earth_rate_ned(T(math.pi / 2)), T([0.0, 0.0, -F.OMEGA_EARTH]), atol=1e-18)


def test_geodetic_ned_roundtrip():
    lat0, lon0, h0 = T(math.radians(52.0)), T(math.radians(9.95)), T(100.0)
    ref = ReferenceFrame(lat0.item(), lon0.item(), h0.item())
    lat, lon, h = T(math.radians(52.02)), T(math.radians(9.97)), T(350.0)
    p = F.geodetic_to_ned(lat, lon, h, lat0, lon0, h0)
    lat2, lon2, h2 = F.ned_to_geodetic(p, lat0, lon0, h0)
    assert torch.allclose(lat2, lat, atol=1e-12)
    assert torch.allclose(lon2, lon, atol=1e-12)
    assert torch.allclose(h2, h, atol=1e-6)
    # local mapping distances ~ 2.2 km north, ~1.4 km east
    assert 2000 < p[0].item() < 2500 and 1000 < p[1].item() < 1500
    assert p[2].item() < 0  # higher than origin -> down is negative
    # ReferenceFrame API agrees
    assert torch.allclose(ref.geodetic_to_ned(lat, lon, h), p, atol=1e-8)


def test_quat_conventions_and_mul():
    q_yaw90 = F.quat_from_rotvec(T([0.0, 0.0, math.pi / 2]))
    R = F.quat_to_dcm(q_yaw90)
    R_exp = F.euler_zyx_to_dcm(T(0.0), T(0.0), T(math.pi / 2))
    assert torch.allclose(R, R_exp, atol=1e-14)
    assert R[0, 0].item() == pytest.approx(0.0, abs=1e-14)
    assert R[0, 1].item() == pytest.approx(-1.0, abs=1e-14)
    assert R[1, 0].item() == pytest.approx(1.0, abs=1e-14)
    # Hamilton scalar-first product corresponds to rotation composition
    qa = F.quat_from_rotvec(T([0.2, -0.1, 0.5]))
    qb = F.quat_from_rotvec(T([-0.4, 0.3, 0.2]))
    assert torch.allclose(F.quat_to_dcm(F.quat_mul(qa, qb)), F.quat_to_dcm(qa) @ F.quat_to_dcm(qb), atol=1e-13)
    # q and -q are the same rotation
    assert torch.allclose(F.quat_to_dcm(-qa), F.quat_to_dcm(qa), atol=1e-14)


def test_quat_roundtrip_all_branches():
    rots = [
        [0.0, 0.0, 0.0],
        [1e-9, 0.0, 0.0],
        [0.1, 0.2, 0.3],
        [math.pi, 0.0, 0.0],
        [0.0, math.pi, 0.0],
        [0.0, 0.0, math.pi],
        [math.pi / 2, 0.0, math.pi / 2],
        [-2.0, 0.4, -0.3],
        [0.3, -0.9, 2.2],
    ]
    for rv in rots:
        q = F.quat_from_rotvec(T(rv))
        R = F.quat_to_dcm(q)
        q2 = F.dcm_to_quat(R)
        assert torch.allclose(F.quat_to_dcm(q2), R, atol=1e-12)
        rv2 = F.rotvec_from_quat(q)
        # rotation vector may flip by 2*pi at exactly pi; compare rotations
        assert torch.allclose(F.so3_exp(rv2), R, atol=1e-12)
    # non-identity DCMs with each dominant quaternion component
    for R in [F.euler_zyx_to_dcm(T(a), T(b), T(c)) for a, b, c in [(0.5, 0.2, 1.0), (2.6, -0.4, -1.2), (0.0, 0.0, math.pi)]]:
        q = F.dcm_to_quat(R)
        assert torch.allclose(F.quat_to_dcm(q), R, atol=1e-12)


def test_euler_zyx_roundtrip_and_rates():
    roll = T([0.1, -0.3, 0.02])
    pitch = T([0.05, 0.15, -0.1])
    yaw = T([0.7, -2.5, 1.2])
    R = F.euler_zyx_to_dcm(roll, pitch, yaw)
    r2, p2, y2 = F.dcm_to_euler_zyx(R)
    assert torch.allclose(r2, roll, atol=1e-13)
    assert torch.allclose(p2, pitch, atol=1e-13)
    assert torch.allclose(y2, yaw, atol=1e-13)
    # R = Rz(yaw) Ry(pitch) Rx(roll)
    Rz = T([[math.cos(0.7), -math.sin(0.7), 0], [math.sin(0.7), math.cos(0.7), 0], [0, 0, 1]])
    Ry = T([[math.cos(0.05), 0, math.sin(0.05)], [0, 1, 0], [-math.sin(0.05), 0, math.cos(0.05)]])
    Rx = T([[1, 0, 0], [0, math.cos(0.1), -math.sin(0.1)], [0, math.sin(0.1), math.cos(0.1)]])
    assert torch.allclose(F.euler_zyx_to_dcm(T(0.1), T(0.05), T(0.7)), Rz @ Ry @ Rx, atol=1e-14)
    # body rate from Euler rates vs quaternion derivative
    eul = T([0.3, -0.2, 1.1])
    euld = T([0.15, 0.25, -0.4])
    w = F.euler_rates_to_omega_nb_body(eul, euld)
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(eul[0], eul[1], eul[2]))
    wq = torch.cat([T(0.0)[None], w])
    qdot = 0.5 * F.quat_mul(q, wq)
    eps = 1e-6
    R_plus = F.euler_zyx_to_dcm(*(eul + eps * euld))
    q_plus = F.dcm_to_quat(R_plus)
    if float(torch.dot(q_plus, q)) < 0:
        q_plus = -q_plus
    qdot_num = (q_plus - q) / eps
    assert torch.allclose(qdot, qdot_num, atol=1e-6)


def test_so3_exp_log():
    for rv in [[0.0, 0.0, 0.0], [0.01, -0.02, 0.03], [0.8, -0.5, 1.2], [math.pi, 0.0, 0.0]]:
        R = F.so3_exp(T(rv))
        rv2 = F.so3_log(R)
        assert torch.allclose(F.so3_exp(rv2), R, atol=1e-12)


def test_earth_models_and_gravity_derivatives():
    lat = T([0.0, math.radians(45.0), math.pi / 2])
    h = T([0.0, 0.0, 0.0])
    g = F.normal_gravity(lat, h)
    assert g[0].item() == pytest.approx(9.7803253359, abs=1e-9)
    assert g[1].item() == pytest.approx(9.80619777, abs=1e-6)
    assert g[2].item() == pytest.approx(9.83218494, abs=1e-6)
    # height correction and analytic derivatives vs autograd
    lat_v = torch.tensor(math.radians(52.0), dtype=D, requires_grad=True)
    h_v = torch.tensor(100.0, dtype=D, requires_grad=True)
    gv = F.normal_gravity(lat_v, h_v)
    gv.backward()
    assert abs(F.normal_gravity_lat_derivative(lat_v.detach(), h_v.detach()).item() - lat_v.grad.item()) < 1e-9
    assert abs(F.normal_gravity_h_derivative(lat_v.detach(), h_v.detach()).item() - h_v.grad.item()) < 1e-12
    # transport rate formula
    v = T([10.0, 5.0, -1.0])
    latp, hp = T(math.radians(45.0)), T(100.0)
    rn, rm = F.radii_of_curvature(latp)
    wen = F.transport_rate_ned(latp, hp, v)
    expected = T([
        v[1].item() / (rn.item() + hp.item()),
        -v[0].item() / (rm.item() + hp.item()),
        -v[1].item() * math.tan(latp.item()) / (rn.item() + hp.item()),
    ])
    assert torch.allclose(wen, expected, atol=1e-16)
    # odometer check: R_N, R_M within known WGS-84 range
    assert float(rn) == pytest.approx(6388838.290121, abs=1e-2)
    assert float(rm) == pytest.approx(6367381.815518, abs=1.0)


def test_lever_arm_roundtrip_and_omega_eb_stationary():
    p = T([10.0, -20.0, 3.0])
    v = T([1.0, 2.0, -0.5])
    c_bn = F.euler_zyx_to_dcm(T(0.1), T(-0.05), T(0.7))
    omega_ib = T([0.02, -0.01, 0.3])
    l_b = T([0.7, -0.2, 1.3])
    p_ant, v_ant = F.lever_arm_pv(p, v, c_bn, omega_ib, l_b)
    p_back, v_back = F.lever_arm_pv(p_ant, v_ant, c_bn, omega_ib, l_b, inverse=True)
    assert torch.allclose(p_back, p, atol=1e-13)
    assert torch.allclose(v_back, v, atol=1e-13)
    # a stationary Earth-fixed body rotates at omega_ib = C_n^b omega_ie^n;
    # the Earth-relative rate omega_eb is zero and the Earth-referenced lever
    # velocity must vanish (this is why the filter uses omega_eb, not omega_ib).
    lat = math.radians(52.0)
    layer = F.earth_rate_ned(T(lat))
    omega_stationary_ib = F.earth_rate_ned(T(lat))  # nav-frame vector; body vector below
    omega_ib_b = torch.einsum("ji,j->i", c_bn, omega_stationary_ib)
    omega_eb_b = omega_ib_b - torch.einsum("ji,j->i", c_bn, layer)
    assert torch.allclose(omega_eb_b, torch.zeros(3, dtype=D), atol=1e-18)
    _, v_ant0 = F.lever_arm_pv(T([0.0, 0.0, 0.0]), T([0.0, 0.0, 0.0]), c_bn, omega_eb_b, l_b)
    assert torch.allclose(v_ant0, torch.zeros(3, dtype=D), atol=1e-18)
    # ... whereas naively using omega_ib gives a spurious velocity
    _, v_ant_bad = F.lever_arm_pv(T([0.0, 0.0, 0.0]), T([0.0, 0.0, 0.0]), c_bn, omega_ib_b, l_b)
    assert torch.linalg.vector_norm(v_ant_bad).item() > 0.0


def test_attitude_error_convention_injection():
    ref = ReferenceFrame.from_geodetic(52.0, 9.95, 100.0)
    roll, pitch, yaw = 0.2, -0.1, 1.0
    q_est = F.dcm_to_quat(F.euler_zyx_to_dcm(T(roll), T(pitch), T(yaw)))
    dpsi = T([0.02, -0.03, 0.04])
    q_true = F.quat_mul(F.quat_from_rotvec(dpsi), q_est)
    est = NavState(lat=T(math.radians(52.0)), lon=T(math.radians(9.95)), h=T(100.0),
                   v=T([5.0, 2.0, 0.0]), q=q_est, b_a=T([0.0, 0.0, 0.0]), b_g=T([0.0, 0.0, 0.0]))
    true = NavState(lat=est.lat, lon=est.lon, h=est.h, v=est.v, q=q_true,
                    b_a=est.b_a, b_g=est.b_g)
    # R_true = Exp(dpsi) R_est
    assert torch.allclose(F.quat_to_dcm(q_true), F.so3_exp(dpsi) @ F.quat_to_dcm(q_est), atol=1e-14)
    # injection adds the error (left-multiplies attitude) and state_error recovers it
    injected = NavState(lat=est.lat + 1.0 / (F.radii_of_curvature(est.lat)[1] + est.h),
                        lon=est.lon, h=est.h, v=est.v + T([0.5, 0.0, 0.0]),
                        q=F.quat_mul(F.quat_from_rotvec(dpsi), q_est), b_a=est.b_a, b_g=est.b_g)
    from dlkf.nav.mechanization import state_error
    x = state_error(injected, est, ref, "conventional")
    # injecting dp_N = 1 m through the geodetic conversion is recovered in NED
    assert torch.allclose(x[0:3], T([1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(x[3:6], T([0.5, 0.0, 0.0]), atol=1e-14)
    assert torch.allclose(x[6:9], dpsi, atol=1e-12)
