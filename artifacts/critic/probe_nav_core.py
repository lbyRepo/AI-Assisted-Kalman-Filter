#!/usr/bin/env python3
"""Independent critic probes: frames, Earth/gravity, lever arm, mechanization,
error Jacobians, measurement Jacobian, PSD/Q units and ideal-IMU truth replay.

Read-only audit probe. Uses dev seeds (<10,000) only; no verification seeds.
Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_nav_core.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dlkf.nav import frames as F  # noqa: E402
from dlkf.nav.config import FilterConfig, SimConfig  # noqa: E402
from dlkf.nav.core import gnss_measurement_model  # noqa: E402
from dlkf.nav.mechanization import (  # noqa: E402
    error_jacobian,
    error_transition,
    inject_errors,
    process_noise,
    propagate_state,
    state_error,
)
from dlkf.nav.state import NavState, ReferenceFrame  # noqa: E402

D = torch.float64
results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def dcm_close(R: torch.Tensor) -> bool:
    return bool(torch.allclose(R @ R.transpose(-1, -2), torch.eye(3, dtype=D), atol=1e-10))


# ---------------------------------------------------------------------------
# 1. Frames / geodesy / SO(3)
# ---------------------------------------------------------------------------
def probe_frames() -> None:
    # WGS-84 known points (ECEF metres)
    lat = torch.tensor([0.0, math.pi / 2, math.radians(52.0)], dtype=D)
    lon = torch.tensor([0.0, 0.0, math.radians(9.95)], dtype=D)
    h = torch.tensor([0.0, 0.0, 100.0], dtype=D)
    xyz = F.geodetic_to_ecef(lat, lon, h)
    check(
        "wgs84_equator",
        abs(float(xyz[0, 0]) - 6378137.0) < 1e-6 and abs(float(xyz[0, 1])) < 1e-9,
        f"{xyz[0].tolist()}",
    )
    check(
        "wgs84_pole_z",
        abs(float(xyz[1, 2]) - 6356752.314245179) < 1e-3,
        f"z={float(xyz[1,2]):.6f}",
    )
    lat2, lon2, h2 = F.ecef_to_geodetic(xyz)
    check(
        "geodetic_ecef_roundtrip",
        bool(torch.allclose(lat2, lat, atol=1e-12))
        and bool(torch.allclose(lon2, lon, atol=1e-12))
        and bool(torch.allclose(h2, h, atol=1e-7)),
        f"max |dlat|={float((lat2-lat).abs().max()):.2e} dh={float((h2-h).abs().max()):.2e}",
    )
    # NED roundtrip around origin
    ref = ReferenceFrame.from_geodetic(52.0, 9.95, 100.0)
    p = torch.tensor([[123.4, -567.8, 12.3], [-900.0, 250.0, -40.0]], dtype=D)
    la, lo, hh = ref.ned_to_geodetic(p)
    p2 = ref.geodetic_to_ned(la, lo, hh)
    check("ned_geodetic_roundtrip", bool(torch.allclose(p, p2, atol=1e-6)), f"max err {float((p-p2).abs().max()):.2e} m")

    # quaternion / DCM conventions
    # yaw 90 deg: body forward (x) -> NED East
    q_yaw = F.quat_from_rotvec(torch.tensor([0.0, 0.0, math.pi / 2], dtype=D))
    R = F.quat_to_dcm(q_yaw)
    check("yaw90_body_x_to_east", bool(torch.allclose(R @ torch.tensor([1.0, 0, 0], dtype=D), torch.tensor([0.0, 1, 0], dtype=D), atol=1e-12)),
          f"R x = {(R @ torch.tensor([1.0,0,0],dtype=D)).tolist()}")
    # roll +90: body right (y) -> Down (z)
    Rr = F.euler_zyx_to_dcm(torch.tensor(math.pi / 2, dtype=D), torch.tensor(0.0, dtype=D), torch.tensor(0.0, dtype=D))
    check("roll90_body_y_to_down", bool(torch.allclose(Rr @ torch.tensor([0.0, 1, 0], dtype=D), torch.tensor([0.0, 0, 1], dtype=D), atol=1e-12)),
          f"R y = {(Rr @ torch.tensor([0.0,1,0],dtype=D)).tolist()}")
    # pitch +90: nose up -> body x -> NED Up (-D)
    Rp = F.euler_zyx_to_dcm(torch.tensor(0.0, dtype=D), torch.tensor(math.pi / 2, dtype=D), torch.tensor(0.0, dtype=D))
    check("pitch90_nose_up", bool(torch.allclose(Rp @ torch.tensor([1.0, 0, 0], dtype=D), torch.tensor([0.0, 0, -1], dtype=D), atol=1e-12)))
    # random Euler/DCM/quat roundtrips
    rng = np.random.default_rng(123)
    ang = torch.tensor(rng.uniform(-1.2, 1.2, size=(20, 3)), dtype=D)
    R2 = F.euler_zyx_to_dcm(ang[:, 0], ang[:, 1], ang[:, 2])
    r3, p3, y3 = F.dcm_to_euler_zyx(R2)
    check("euler_dcm_roundtrip", bool(torch.allclose(torch.stack([r3, p3, y3], -1), ang, atol=1e-12)))
    q2 = F.dcm_to_quat(R2)
    check("dcm_quat_roundtrip", bool(torch.allclose(F.quat_to_dcm(q2), R2, atol=1e-12)))
    check("dcm_orthonormal", dcm_close(R2))
    # euler rates map: numerical derivative of R = Rz Ry Rx for small dt
    eul = torch.tensor([0.13, -0.22, 0.71], dtype=D)
    euld = torch.tensor([0.21, -0.33, 0.47], dtype=D)
    w_nb = F.euler_rates_to_omega_nb_body(eul, euld)
    dt = 1e-7
    e1 = eul + euld * dt
    R0 = F.euler_zyx_to_dcm(*eul)
    R1 = F.euler_zyx_to_dcm(*e1)
    Rdot = (R1 - R0) / dt
    w_num = F.rotvec_from_quat(F.dcm_to_quat(R0.T @ R1)) / dt  # R0^T R1 ~ Exp(w dt)
    check("euler_rates_match_numeric", bool(torch.allclose(w_nb, w_num, atol=1e-5)),
          f"w={w_nb.tolist()} numeric={w_num.tolist()}")

    # Earth rate / transport / gravity
    lat_v = torch.tensor([0.0, math.radians(45.0), math.radians(52.0), math.pi / 2], dtype=D)
    om = F.earth_rate_ned(lat_v)
    check("earth_rate_known", bool(torch.allclose(om[0], torch.tensor([F.OMEGA_EARTH, 0, 0], dtype=D), atol=1e-18))
          and bool(torch.allclose(om[3], torch.tensor([0, 0, -F.OMEGA_EARTH], dtype=D), atol=1e-18)))
    v = torch.tensor([10.0, -5.0, 2.0], dtype=D)
    tr = F.transport_rate_ned(torch.tensor(math.radians(52.0), dtype=D), torch.tensor(100.0, dtype=D), v)
    rn, rm = F.radii_of_curvature(torch.tensor(math.radians(52.0), dtype=D))
    tr_exp = torch.tensor([float(v[1]) / (float(rn) + 100.0), -float(v[0]) / (float(rm) + 100.0),
                           -float(v[1]) * math.tan(math.radians(52.0)) / (float(rn) + 100.0)], dtype=D)
    check("transport_rate_formula", bool(torch.allclose(tr, tr_exp, atol=1e-15)))
    g_eq = float(F.normal_gravity(torch.tensor(0.0, dtype=D), torch.tensor(0.0, dtype=D)))
    g_pole = float(F.normal_gravity(torch.tensor(math.pi / 2, dtype=D), torch.tensor(0.0, dtype=D)))
    check("gravity_known_values", abs(g_eq - 9.7803253359) < 1e-8 and abs(g_pole - 9.8321849378) < 2e-6,
          f"eq={g_eq:.10f} pole={g_pole:.10f}")
    # gravity derivatives vs finite difference
    la = torch.tensor(math.radians(52.0), dtype=D)
    hh = torch.tensor(100.0, dtype=D)
    eps = 1e-6
    dlat_fd = (F.normal_gravity(la + eps, hh) - F.normal_gravity(la - eps, hh)) / (2 * eps)
    dh_fd = (F.normal_gravity(la, hh + eps) - F.normal_gravity(la, hh - eps)) / (2 * eps)
    check("gravity_derivatives", abs(float(dlat_fd) - float(F.normal_gravity_lat_derivative(la, hh))) < 1e-8
          and abs(float(dh_fd) - float(F.normal_gravity_h_derivative(la, hh))) < 1e-9,
          f"dlat fd={float(dlat_fd):.6e} an={float(F.normal_gravity_lat_derivative(la,hh)):.6e}; dh fd={float(dh_fd):.6e} an={float(F.normal_gravity_h_derivative(la,hh)):.6e}")

    # SO(3) exp/log roundtrip
    rv = torch.tensor(rng.uniform(-2.0, 2.0, size=(15, 3)), dtype=D)
    check("so3_exp_log_roundtrip", bool(torch.allclose(F.so3_log(F.so3_exp(rv)), rv, atol=1e-10)))

    # lever arm: p_ant = p_imu + R l_b; v_ant = v_imu + R (omega_eb x l_b)
    R = F.euler_zyx_to_dcm(torch.tensor(0.2, dtype=D), torch.tensor(-0.1, dtype=D), torch.tensor(1.1, dtype=D))
    p = torch.tensor([[3.0, -2.0, 1.0]], dtype=D)
    vv = torch.tensor([[5.0, 1.0, -0.5]], dtype=D)
    om_eb = torch.tensor([[0.05, -0.02, 0.3]], dtype=D)
    l = torch.tensor([0.0, -0.07, -0.365], dtype=D)
    pa, va = F.lever_arm_pv(p, vv, R, om_eb, l)
    exp_l_ned = (R @ l.unsqueeze(-1)).squeeze(-1)
    check("lever_arm_position", bool(torch.allclose(pa - p, exp_l_ned.unsqueeze(0), atol=1e-14)))
    exp_v = (R @ torch.linalg.cross(om_eb[0], l)).unsqueeze(0)
    check("lever_arm_velocity", bool(torch.allclose(va - vv, exp_v, atol=1e-14)))
    pi, vi = F.lever_arm_pv(pa, va, R, om_eb, l, inverse=True)
    check("lever_arm_inverse", bool(torch.allclose(pi, p, atol=1e-12)) and bool(torch.allclose(vi, vv, atol=1e-12)))
    # stationary body on Earth: gyro measures omega_ib = C_n^b omega_ie -> omega_eb = 0
    om_ie = F.earth_rate_ned(torch.tensor(math.radians(52.0), dtype=D))
    om_ie_b = (R.transpose(-1, -2) @ om_ie.unsqueeze(-1)).squeeze(-1)
    om_eb_stat = om_ie_b - om_ie_b
    pa2, va2 = F.lever_arm_pv(p, vv, R, om_eb_stat.unsqueeze(0), l)
    check("lever_arm_stationary_earth_relative", bool(torch.allclose(va2, vv, atol=1e-12)),
          f"|dv|={float((va2-vv).norm()):.2e}")
    # using omega_ib instead of omega_eb would give a spurious non-zero stationary velocity
    _pa3, va3 = F.lever_arm_pv(p, vv, R, om_ie_b.unsqueeze(0), l)
    results["numbers"]["lever_arm_wrong_omega_ib_stationary_dv_m_s"] = float((va3 - vv).norm())
    check("lever_arm_wrong_omega_ib_spurious", float((va3 - vv).norm()) > 1e-5,
          f"|dv with omega_ib|={float((va3-vv).norm()):.2e} m/s")


# ---------------------------------------------------------------------------
# 2. Truth replay with ideal IMU (oracle initializer is test-only)
# ---------------------------------------------------------------------------
def probe_truth_replay() -> None:
    sim_cfg = SimConfig.from_yaml(ROOT / "configs" / "sim_mixed.yaml")
    # dev seed pair only (verification seeds are not used by critic probes)
    from dlkf.nav.simulator import simulate

    ds = simulate(sim_cfg, seed=9301, geometry_seed=9001)
    truth = ds.truth_state_imu(0)
    state = truth
    dt = ds.dt_imu
    imu = ds.imu_ideal
    T = imu.shape[0]
    # propagate from t=0 to t=T-1 with the shared mechanization (sample k covers (k-1,k])
    p_err = []
    v_err = []
    att_err = []
    for k in range(1, T):
        state = propagate_state(state, torch.as_tensor(imu[k], dtype=D), dt, torch.zeros(6, dtype=D))
    truth_end = ds.truth_state_imu(T - 1)
    dp = (state.position_ned(ds.reference) - truth_end.position_ned(ds.reference)).norm().item()
    dv = (state.v - truth_end.v).norm().item()
    dpsi = F.rotvec_from_quat(F.quat_mul(truth_end.q, F.quat_conj(state.q))).norm().item()
    # also check at 60 s
    state = truth
    k60 = int(round(60.0 / dt))
    for k in range(1, k60 + 1):
        state = propagate_state(state, torch.as_tensor(imu[k], dtype=D), dt, torch.zeros(6, dtype=D))
    t60 = ds.truth_state_imu(k60)
    dp60 = (state.position_ned(ds.reference) - t60.position_ned(ds.reference)).norm().item()
    dv60 = (state.v - t60.v).norm().item()
    dpsi60 = F.rotvec_from_quat(F.quat_mul(t60.q, F.quat_conj(state.q))).norm().item()
    results["numbers"]["truth_replay"] = {
        "seed": 9301, "geometry_seed": 9001, "duration_s": float(ds.t_truth[-1]),
        "pos_err_60s_m": dp60, "vel_err_60s_m_s": dv60, "att_err_60s_rad": dpsi60,
        "pos_err_300s_m": dp, "vel_err_300s_m_s": dv, "att_err_300s_rad": dpsi,
    }
    check("ideal_imu_replay_60s", dp60 < 0.05 and dv60 < 0.01 and dpsi60 < 0.002,
          f"pos={dp60:.4e} m vel={dv60:.3e} m/s att={dpsi60:.3e} rad")
    check("ideal_imu_replay_300s", dp < 0.5 and dv < 0.05 and dpsi < 0.005,
          f"pos={dp:.4e} m vel={dv:.3e} m/s att={dpsi:.3e} rad")

    # Earth rotation / gravity must be active: disable and confirm large divergence.
    import dlkf.nav.mechanization as MECH

    def replay_with(disable_earth: bool, disable_gravity: bool) -> float:
        orig_er, orig_tr, orig_g = MECH.earth_rate_ned, MECH.transport_rate_ned, MECH.normal_gravity_ned
        try:
            if disable_earth:
                MECH.earth_rate_ned = lambda lat: torch.zeros(lat.shape + (3,), dtype=lat.dtype)
                MECH.transport_rate_ned = lambda lat, h, v: torch.zeros(v.shape, dtype=v.dtype)
            if disable_gravity:
                MECH.normal_gravity_ned = lambda lat, h: torch.zeros(lat.shape + (3,), dtype=lat.dtype)
            s = truth
            for k in range(1, k60 + 1):
                s = MECH.propagate_state(s, torch.as_tensor(imu[k], dtype=D), dt, torch.zeros(6, dtype=D))
            return (s.position_ned(ds.reference) - t60.position_ned(ds.reference)).norm().item()
        finally:
            MECH.earth_rate_ned, MECH.transport_rate_ned, MECH.normal_gravity_ned = orig_er, orig_tr, orig_g

    err_full = replay_with(False, False)
    err_noearth = replay_with(True, False)
    err_nograv = replay_with(False, True)
    # Also compare no-earth *relative to* full (the absolute error may partly cancel)
    results["numbers"]["earth_gravity_active"] = {
        "replay_pos_err_full_m": err_full,
        "replay_pos_err_no_earth_m": err_noearth,
        "replay_pos_err_no_gravity_m": err_nograv,
    }
    check("earth_terms_active", err_noearth > 10.0 * max(err_full, 1e-3) and err_nograv > 10.0 * max(err_full, 1e-3),
          f"full={err_full:.3e} noearth={err_noearth:.3e} nograv={err_nograv:.3e} m over 60 s")


# ---------------------------------------------------------------------------
# 3. Error-state F / Phi finite-difference consistency
# ---------------------------------------------------------------------------
def probe_jacobians() -> None:
    conv = FilterConfig.from_yaml(ROOT / "configs" / "nav_conventional.yaml")
    learned = FilterConfig.from_yaml(ROOT / "configs" / "nav_learned.yaml")
    ref = ReferenceFrame.from_geodetic(52.0, 9.95, 100.0)
    rng = np.random.default_rng(7)
    # a moving, tilted state
    p = torch.tensor([120.0, -80.0, -5.0], dtype=D)
    v = torch.tensor([12.0, 4.0, -0.3], dtype=D)
    eul = torch.tensor([0.12, -0.08, 1.2], dtype=D)
    q = F.dcm_to_quat(F.euler_zyx_to_dcm(*eul))
    lat, lon, h = ref.ned_to_geodetic(p)
    est = NavState(lat=lat, lon=lon, h=h, v=v, q=q,
                   b_a=torch.tensor([0.01, -0.02, 0.015], dtype=D),
                   b_g=torch.tensor([0.0002, -0.0003, 0.0001], dtype=D))
    imu_raw = torch.tensor([0.4, -0.2, -9.75, 0.03, -0.02, 0.15], dtype=D)  # moving/turning
    dt = 0.02
    lever = torch.tensor([0.0, -0.07, -0.365], dtype=D)

    for mode, dim in (("conventional", 15), ("learned", 9)):
        err6 = torch.cat([est.b_a, est.b_g]) if mode == "conventional" else torch.tensor(
            [0.012, -0.011, 0.02, 0.0003, -0.0002, 0.0001], dtype=D)
        dx = torch.tensor(rng.normal(0, 1, size=dim), dtype=D) * torch.tensor(
            [0.4, 0.4, 0.4, 0.08, 0.08, 0.08, 0.01, 0.01, 0.01, 0.003, 0.003, 0.003, 0.00005, 0.00005, 0.00005][:dim],
            dtype=D,
        )
        # truth state consistent with x = true - estimate
        true_state = inject_errors(est, dx, mode=mode)
        if mode == "conventional":
            # truth IMU error = estimate bias + delta_bias, since x=true-estimate
            err6_true = err6 + torch.cat([dx[9:12], dx[12:15]])
        else:
            err6_true = err6
        est_next = propagate_state(est, imu_raw, dt, err6)
        true_next = propagate_state(true_state, imu_raw, dt, err6_true)
        dx_next = state_error(true_next, est_next, ref, mode=mode)
        _F, phi = error_transition(est, imu_raw, dt, err6, mode=mode)
        pred = phi @ dx
        resid = (dx_next - pred).abs()
        scale = float(torch.maximum(dx.abs(), pred.abs()).max())
        rel = float(resid.max()) / max(scale, 1e-12)
        # second order residual should be << dx (dt^2)
        expected = float((dx.abs().max()))
        results["numbers"][f"Phi_{mode}"] = {
            "max_abs_residual": float(resid.max()), "max_rel_to_state": rel,
            "max_abs_dx": expected, "dx_next_minus_phi_dx_over_dt_norm": float(((dx_next - pred) / dt).norm()),
        }
        check(f"Phi_consistency_{mode}", rel < 0.02, f"max rel residual={rel:.3e} (dt={dt}, second order)")

        # linear F check: (dx_next - dx)/dt vs F(state) dx (first order in dt).
        # Position perturbations are excluded here: the NED-chart inject/state_error round-trip
        # has a ~1e-6 m fixed offset at this 136 m offset from the origin, which would be
        # amplified by 1/dt.  The position-velocity block (F[0:3,3:6]=I) is covered by the Phi
        # consistency check above (full 15/9-D dx at dt=0.02) and verified directly below.
        # Scale the perturbation down so quadratic-in-dx terms (e.g. 0.5*|dpsi|^2*|f|)
        # are negligible; the linearisation error is then isolated.
        dx_nopos = dx.clone() * 0.02
        dx_nopos[0:3] = 0.0
        true_state_np = inject_errors(est, dx_nopos, mode=mode)
        if mode == "conventional":
            err6_true_np = err6 + torch.cat([dx_nopos[9:12], dx_nopos[12:15]])
        else:
            err6_true_np = err6
        dt_small = 1e-4
        en = propagate_state(est, imu_raw, dt_small, err6)
        tn = propagate_state(true_state_np, imu_raw, dt_small, err6_true_np)
        dxn = state_error(tn, en, ref, mode=mode)
        Fmat = error_jacobian(est, imu_raw, err6, mode=mode)
        pred_f = Fmat @ dx_nopos
        fd = (dxn - dx_nopos) / dt_small
        # Position rows are compared via F[0:3,3:6]=I: at tiny dx/dt the NED position
        # difference is roundoff-limited (ECEF ~1e-9 m -> 1e-5 m/s at dt=1e-4).
        abs_err = float((fd[3:] - pred_f[3:]).abs().max())
        scale = float(torch.maximum(fd[3:].abs(), pred_f[3:].abs()).max())
        rel_f = abs_err / max(scale, 1e-12)
        results["numbers"][f"F_{mode}"] = {
            "max_abs_err": abs_err, "scale": scale, "rel_err_fd": rel_f,
            "F_at_midpoint_minus_F_at_state_max": float((_F - Fmat).abs().max()),
        }
        check(f"F_consistency_{mode}", rel_f < 2e-3,
              f"max abs residual {abs_err:.3e} on scale {scale:.3e} (rel {rel_f:.2e})")
        check(f"F_position_velocity_block_{mode}",
              bool(torch.allclose(Fmat[0:3, 3:6], torch.eye(3, dtype=D), atol=0.0)))

    # Measurement Jacobian H finite difference, conventional (with bias and lever arm)
    # Construct truth from error dx; compute exact antenna measurement from truth, then
    # convert using the filter's estimate exactly as core.gnss_measurement_model does.
    def measurement_fd(mode: str, dim: int) -> tuple[float, float]:
        err6 = torch.cat([est.b_a, est.b_g]) if mode == "conventional" else torch.tensor(
            [0.012, -0.011, 0.02, 0.0003, -0.0002, 0.0001], dtype=D)
        dx = torch.zeros(dim, dtype=D)
        dx[0:3] = torch.tensor([1.2, -0.8, 0.4], dtype=D)
        dx[3:6] = torch.tensor([0.25, -0.15, 0.1], dtype=D)
        dx[6:9] = torch.tensor([0.012, -0.008, 0.02], dtype=D)
        if dim == 15:
            dx[9:12] = torch.tensor([0.004, -0.003, 0.002], dtype=D)
            dx[12:15] = torch.tensor([0.00005, -0.00004, 0.00003], dtype=D)
        true_state = inject_errors(est, dx, mode=mode)
        # truth IMU: f_true = f_meas - b_true ; true error6 = err6_hat + delta_bias
        err6_true = err6 + torch.cat([dx[9:12], dx[12:15]]) if dim == 15 else err6
        f_b_true, w_ib_true = imu_raw[:3] - err6_true[:3], imu_raw[3:] - err6_true[3:]
        R_true = true_state.dcm_bn()
        om_ie_true = F.earth_rate_ned(true_state.lat)
        om_eb_true = w_ib_true - R_true.transpose(-1, -2) @ om_ie_true
        p_ant_true, v_ant_true = F.lever_arm_pv(
            true_state.position_ned(ref), true_state.v, R_true, om_eb_true, lever
        )
        y_ant = torch.cat([p_ant_true, v_ant_true])
        info = gnss_measurement_model(est, y_ant, imu_raw, err6, ref, lever, dim)
        innov = info["innovation"]
        H = info["H"]
        pred = H @ dx
        resid = (innov - pred).abs()
        # approximate neglected omega_ie attitude coupling magnitude:
        # l x (delta C_n^b omega_ie) ~ |l|*Omega*|dpsi|
        neglect = float(lever.norm() * F.OMEGA_EARTH * dx[6:9].norm())
        rel = float((resid / torch.maximum(pred.abs(), torch.ones_like(pred) * 0.02)).max())
        # Second-order attitude lever-arm term 0.5*|dpsi|^2*|l| explains the position residual.
        second_order_pos = float(0.5 * dx[6:9].norm() ** 2 * lever.norm())
        results["numbers"][f"H_{mode}_detail"] = {
            "pos_residual_m": float(resid[:3].max()),
            "vel_residual_m_s": float(resid[3:].max()),
            "predicted_second_order_pos_m": second_order_pos,
            "neglected_omega_ie_attitude_term_m_s": float(lever.norm() * F.OMEGA_EARTH * dx[6:9].norm()),
        }
        return float(resid.max()), rel

    for mode, dim in (("conventional", 15), ("learned", 9)):
        max_res, rel = measurement_fd(mode, dim)
        results["numbers"][f"H_{mode}"] = {"max_abs_residual": max_res, "max_rel_residual": rel}
        # innovation magnitude is order 1, H dx order 1; residual should be second order + documented neglect
        check(f"H_consistency_{mode}", max_res < 0.02, f"max |innov - H dx|={max_res:.4e} (rel {rel:.2e})")

    # H blocks explicit check with l_b=0 -> [I6 0]
    info0 = gnss_measurement_model(est, torch.zeros(6, dtype=D), imu_raw, torch.cat([est.b_a, est.b_g]),
                                   ref, torch.zeros(3, dtype=D), 15)
    H0 = info0["H"]
    eye6 = torch.zeros(6, 15, dtype=D)
    eye6[:, :6] = torch.eye(6, dtype=D)
    check("H_zero_lever_reduces_I6_0", bool(torch.allclose(H0, eye6, atol=1e-14)))

    # Q PSD and unit formulas
    qa = conv.q_accel
    qg = conv.q_gyro
    Q = process_noise(dt, conv, "conventional")
    eig = torch.linalg.eigvalsh(0.5 * (Q + Q.T))
    check("Q_psd", bool(eig.min() >= -1e-18), f"min eig={float(eig.min()):.3e}")
    check("Q_units_dt_terms",
          abs(float(Q[3, 3]) - qa * dt) < 1e-16
          and abs(float(Q[0, 3]) - qa * dt * dt / 2) < 1e-16
          and abs(float(Q[0, 0]) - qa * dt ** 3 / 3) < 1e-16
          and abs(float(Q[6, 6]) - qg * dt) < 1e-16
          and abs(float(Q[9, 9]) - conv.q_accel_bias * dt) < 1e-16
          and abs(float(Q[12, 12]) - conv.q_gyro_bias * dt) < 1e-16)
    Q9 = process_noise(dt, learned, "learned")
    check("Q_learned_is_pva_block", bool(torch.allclose(Q9, Q[:9, :9])))

    # inject/state_error roundtrip
    for mode, dim in (("conventional", 15), ("learned", 9)):
        dx = torch.tensor(rng.normal(0, 1, size=dim), dtype=D) * torch.tensor(
            [0.3, 0.3, 0.3, 0.06, 0.06, 0.06, 0.008, 0.008, 0.008, 0.002, 0.002, 0.002, 4e-5, 4e-5, 4e-5][:dim], dtype=D)
        st = inject_errors(est, dx, mode)
        back = state_error(st, est, ref, mode)
        # inject_errors uses the local first-order NED chart; roundtrip error is O(dp*dist/R)
        # (dp ~ 0.3 m at 120 m from the reference origin -> ~1e-5 m), negligible for filter use.
        err_vec = (back - dx).abs()
        check(f"inject_state_error_roundtrip_{mode}", bool(torch.allclose(back, dx, atol=5e-5)),
              f"max err {float(err_vec.max()):.2e} (dp err {float(err_vec[:3].max()):.2e} m)")

    # R matrix from config: PD, diagonal 6x6, equals pos/vel std squared
    Rm = conv.R_matrix()
    check("R_diag_and_pd",
          bool(torch.allclose(Rm, torch.diag(torch.tensor([0.25] * 3 + [0.0025] * 3, dtype=D))))
          and bool(torch.linalg.eigvalsh(Rm).min() > 0))


if __name__ == "__main__":
    probe_frames()
    probe_truth_replay()
    probe_jacobians()
    out = ROOT / "artifacts" / "critic" / "probe_nav_core_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
