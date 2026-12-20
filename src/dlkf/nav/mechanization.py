"""Shared strapdown mechanisation and error-state dynamics (torch).

One implementation is used by:
  * truth-replay/validation,
  * the conventional 15-state error-state filter,
  * the learned 9-state error-state filter.

State conventions (frozen):
  nav frame NED, body frame FRD, WGS-84 geodetic internal state,
  ``q_nb`` Hamilton scalar-first body->NED,
  attitude error ``R_true = Exp([dpsi]x) R_hat`` (dpsi in NED),
  error states ``x = true - estimate``.

IMU samples: ``imu_raw[..., :3]`` = specific force (m/s^2, FRD),
``imu_raw[..., 3:]`` = angular rate (rad/s, FRD).  ``error6`` is subtracted:
``f_used = f_raw - error6[:3]``, ``omega_used = omega_raw - error6[3:]``.
For the conventional filter ``error6 = [b_a_hat, b_g_hat]``; for the learned
filter ``error6`` is the externally supplied (held) IMU-error correction.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .config import FilterConfig
from .frames import (
    OMEGA_EARTH,
    WGS84_E2,
    earth_rate_ned,
    normal_gravity,
    normal_gravity_h_derivative,
    normal_gravity_lat_derivative,
    normal_gravity_ned,
    quat_conj,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    quat_to_dcm,
    radii_of_curvature,
    rotvec_from_quat,
    skew,
    transport_rate_ned,
)
from .state import NavState

_STATE_DIM = {"conventional": 15, "learned": 9}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.cross(a, b, dim=-1)


def _matvec(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ij,...j->...i", m, v)


def _matTvec(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ji,...j->...i", m, v)


def _eye3_like(x: torch.Tensor) -> torch.Tensor:
    i = torch.eye(3, dtype=x.dtype, device=x.device)
    return i.expand(*x.shape[:-1], 3, 3) if x.dim() > 1 else i


def correct_imu(
    imu_raw: torch.Tensor, error6: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Subtract a 6-vector IMU error/bias estimate from raw IMU measurements."""
    imu_raw = torch.as_tensor(imu_raw)
    error6 = torch.as_tensor(error6, dtype=imu_raw.dtype, device=imu_raw.device)
    if error6.shape[-1] != 6:
        raise ValueError(f"error6 must end in 6, got {tuple(error6.shape)}")
    return imu_raw[..., :3] - error6[..., :3], imu_raw[..., 3:] - error6[..., 3:]


def _kinematic_terms(
    lat: torch.Tensor,
    lon: torch.Tensor,
    h: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    f_b: torch.Tensor,
    omega_ib_b: torch.Tensor,
):
    """Time derivatives of the nominal navigation state and intermediate terms."""
    c_bn = quat_to_dcm(q)
    r_n, r_m = radii_of_curvature(lat)
    omega_ie = earth_rate_ned(lat)
    omega_en = transport_rate_ned(lat, h, v)
    omega_in = omega_ie + omega_en
    omega_nb_b = omega_ib_b - _matTvec(c_bn, omega_in)
    f_n = _matvec(c_bn, f_b)
    v_dot = f_n - _cross(2.0 * omega_ie + omega_en, v) + normal_gravity_ned(lat, h)
    lat_dot = v[..., 0] / (r_m + h)
    lon_dot = v[..., 1] / ((r_n + h) * torch.cos(lat))
    h_dot = -v[..., 2]
    return {
        "c_bn": c_bn,
        "r_n": r_n,
        "r_m": r_m,
        "omega_ie": omega_ie,
        "omega_en": omega_en,
        "omega_in": omega_in,
        "omega_nb_b": omega_nb_b,
        "f_n": f_n,
        "v_dot": v_dot,
        "lat_dot": lat_dot,
        "lon_dot": lon_dot,
        "h_dot": h_dot,
    }


def _bias_fields(state: NavState) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    return state.b_a, state.b_g


def propagate_state(
    state: NavState, imu_raw: torch.Tensor, dt: float, error6: torch.Tensor
) -> NavState:
    """Propagate the nominal navigation state over one IMU interval.

    Second-order (midpoint) integration of the coupled geodetic/NED mechanisation
    with Earth rotation, transport rate, Coriolis and normal gravity; the IMU
    sample is treated as constant over the interval (the simulator generates
    interval-average IMU values).  Bias fields are carried unchanged.
    """
    f_b, omega_ib_b = correct_imu(imu_raw, error6)
    t = _kinematic_terms(state.lat, state.lon, state.h, state.v, state.q, f_b, omega_ib_b)
    half = 0.5 * dt
    # midpoint state (Euler half-step for the state, exponential half-step for q)
    lat_m = state.lat + half * t["lat_dot"]
    lon_m = state.lon + half * t["lon_dot"]
    h_m = state.h + half * t["h_dot"]
    v_m = state.v + half * t["v_dot"]
    q_m = quat_normalize(
        quat_mul(state.q, quat_from_rotvec(t["omega_nb_b"] * half))
    )
    t_m = _kinematic_terms(lat_m, lon_m, h_m, v_m, q_m, f_b, omega_ib_b)
    # full step
    lat_new = state.lat + dt * t_m["lat_dot"]
    lon_new = state.lon + dt * t_m["lon_dot"]
    h_new = state.h + dt * t_m["h_dot"]
    v_new = state.v + dt * t_m["v_dot"]
    q_new = quat_normalize(
        quat_mul(state.q, quat_from_rotvec(t_m["omega_nb_b"] * dt))
    )
    return NavState(
        lat=lat_new,
        lon=lon_new,
        h=h_new,
        v=v_new,
        q=q_new,
        b_a=state.b_a,
        b_g=state.b_g,
    )


def _midpoint_state(
    state: NavState, imu_raw: torch.Tensor, dt: float, error6: torch.Tensor
) -> NavState:
    f_b, omega_ib_b = correct_imu(imu_raw, error6)
    t = _kinematic_terms(state.lat, state.lon, state.h, state.v, state.q, f_b, omega_ib_b)
    half = 0.5 * dt
    return NavState(
        lat=state.lat + half * t["lat_dot"],
        lon=state.lon + half * t["lon_dot"],
        h=state.h + half * t["h_dot"],
        v=state.v + half * t["v_dot"],
        q=quat_normalize(quat_mul(state.q, quat_from_rotvec(t["omega_nb_b"] * half))),
        b_a=state.b_a,
        b_g=state.b_g,
    )


# ---------------------------------------------------------------------------
# Continuous-time error dynamics F
# ---------------------------------------------------------------------------
def error_jacobian(
    state: NavState, imu_raw: torch.Tensor, error6: torch.Tensor, mode: str = "conventional"
) -> torch.Tensor:
    """Continuous-time error-state Jacobian F at *state* (x = true - estimate).

    Returns (..., 15, 15) for ``mode='conventional'`` or (..., 9, 9) for
    ``mode='learned'``.  Attitude errors are NED; bias errors are FRD.
    """
    if mode not in _STATE_DIM:
        raise ValueError(f"unknown mode {mode!r}")
    f_b, omega_ib_b = correct_imu(imu_raw, error6)
    t = _kinematic_terms(state.lat, state.lon, state.h, state.v, state.q, f_b, omega_ib_b)
    lat, h, v = state.lat, state.h, state.v
    c_bn = t["c_bn"]
    r_n, r_m, rho_n, rho_m = t["r_n"], t["r_m"], t["r_n"] + h, t["r_m"] + h
    omega_ie, omega_en, omega_in = t["omega_ie"], t["omega_en"], t["omega_in"]
    omega_2 = 2.0 * omega_ie + omega_en
    vn, ve, _vd = v.unbind(-1)
    s = _eye3_like(lat)
    dtype, device = lat.dtype, lat.device
    zero = torch.zeros((), dtype=dtype, device=device)

    # d(omega_en)/d(v)
    j_en_v = torch.zeros(lat.shape + (3, 3), dtype=dtype, device=device)
    j_en_v[..., 0, 1] = 1.0 / rho_n
    j_en_v[..., 1, 0] = -1.0 / rho_m
    j_en_v[..., 2, 1] = -torch.tan(lat) / rho_n

    # derivatives wrt geodetic latitude and height
    omega = torch.as_tensor(OMEGA_EARTH, dtype=dtype, device=device)
    slat, clat = torch.sin(lat), torch.cos(lat)
    d_ie_dphi = torch.stack(
        [-omega * slat, torch.full_like(slat, 0.0), -omega * clat], dim=-1
    )
    d_en_dphi = torch.zeros(lat.shape + (3,), dtype=dtype, device=device)
    d_en_dphi[..., 2] = -ve / (torch.cos(lat) ** 2 * rho_n)
    d_en_dh = torch.stack(
        [
            -ve / (rho_n * rho_n),
            vn / (rho_m * rho_m),
            ve * torch.tan(lat) / (rho_n * rho_n),
        ],
        dim=-1,
    )

    # d(omega_in)/dp (position error in NED chart) and /dv
    j_in_p = torch.zeros(lat.shape + (3, 3), dtype=dtype, device=device)
    j_in_p[..., :, 0] = (d_ie_dphi + d_en_dphi) / rho_m.unsqueeze(-1)
    j_in_p[..., :, 2] = -d_en_dh
    j_in_v = j_en_v
    j_2_p = j_in_p.clone()
    j_2_p[..., :, 0] = j_2_p[..., :, 0] + d_ie_dphi / rho_m.unsqueeze(-1)
    j_2_v = j_in_v

    # gravity gradient contribution (gravity vector is along +down; only its
    # magnitude varies): delta g = [0,0, gamma_lat dlat + gamma_h dh].
    g_p = torch.zeros(lat.shape + (3, 3), dtype=dtype, device=device)
    g_p[..., 2, 0] = normal_gravity_lat_derivative(lat, h) / rho_m
    g_p[..., 2, 2] = -normal_gravity_h_derivative(lat, h)

    n = 15
    F = torch.zeros(lat.shape + (n, n), dtype=dtype, device=device)
    I3 = torch.eye(3, dtype=dtype, device=device)
    F[..., 0:3, 3:6] = I3
    # velocity rows
    F[..., 3:6, 0:3] = skew(v) @ j_2_p + g_p
    F[..., 3:6, 3:6] = -skew(omega_2) + skew(v) @ j_2_v
    F[..., 3:6, 6:9] = -skew(t["f_n"])
    F[..., 3:6, 9:12] = -c_bn
    # attitude rows
    F[..., 6:9, 0:3] = -j_in_p
    F[..., 6:9, 3:6] = -j_in_v
    F[..., 6:9, 6:9] = -skew(omega_in)
    F[..., 6:9, 12:15] = -c_bn
    # bias rows are zero
    dim = _STATE_DIM[mode]
    return F[..., :dim, :dim]


def error_transition(
    state: NavState, imu_raw: torch.Tensor, dt: float, error6: torch.Tensor, mode: str = "conventional"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(F_mid, Phi)`` for one interval.

    ``F_mid`` is evaluated at the midpoint state of the nominal propagation.
    ``Phi = I + F dt + 0.5 F^2 dt^2`` (second-order approximation of exp(F dt));
    F dt is small (O(1e-2) or less) at 50-100 Hz.
    """
    mid = _midpoint_state(state, imu_raw, dt, error6)
    F = error_jacobian(mid, imu_raw, error6, mode)
    dim = F.shape[-1]
    eye = torch.eye(dim, dtype=F.dtype, device=F.device)
    Phi = eye + F * dt + 0.5 * (F @ F) * (dt * dt)
    return F, Phi


def process_noise(
    dt: float, cfg: FilterConfig, mode: str = "conventional", dtype=torch.float64, device=None
) -> torch.Tensor:
    """Discrete process-noise covariance for one propagation step (see FilterConfig)."""
    n = _STATE_DIM[mode]
    Q = torch.zeros((15, 15), dtype=dtype, device=device)
    I3 = torch.eye(3, dtype=dtype, device=device)
    qa, qg = cfg.q_accel, cfg.q_gyro
    Q[0:3, 0:3] = I3 * (qa * dt**3 / 3.0)
    Q[0:3, 3:6] = I3 * (qa * dt**2 / 2.0)
    Q[3:6, 0:3] = I3 * (qa * dt**2 / 2.0)
    Q[3:6, 3:6] = I3 * (qa * dt)
    Q[6:9, 6:9] = I3 * (qg * dt)
    Q[9:12, 9:12] = I3 * (cfg.q_accel_bias * dt)
    Q[12:15, 12:15] = I3 * (cfg.q_gyro_bias * dt)
    return Q[:n, :n]


def propagate_covariance(P: torch.Tensor, Phi: torch.Tensor, Qd: torch.Tensor) -> torch.Tensor:
    """``P <- Phi P Phi^T + Qd`` (symmetrised)."""
    Pn = Phi @ P @ Phi.transpose(-1, -2) + Qd
    return 0.5 * (Pn + Pn.transpose(-1, -2))


# ---------------------------------------------------------------------------
# Error injection and error extraction
# ---------------------------------------------------------------------------
def inject_errors(state: NavState, dx: torch.Tensor, mode: str = "conventional") -> NavState:
    """Add an error estimate to the nominal state (feedback / true-state construction).

    ``p += dp`` (NED chart): dlat = dp_N/(R_M+h), dlon = dp_E/((R_N+h)cos(lat)),
    dh = -dp_D.  ``v += dv``; ``R <- Exp([dpsi]x) R``; ``b += db``.
    """
    dim = _STATE_DIM[mode]
    if dx.shape[-1] != dim:
        raise ValueError(f"dx must end in {dim} for mode {mode!r}, got {tuple(dx.shape)}")
    r_n, r_m = radii_of_curvature(state.lat)
    dp = dx[..., 0:3]
    dv = dx[..., 3:6]
    dpsi = dx[..., 6:9]
    lat_new = state.lat + dp[..., 0] / (r_m + state.h)
    lon_new = state.lon + dp[..., 1] / ((r_n + state.h) * torch.cos(state.lat))
    h_new = state.h - dp[..., 2]
    v_new = state.v + dv
    q_new = quat_normalize(quat_mul(quat_from_rotvec(dpsi), state.q))
    b_a, b_g = state.b_a, state.b_g
    if dim == 15:
        if b_a is None or b_g is None:
            raise ValueError("conventional error injection requires b_a and b_g")
        b_a = b_a + dx[..., 9:12]
        b_g = b_g + dx[..., 12:15]
    return NavState(lat=lat_new, lon=lon_new, h=h_new, v=v_new, q=q_new, b_a=b_a, b_g=b_g)


def state_error(
    true: NavState, est: NavState, ref, mode: str = "conventional"
) -> torch.Tensor:
    """Error state ``x = true - estimate`` in the frozen parameterisation."""
    dp = true.position_ned(ref) - est.position_ned(ref)
    dv = true.v - est.v
    dpsi = rotvec_from_quat(quat_mul(true.q, quat_conj(est.q)))
    parts = [dp, dv, dpsi]
    if mode == "conventional":
        if true.b_a is None or est.b_a is None or true.b_g is None or est.b_g is None:
            raise ValueError("conventional state_error requires biases")
        parts += [true.b_a - est.b_a, true.b_g - est.b_g]
    return torch.cat(parts, dim=-1)


__all__ = [
    "correct_imu",
    "propagate_state",
    "error_jacobian",
    "error_transition",
    "process_noise",
    "propagate_covariance",
    "inject_errors",
    "state_error",
]
