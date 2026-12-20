"""Reference frames, WGS-84 geodesy, Earth/gravity models and SO(3) utilities.

Conventions (frozen in docs/contracts.md, detailed in docs/nav_conventions.md):

* Navigation frame: local NED (North, East, Down).
* Body / IMU frame: FRD (Forward, Right, Down).
* Quaternion: Hamilton, scalar-first, ``q = [w, x, y, z]``; ``q_nb`` maps
  body-frame vectors into the NED frame, ``v_n = R(q_nb) v_b``.
* Attitude error: ``R_true = Exp([dpsi]_x) R_hat`` with ``dpsi`` resolved in
  NED.  Error states are ``x = true - estimate``.
* Euler angles: ZYX, ``(roll, pitch, yaw) = (phi, theta, psi)`` with
  ``R_nb = Rz(psi) Ry(theta) Rx(phi)``.  Yaw is clockwise from north, pitch is
  positive nose-up, roll is positive right-wing-down.
* Geodetic coordinates are (latitude [rad], longitude [rad], ellipsoidal
  height [m]) on WGS-84.  All functions are torch functions (CPU float64 by
  default), autograd-safe and support leading batch dimensions.

Only functions here are allowed to define the frame/Earth model.  Truth
generation, mechanisation, the filter core and the simulator all call them.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

# ---------------------------------------------------------------------------
# WGS-84 constants
# ---------------------------------------------------------------------------
WGS84_A = 6378137.0  # semi-major axis [m]
WGS84_F = 1.0 / 298.257223563  # flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)  # semi-minor axis [m]
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # first eccentricity squared
OMEGA_EARTH = 7.2921150e-5  # Earth rotation rate [rad/s] (contract value)
# WGS-84 normal gravity (Somigliana) constants
GAMMA_E = 9.7803253359  # equatorial normal gravity [m/s^2]
GRAV_K = 0.00193185265241
# Free-air height correction coefficients used by the normal-gravity model
GRAV_H1 = 3.0877e-6
GRAV_H2 = 4.4e-9
GRAV_H3 = 7.2e-13

_TINY = 1e-30


def _as_tensor(x, like: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Convert a scalar/list/array to a tensor, following dtype/device of *like*."""
    if isinstance(x, torch.Tensor):
        return x
    if like is None:
        return torch.as_tensor(x, dtype=torch.float64)
    return torch.as_tensor(x, dtype=like.dtype, device=like.device)


def _first_tensor(*args) -> Optional[torch.Tensor]:
    for a in args:
        if isinstance(a, torch.Tensor):
            return a
    return None


# ---------------------------------------------------------------------------
# Skew / SO(3)
# ---------------------------------------------------------------------------
def skew(v: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric matrix ``[v]_x`` (..., 3) -> (..., 3, 3)."""
    v = torch.as_tensor(v)
    zero = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([zero, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zero, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


# ---------------------------------------------------------------------------
# Quaternions (Hamilton, scalar first)
# ---------------------------------------------------------------------------
def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    """Normalise a quaternion."""
    q = torch.as_tensor(q)
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(_TINY)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product ``a * b`` (both scalar-first)."""
    a = torch.as_tensor(a)
    b = torch.as_tensor(b)
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Conjugate (inverse for unit quaternions)."""
    q = torch.as_tensor(q)
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)


def quat_from_rotvec(phi: torch.Tensor) -> torch.Tensor:
    """Quaternion for a rotation vector ``phi`` (axis * angle, radians)."""
    phi = torch.as_tensor(phi)
    theta = torch.linalg.vector_norm(phi, dim=-1)
    theta2 = theta * theta
    small = theta < 1e-6
    safe = torch.where(small, torch.ones_like(theta), theta)
    half = 0.5 * theta
    s_over_theta = torch.where(
        small,
        0.5 - theta2 / 48.0 + theta2 * theta2 / 3840.0,
        torch.sin(half) / safe,
    )
    w = torch.where(small, 1.0 - theta2 / 8.0 + theta2 * theta2 / 384.0, torch.cos(half))
    v = phi * s_over_theta.unsqueeze(-1)
    return torch.cat([w.unsqueeze(-1), v], dim=-1)


def rotvec_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Rotation vector (angle in [0, pi]) of a unit quaternion."""
    q = quat_normalize(torch.as_tensor(q))
    # canonicalise sign so that w >= 0
    sign = torch.where(q[..., :1] < 0, -torch.ones_like(q[..., :1]), torch.ones_like(q[..., :1]))
    q = q * sign
    w = q[..., 0]
    v = q[..., 1:]
    vn = torch.linalg.vector_norm(v, dim=-1)
    small = vn < 1e-8
    angle = 2.0 * torch.atan2(vn, w)
    factor = torch.where(
        small,
        2.0 / w.clamp_min(1e-8),
        angle / vn.clamp_min(_TINY),
    )
    return v * factor.unsqueeze(-1)


def quat_to_dcm(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrix (body->NED for ``q_nb``) from a Hamilton quaternion."""
    q = quat_normalize(torch.as_tensor(q))
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def dcm_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Hamilton scalar-first quaternion from a rotation matrix (Shepperd)."""
    R = torch.as_tensor(R)
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    eps = 1e-12
    s0 = (1.0 + m00 + m11 + m22).clamp_min(eps)
    s1 = (1.0 + m00 - m11 - m22).clamp_min(eps)
    s2 = (1.0 - m00 + m11 - m22).clamp_min(eps)
    s3 = (1.0 - m00 - m11 + m22).clamp_min(eps)
    r0, r1, r2, r3 = torch.sqrt(s0), torch.sqrt(s1), torch.sqrt(s2), torch.sqrt(s3)
    q0 = torch.stack(
        [0.5 * r0, (m21 - m12) / (2.0 * r0), (m02 - m20) / (2.0 * r0), (m10 - m01) / (2.0 * r0)],
        dim=-1,
    )
    q1 = torch.stack(
        [(m21 - m12) / (2.0 * r1), 0.5 * r1, (m01 + m10) / (2.0 * r1), (m02 + m20) / (2.0 * r1)],
        dim=-1,
    )
    q2 = torch.stack(
        [(m02 - m20) / (2.0 * r2), (m01 + m10) / (2.0 * r2), 0.5 * r2, (m12 + m21) / (2.0 * r2)],
        dim=-1,
    )
    q3 = torch.stack(
        [(m10 - m01) / (2.0 * r3), (m02 + m20) / (2.0 * r3), (m12 + m21) / (2.0 * r3), 0.5 * r3],
        dim=-1,
    )
    s = torch.stack([s0, s1, s2, s3], dim=-1)
    idx = s.argmax(dim=-1)
    q = torch.where((idx == 0).unsqueeze(-1), q0, q1)
    q = torch.where((idx == 2).unsqueeze(-1), q2, q)
    q = torch.where((idx == 3).unsqueeze(-1), q3, q)
    q = quat_normalize(q)
    # canonical sign: w >= 0
    q = torch.where(q[..., :1] < 0, -q, q)
    return q


# ---------------------------------------------------------------------------
# Euler angles (ZYX: yaw, pitch, roll)
# ---------------------------------------------------------------------------
def euler_zyx_to_dcm(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """DCM ``R_nb = Rz(yaw) Ry(pitch) Rx(roll)`` from ZYX Euler angles."""
    t = _first_tensor(roll, pitch, yaw)
    roll = _as_tensor(roll, t)
    pitch = _as_tensor(pitch, t)
    yaw = _as_tensor(yaw, t)
    sr, cr = torch.sin(roll), torch.cos(roll)
    sp, cp = torch.sin(pitch), torch.cos(pitch)
    sy, cy = torch.sin(yaw), torch.cos(yaw)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def dcm_to_euler_zyx(R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ZYX Euler angles ``(roll, pitch, yaw)`` from a DCM.

    The convention is ``R = Rz(yaw) Ry(pitch) Rx(roll)``.  Pitch is returned in
    [-pi/2, pi/2].  Gimbal lock (|pitch| = pi/2) is outside the vehicle
    envelope; at that singular point roll/yaw are not separately observable.
    """
    R = torch.as_tensor(R)
    r20 = R[..., 2, 0]
    r21 = R[..., 2, 1]
    r22 = R[..., 2, 2]
    r00 = R[..., 0, 0]
    r10 = R[..., 1, 0]
    pitch = torch.asin((-r20).clamp(-1.0, 1.0))
    roll = torch.atan2(r21, r22)
    yaw = torch.atan2(r10, r00)
    return roll, pitch, yaw


def euler_rates_to_omega_nb_body(
    euler: torch.Tensor, euler_dot: torch.Tensor
) -> torch.Tensor:
    """Body rate relative to NED from ZYX Euler angles and their rates.

    ``euler = (roll, pitch, yaw)``, ``euler_dot = (roll_dot, pitch_dot, yaw_dot)``.
    Returns ``omega_nb^b = [p, q, r]`` (FRD) with
    ``p = roll_dot - yaw_dot sin(pitch)``,
    ``q = pitch_dot cos(roll) + yaw_dot sin(roll) cos(pitch)``,
    ``r = -pitch_dot sin(roll) + yaw_dot cos(roll) cos(pitch)``.
    """
    euler = torch.as_tensor(euler)
    euler_dot = torch.as_tensor(euler_dot)
    roll, pitch, _ = euler.unbind(-1)
    roll_dot, pitch_dot, yaw_dot = euler_dot.unbind(-1)
    sr, cr = torch.sin(roll), torch.cos(roll)
    sp, cp = torch.sin(pitch), torch.cos(pitch)
    p = roll_dot - yaw_dot * sp
    q = pitch_dot * cr + yaw_dot * sr * cp
    r = -pitch_dot * sr + yaw_dot * cr * cp
    return torch.stack([p, q, r], dim=-1)


# ---------------------------------------------------------------------------
# SO(3) exp/log
# ---------------------------------------------------------------------------
def so3_exp(phi: torch.Tensor) -> torch.Tensor:
    """Exponential map so(3) -> SO(3)."""
    return quat_to_dcm(quat_from_rotvec(phi))


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithm map SO(3) -> so(3) (rotation vector, angle in [0, pi])."""
    return rotvec_from_quat(dcm_to_quat(R))


# ---------------------------------------------------------------------------
# WGS-84 geodesy and geodetic <-> ECEF <-> NED
# ---------------------------------------------------------------------------
def geodetic_to_ecef(
    lat: torch.Tensor, lon: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    """Geodetic (lat [rad], lon [rad], h [m]) -> ECEF (m)."""
    t = _first_tensor(lat, lon, h)
    lat = _as_tensor(lat, t)
    lon = _as_tensor(lon, t)
    h = _as_tensor(h, t)
    t = _first_tensor(lat, lon, h)
    a = _as_tensor(WGS84_A, t)
    e2 = _as_tensor(WGS84_E2, t)
    slat, clat = torch.sin(lat), torch.cos(lat)
    slon, clon = torch.sin(lon), torch.cos(lon)
    n = a / torch.sqrt(1.0 - e2 * slat * slat)
    x = (n + h) * clat * clon
    y = (n + h) * clat * slon
    z = (n * (1.0 - e2) + h) * slat
    return torch.stack([x, y, z], dim=-1)


def ecef_to_geodetic(xyz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ECEF (m) -> geodetic (lat [rad], lon [rad], h [m]) using Bowring's method."""
    xyz = torch.as_tensor(xyz)
    x, y, z = xyz.unbind(-1)
    a = _as_tensor(WGS84_A, xyz)
    b = _as_tensor(WGS84_B, xyz)
    e2 = _as_tensor(WGS84_E2, xyz)
    ep2 = e2 / (1.0 - e2)
    p = torch.sqrt(x * x + y * y)
    lon = torch.atan2(y, x)
    theta = torch.atan2(z * a, p * b)
    st, ct = torch.sin(theta), torch.cos(theta)
    lat = torch.atan2(z + ep2 * b * st * st * st, p - e2 * a * ct * ct * ct)
    slat = torch.sin(lat)
    n = a / torch.sqrt(1.0 - e2 * slat * slat)
    h = p * torch.cos(lat) + z * slat - a * a / n
    return lat, lon, h


def dcm_ecef_to_ned(lat: torch.Tensor, lon: torch.Tensor) -> torch.Tensor:
    """DCM ``C_e^n`` mapping ECEF vectors into local NED at (lat, lon)."""
    t = _first_tensor(lat, lon)
    lat = _as_tensor(lat, t)
    lon = _as_tensor(lon, t)
    t = _first_tensor(lat, lon)
    slat, clat = torch.sin(lat), torch.cos(lat)
    slon, clon = torch.sin(lon), torch.cos(lon)
    zero = torch.zeros_like(slat)
    north = torch.stack([-slat * clon, -slat * slon, clat], dim=-1)
    east = torch.stack([-slon, clon, zero], dim=-1)
    down = torch.stack([-clat * clon, -clat * slon, -slat], dim=-1)
    return torch.stack([north, east, down], dim=-2)


def geodetic_to_ned(
    lat: torch.Tensor,
    lon: torch.Tensor,
    h: torch.Tensor,
    lat0: torch.Tensor,
    lon0: torch.Tensor,
    h0: torch.Tensor,
) -> torch.Tensor:
    """NED coordinates of a geodetic point relative to geodetic origin (seconds of arc free).

    Returns ``C_e^n(lat0, lon0) (r_e(lat, lon, h) - r_e(lat0, lon0, h0))``.
    """
    t = _first_tensor(lat, lon, h, lat0, lon0, h0)
    r = geodetic_to_ecef(lat, lon, h)
    r0 = geodetic_to_ecef(lat0, lon0, h0)
    c = dcm_ecef_to_ned(lat0, lon0)
    return torch.einsum("...ij,...j->...i", c, r - r0)


def ned_to_geodetic(
    p_ned: torch.Tensor,
    lat0: torch.Tensor,
    lon0: torch.Tensor,
    h0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse of :func:`geodetic_to_ned`."""
    p_ned = torch.as_tensor(p_ned)
    t = _first_tensor(p_ned, lat0, lon0, h0)
    lat0 = _as_tensor(lat0, t)
    lon0 = _as_tensor(lon0, t)
    h0 = _as_tensor(h0, t)
    r0 = geodetic_to_ecef(lat0, lon0, h0)
    c_n_e = dcm_ecef_to_ned(lat0, lon0).transpose(-1, -2)
    r = r0 + torch.einsum("...ij,...j->...i", c_n_e, p_ned)
    return ecef_to_geodetic(r)


# ---------------------------------------------------------------------------
# Earth rotation, transport rate, radii, normal gravity
# ---------------------------------------------------------------------------
def radii_of_curvature(lat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """WGS-84 prime-vertical (R_N) and meridional (R_M) radii of curvature [m]."""
    lat = torch.as_tensor(lat)
    a = _as_tensor(WGS84_A, lat)
    e2 = _as_tensor(WGS84_E2, lat)
    s2 = torch.sin(lat) ** 2
    w = 1.0 - e2 * s2
    r_n = a / torch.sqrt(w)
    r_m = a * (1.0 - e2) / (w * torch.sqrt(w))
    return r_n, r_m


def earth_rate_ned(lat: torch.Tensor) -> torch.Tensor:
    """Earth rotation rate resolved in local NED: ``Omega [cos(lat), 0, -sin(lat)]``."""
    lat = torch.as_tensor(lat)
    omega = _as_tensor(OMEGA_EARTH, lat)
    zero = torch.zeros_like(lat)
    return torch.stack([omega * torch.cos(lat), zero, -omega * torch.sin(lat)], dim=-1)


def transport_rate_ned(
    lat: torch.Tensor, h: torch.Tensor, v_ned: torch.Tensor
) -> torch.Tensor:
    """Transport rate of NED relative to ECEF, resolved in NED.

    ``omega_en^n = [v_E/(R_N+h), -v_N/(R_M+h), -v_E tan(lat)/(R_N+h)]``.
    """
    t = _first_tensor(lat, h, v_ned)
    lat = _as_tensor(lat, t)
    h = _as_tensor(h, t)
    v_ned = torch.as_tensor(v_ned)
    r_n, r_m = radii_of_curvature(lat)
    vn, ve, _vd = v_ned.unbind(-1)
    zero = torch.zeros_like(vn)
    return torch.stack(
        [
            ve / (r_n + h),
            -vn / (r_m + h),
            -ve * torch.tan(lat) / (r_n + h),
        ],
        dim=-1,
    )


def normal_gravity(lat: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """WGS-84 normal gravity magnitude [m/s^2] at geodetic latitude/height.

    Somigliana's formula on the ellipsoid plus the standard free-air height
    correction.  This is the magnitude of plumb-bob gravity (gravitation plus
    Earth-rotation centrifugal acceleration) and acts along the local down axis.
    """
    t = _first_tensor(lat, h)
    lat = _as_tensor(lat, t)
    h = _as_tensor(h, t)
    t = _first_tensor(lat, h)
    s2 = torch.sin(lat) ** 2
    gamma0 = (
        _as_tensor(GAMMA_E, t)
        * (1.0 + _as_tensor(GRAV_K, t) * s2)
        / torch.sqrt(1.0 - _as_tensor(WGS84_E2, t) * s2)
    )
    return (
        gamma0
        - (_as_tensor(GRAV_H1, t) - _as_tensor(GRAV_H2, t) * s2) * h
        + _as_tensor(GRAV_H3, t) * h * h
    )


def normal_gravity_ned(lat: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Normal gravity vector in NED ``[0, 0, gamma(lat,h)]`` (down positive)."""
    gamma = normal_gravity(lat, h)
    zero = torch.zeros_like(gamma)
    return torch.stack([zero, zero, gamma], dim=-1)


def normal_gravity_lat_derivative(lat: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """d(normal_gravity)/d(lat) [m/s^2 per rad]."""
    t = _first_tensor(lat, h)
    lat = _as_tensor(lat, t)
    h = _as_tensor(h, t)
    t = _first_tensor(lat, h)
    s = torch.sin(lat)
    c = torch.cos(lat)
    e2 = _as_tensor(WGS84_E2, t)
    k = _as_tensor(GRAV_K, t)
    denom = 1.0 - e2 * s * s
    dgamma0 = (
        _as_tensor(GAMMA_E, t)
        * s
        * c
        / torch.sqrt(denom)
        * (2.0 * k + e2 * (1.0 + k * s * s) / denom)
    )
    return dgamma0 + 2.0 * _as_tensor(GRAV_H2, t) * s * c * h


def normal_gravity_h_derivative(lat: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """d(normal_gravity)/d(h) [1/s^2] (negative; gravity weakens with height)."""
    t = _first_tensor(lat, h)
    lat = _as_tensor(lat, t)
    h = _as_tensor(h, t)
    t = _first_tensor(lat, h)
    s2 = torch.sin(lat) ** 2
    return (
        -(_as_tensor(GRAV_H1, t) - _as_tensor(GRAV_H2, t) * s2)
        + 2.0 * _as_tensor(GRAV_H3, t) * h
    )


# ---------------------------------------------------------------------------
# Lever arm
# ---------------------------------------------------------------------------
def lever_arm_pv(
    p_ned: torch.Tensor,
    v_ned: torch.Tensor,
    dcm_bn: torch.Tensor,
    omega_eb_b: torch.Tensor,
    lever_arm_body: torch.Tensor,
    inverse: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply (or remove) a rigid lever arm for Earth-referenced NED velocity.

    The antenna (measurement point) is displaced from the IMU by ``l_b`` in the
    body FRD frame.  With ``C = dcm_bn`` (body->NED) and the body angular rate
    relative to the Earth, ``omega_eb_b = omega_ib_b - C_n^b omega_ie^n``
    (rad/s, FRD)::

        p_ant = p_imu + C l_b
        v_ant = v_imu + C (omega_eb_b x l_b)

    For Earth-referenced velocity this is the exact rigid-body relation (no
    transport-rate cross-term appears).  ``inverse=True`` subtracts the same
    terms (antenna -> IMU).  Note that ``omega_eb_b`` is *not* the inertial
    rate ``omega_ib_b``; using the inertial rate would give a stationary body
    a spurious antenna velocity from Earth rotation.
    """
    p_ned = torch.as_tensor(p_ned)
    v_ned = torch.as_tensor(v_ned)
    dcm_bn = torch.as_tensor(dcm_bn)
    omega_eb_b = torch.as_tensor(omega_eb_b)
    lever_arm_body = torch.as_tensor(lever_arm_body)
    l_ned = torch.einsum("...ij,...j->...i", dcm_bn, lever_arm_body.expand_as(p_ned))
    w_l = torch.linalg.cross(omega_eb_b, lever_arm_body.expand_as(omega_eb_b), dim=-1)
    w_l_ned = torch.einsum("...ij,...j->...i", dcm_bn, w_l)
    sign = -1.0 if inverse else 1.0
    return p_ned + sign * l_ned, v_ned + sign * w_l_ned


__all__ = [
    "WGS84_A",
    "WGS84_F",
    "WGS84_B",
    "WGS84_E2",
    "OMEGA_EARTH",
    "GAMMA_E",
    "GRAV_K",
    "skew",
    "quat_normalize",
    "quat_mul",
    "quat_conj",
    "quat_from_rotvec",
    "rotvec_from_quat",
    "quat_to_dcm",
    "dcm_to_quat",
    "euler_zyx_to_dcm",
    "dcm_to_euler_zyx",
    "euler_rates_to_omega_nb_body",
    "so3_exp",
    "so3_log",
    "geodetic_to_ecef",
    "ecef_to_geodetic",
    "dcm_ecef_to_ned",
    "geodetic_to_ned",
    "ned_to_geodetic",
    "radii_of_curvature",
    "earth_rate_ned",
    "transport_rate_ned",
    "normal_gravity",
    "normal_gravity_ned",
    "normal_gravity_lat_derivative",
    "normal_gravity_h_derivative",
    "lever_arm_pv",
]
