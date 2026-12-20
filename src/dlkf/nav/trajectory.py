"""Analytic 3-D vehicle truth trajectories (NED speed/heading/vertical-rate model).

The truth trajectory is defined by smooth (PCHIP) speed, yaw-rate and
vertical-rate profiles.  They are integrated to a local NED path, fitted with
C2 cubic splines, and converted through the shared WGS-84 / Earth model to
geodetic position, NED velocity, attitude, specific force and body angular
rates.  GNSS antenna PV and ideal IMU samples are derived from the analytic
truth, so replaying the noise-free ideal IMU through the shared mechanisation
reproduces the truth (up to integration tolerance) including Earth rotation,
transport rate and gravity.

IMU sample timing convention (used by the simulator and the run drivers):

* state epochs are ``t_imu = t0 + k*dt`` for k = 0..T-1;
* raw IMU sample k (k >= 1) is the sensor output over the interval
  ``(t_{k-1}, t_k]`` and propagates the state from t_{k-1} to t_k;
* sample k = 0 is the instantaneous value at t0 and is only used for the
  initial CNN-window row; it is never propagated.

This convention keeps the feature windows strictly causal.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.integrate import cumulative_simpson
import torch

from .config import TrajectoryConfig
from .frames import (
    dcm_ecef_to_ned,
    dcm_to_quat,
    earth_rate_ned,
    euler_rates_to_omega_nb_body,
    euler_zyx_to_dcm,
    ecef_to_geodetic,
    geodetic_to_ecef,
    geodetic_to_ned,
    normal_gravity_ned,
    quat_to_dcm,
    transport_rate_ned,
)
from .state import ReferenceFrame

_G0 = 9.80665


@dataclass
class _GaussRule:
    nodes: np.ndarray
    weights: np.ndarray


def _gauss_legendre(n: int = 4) -> _GaussRule:
    x, w = np.polynomial.legendre.leggauss(n)
    return _GaussRule(nodes=x, weights=w)


_GL4 = _gauss_legendre(4)


def _t(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def _torch_cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.cross(a, b, dim=-1)


def _matvec(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.einsum("...ij,...j->...i", m, v)


def _jitter_knot_times(
    rng: np.random.Generator, base_t: np.ndarray, jitter: float, total: float, min_gap: float = 0.5
) -> np.ndarray:
    """Jitter interior knot times while preserving ordering and the endpoints."""
    out = np.asarray(base_t, dtype=float).copy()
    n = out.size
    if jitter <= 0 or n <= 2:
        return out
    for j in range(1, n - 1):
        out[j] += rng.uniform(-jitter, jitter)
    out[0] = 0.0
    out[-1] = total
    for j in range(1, n):
        out[j] = max(out[j], out[j - 1] + min_gap)
    # pull interior knots back from the fixed endpoint if they were pushed too far
    for j in range(n - 2, 0, -1):
        out[j] = min(out[j], out[j + 1] - min_gap)
    out[-1] = total
    return out


# Base 300 s mixed-motion template: (t, speed m/s, yaw-rate rad/s, vertical rate m/s)
_BASE_MIXED = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0],
        [14.0, 14.0, 0.0, 0.0],
        [26.0, 14.0, 0.0, 0.0],
        [31.0, 12.0, 0.17, 0.0],
        [39.0, 12.0, 0.0, 0.0],
        [44.0, 13.0, -0.16, 0.0],
        [52.0, 13.0, 0.0, 0.0],
        [57.0, 4.0, 0.0, 0.0],
        [61.0, 0.0, 0.0, 0.0],
        [67.0, 0.0, 0.0, 0.0],
        [76.0, 17.0, 0.0, 0.0],
        [91.0, 18.0, 0.0, 0.0],
        [101.0, 18.0, 0.10, 0.0],
        [111.0, 18.0, 0.0, 1.5],
        [120.0, 18.0, 0.0, 0.0],
        [135.0, 18.0, 0.0, 0.0],
        [143.0, 20.0, 0.08, 0.0],
        [152.0, 20.0, 0.0, 0.0],
        [162.0, 10.0, 0.0, 0.0],
        [172.0, 10.0, 0.0, 0.0],
        [177.0, 10.0, 0.22, 0.0],  # figure-eight: right circle ...
        [202.0, 10.0, 0.22, 0.0],
        [206.0, 10.0, -0.22, 0.0],  # ... then left circle
        [230.0, 10.0, -0.22, 0.0],
        [234.0, 10.0, 0.0, 0.0],
        [242.0, 15.0, 0.0, 0.0],
        [252.0, 15.0, 0.0, 0.0],
        [260.0, 15.0, 0.13, 0.0],
        [267.0, 15.0, 0.0, -1.2],
        [273.0, 14.0, 0.0, 0.0],
        [279.0, 5.0, 0.0, 0.0],
        [283.0, 0.0, 0.0, 0.0],
        [288.0, 0.0, 0.0, 0.0],
        [293.0, 8.0, 0.0, 0.0],
        [300.0, 8.0, 0.0, 0.0],
    ],
    dtype=float,
)

# indices into _BASE_MIXED for turn-rate sign randomisation
_S_TURN_SIGNS = (4, 6)
_SINGLE_TURN_SIGNS = (13, 17, 28)
_FIG8_IDX = (21, 22, 23, 24)
_VERTICAL_IDX = (14, 29)
_MAX_SPEED = 22.5  # 81 km/h


class AnalyticTrajectory:
    """Smooth truth trajectory for a 300 s mixed scenario (or a static scenario)."""

    def __init__(
        self,
        cfg: TrajectoryConfig,
        geometry_seed: Optional[int] = None,
        base_duration_s: float = 300.0,
    ) -> None:
        self.cfg = cfg
        self.scenario = cfg.scenario
        if self.scenario not in ("mixed", "static"):
            raise ValueError(f"unknown trajectory scenario {self.scenario!r}")
        self.geometry_seed = int(cfg.geometry_seed if geometry_seed is None else geometry_seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([int(self.geometry_seed), 1]))
        self.base_duration = float(base_duration_s)
        self.base_ref = ReferenceFrame.from_geodetic(
            cfg.origin_lat_deg, cfg.origin_lon_deg, cfg.origin_h_m
        )
        self.initial_yaw = float(cfg.initial_yaw_rad)
        if self.scenario == "mixed":
            if self.base_duration > 300.0 + 1e-9:
                raise ValueError(
                    "the mixed trajectory template is 300 s; request start_time_s + duration_s <= 300 s"
                )
            self._build_mixed()
        else:
            self._build_static()

    # ------------------------------------------------------------------ build
    def _build_static(self) -> None:
        T = self.base_duration
        tt = np.array([0.0, T])
        zero = np.zeros(2)
        self.sp_pos = [CubicSpline(tt, zero, bc_type="natural") for _ in range(3)]
        self.sp_euler = [
            CubicSpline(tt, np.array([0.0, 0.0]), bc_type="natural"),  # roll
            CubicSpline(tt, np.array([0.0, 0.0]), bc_type="natural"),  # pitch
            CubicSpline(tt, np.array([self.initial_yaw, self.initial_yaw]), bc_type="natural"),
        ]
        self.knots = {"t": tt, "speed": zero, "yaw_rate": zero, "vertical_rate": zero}

    def _build_mixed(self) -> None:
        base = _BASE_MIXED.copy()
        rng = self.rng
        n = base.shape[0]
        # randomise knot times (endpoints fixed at 0 and 300 s)
        t_new = _jitter_knot_times(rng, base[:, 0], self.cfg.time_jitter_s, 300.0)
        # randomise turn signs / scales and figure-eight orientation
        r = base[:, 2].copy()
        for idx in _S_TURN_SIGNS:
            r[idx] = r[idx] * rng.uniform(0.85, 1.15) * rng.choice([-1.0, 1.0])
        for idx in _SINGLE_TURN_SIGNS:
            r[idx] = r[idx] * rng.uniform(0.85, 1.15) * rng.choice([-1.0, 1.0])
        fig_scale = rng.uniform(0.9, 1.1) * rng.choice([-1.0, 1.0])
        for idx in _FIG8_IDX:
            r[idx] = r[idx] * fig_scale
        w = base[:, 3].copy()
        for idx in _VERTICAL_IDX:
            w[idx] = w[idx] * rng.uniform(0.85, 1.15) * rng.choice([-1.0, 1.0])
        # randomise speeds (zero stays zero)
        scale = rng.uniform(*self.cfg.speed_scale_range)
        v = base[:, 1] * scale
        v = np.clip(v, 0.0, _MAX_SPEED)
        # small per-knot speed jitter for diversity (not on zero knots)
        nz = v > 0.1
        v[nz] *= rng.uniform(0.95, 1.05, size=int(nz.sum()))
        v = np.clip(v, 0.0, _MAX_SPEED)

        knots_t = t_new
        knots_v = v
        knots_r = r
        knots_w = w
        self.knots = {"t": knots_t, "speed": knots_v, "yaw_rate": knots_r, "vertical_rate": knots_w}

        dt = 0.002
        td = np.arange(0.0, 300.0 + 0.5 * dt, dt)
        speed = PchipInterpolator(knots_t, knots_v)(td)
        yaw_rate = PchipInterpolator(knots_t, knots_r)(td)
        vertical_rate = PchipInterpolator(knots_t, knots_w)(td)
        speed_dot = PchipInterpolator(knots_t, knots_v).derivative()(td)
        yaw = self.initial_yaw + cumulative_simpson(yaw_rate, dx=dt, initial=0.0)
        qn = cumulative_simpson(speed * np.cos(yaw), dx=dt, initial=0.0)
        qe = cumulative_simpson(speed * np.sin(yaw), dx=dt, initial=0.0)
        qd = -cumulative_simpson(vertical_rate, dx=dt, initial=0.0)
        # attitude: small roll from lateral acceleration, pitch from accel/slope
        a_lat = speed * yaw_rate
        roll = np.clip(-0.35 * a_lat / _G0, -0.18, 0.18)
        pitch = np.clip(
            0.25 * speed_dot / _G0 + 0.8 * np.arctan2(vertical_rate, np.maximum(speed, 1.0)),
            -0.18,
            0.18,
        )
        # control knots every 0.1 s for the truth splines
        stride = int(round(0.1 / dt))
        idx = np.arange(0, td.size, stride)
        if idx[-1] != td.size - 1:
            idx = np.append(idx, td.size - 1)
        tc = td[idx]
        self.sp_pos = [
            CubicSpline(tc, qn[idx], bc_type="natural"),
            CubicSpline(tc, qe[idx], bc_type="natural"),
            CubicSpline(tc, qd[idx], bc_type="natural"),
        ]
        self.sp_euler = [
            CubicSpline(tc, roll[idx], bc_type="natural"),
            CubicSpline(tc, pitch[idx], bc_type="natural"),
            CubicSpline(tc, yaw[idx], bc_type="natural"),
        ]
        self.control_t = tc

    # ------------------------------------------------------------- evaluation
    def _derivatives(self, times_np: np.ndarray):
        t = np.asarray(times_np, dtype=float)
        pos = np.stack([sp(t) for sp in self.sp_pos], axis=-1)
        vel = np.stack([sp(t, 1) for sp in self.sp_pos], axis=-1)
        acc = np.stack([sp(t, 2) for sp in self.sp_pos], axis=-1)
        eul = np.stack([sp(t) for sp in self.sp_euler], axis=-1)
        euld = np.stack([sp(t, 1) for sp in self.sp_euler], axis=-1)
        return pos, vel, acc, eul, euld

    @torch.no_grad()
    def geodetic_at(self, times_s: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Geodetic latitude/longitude/height at times [s] on the base timeline."""
        times_s = np.atleast_1d(np.asarray(times_s, dtype=float))
        pos, _vel, _acc, _eul, _euld = self._derivatives(times_s)
        r_e0 = geodetic_to_ecef(
            torch.tensor(self.cfg.origin_lat_deg * math.pi / 180.0, dtype=torch.float64),
            torch.tensor(self.cfg.origin_lon_deg * math.pi / 180.0, dtype=torch.float64),
            torch.tensor(self.cfg.origin_h_m, dtype=torch.float64),
        )
        c0 = dcm_ecef_to_ned(
            torch.tensor(self.cfg.origin_lat_deg * math.pi / 180.0, dtype=torch.float64),
            torch.tensor(self.cfg.origin_lon_deg * math.pi / 180.0, dtype=torch.float64),
        ).transpose(-1, -2)
        r_e = r_e0 + torch.einsum("ij,nj->ni", c0, _t(pos))
        lat, lon, h = ecef_to_geodetic(r_e)
        return lat, lon, h

    @torch.no_grad()
    def evaluate(self, times_s: np.ndarray, ref: ReferenceFrame) -> Dict[str, torch.Tensor]:
        """Evaluate truth kinematics at times on the base timeline.

        Returns a dictionary of torch float64 tensors indexed by time:
        geodetic lat/lon/h, NED velocity, NED position relative to *ref*,
        attitude Euler/quaternion, specific force and body angular rates.
        """
        times_s = np.atleast_1d(np.asarray(times_s, dtype=float))
        pos, vel, acc, eul, euld = self._derivatives(times_s)
        base_lat = self.cfg.origin_lat_deg * math.pi / 180.0
        base_lon = self.cfg.origin_lon_deg * math.pi / 180.0
        base_h = self.cfg.origin_h_m
        lat0_t = torch.tensor(base_lat, dtype=torch.float64)
        lon0_t = torch.tensor(base_lon, dtype=torch.float64)
        h0_t = torch.tensor(base_h, dtype=torch.float64)
        r_e0 = geodetic_to_ecef(lat0_t, lon0_t, h0_t)
        c0 = dcm_ecef_to_ned(lat0_t, lon0_t)  # C_e^n at base origin
        c0_e = c0.transpose(-1, -2)  # C_n^e
        pos_t, vel_t, acc_t = _t(pos), _t(vel), _t(acc)
        r_e = r_e0 + torch.einsum("ij,nj->ni", c0_e, pos_t)
        v_e = torch.einsum("ij,nj->ni", c0_e, vel_t)
        a_e = torch.einsum("ij,nj->ni", c0_e, acc_t)
        lat, lon, h = ecef_to_geodetic(r_e)
        c_e_n = dcm_ecef_to_ned(lat, lon)
        v_n = _matvec(c_e_n, v_e)
        a_n_kin = _matvec(c_e_n, a_e)
        omega_ie = earth_rate_ned(lat)
        omega_en = transport_rate_ned(lat, h, v_n)
        v_dot = a_n_kin - _torch_cross(omega_en, v_n)
        g_n = normal_gravity_ned(lat, h)
        f_n = v_dot + _torch_cross(2.0 * omega_ie + omega_en, v_n) - g_n
        eul_t = _t(eul)
        euld_t = _t(euld)
        c_b_n = euler_zyx_to_dcm(eul_t[..., 0], eul_t[..., 1], eul_t[..., 2])
        c_n_b = c_b_n.transpose(-1, -2)
        f_b = _matvec(c_n_b, f_n)
        omega_nb_b = euler_rates_to_omega_nb_body(eul_t, euld_t)
        omega_ib_b = omega_nb_b + _matvec(c_n_b, omega_ie + omega_en)
        omega_eb_b = omega_ib_b - _matvec(c_n_b, omega_ie)
        q_nb = dcm_to_quat(c_b_n)
        p_ned = ref.geodetic_to_ned(lat, lon, h)
        return {
            "lat": lat,
            "lon": lon,
            "h": h,
            "v_ned": v_n,
            "p_ned": p_ned,
            "euler": eul_t,
            "q_nb": q_nb,
            "dcm_bn": c_b_n,
            "f_b": f_b,
            "omega_ib_b": omega_ib_b,
            "omega_eb_b": omega_eb_b,
            "omega_ie_n": omega_ie,
            "omega_en_n": omega_en,
        }

    def interval_average_imu(
        self,
        interval_starts_s: np.ndarray,
        dt: float,
        ref: ReferenceFrame,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gauss-averaged ideal f_b and omega_ib_b over [t_k, t_k+dt] intervals.

        Returns arrays with shape (n_intervals, 3), (n_intervals, 3).
        """
        starts = np.atleast_1d(np.asarray(interval_starts_s, dtype=float))
        half = 0.5 * dt
        gauss_times = starts[:, None] + half * (1.0 + _GL4.nodes[None, :])
        ev = self.evaluate(gauss_times.reshape(-1), ref)
        f = ev["f_b"].reshape(starts.size, _GL4.nodes.size, 3)
        w = ev["omega_ib_b"].reshape(starts.size, _GL4.nodes.size, 3)
        weights = torch.as_tensor(0.5 * _GL4.weights, dtype=torch.float64)
        f_avg = torch.einsum("nij,i->nj", f, weights)
        w_avg = torch.einsum("nij,i->nj", w, weights)
        return f_avg, w_avg


__all__ = ["AnalyticTrajectory"]
