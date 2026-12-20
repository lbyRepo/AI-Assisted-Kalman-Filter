"""Initial alignment.

Production path (data only, D005)
---------------------------------
``align_gnss_aided`` uses only IMU and GNSS measurements (never reference PVA):
first valid GNSS position/velocity, accelerometer levelling over a short window
ending at the initialization epoch, yaw from the GNSS velocity heading when
moving or a configured prior when stationary, lever-arm conversion of the GNSS
antenna PV to the IMU point, zero initial IMU biases, and P0 from the filter
config.  It returns its result at the IMU epoch nearest the first valid GNSS
epoch; run drivers accept ``start_imu_index`` so data before that epoch can be
skipped (or the caller can trim the arrays).

Test-only oracle
----------------
``align_oracle_truth`` copies reference truth at t0.  It is permitted only in
labelled unit tests / pure replay-math tests and is never called by production
driver code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch

from .config import FilterConfig
from .data import SimDataset
from .frames import (
    dcm_to_quat,
    earth_rate_ned,
    euler_zyx_to_dcm,
    lever_arm_pv,
)
from .schedule import map_gnss_to_imu
from .state import NavState, ReferenceFrame


@dataclass
class InitialState:
    state: NavState
    P: torch.Tensor
    imu_index: int
    gnss_index: int
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _as_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def align_gnss_aided(
    imu,
    dt_imu: float,
    gnss_pv,
    gnss_valid,
    t_gnss,
    ref: ReferenceFrame,
    cfg: FilterConfig,
    *,
    t_imu=None,
    gnss_to_imu=None,
    mapping: str = "nearest",
) -> InitialState:
    """Data-only production initializer (no reference PVA arguments exist)."""
    imu_np = _as_np(imu).astype(float)
    gnss_np = _as_np(gnss_pv).astype(float)
    valid_np = _as_np(gnss_valid).astype(bool)
    tg = np.atleast_1d(_as_np(t_gnss).astype(float))
    if imu_np.ndim != 2 or imu_np.shape[1] != 6:
        raise ValueError("imu must have shape (T,6)")
    if gnss_np.ndim != 2 or gnss_np.shape[1] != 6:
        raise ValueError("gnss_pv must have shape (Tg,6)")
    if tg.size != gnss_np.shape[0] or valid_np.size != gnss_np.shape[0]:
        raise ValueError("gnss timestamps/valid mask length mismatch")
    ti = (
        np.arange(imu_np.shape[0], dtype=float) * float(dt_imu)
        if t_imu is None
        else np.atleast_1d(_as_np(t_imu).astype(float))
    )
    if ti.size != imu_np.shape[0]:
        raise ValueError("t_imu length mismatch")
    if gnss_to_imu is None:
        idx_map, _, _ = map_gnss_to_imu(tg, ti, mode=mapping)
    else:
        idx_map = np.asarray(gnss_to_imu, dtype=np.int64)
    finite = np.isfinite(gnss_np).all(axis=1)
    usable = valid_np & finite & (idx_map >= 0)
    if not usable.any():
        raise ValueError("no valid GNSS epoch available for alignment")
    j0 = int(np.argmax(usable))
    i0 = int(idx_map[j0])
    z = torch.as_tensor(gnss_np[j0], dtype=torch.float64)
    if cfg.gnss_time_tolerance_s is not None:
        err = abs(float(ti[i0] - tg[j0]))
        if err > cfg.gnss_time_tolerance_s + 1e-12:
            raise ValueError(
                f"first valid GNSS epoch maps to IMU epoch {err:.4f} s away, "
                f"exceeds gnss_time_tolerance_s={cfg.gnss_time_tolerance_s}"
            )

    # ---------------------------------------------------------- IMU window
    n_win = max(1, int(round(float(cfg.alignment_static_window_s) / float(dt_imu))))
    lo = max(0, i0 - n_win + 1)
    f_mean = imu_np[lo : i0 + 1, :3].mean(axis=0)
    w_mean = imu_np[lo : i0 + 1, 3:].mean(axis=0)
    f_norm = float(np.linalg.norm(f_mean))
    if f_norm < 1e-6:
        roll, pitch = 0.0, 0.0
    else:
        roll = float(np.arctan2(-f_mean[1], -f_mean[2]))
        pitch = float(np.arctan2(f_mean[0], np.hypot(f_mean[1], f_mean[2])))

    # yaw: velocity heading when moving, otherwise configured prior
    v_ant = gnss_np[j0, 3:6]
    speed = float(np.hypot(v_ant[0], v_ant[1]))
    if speed > float(cfg.alignment_yaw_speed_threshold_m_s):
        yaw = float(np.arctan2(v_ant[1], v_ant[0]))
        yaw_source = "gnss_velocity_heading"
    else:
        yaw = float(cfg.alignment_yaw_prior_rad)
        yaw_source = "prior"

    c_bn = euler_zyx_to_dcm(
        torch.tensor(roll, dtype=torch.float64),
        torch.tensor(pitch, dtype=torch.float64),
        torch.tensor(yaw, dtype=torch.float64),
    )
    q = dcm_to_quat(c_bn)
    lever = torch.as_tensor(cfg.lever_arm_body, dtype=torch.float64)

    # approximate geodetic position from the antenna measurement (used only for
    # the Earth-rate projection in the lever-arm velocity correction)
    lat_a, lon_a, h_a = ref.ned_to_geodetic(z[:3])
    omega_ie = earth_rate_ned(lat_a)
    omega_ie_b = torch.einsum("ji,j->i", c_bn, omega_ie)
    omega_eb_raw = torch.as_tensor(w_mean, dtype=torch.float64) - omega_ie_b
    p_imu, v_imu = lever_arm_pv(z[:3], z[3:], c_bn, omega_eb_raw, lever, inverse=True)
    lat, lon, h = ref.ned_to_geodetic(p_imu)

    state = NavState(
        lat=lat,
        lon=lon,
        h=h,
        v=v_imu,
        q=q,
        b_a=torch.zeros(3, dtype=torch.float64),
        b_g=torch.zeros(3, dtype=torch.float64),
    )
    p0 = cfg.P0_matrix(len(cfg.p0_diag), dtype=torch.float64)
    diag = {
        "oracle": False,
        "gnss_index": j0,
        "gnss_time": float(tg[j0]),
        "imu_index": i0,
        "imu_time": float(ti[i0]),
        "mapping_time_error": float(ti[i0] - tg[j0]),
        "alignment_samples": int(i0 - lo + 1),
        "roll_rad": roll,
        "pitch_rad": pitch,
        "yaw_rad": yaw,
        "yaw_source": yaw_source,
        "gnss_speed_m_s": speed,
        "accel_mean_m_s2": [float(x) for x in f_mean],
        "gyro_mean_rad_s": [float(x) for x in w_mean],
    }
    return InitialState(state=state, P=p0, imu_index=i0, gnss_index=j0, diagnostics=diag)


def align_oracle_truth(
    dataset: SimDataset, cfg: FilterConfig, imu_index: int = 0, P: Optional[torch.Tensor] = None
) -> InitialState:
    """TEST-ONLY oracle initializer copying reference truth at one IMU epoch.

    Production and verification playback paths must not call this function.
    """
    state = dataset.truth_state_imu(int(imu_index))
    if P is None:
        P = cfg.P0_matrix(len(cfg.p0_diag), dtype=torch.float64)
    return InitialState(
        state=state,
        P=P,
        imu_index=int(imu_index),
        gnss_index=-1,
        diagnostics={"oracle": True, "imu_index": int(imu_index)},
    )


def initial_state_p(state: InitialState, state_dim: int) -> torch.Tensor:
    """Return the leading state_dim x state_dim block of the initial covariance."""
    if state.P.shape[-1] < state_dim:
        raise ValueError(f"initial covariance is {state.P.shape[-1]}x{state.P.shape[-1]}, need {state_dim}")
    return state.P[:state_dim, :state_dim].clone()


__all__ = ["InitialState", "align_gnss_aided", "align_oracle_truth", "initial_state_p"]
