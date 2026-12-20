#!/usr/bin/env python3
"""Metric helpers for Gate M diagnostic outputs (task-6; not Gate V).

Definitions follow the frozen filter convention x = true - estimate:
position/velocity errors in NED and attitude error dpsi = Log(R_true R_hat^T)
in NED.  Region metrics match the Gate V / AI-validation conventions:
  pos2d_rms = sqrt(mean(dp_x^2 + dp_y^2)),
  pos3d_rms = sqrt(mean(sum(dp^2))),
  velocity_rms = sqrt(mean(sum(dv^2))),
  attitude_rms = sqrt(mean(sum(dpsi^2))).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch

from dlkf.nav.frames import quat_to_dcm, so3_log


def pva_errors(p_hat, v_hat, q_hat, p_true, v_true, q_true) -> Dict[str, torch.Tensor]:
    dp = p_true - p_hat
    dv = v_true - v_hat
    R_true = quat_to_dcm(q_true)
    R_hat = quat_to_dcm(q_hat)
    dpsi = so3_log(R_true @ R_hat.transpose(-1, -2))
    return {"dp": dp, "dv": dv, "dpsi": dpsi}


def region_metrics(dp: torch.Tensor, dv: torch.Tensor, dpsi: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    dp = dp[mask]
    dv = dv[mask]
    dpsi = dpsi[mask]
    if dp.numel() == 0:
        return {}
    mse2 = float(torch.mean(dp[:, 0] ** 2 + dp[:, 1] ** 2).item())
    mse3 = float(torch.mean(torch.sum(dp ** 2, dim=-1)).item())
    vel_mse3 = float(torch.mean(torch.sum(dv ** 2, dim=-1)).item())
    att_mse = float(torch.mean(torch.sum(dpsi ** 2, dim=-1)).item())
    e2 = torch.linalg.norm(dp[:, :2], dim=-1)
    return {
        "n_samples": int(dp.shape[0]),
        "mse_2d": mse2,
        "rms_2d_m": math.sqrt(mse2),
        "aggregate_pos2d_rms_m": math.sqrt(mse2),
        "mse_3d": mse3,
        "rms_3d_m": math.sqrt(mse3),
        "aggregate_pos3d_rms_m": math.sqrt(mse3),
        "velocity_mse_3d": vel_mse3,
        "velocity_rms_m_s": math.sqrt(vel_mse3),
        "aggregate_vel3d_rms_m_s": math.sqrt(vel_mse3),
        "attitude_mse": att_mse,
        "attitude_rms_rad": math.sqrt(att_mse),
        "aggregate_att_geodesic_rms_rad": math.sqrt(att_mse),
        "max_2d_error_m": float(torch.max(e2).item()),
        "final_2d_error_m": float(e2[-1].item()),
    }


def _mask(t: torch.Tensor, a: float, b: float) -> torch.Tensor:
    return (t >= a) & (t < b)


def _instant(dp, dv, dpsi, i: int) -> Dict[str, float]:
    e2 = float(torch.linalg.norm(dp[i, :2]).item())
    e3 = float(torch.linalg.norm(dp[i]).item())
    ve = float(torch.linalg.norm(dv[i]).item())
    att = float(torch.linalg.norm(dpsi[i]).item())
    return {
        "idx": int(i),
        "pos2d_error_m": e2,
        "pos3d_error_m": e3,
        "velocity_error_m_s": ve,
        "attitude_error_rad": att,
        "dp_ned_m": dp[i].detach().cpu().tolist(),
        "dv_ned_m_s": dv[i].detach().cpu().tolist(),
        "dpsi_ned_rad": dpsi[i].detach().cpu().tolist(),
    }


def protocol_metrics(dp: torch.Tensor, dv: torch.Tensor, dpsi: torch.Tensor,
                     t_imu: torch.Tensor, protocol: str) -> Dict[str, Any]:
    """Compute protocol region metrics for one filter run, tensors shaped (T,*)."""
    t = t_imu
    out: Dict[str, Any] = {}
    if protocol == "300_fully_aided":
        out["aided_60_300"] = region_metrics(dp, dv, dpsi, _mask(t, 60.0, 300.0))
        out["early_0_60"] = region_metrics(dp, dv, dpsi, _mask(t, 0.0, 60.0))
        out["half1_60_180"] = region_metrics(dp, dv, dpsi, _mask(t, 60.0, 180.0))
        out["half2_180_300"] = region_metrics(dp, dv, dpsi, _mask(t, 180.0, 300.0))
    elif protocol == "300_outage":
        out["outage_120_180"] = region_metrics(dp, dv, dpsi, _mask(t, 120.0, 180.0))
        out["pre_60_120"] = region_metrics(dp, dv, dpsi, _mask(t, 60.0, 120.0))
        out["post_180_300"] = region_metrics(dp, dv, dpsi, _mask(t, 180.0, 300.0))
        out["all_0_300"] = region_metrics(dp, dv, dpsi, _mask(t, 0.0, 300.0))
        i0 = int(torch.argmin(torch.abs(t - 120.0)).item())
        i1 = int(torch.nonzero(t < 180.0, as_tuple=False).reshape(-1)[-1].item())
        out["at_120s"] = _instant(dp, dv, dpsi, i0)
        out["at_outage_end"] = _instant(dp, dv, dpsi, i1)
    elif protocol == "120_outage":
        out["outage_60_90"] = region_metrics(dp, dv, dpsi, _mask(t, 60.0, 90.0))
        out["pre_0_60"] = region_metrics(dp, dv, dpsi, _mask(t, 0.0, 60.0))
        out["post_90_120"] = region_metrics(dp, dv, dpsi, _mask(t, 90.0, 120.0))
        out["all_0_120"] = region_metrics(dp, dv, dpsi, _mask(t, 0.0, 120.0))
        i0 = int(torch.argmin(torch.abs(t - 60.0)).item())
        i1 = int(torch.nonzero(t < 90.0, as_tuple=False).reshape(-1)[-1].item())
        out["at_60s"] = _instant(dp, dv, dpsi, i0)
        out["at_outage_end"] = _instant(dp, dv, dpsi, i1)
    else:
        raise ValueError(f"unknown protocol {protocol!r}")
    return out


def cumulative_integral(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Cumulative trapezoidal integral along time for array y (T,...)."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(y, dtype=float)
    if y.shape[0] <= 1:
        return out
    dt = np.diff(t)
    inc = 0.5 * (y[1:] + y[:-1]) * dt.reshape((-1,) + (1,) * (y.ndim - 1))
    out[1:] = np.cumsum(inc, axis=0)
    return out
