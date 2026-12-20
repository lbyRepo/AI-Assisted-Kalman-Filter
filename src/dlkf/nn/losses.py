"""Training losses and validation metrics for the DLKF policy.

The paper (Li et al., 2026, Section 3) trains end-to-end through the filter with
reference PVA used only as the learning target, smooth-L1 component losses, and
adaptive weights.  Reference PVA never enters the policy inputs; this module is
used only after the navigation runner has produced a filtered trajectory.

Choices recorded in ``docs/ai_api.md``:

* position and velocity losses are smooth-L1 (Girshick 2015 / PyTorch
  ``smooth_l1_loss`` with ``beta=1.0``) on the per-axis NED errors, averaged
  over batch, time and axes;
* attitude loss is smooth-L1 of the geodesic attitude error angle between the
  filtered and reference quaternions (radians), averaged over batch and time;
* adaptive weights are inverse to the exponential moving average (EMA) of the
  unweighted component losses (paper: weights chosen relative to the losses;
  larger weights for velocity/attitude while position dominates), normalised so
  the mean weight is one.  The exact rule is implemented in
  :func:`adaptive_weights_from_ema`.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from dlkf.nav.frames import quat_conj, quat_mul, quat_normalize

COMPONENTS = ("position", "velocity", "attitude")


def smooth_l1_elementwise(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Smooth-L1 (Huber) per element with target zero."""
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none", beta=float(beta))


def smooth_l1_mean(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    return smooth_l1_elementwise(x, beta=beta).mean()


def geodesic_attitude_angle(q_ref: torch.Tensor, q_hat: torch.Tensor) -> torch.Tensor:
    """Geodesic angle (radians) between two scalar-first quaternion rotations.

    ``delta = q_ref^{-1} * q_hat``; the rotation angle is
    ``2*atan2(||vec(delta)||, |w(delta)|)`` in [0, pi].  Uses the absolute scalar
    part so the sign ambiguity of quaternions does not matter.  Inputs are
    normalised first (the navigation core keeps them normalised; normalising
    again makes the function safe with tiny numerical drift and preserves
    differentiability).
    """
    qa = quat_normalize(q_ref)
    qb = quat_normalize(q_hat)
    delta = quat_mul(quat_conj(qa), qb)
    w = delta[..., 0]
    v = delta[..., 1:]
    angle = 2.0 * torch.atan2(torch.linalg.vector_norm(v, dim=-1), w.abs().clamp_min(1e-12))
    return angle


def pva_component_losses(
    p_hat: torch.Tensor,
    v_hat: torch.Tensor,
    q_hat: torch.Tensor,
    p_ref: torch.Tensor,
    v_ref: torch.Tensor,
    q_ref: torch.Tensor,
    beta: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Unweighted smooth-L1 P, V and geodesic-attitude component losses.

    All tensors have shape ``(B, T, 3)`` (or ``(B, T, 4)`` for quaternions).
    Returns a dict with differentiable scalar tensors and the raw error arrays.
    """
    if p_hat.shape != p_ref.shape or v_hat.shape != v_ref.shape or p_hat.shape[-1] != 3:
        raise ValueError("p/v tensors must all be (B,T,3) with matching shapes")
    if q_hat.shape != q_ref.shape or q_hat.shape[-1] != 4:
        raise ValueError("quaternions must be (B,T,4) with matching shapes")
    p_err = p_hat - p_ref
    v_err = v_hat - v_ref
    angle = geodesic_attitude_angle(q_ref, q_hat)
    losses = {
        "position": smooth_l1_mean(p_err, beta),
        "velocity": smooth_l1_mean(v_err, beta),
        "attitude": smooth_l1_mean(angle, beta),
        "total_unweighted": None,  # filled below
    }
    losses["total_unweighted"] = losses["position"] + losses["velocity"] + losses["attitude"]
    losses["p_err"] = p_err  # type: ignore[assignment]
    losses["v_err"] = v_err  # type: ignore[assignment]
    losses["attitude_angle"] = angle  # type: ignore[assignment]
    return losses


def adaptive_weights_from_ema(
    ema_losses: Mapping[str, torch.Tensor],
    clip: Tuple[float, float] = (0.05, 50.0),
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Inverse-EMA adaptive loss weights, normalised to mean one.

    ``raw_i = mean_j(ema_j) / ema_i``; clipped to ``clip``; then divided by the
    arithmetic mean of the clipped weights so the overall loss scale is
    comparable across training phases.  A component with a larger current loss
    receives a smaller weight, and vice versa, matching the paper's description
    that velocity and attitude get larger weights while the position error
    dominates.
    """
    keys = COMPONENTS
    vals = [torch.as_tensor(ema_losses[k], dtype=torch.float64) for k in keys]
    mean = torch.stack(vals).mean()
    raw = torch.stack([mean / torch.clamp(v, min=eps) for v in vals])
    lo, hi = float(clip[0]), float(clip[1])
    clipped = torch.clamp(raw, min=lo, max=hi)
    norm = clipped / clipped.mean()
    return {k: norm[i] for i, k in enumerate(keys)}


def weighted_total_loss(
    losses: Mapping[str, torch.Tensor], weights: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    return sum(losses[k] * torch.as_tensor(weights[k], dtype=losses[k].dtype) for k in COMPONENTS)


def update_ema(
    ema: Optional[Dict[str, torch.Tensor]],
    losses: Mapping[str, torch.Tensor],
    decay: float,
) -> Dict[str, torch.Tensor]:
    """Update (or initialise) the detached EMA of unweighted component losses."""
    if ema is None:
        return {k: losses[k].detach().clone() for k in COMPONENTS}
    return {k: decay * ema[k] + (1.0 - decay) * losses[k].detach() for k in COMPONENTS}


def outage_interval_mask(t_imu: torch.Tensor, intervals: Sequence[Sequence[float]]) -> torch.Tensor:
    """Boolean mask True inside any half-open outage interval [a,b)."""
    t = t_imu
    mask = torch.zeros(t.shape, dtype=torch.bool, device=t.device)
    for a, b in intervals:
        mask |= (t >= float(a)) & (t < float(b))
    return mask


def trajectory_metrics(
    p_hat: torch.Tensor,
    v_hat: torch.Tensor,
    q_hat: torch.Tensor,
    p_ref: torch.Tensor,
    v_ref: torch.Tensor,
    q_ref: torch.Tensor,
    t_imu: torch.Tensor,
    outage_intervals: Sequence[Sequence[float]] = (),
) -> Dict[str, float]:
    """RMS/RMS-like validation metrics for one or more trajectories.

    Shapes are ``(B,T,3/4)``.  Position errors are NED relative to the same
    reference origin as the input trajectories.  The primary outage endpoint is
    the 2D (N/E) position RMS over the outage; 3D, velocity and geodesic
    attitude RMS are reported as secondary metrics.  Values are averaged over
    batch and the selected time samples (RMS of the per-sample norms).
    """
    with torch.no_grad():
        p_err = (p_hat - p_ref).to(torch.float64)
        v_err = (v_hat - v_ref).to(torch.float64)
        angle = geodesic_attitude_angle(q_ref.to(torch.float64), q_hat.to(torch.float64))
        t = t_imu.to(torch.float64)
        out: Dict[str, float] = {}

        def rms(x: torch.Tensor) -> float:
            return float(torch.sqrt(torch.mean(x.to(torch.float64) ** 2)).item())

        def collect(sel: torch.Tensor) -> Dict[str, float]:
            if bool(sel.any()):
                pe = p_err[:, sel, :]
                ve = v_err[:, sel, :]
                at = angle[:, sel]
                return {
                    "pos2d_rms_m": rms(torch.linalg.vector_norm(pe[..., :2], dim=-1)),
                    "pos3d_rms_m": rms(torch.linalg.vector_norm(pe, dim=-1)),
                    "vel3d_rms_m_s": rms(torch.linalg.vector_norm(ve, dim=-1)),
                    "att_geodesic_rms_rad": rms(at),
                    "pos2d_final_m": float(torch.linalg.vector_norm(pe[:, -1, :2], dim=-1).mean().item()),
                }
            return {
                "pos2d_rms_m": float("nan"),
                "pos3d_rms_m": float("nan"),
                "vel3d_rms_m_s": float("nan"),
                "att_geodesic_rms_rad": float("nan"),
                "pos2d_final_m": float("nan"),
            }

        out["all"] = collect(torch.ones(t.shape, dtype=torch.bool, device=t.device))
        if outage_intervals:
            mask = outage_interval_mask(t, outage_intervals)
            out["outage"] = collect(mask)
            out["aided"] = collect(~mask)
        else:
            nan_metrics = {
                "pos2d_rms_m": float("nan"),
                "pos3d_rms_m": float("nan"),
                "vel3d_rms_m_s": float("nan"),
                "att_geodesic_rms_rad": float("nan"),
                "pos2d_final_m": float("nan"),
            }
            out["outage"] = dict(nan_metrics)
            out["aided"] = collect(torch.ones(t.shape, dtype=torch.bool, device=t.device))
        return out


__all__ = [
    "COMPONENTS",
    "smooth_l1_elementwise",
    "smooth_l1_mean",
    "geodesic_attitude_angle",
    "pva_component_losses",
    "adaptive_weights_from_ema",
    "weighted_total_loss",
    "update_ema",
    "outage_interval_mask",
    "trajectory_metrics",
]
