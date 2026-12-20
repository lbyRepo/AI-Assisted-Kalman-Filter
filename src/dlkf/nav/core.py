"""Shared error-state filter core (conventional 15-state and learned 9-state).

The same propagation, Earth model, error injection and measurement model are
used by both filters.  The conventional filter computes its own Kalman gain from
the covariance; the learned filter applies a gain and IMU correction supplied
by the DNN policy.  Both are differentiable torch code; the conventional driver
runs under ``torch.no_grad()``.

Measurement model with lever arm
--------------------------------
The GNSS measurement point (antenna) is displaced from the IMU by ``l_b`` in
body FRD.  Antenna and IMU positions/velocities are related by

    p_ant = p_imu + R_nb l_b
    v_ant = v_imu + R_nb (omega_eb^b x l_b)

where ``omega_eb^b = omega_ib^b - C_n^b omega_ie^n`` is the Earth-relative body
rate used consistently in truth generation and the filter.  The filter converts
the GNSS antenna measurement to the IMU point using the nominal attitude and
bias-corrected gyro, then forms ``innovation = y_imu_corrected - [p_hat; v_hat]``.
The Jacobian (x = true - estimate) is

    H_p = [I, 0, -[R l_b]x, 0, 0]
    H_v = [0, I, -[R (omega_eb^b x l_b)]x, 0, +R [l_b]x]

(the last block exists only in the 15-state filter).  With ``l_b = 0`` this
reduces exactly to ``H = [I6 0]``.  The Jacobian neglects the small attitude
dependence of ``omega_eb`` through ``C_n^b omega_ie^n`` (order Omega*l ~ 7e-5 m/s
for a 1 m lever arm), as frozen by contract D004.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from .config import FilterConfig
from .frames import earth_rate_ned, lever_arm_pv, skew
from .mechanization import (
    error_transition,
    inject_errors,
    process_noise,
    propagate_covariance,
    propagate_state,
)
from .state import NavState, ReferenceFrame

_STATE_DIM = {"conventional": 15, "learned": 9}


# ---------------------------------------------------------------------------
# Measurement model
# ---------------------------------------------------------------------------
def gnss_measurement_model(
    state: NavState,
    gnss_pv_antenna: torch.Tensor,
    imu_raw: torch.Tensor,
    error6: torch.Tensor,
    ref: ReferenceFrame,
    lever_arm_body: torch.Tensor,
    state_dim: int,
) -> Dict[str, torch.Tensor]:
    """Return predicted antenna PV, corrected measurement, innovation and H.

    ``gnss_pv_antenna[..., :6] = [p_N,p_E,p_D,v_N,v_E,v_D]`` at the antenna in
    the reference NED frame.  ``imu_raw[..., 3:]`` is the raw gyro sample used
    for the lever-arm velocity correction; ``error6`` is the error vector
    subtracted from the raw IMU (bias estimate or held DNN correction).
    """
    dtype = state.lat.dtype
    device = state.lat.device
    gnss_pv_antenna = torch.as_tensor(gnss_pv_antenna, dtype=dtype, device=device)
    imu_raw = torch.as_tensor(imu_raw, dtype=dtype, device=device)
    error6 = torch.as_tensor(error6, dtype=dtype, device=device)
    lever_arm_body = torch.as_tensor(lever_arm_body, dtype=dtype, device=device)
    c_bn = state.dcm_bn()
    omega_used = imu_raw[..., 3:] - error6[..., 3:]
    # C_n^b omega_ie^n (third row/col operation: C_bn^T @ omega_ie)
    omega_ie_n = earth_rate_ned(state.lat)
    omega_ie_b = torch.einsum("...ji,...j->...i", c_bn, omega_ie_n)
    omega_eb_b = omega_used - omega_ie_b
    p_imu = state.position_ned(ref)
    v_imu = state.v
    p_ant_pred, v_ant_pred = lever_arm_pv(
        p_imu, v_imu, c_bn, omega_eb_b, lever_arm_body
    )
    p_imu_corr, v_imu_corr = lever_arm_pv(
        gnss_pv_antenna[..., :3],
        gnss_pv_antenna[..., 3:],
        c_bn,
        omega_eb_b,
        lever_arm_body,
        inverse=True,
    )
    y = torch.cat([p_imu_corr, v_imu_corr], dim=-1)
    innovation = y - torch.cat([p_imu, v_imu], dim=-1)

    # lever-arm vectors in NED
    l_ned = torch.einsum("...ij,...j->...i", c_bn, lever_arm_body.expand_as(p_imu))
    w_l = torch.linalg.cross(
        omega_eb_b, lever_arm_body.expand_as(omega_eb_b), dim=-1
    )
    w_l_ned = torch.einsum("...ij,...j->...i", c_bn, w_l)

    h = torch.zeros(state.lat.shape + (6, 15), dtype=dtype, device=device)
    eye = torch.eye(3, dtype=dtype, device=device)
    h[..., 0:3, 0:3] = eye
    h[..., 0:3, 6:9] = -skew(l_ned)
    h[..., 3:6, 3:6] = eye
    h[..., 3:6, 6:9] = -skew(w_l_ned)
    h[..., 3:6, 12:15] = c_bn @ skew(lever_arm_body)
    h = h[..., :state_dim]
    return {
        "p_ant_pred": p_ant_pred,
        "v_ant_pred": v_ant_pred,
        "p_imu_pred": p_imu,
        "v_imu_pred": v_imu,
        "omega_eb_b": omega_eb_b,
        "y": y,
        "innovation": innovation,
        "H": h,
    }


def _where_state(
    mask: torch.Tensor, new: NavState, old: NavState
) -> NavState:
    """Select fields of *new* where mask is true else *old* (torch.where)."""
    out = {}
    for name in ("lat", "lon", "h", "v", "q", "b_a", "b_g"):
        a = getattr(new, name)
        b = getattr(old, name)
        if a is None and b is None:
            out[name] = None
            continue
        if a is None:
            a = torch.zeros_like(b)
        if b is None:
            b = torch.zeros_like(a)
        m = mask
        while m.dim() < a.dim():
            m = m.unsqueeze(-1)
        out[name] = torch.where(m, a, b)
        if name == "q":
            from .frames import quat_normalize

            out[name] = quat_normalize(out[name])
    return NavState(**out)


class NavFilterCore:
    """One filter core for both modes.

    Parameters
    ----------
    cfg : FilterConfig
    ref : ReferenceFrame
    state : NavState
        Batch dimension (...,) is allowed (recommended: one leading batch dim).
    P : optional tensor (...,15,15) or (...,9,9)
    mode : "conventional" or "learned"
    imu_correction : optional held correction, shape (6,) or (...,6)
    track_covariance : optional override (learned mode); conventional always tracks.
    """

    def __init__(
        self,
        cfg: FilterConfig,
        ref: ReferenceFrame,
        state: NavState,
        P: Optional[torch.Tensor] = None,
        mode: str = "conventional",
        imu_correction: Optional[torch.Tensor] = None,
        track_covariance: Optional[bool] = None,
    ) -> None:
        if mode not in _STATE_DIM:
            raise ValueError(f"unknown mode {mode!r}")
        self.cfg = cfg
        self.ref = ref
        self.mode = mode
        self.state_dim = _STATE_DIM[mode]
        self.gate_threshold = cfg.gate_threshold if cfg.gate_enabled else float("inf")
        dtype = state.lat.dtype
        device = state.lat.device
        if mode == "conventional":
            if state.b_a is None:
                state = NavState(
                    lat=state.lat, lon=state.lon, h=state.h, v=state.v, q=state.q,
                    b_a=torch.zeros_like(state.v), b_g=state.b_g,
                )
            if state.b_g is None:
                state = NavState(
                    lat=state.lat, lon=state.lon, h=state.h, v=state.v, q=state.q,
                    b_a=state.b_a, b_g=torch.zeros_like(state.v),
                )
            self.imu_correction = None
            if P is None:
                P = cfg.P0_matrix(15, dtype=dtype, device=device)
        else:
            track = cfg.track_covariance if track_covariance is None else track_covariance
            if track and P is None:
                P = cfg.P0_matrix(9, dtype=dtype, device=device)
            if track_covariance is False:
                P = None
            self._track_covariance = track
            corr = (
                torch.as_tensor(cfg.initial_imu_correction, dtype=dtype, device=device)
                if imu_correction is None
                else torch.as_tensor(imu_correction, dtype=dtype, device=device)
            )
            if corr.shape[-1] != 6:
                raise ValueError("imu_correction must end in 6")
            # broadcast to state batch shape
            target_shape = state.lat.shape + (6,)
            corr = corr.expand(target_shape).clone() if corr.shape != target_shape else corr
            self.imu_correction = corr
            if cfg.gate_enabled and P is None:
                raise ValueError(
                    "gate_enabled requires covariance tracking (P) in learned/gate mode; "
                    "disable gating for both filters or track covariance"
                )
        self.state = state
        self.P = P
        self.last_imu_raw: Optional[torch.Tensor] = None
        self.update_count = 0

    # ------------------------------------------------------------- internals
    def _error6(self) -> torch.Tensor:
        if self.mode == "conventional":
            return torch.cat([self.state.b_a, self.state.b_g], dim=-1)
        return self.imu_correction

    def _zeros_state_like(self, n: int) -> torch.Tensor:
        return torch.zeros(
            self.state.lat.shape + (n,),
            dtype=self.state.lat.dtype,
            device=self.state.lat.device,
        )

    # ----------------------------------------------------------- propagation
    def propagate(self, imu_raw: torch.Tensor, dt: float):
        """Propagate nominal state and covariance over one IMU interval."""
        imu_raw = torch.as_tensor(
            imu_raw, dtype=self.state.lat.dtype, device=self.state.lat.device
        )
        error6 = self._error6()
        if self.P is not None:
            _F, phi = error_transition(self.state, imu_raw, dt, error6, self.mode)
            qd = process_noise(
                dt, self.cfg, self.mode, dtype=self.P.dtype, device=self.P.device
            )
        self.state = propagate_state(self.state, imu_raw, dt, error6)
        if self.P is not None:
            self.P = propagate_covariance(self.P, phi, qd)
        self.last_imu_raw = imu_raw
        return self.state

    # ------------------------------------------------------------- measurement
    def measurement_info(
        self, gnss_pv_antenna: torch.Tensor, imu_raw: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """Predicted measurement, innovation, H, S, NIS and gate diagnostic."""
        if imu_raw is None:
            imu_raw = self.last_imu_raw
        if imu_raw is None:
            if any(abs(x) > 0 for x in self.cfg.lever_arm_body):
                raise ValueError(
                    "imu_raw (current raw gyro sample) is required when lever_arm_body is nonzero"
                )
            imu_raw = self._zeros_state_like(6)
        imu_raw = torch.as_tensor(
            imu_raw, dtype=self.state.lat.dtype, device=self.state.lat.device
        )
        error6 = self._error6()
        lev = torch.as_tensor(
            self.cfg.lever_arm_body, dtype=self.state.lat.dtype, device=self.state.lat.device
        )
        info = gnss_measurement_model(
            self.state, gnss_pv_antenna, imu_raw, error6, self.ref, lev, self.state_dim
        )
        info["xpred"] = self._zeros_state_like(self.state_dim)
        info["gate_threshold"] = self.gate_threshold
        if self.P is not None:
            h = info["H"]
            r = self.cfg.R_matrix(dtype=self.P.dtype, device=self.P.device)
            ph_t = self.P @ h.transpose(-1, -2)
            s = h @ ph_t + r
            s = 0.5 * (s + s.transpose(-1, -2))
            info["S"] = s
            info["PHt"] = ph_t
            nis = _quadratic(info["innovation"], s)
            info["nis"] = nis
            info["nis_within_gate"] = nis <= self.gate_threshold
        else:
            info["S"] = None
            info["PHt"] = None
            info["nis"] = None
            info["nis_within_gate"] = None
        return info

    def apply_update(
        self,
        info: Dict[str, Any],
        gain: Optional[torch.Tensor] = None,
        imu_correction: Optional[torch.Tensor] = None,
        active_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Apply a measurement update using info, with optional per-sample mask.

        * Conventional mode: if ``gain`` is None the Kalman gain is computed
          from P, H and R; gating is applied when configured.
        * Learned mode: ``gain`` (...,9,6) is required; covariance (if present)
          is updated in Joseph form with that gain; gating is only applied when
          ``cfg.gate_enabled`` is true.
        * ``imu_correction`` (learned) becomes the new held correction for
          active samples for intervals after this update.  It is adopted even
          if the measurement is gated (the policy output is independent of the
          gate decision).
        """
        dtype = self.state.lat.dtype
        device = self.state.lat.device
        batch_shape = self.state.lat.shape
        if active_mask is None:
            active = torch.ones(batch_shape, dtype=torch.bool, device=device)
        else:
            active = torch.as_tensor(active_mask, device=device).to(torch.bool)
            if active.shape != batch_shape:
                active = torch.broadcast_to(active, batch_shape)
        h = info["H"]
        innovation = info["innovation"]
        r = self.cfg.R_matrix(dtype=dtype, device=device)
        gate_ok = info["nis_within_gate"]
        if gate_ok is None:
            gate_ok = torch.ones(batch_shape, dtype=torch.bool, device=device)
        if self.cfg.gate_enabled:
            passed = active & gate_ok
        else:
            passed = active
        gated = active & ~gate_ok

        # ---------------- Kalman gain / supplied gain
        if gain is not None:
            k = torch.as_tensor(gain, dtype=dtype, device=device)
            if k.shape[-2:] != (self.state_dim, 6):
                raise ValueError(
                    f"gain must be (...,{self.state_dim},6), got {tuple(k.shape)}"
                )
            if k.shape[:-2] != batch_shape:
                k = k.expand(batch_shape + (self.state_dim, 6))
        else:
            if self.mode == "learned":
                raise ValueError("learned mode requires an externally supplied gain (9x6)")
            if self.P is None:
                raise ValueError("gain is required when covariance is not tracked")
            s = info["S"]
            k = torch.linalg.solve(
                s, info["PHt"].transpose(-1, -2)
            ).transpose(-1, -2)
        dx = (k @ innovation.unsqueeze(-1)).squeeze(-1)
        mask_used = passed
        dx_used = dx * mask_used.unsqueeze(-1).to(dtype)

        # ---------------- state injection and covariance update
        injected = inject_errors(self.state, dx_used, self.mode)
        new_state = _where_state(passed, injected, self.state)
        new_p = None
        if self.P is not None:
            eye = torch.eye(
                self.state_dim, dtype=self.P.dtype, device=self.P.device
            )
            ikh = eye - k @ h
            p_new = ikh @ self.P @ ikh.transpose(-1, -2) + k @ r @ k.transpose(-1, -2)
            p_new = 0.5 * (p_new + p_new.transpose(-1, -2))
            m = passed
            while m.dim() < p_new.dim():
                m = m.unsqueeze(-1)
            new_p = torch.where(m, p_new, self.P)
        self.state = new_state
        if new_p is not None:
            self.P = new_p

        # ---------------- held DNN correction (learned mode)
        if self.mode == "learned" and imu_correction is not None:
            corr = torch.as_tensor(imu_correction, dtype=dtype, device=device)
            if corr.shape[-1] != 6:
                raise ValueError("imu_correction must end in 6")
            if corr.shape[:-1] != batch_shape:
                corr = corr.expand(batch_shape + (6,))
            m = active
            while m.dim() < corr.dim():
                m = m.unsqueeze(-1)
            self.imu_correction = torch.where(m, corr, self.imu_correction)

        self.update_count += int(passed.to(torch.int64).sum().item()) if passed.dim() == 0 else int(passed.sum().item())
        # error state is reset (closed loop); xpred is zero after the previous reset
        return {
            "xpred": info["xpred"],
            "xpost": dx_used,
            "innovation": innovation,
            "y": info["y"],
            "H": h,
            "used": passed,
            "gated": gated,
            "active": active,
            "nis": info["nis"],
            "nis_within_gate": gate_ok,
            "gate_threshold": info["gate_threshold"],
            "gain": k,
            "correction": self.imu_correction.clone()
            if self.mode == "learned" and self.imu_correction is not None
            else None,
            "outage": torch.zeros(batch_shape, dtype=torch.bool, device=device),
        }

    def update(
        self,
        gnss_pv_antenna: torch.Tensor,
        valid: bool = True,
        gain: Optional[torch.Tensor] = None,
        imu_correction: Optional[torch.Tensor] = None,
        imu_raw: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Convenience one-call update (predict measurement then apply)."""
        if isinstance(valid, torch.Tensor) and valid.numel() != 1:
            raise ValueError("core.update expects a scalar valid flag; use two-phase API for masks")
        valid_b = bool(valid) if not isinstance(valid, torch.Tensor) else bool(valid.item())
        if not valid_b:
            z = self._zeros_state_like(self.state_dim)
            innov = self._zeros_state_like(6)
            batch_shape = self.state.lat.shape
            info = {
                "xpred": z,
                "xpost": z,
                "innovation": innov,
                "y": innov,
                "H": torch.zeros(
                    batch_shape + (6, self.state_dim),
                    dtype=self.state.lat.dtype,
                    device=self.state.lat.device,
                ),
                "used": torch.zeros(batch_shape, dtype=torch.bool, device=self.state.lat.device),
                "gated": torch.zeros(batch_shape, dtype=torch.bool, device=self.state.lat.device),
                "active": torch.zeros(batch_shape, dtype=torch.bool, device=self.state.lat.device),
                "nis": None,
                "nis_within_gate": None,
                "gate_threshold": self.gate_threshold,
                "gain": None,
                "correction": self.imu_correction.clone()
                if self.mode == "learned" and self.imu_correction is not None
                else None,
                "outage": torch.ones(batch_shape, dtype=torch.bool, device=self.state.lat.device),
            }
            return info
        info = self.measurement_info(gnss_pv_antenna, imu_raw=imu_raw)
        out = self.apply_update(info, gain=gain, imu_correction=imu_correction)
        out["outage"] = torch.zeros(
            self.state.lat.shape, dtype=torch.bool, device=self.state.lat.device
        )
        return out


def _quadratic(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """x^T S^{-1} x for x (...,m), S (...,m,m)."""
    y = torch.linalg.solve(s, x.unsqueeze(-1)).squeeze(-1)
    return (x * y).sum(dim=-1)


class ConventionalFilter(NavFilterCore):
    """15-state conventional loose GNSS/INS filter shell (same core)."""

    def __init__(self, cfg: FilterConfig, ref: ReferenceFrame, state: NavState, P=None) -> None:
        super().__init__(cfg, ref, state, P=P, mode="conventional")


class LearnedFilter(NavFilterCore):
    """9-state learned-filter shell; gain and IMU correction come from the DNN."""

    def __init__(
        self,
        cfg: FilterConfig,
        ref: ReferenceFrame,
        state: NavState,
        P=None,
        imu_correction=None,
        track_covariance: Optional[bool] = None,
    ) -> None:
        super().__init__(
            cfg, ref, state, P=P, mode="learned",
            imu_correction=imu_correction, track_covariance=track_covariance,
        )

    def set_imu_correction(self, correction: torch.Tensor) -> None:
        """Replace the held 6-D IMU-error correction (after the next active update)."""
        correction = torch.as_tensor(
            correction, dtype=self.state.lat.dtype, device=self.state.lat.device
        )
        target = self.state.lat.shape + (6,)
        self.imu_correction = correction.expand(target).clone()


__all__ = [
    "gnss_measurement_model",
    "NavFilterCore",
    "ConventionalFilter",
    "LearnedFilter",
]
