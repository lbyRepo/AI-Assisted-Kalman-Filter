"""High-level filter drivers: run_conventional and run_learned.

Batch semantics
---------------
* Inputs have one leading batch dimension B: ``imu (B,T,6)``, ``gnss_pv
  (B,Tg,6)``, ``gnss_valid (B,Tg)``.  2-D input is accepted as B=1.
* ``init_state`` is either a single NavState (shared) or a batched NavState
  with leading dimension B.  ``P_init`` may be (n,n) or (B,n,n).  ``hidden`` is
  a nested tuple/list/dict of batch-leading tensors.
* ``update_mask`` is (Tg,) or (B,Tg) and is ANDed with GNSS validity, finite
  measurements, a valid GNSS->IMU mapping, and the start epoch.

IMU/GNSS timing
---------------
IMU sample k >= 1 is the interval-average over (t_{k-1}, t_k] and propagates
the state from t_{k-1} to t_k; sample 0 is the instantaneous value at t_imu[0]
and only feeds the first CNN row.  GNSS epochs map explicitly to the nearest
IMU state epoch (or a supplied mapping); no interpolation is performed and the
mapping, mapped times and timing errors are returned.  If timestamps are
omitted they are inferred as uniform from ``dt_imu`` and
``cfg.gnss_nominal_rate_hz`` and the result records this basis; production use
should pass explicit timestamps.

The learned policy is called only for samples active at a GNSS event (valid,
scheduled, mapped, finite, after start).  During outages and stride-skipped
epochs there is no policy call, the correction and hidden state are unchanged.
Update diagnostics are returned detached; the differentiable outputs are the
trajectories, the returned hidden state, and (through policy calls) the
applied gains/corrections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import FilterConfig
from .core import NavFilterCore
from .features import (
    CnnWindowBuffer,
    LstmFeatureHistory,
    state_feature_row,
    tree_batch_size,
    tree_index,
    tree_scatter,
)
from .schedule import build_update_schedule, map_gnss_to_imu
from .state import NavState, ReferenceFrame

_STATE_DIM = {"conventional": 15, "learned": 9}


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class FilterRunResult:
    mode: str
    state_dim: int
    t_imu: torch.Tensor
    t_gnss: torch.Tensor
    start_imu_index: int
    gnss_to_imu: torch.Tensor
    gnss_imu_time: torch.Tensor
    gnss_time_error: torch.Tensor
    p_ned: torch.Tensor
    v_ned: torch.Tensor
    euler: torch.Tensor
    q_nb: torch.Tensor
    lat: torch.Tensor
    lon: torch.Tensor
    h: torch.Tensor
    b_a: Optional[torch.Tensor]
    b_g: Optional[torch.Tensor]
    P_hist: Optional[torch.Tensor]
    P_final: Optional[torch.Tensor]
    updates: Dict[str, Any]
    features: Optional[Dict[str, Any]] = None
    init_state: Any = None
    hidden: Any = None
    policy_call_count: int = 0
    policy_call_times: List[float] = field(default_factory=list)
    policy_calls_per_sample: Optional[torch.Tensor] = None
    time_basis: str = "explicit"
    mapping_mode: str = "nearest"
    gnss_to_imu_source: str = "computed"
    note: str = ""

    def update(self, key: str) -> Any:
        return self.updates[key]


# ---------------------------------------------------------------------------
# Input normalisation helpers
# ---------------------------------------------------------------------------
def _to_tensor(x, dtype=None, device=None, name="array") -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        out = x
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype=dtype)
        if device is not None and out.device != device:
            out = out.to(device=device)
        return out
    out = torch.as_tensor(np.asarray(x))
    if dtype is None:
        dtype = torch.float64
    return out.to(dtype=dtype, device=device)


def _ensure_batch3(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"{name} must have shape (B,T,6); got {tuple(x.shape)}")
    if x.shape[-1] != 6:
        raise ValueError(f"{name} must end in 6; got {tuple(x.shape)}")
    return x


def _ensure_bool2(x, B: int, Tg: int, device, name: str) -> torch.Tensor:
    t = _to_tensor(x, dtype=torch.bool, device=device, name=name)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.shape != (B, Tg):
        raise ValueError(f"{name} must have shape (B,Tg) or (Tg,), got {tuple(t.shape)}")
    return t


def _batch_state(state: NavState, B: int, dtype, device) -> NavState:
    if not isinstance(state, NavState):
        raise TypeError("init_state must be a NavState")
    state = state.to(dtype=dtype, device=device)
    if state.lat.dim() == 0:
        def exp(x):
            return None if x is None else x.unsqueeze(0).expand(B, *x.shape)

        return NavState(
            lat=exp(state.lat), lon=exp(state.lon), h=exp(state.h), v=exp(state.v),
            q=exp(state.q), b_a=exp(state.b_a), b_g=exp(state.b_g),
        )
    if state.lat.shape[0] != B:
        raise ValueError(f"init_state batch {tuple(state.lat.shape)} does not match B={B}")
    return state


def _batch_P(P: Optional[torch.Tensor], B: int, dim: int, dtype, device) -> Optional[torch.Tensor]:
    if P is None:
        return None
    P = _to_tensor(P, dtype=dtype, device=device)
    if P.dim() == 2:
        P = P.unsqueeze(0).expand(B, dim, dim)
    elif P.dim() == 3:
        if P.shape[0] != B:
            raise ValueError("P_init batch dimension does not match B")
    else:
        raise ValueError("P_init must be (n,n) or (B,n,n)")
    if P.shape[-2:] != (dim, dim):
        raise ValueError(f"P_init must be {dim}x{dim}, got {tuple(P.shape[-2:])}")
    return P


def _check_reference(ref: ReferenceFrame, B: int) -> None:
    for attr in ("lat0_rad", "lon0_rad", "h0"):
        v = getattr(ref, attr)
        if isinstance(v, torch.Tensor) and v.dim() > 0:
            if v.shape[0] != B:
                raise ValueError(f"batched ReferenceFrame.{attr} must have leading size B={B}")
            if v.dim() != 1:
                raise ValueError(f"ReferenceFrame.{attr} must be scalar or (B,)")


def _times(x, T: int, name: str) -> torch.Tensor:
    if x is None:
        raise ValueError(f"{name} is required when infer_times is False")
    t = _to_tensor(x, dtype=torch.float64, name=name).reshape(-1)
    if t.numel() != T:
        raise ValueError(f"{name} length {t.numel()} != expected {T}")
    if t.numel() > 1 and not bool(torch.all(torch.diff(t) > 0)):
        raise ValueError(f"{name} must be strictly increasing")
    return t


def _parse_policy_output(out: Any, hidden_old: Any, B_act: int, state_dim: int, dtype, device):
    if isinstance(out, dict):
        gain = out.get("gain", out.get("K"))
        corr = out.get("imu_correction", out.get("correction", out.get("c")))
        hidden_new = out.get("hidden", out.get("hidden_new", hidden_old))
    elif isinstance(out, (tuple, list)):
        if len(out) == 3:
            gain, corr, hidden_new = out
        elif len(out) == 2:
            gain, corr = out
            hidden_new = hidden_old
        else:
            raise ValueError("policy must return (gain, imu_correction, hidden_new)")
    else:
        raise TypeError("policy must return a tuple/list or dict")
    if gain is None or corr is None:
        raise ValueError("policy must return gain and imu_correction")
    gain = _to_tensor(gain, dtype=dtype, device=device)
    corr = _to_tensor(corr, dtype=dtype, device=device)
    if gain.shape[-2:] != (state_dim, 6):
        raise ValueError(
            f"policy gain must have shape (B,{state_dim},6); got {tuple(gain.shape)} "
            "(the 54-D flat output must be reshaped row-major to 9x6)"
        )
    if gain.shape[:-2] != (B_act,):
        raise ValueError(f"policy gain batch {tuple(gain.shape[:-2])} != active batch {B_act}")
    if corr.shape != (B_act, 6):
        raise ValueError(f"policy imu_correction must be (B,6), got {tuple(corr.shape)}")
    return gain, corr, hidden_new


# ---------------------------------------------------------------------------
# Diagnostic hook validation (Gate M; default OFF, never used by Gate V)
# ---------------------------------------------------------------------------
def _normalize_diagnostic_zero_correction_interval(
    interval: Optional[Tuple[float, float]],
) -> Optional[Tuple[float, float]]:
    """Validate an optional diagnostic outage-only zero-held-correction interval.

    The hook exists solely for the Gate M ``zero_held_correction_at_outage``
    intervention: for IMU propagation intervals whose endpoint ``t_i`` lies in
    ``(lo, hi]`` the held 6-D correction is treated as zero, while the real
    held correction is preserved/restored outside that interval and during
    active policy updates.  Default ``None`` must leave the production path
    unchanged (the hook branch is never entered and no extra diagnostics keys
    are added).
    """
    if interval is None:
        return None
    if not isinstance(interval, (tuple, list)) or len(interval) != 2:
        raise ValueError("diagnostic_zero_correction_interval_s must be a (lo, hi) pair")
    lo, hi = float(interval[0]), float(interval[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("diagnostic_zero_correction_interval_s bounds must be finite")
    if lo < 0.0 or hi < lo:
        raise ValueError("diagnostic_zero_correction_interval_s requires 0 <= lo <= hi")
    return (lo, hi)


# ---------------------------------------------------------------------------
# Shared driver
# ---------------------------------------------------------------------------
def _run(
    mode: str,
    imu,
    dt_imu: float,
    gnss_pv,
    gnss_valid,
    update_mask,
    policy: Optional[Callable],
    init_state,
    hidden,
    cfg: FilterConfig,
    ref: ReferenceFrame,
    *,
    t_imu=None,
    t_gnss=None,
    gnss_to_imu=None,
    mapping_mode: str = "nearest",
    P_init=None,
    start_imu_index: int = 0,
    store_features: bool = True,
    store_covariance: bool = False,
    diagnostic_zero_correction_interval_s: Optional[Tuple[float, float]] = None,
) -> FilterRunResult:
    if mode not in _STATE_DIM:
        raise ValueError(mode)
    if mode == "learned" and policy is None:
        raise ValueError("run_learned requires a policy callable")
    if mode == "conventional" and policy is not None:
        raise ValueError("conventional mode must not receive a policy (no DNN in conventional path)")
    if dt_imu <= 0:
        raise ValueError("dt_imu must be positive")
    zero_corr_interval = _normalize_diagnostic_zero_correction_interval(
        diagnostic_zero_correction_interval_s
    )
    if zero_corr_interval is not None and mode != "learned":
        raise ValueError(
            "diagnostic_zero_correction_interval_s is only valid for the 9-state learned runner"
        )
    state_dim = _STATE_DIM[mode]

    imu_t = _ensure_batch3(_to_tensor(imu, name="imu"), "imu")
    dtype, device = imu_t.dtype, imu_t.device
    B, T, _ = imu_t.shape
    gnss_t = _ensure_batch3(_to_tensor(gnss_pv, dtype=dtype, device=device, name="gnss_pv"), "gnss_pv")
    if gnss_t.shape[0] != B:
        raise ValueError("gnss_pv batch dimension does not match imu")
    Tg = gnss_t.shape[1]
    valid_t = _ensure_bool2(gnss_valid, B, Tg, device, "gnss_valid")
    finite = torch.isfinite(gnss_t).all(dim=-1)

    # ---- timestamps -------------------------------------------------------
    time_basis = "explicit"
    if t_imu is None:
        t_imu_t = torch.arange(T, dtype=torch.float64) * float(dt_imu)
        time_basis = "inferred_uniform_imu"
    else:
        t_imu_t = _times(t_imu, T, "t_imu")
    if t_gnss is None:
        t_gnss_t = torch.arange(Tg, dtype=torch.float64) / float(cfg.gnss_nominal_rate_hz)
        time_basis = time_basis + "+inferred_uniform_gnss" if time_basis != "explicit" else "inferred_uniform_gnss"
    else:
        t_gnss_t = _times(t_gnss, Tg, "t_gnss")

    # ---- GNSS -> IMU mapping ---------------------------------------------
    if gnss_to_imu is None:
        idx_np, mapped_np, err_np = map_gnss_to_imu(
            t_gnss_t.numpy(),
            t_imu_t.numpy(),
            tolerance_s=cfg.gnss_time_tolerance_s,
            mode=mapping_mode,
        )
        gnss_to_imu_source = "computed"
    else:
        idx_np = np.asarray(gnss_to_imu, dtype=np.int64).reshape(-1)
        if idx_np.size != Tg:
            raise ValueError(f"gnss_to_imu length {idx_np.size} != Tg {Tg}")
        bad = (idx_np < -1) | (idx_np >= T)
        if bad.any():
            raise ValueError("gnss_to_imu contains indices outside [-1, T-1]")
        ti_np = t_imu_t.numpy()
        tg_np = t_gnss_t.numpy()
        mapped_np = np.where(idx_np >= 0, ti_np[np.clip(idx_np, 0, T - 1)], np.nan)
        err_np = np.where(idx_np >= 0, mapped_np - tg_np, np.nan)
        gnss_to_imu_source = "provided"
    gnss_to_imu_t = torch.as_tensor(idx_np, dtype=torch.long)
    mapped_t = torch.as_tensor(mapped_np, dtype=torch.float64)
    err_t = torch.as_tensor(err_np, dtype=torch.float64)

    # ---- update schedule --------------------------------------------------
    if update_mask is None:
        if mode == "learned":
            sched = build_update_schedule(
                t_gnss_t.numpy(), np.ones(Tg, dtype=bool), cfg.update_stride_s
            )
            mask_t = torch.as_tensor(sched, dtype=torch.bool, device=device).unsqueeze(0).expand(B, Tg)
        else:
            mask_t = torch.ones((B, Tg), dtype=torch.bool, device=device)
    else:
        mask_t = _ensure_bool2(update_mask, B, Tg, device, "update_mask")

    # ---- initial state / covariance --------------------------------------
    if start_imu_index < 0 or start_imu_index >= T:
        raise ValueError(f"start_imu_index {start_imu_index} outside [0,{T - 1}]")
    _check_reference(ref, B)
    state0 = _batch_state(init_state, B, dtype, device)
    if mode == "learned" and P_init is not None:
        P_init = _to_tensor(P_init)
        if P_init.shape[-2:] == (15, 15):
            P_init = P_init[..., :9, :9]
    P0 = _batch_P(P_init, B, state_dim, dtype, device)
    if P0 is None:
        if mode == "learned" and not cfg.track_covariance:
            pass
        else:
            p0_cfg = cfg.P0_matrix(state_dim, dtype=dtype, device=device)
            P0 = p0_cfg.unsqueeze(0).expand(B, state_dim, state_dim)
    core = NavFilterCore(cfg, ref, state0, P=P0, mode=mode)

    # ---- event buckets ----------------------------------------------------
    events_by_imu: Dict[int, List[int]] = {}
    idx_cpu = idx_np
    for j in range(Tg):
        i = int(idx_cpu[j])
        if i >= start_imu_index and i < T:
            events_by_imu.setdefault(i, []).append(j)

    # ---- feature infrastructure ------------------------------------------
    window = CnnWindowBuffer((B,), cfg.window_samples, dtype=dtype, device=device)
    history = LstmFeatureHistory((B,), state_dim=9, dtype=dtype, device=device)
    window.append(state_feature_row(core.state, imu_t[:, start_imu_index], ref))

    upd: Dict[str, Any] = {
        "gnss_imu_index": gnss_to_imu_t.detach(),
        "gnss_imu_time": mapped_t.detach(),
        "gnss_time_error": err_t.detach(),
        "active": torch.zeros((B, Tg), dtype=torch.bool, device=device),
        "policy_called": torch.zeros((B, Tg), dtype=torch.bool, device=device),
        "used": torch.zeros((B, Tg), dtype=torch.bool, device=device),
        "gated": torch.zeros((B, Tg), dtype=torch.bool, device=device),
        "xpred": torch.zeros((B, Tg, state_dim), dtype=dtype, device=device),
        "xpost": torch.zeros((B, Tg, state_dim), dtype=dtype, device=device),
        "innovation": torch.zeros((B, Tg, 6), dtype=dtype, device=device),
        "y": torch.zeros((B, Tg, 6), dtype=dtype, device=device),
        "H": torch.zeros((B, Tg, 6, state_dim), dtype=dtype, device=device),
        "gain_used": torch.zeros((B, Tg, state_dim, 6), dtype=dtype, device=device),
        "nis": torch.full((B, Tg), float("nan"), dtype=dtype, device=device),
        "nis_within_gate": torch.zeros((B, Tg), dtype=torch.bool, device=device),
        "policy_called_event": torch.zeros((Tg,), dtype=torch.bool, device=device),
        "gate_threshold": float(core.gate_threshold),
    }
    if mode == "learned":
        upd["correction"] = torch.zeros((B, Tg, 6), dtype=dtype, device=device)
    else:
        upd["correction"] = None

    feats: Optional[Dict[str, Any]] = None
    if store_features:
        feats = {
            "cnn_windows": torch.zeros((B, Tg, cfg.window_samples, 15), dtype=dtype, device=device),
            "features30": torch.zeros((B, Tg, 30), dtype=dtype, device=device),
            "window_samples": int(cfg.window_samples),
        }

    policy_call_count = 0
    policy_call_times: List[float] = []
    states: List[NavState] = []
    p_hist: List[torch.Tensor] = []
    diagnostic_zeroed_imu_indices: List[int] = []

    for i in range(start_imu_index, T):
        if i > start_imu_index:
            # Gate M diagnostic hook: default OFF.  When an interval is supplied,
            # ignore the held correction only for propagation intervals whose
            # endpoint lies in (lo, hi]; the actual held correction is restored
            # immediately so later propagation/updates see the normal value.
            zero_held = False
            if zero_corr_interval is not None:
                lo, hi = zero_corr_interval
                zero_held = lo < float(t_imu_t[i].item()) <= hi
            if zero_held:
                if core.imu_correction is None:
                    raise RuntimeError("diagnostic zero-correction hook requires a held correction")
                held_correction = core.imu_correction
                core.imu_correction = torch.zeros_like(held_correction)
                diagnostic_zeroed_imu_indices.append(i)
                try:
                    core.propagate(imu_t[:, i], dt_imu)
                finally:
                    core.imu_correction = held_correction
            else:
                core.propagate(imu_t[:, i], dt_imu)
            window.append(state_feature_row(core.state, imu_t[:, i], ref))
        # --------------------------------------------------------- GNSS events
        for j in events_by_imu.get(i, []):
            active = valid_t[:, j] & finite[:, j] & mask_t[:, j]
            if not bool(active.any()):
                continue
            z_safe = torch.where(active.unsqueeze(-1), gnss_t[:, j], torch.zeros_like(gnss_t[:, j]))
            info = core.measurement_info(z_safe, imu_raw=imu_t[:, i])
            win = window.window()
            f30 = history.features(info["y"], info["innovation"], state_dim=9)
            active_idx = torch.nonzero(active, as_tuple=False).reshape(-1)
            B_act = int(active_idx.numel())
            gain_full: Optional[torch.Tensor] = None
            corr_full: Optional[torch.Tensor] = None
            if mode == "learned":
                hidden_active = tree_index(hidden, active_idx)
                out = policy(
                    win.index_select(0, active_idx),
                    f30.index_select(0, active_idx),
                    hidden_active,
                )
                gain_act, corr_act, hidden_new_act = _parse_policy_output(
                    out, hidden_active, B_act, state_dim, dtype, device
                )
                hidden = tree_scatter(
                    hidden, active_idx, hidden_new_act, full_batch_size=B
                )
                gain_full = torch.zeros((B, state_dim, 6), dtype=dtype, device=device)
                gain_full.index_copy_(0, active_idx, gain_act)
                corr_full = core.imu_correction.clone()
                corr_full.index_copy_(0, active_idx, corr_act)
                policy_call_count += 1
                policy_call_times.append(float(t_imu_t[i].item()))
                upd["policy_called_event"][j] = True

            out = core.apply_update(
                info, gain=gain_full, imu_correction=corr_full, active_mask=active
            )
            # diagnostics (detached snapshots; the live graph stays in core/history)
            upd["active"][:, j] = active
            upd["used"][:, j] = out["used"]
            upd["gated"][:, j] = out["gated"]
            upd["xpred"][:, j] = out["xpred"].detach()
            upd["xpost"][:, j] = out["xpost"].detach()
            upd["innovation"][:, j] = out["innovation"].detach()
            upd["y"][:, j] = info["y"].detach()
            upd["H"][:, j] = out["H"].detach()
            upd["gain_used"][:, j] = out["gain"].detach()
            if info["nis"] is not None:
                upd["nis"][:, j] = info["nis"].detach()
                upd["nis_within_gate"][:, j] = info["nis_within_gate"].detach()
            if mode == "learned":
                upd["policy_called"][:, j] = active
                if out["correction"] is not None:
                    upd["correction"][:, j] = out["correction"].detach()
                else:
                    upd["correction"][:, j] = corr_full.detach()
            if store_features:
                feats["features30"][:, j, :] = torch.where(
                    active.unsqueeze(-1), f30.detach(), feats["features30"][:, j, :]
                )
                feats["cnn_windows"][:, j] = torch.where(
                    active.reshape(B, 1, 1), win.detach(), feats["cnn_windows"][:, j]
                )
            # causal history for active samples only
            history.update(active, out["xpost"], out["xpred"], info["y"], state_dim=9)

        states.append(core.state)
        if store_covariance and core.P is not None:
            p_hist.append(core.P.detach())

    if zero_corr_interval is not None:
        lo, hi = zero_corr_interval
        calls_in_outage = [t for t in policy_call_times if lo <= t < hi]
        if calls_in_outage:
            raise RuntimeError(
                "diagnostic zero-held-correction precondition failed: policy was called at "
                f"{calls_in_outage} inside outage interval [{lo}, {hi}); no policy calls are allowed there"
            )
        upd["diagnostic_zero_correction_interval_s"] = torch.tensor(
            [lo, hi], dtype=torch.float64
        )
        upd["diagnostic_zeroed_imu_indices"] = torch.tensor(
            diagnostic_zeroed_imu_indices, dtype=torch.long
        )

    # ---- stack trajectory -------------------------------------------------
    p_ned = torch.stack([s.position_ned(ref) for s in states], dim=1)
    v_ned = torch.stack([s.v for s in states], dim=1)
    euler = torch.stack(
        [torch.stack(s.euler_zyx(), dim=-1) for s in states], dim=1
    )
    q_nb = torch.stack([s.q for s in states], dim=1)
    lat = torch.stack([s.lat for s in states], dim=1)
    lon = torch.stack([s.lon for s in states], dim=1)
    h = torch.stack([s.h for s in states], dim=1)
    if states[0].b_a is not None:
        b_a = torch.stack([s.b_a for s in states], dim=1)
        b_g = torch.stack([s.b_g for s in states], dim=1)
    else:
        b_a = None
        b_g = None
    P_hist = torch.stack(p_hist, dim=1) if store_covariance and p_hist else None
    P_final = core.P.detach() if core.P is not None else None

    return FilterRunResult(
        mode=mode,
        state_dim=state_dim,
        t_imu=t_imu_t[start_imu_index:].detach(),
        t_gnss=t_gnss_t.detach(),
        start_imu_index=int(start_imu_index),
        gnss_to_imu=gnss_to_imu_t.detach(),
        gnss_imu_time=mapped_t.detach(),
        gnss_time_error=err_t.detach(),
        p_ned=p_ned,
        v_ned=v_ned,
        euler=euler,
        q_nb=q_nb,
        lat=lat,
        lon=lon,
        h=h,
        b_a=b_a,
        b_g=b_g,
        P_hist=P_hist,
        P_final=P_final,
        updates=upd,
        features=feats,
        init_state=init_state,
        hidden=hidden,
        policy_call_count=policy_call_count,
        policy_call_times=policy_call_times,
        policy_calls_per_sample=upd["policy_called"].sum(dim=-1) if mode == "learned" else None,
        time_basis=time_basis,
        mapping_mode=mapping_mode,
        gnss_to_imu_source=gnss_to_imu_source,
    )


# ---------------------------------------------------------------------------
# Public drivers
# ---------------------------------------------------------------------------
def run_conventional(
    imu,
    dt_imu: float,
    gnss_pv,
    gnss_valid,
    update_mask,
    init_state,
    cfg: FilterConfig,
    ref: ReferenceFrame,
    *,
    t_imu=None,
    t_gnss=None,
    gnss_to_imu=None,
    mapping_mode: str = "nearest",
    P_init=None,
    start_imu_index: int = 0,
    store_features: bool = True,
    store_covariance: bool = False,
) -> FilterRunResult:
    """Conventional 15-state closed-loop filter, run under ``torch.no_grad()``."""
    with torch.no_grad():
        return _run(
            "conventional", imu, dt_imu, gnss_pv, gnss_valid, update_mask, None,
            init_state, None, cfg, ref,
            t_imu=t_imu, t_gnss=t_gnss, gnss_to_imu=gnss_to_imu,
            mapping_mode=mapping_mode, P_init=P_init, start_imu_index=start_imu_index,
            store_features=store_features, store_covariance=store_covariance,
        )


def run_learned(
    imu,
    dt_imu: float,
    gnss_pv,
    gnss_valid,
    update_mask,
    policy: Callable,
    init_state,
    hidden,
    cfg: FilterConfig,
    ref: ReferenceFrame,
    *,
    t_imu=None,
    t_gnss=None,
    gnss_to_imu=None,
    mapping_mode: str = "nearest",
    P_init=None,
    start_imu_index: int = 0,
    store_features: bool = True,
    store_covariance: bool = False,
    diagnostic_zero_correction_interval_s: Optional[Tuple[float, float]] = None,
) -> FilterRunResult:
    """Differentiable 9-state learned filter with an external policy.

    ``policy(cnn_window(B_a,M,15), features30(B_a,30), hidden)`` must return
    ``(gain(B_a,9,6), imu_correction(B_a,6), hidden_new)`` and is called only
    for active samples at active GNSS events.

    ``diagnostic_zero_correction_interval_s`` is a Gate M-only, default-OFF
    diagnostic hook (never used by Gate V): when ``(lo, hi)`` is supplied, the
    held correction is treated as zero only for propagation intervals whose
    endpoint lies in ``(lo, hi]``; the held value is restored immediately and
    no policy calls are permitted inside ``[lo, hi)``.  Passing ``None`` is
    byte-identical to the production path.
    """
    return _run(
        "learned", imu, dt_imu, gnss_pv, gnss_valid, update_mask, policy,
        init_state, hidden, cfg, ref,
        t_imu=t_imu, t_gnss=t_gnss, gnss_to_imu=gnss_to_imu,
        mapping_mode=mapping_mode, P_init=P_init, start_imu_index=start_imu_index,
        store_features=store_features, store_covariance=store_covariance,
        diagnostic_zero_correction_interval_s=diagnostic_zero_correction_interval_s,
    )


__all__ = ["FilterRunResult", "run_conventional", "run_learned"]
