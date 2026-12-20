"""Training/validation trajectory pools for the DLKF, built from the nav simulator.

Only the shared navigation simulator and API are used; no mechanisation or
filtering is duplicated here.  Reference PVA is carried alongside each sample
for the loss/metrics only and is never passed to the policy or to the filter
runner.

Training windows
---------------
The paper uses truncated 1-2 min sub-trajectories.  Each training sample here
is a window of ``length_s`` from the shared 300 s mixed template, simulated
directly with ``dlkf.nav.simulate`` and the frozen ADIS16465-class profile (the
D029 per-seed turn-on bias draw comes from the simulator).  To keep the
data-only initial alignment meaningful for a window that starts mid-motion, a
training window with start time ``s >= 1 s`` is simulated as ``length + 1 s``
starting at ``s - 1``; the first second is used only as the alignment history of
``align_gnss_aided`` (no reference data), and the returned sample is the last
``length`` seconds rebased to t=0.  Windows starting at t=0 have no history
(same as the production/verification path at sequence start).  Validation
windows start at t=0 and therefore match the production/verification alignment.

Outages and update strides are *not* baked into the simulated measurements;
the training/evaluation code applies them through the runner's ``gnss_valid``
and ``update_mask`` arguments.  The parent simulator configuration here has no
outage, and GNSS noise/IMU noise are generated exactly as for verification
(with the same profile).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from dlkf.nav.alignment import align_gnss_aided
from dlkf.nav.config import FilterConfig, SimConfig
from dlkf.nav.simulator import simulate
from dlkf.nav.state import NavState, ReferenceFrame

from .config import resolve_repo_path, validate_seed_policy

MIXED_TEMPLATE_DURATION_S = 300.0


@dataclass
class TrajectorySample:
    role: str
    geometry_seed: int
    trial_seed: int
    start_time_s: float
    length_s: float
    imu: np.ndarray  # (T,6)
    gnss_pv: np.ndarray  # (Tg,6), raw GNSS PV, no outage NaNs
    gnss_valid: np.ndarray  # (Tg,) bool
    t_imu: np.ndarray  # (T,)
    t_gnss: np.ndarray  # (Tg,)
    truth_p_ned: np.ndarray  # (T,3) at IMU epochs
    truth_v_ned: np.ndarray
    truth_q: np.ndarray  # (T,4) scalar-first
    init_state: NavState  # data-only alignment result at slice start
    reference: ReferenceFrame
    alignment: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryPool:
    role: str
    length_s: float
    samples: List[TrajectorySample]
    start_mode: str
    start_rng_seed: Optional[int]
    alignment_history_s: float
    imu_rate_hz: float
    gnss_rate_hz: float

    def __len__(self) -> int:
        return len(self.samples)

    def seeds(self) -> Dict[str, List[int]]:
        return {
            "geometry_seeds": [s.geometry_seed for s in self.samples],
            "trial_seeds": [s.trial_seed for s in self.samples],
            "start_times_s": [float(s.start_time_s) for s in self.samples],
        }


def _alignment_history_s(filter_cfg: FilterConfig, gnss_rate_hz: float) -> float:
    """Alignment history rounded up to a whole GNSS interval (>= one GNSS epoch)."""
    raw = max(float(filter_cfg.alignment_static_window_s), 1.0)
    step = 1.0 / float(gnss_rate_hz)
    n = int(math.ceil(raw / step - 1e-12))
    return n * step


def _seed_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), 2]))


def sample_start_times(
    num_samples: int,
    length_s: float,
    *,
    start_mode: str,
    start0_fraction: float,
    rng_seed: Optional[int],
    template_duration_s: float = MIXED_TEMPLATE_DURATION_S,
) -> List[float]:
    """Deterministic slice starts (whole seconds) within the mixed template."""
    if length_s > template_duration_s:
        raise ValueError("length_s exceeds the mixed template duration")
    max_start = int(math.floor(template_duration_s - length_s))
    if max_start < 1:
        raise ValueError("no mid-trajectory start available for this length")
    if start_mode == "zero":
        return [0.0] * int(num_samples)
    if rng_seed is None:
        raise ValueError(f"start_rng_seed is required for start_mode {start_mode!r}")
    rng = _seed_rng(int(rng_seed))
    starts: List[float] = []
    for _ in range(int(num_samples)):
        use_zero = False
        if start_mode == "mixed":
            use_zero = bool(rng.random() < float(start0_fraction))
        elif start_mode != "random":
            raise ValueError(f"unknown start_mode {start_mode!r}")
        if use_zero:
            starts.append(0.0)
        else:
            starts.append(float(int(rng.integers(1, max_start + 1))))
    return starts


def _slice_sim_dataset(
    ds,
    *,
    pad_s: float,
    length_s: float,
    geometry_seed: int,
    trial_seed: int,
    start_time_s: float,
) -> TrajectorySample:
    rate_imu = float(ds.imu_rate_hz)
    rate_gnss = float(ds.gnss_rate_hz)
    dt_imu = ds.dt_imu
    i0 = int(round(pad_s / dt_imu))
    g0 = int(round(pad_s / dt_gnss)) if (dt_gnss := 1.0 / rate_gnss) else 0
    T_i = int(round(length_s * rate_imu)) + 1
    T_g = int(round(length_s * rate_gnss)) + 1
    if i0 + T_i > ds.t_imu.size or g0 + T_g > ds.t_gnss.size:
        raise ValueError("requested slice exceeds simulated dataset")
    t_imu = (ds.t_imu[i0 : i0 + T_i] - pad_s).astype(float)
    t_gnss = (ds.t_gnss[g0 : g0 + T_g] - pad_s).astype(float)
    if abs(t_imu[0]) > 1e-9 or abs(t_gnss[0]) > 1e-9:
        raise ValueError("slice time axis does not start at zero")
    return TrajectorySample(
        role="",
        geometry_seed=int(geometry_seed),
        trial_seed=int(trial_seed),
        start_time_s=float(start_time_s),
        length_s=float(length_s),
        imu=np.asarray(ds.imu_raw[i0 : i0 + T_i], dtype=np.float64).copy(),
        gnss_pv=np.asarray(ds.gnss_pv[g0 : g0 + T_g], dtype=np.float64).copy(),
        gnss_valid=np.asarray(ds.gnss_valid[g0 : g0 + T_g], dtype=bool).copy(),
        t_imu=t_imu,
        t_gnss=t_gnss,
        truth_p_ned=np.asarray(ds.truth_p_ned_imu[i0 : i0 + T_i], dtype=np.float64).copy(),
        truth_v_ned=np.asarray(ds.truth_v_ned_imu[i0 : i0 + T_i], dtype=np.float64).copy(),
        truth_q=np.asarray(ds.truth_q_imu[i0 : i0 + T_i], dtype=np.float64).copy(),
        init_state=None,  # type: ignore[arg-type]
        reference=ds.reference,
        alignment={},
        metadata={},
    )


def make_trajectory_sample(
    sim_cfg: SimConfig,
    filter_cfg: FilterConfig,
    *,
    role: str,
    geometry_seed: int,
    trial_seed: int,
    start_time_s: float,
    length_s: float,
    alignment_history_s: float,
) -> TrajectorySample:
    """Simulate and align one window (data-only alignment; no reference input)."""
    start_time_s = float(start_time_s)
    length_s = float(length_s)
    if start_time_s < 0:
        raise ValueError("start_time_s must be non-negative")
    if start_time_s == 0.0:
        pad = 0.0
    else:
        if start_time_s < alignment_history_s:
            raise ValueError(
                "a mid-trajectory start requires start_time_s >= alignment_history_s "
                f"({start_time_s} < {alignment_history_s})"
            )
        pad = float(alignment_history_s)
    start_abs = start_time_s - pad
    duration = length_s + pad
    if start_abs + duration > MIXED_TEMPLATE_DURATION_S + 1e-9 and sim_cfg.trajectory.scenario == "mixed":
        raise ValueError(
            f"window [{start_time_s}, {start_time_s + length_s}] exceeds the mixed template"
        )
    cfg = copy.deepcopy(sim_cfg)
    cfg.trajectory.start_time_s = float(start_abs)
    cfg.trajectory.duration_s = float(duration)
    cfg.gnss.outages = []  # outages are applied by the training/eval masks, not the simulator
    ds = simulate(cfg, seed=int(trial_seed), geometry_seed=int(geometry_seed))
    sample = _slice_sim_dataset(
        ds,
        pad_s=pad,
        length_s=length_s,
        geometry_seed=geometry_seed,
        trial_seed=trial_seed,
        start_time_s=start_time_s,
    )
    if not bool(sample.gnss_valid.all()):
        raise ValueError("parent GNSS valid mask should be all true (no outages configured)")

    # Data-only alignment at the window start.  For a mid-trajectory window the
    # preceding `pad` seconds of IMU and the GNSS epoch at the window start are
    # used; for t=0 only the instantaneous IMU sample exists (production path).
    if pad > 0.0:
        i_end = int(round(pad / ds.dt_imu))
        g_at = int(round(pad * float(ds.gnss_rate_hz)))
        init = align_gnss_aided(
            ds.imu_raw[: i_end + 1],
            ds.dt_imu,
            ds.gnss_pv[g_at : g_at + 1],
            ds.gnss_valid[g_at : g_at + 1],
            ds.t_gnss[g_at : g_at + 1],
            ds.reference,
            filter_cfg,
            t_imu=ds.t_imu[: i_end + 1],
        )
    else:
        init = align_gnss_aided(
            ds.imu_raw[:1],
            ds.dt_imu,
            ds.gnss_pv[:1],
            ds.gnss_valid[:1],
            ds.t_gnss[:1],
            ds.reference,
            filter_cfg,
            t_imu=ds.t_imu[:1],
        )
    # The alignment result must be evaluated at the window start epoch.
    if int(init.imu_index) != (i_end if pad > 0.0 else 0):
        raise RuntimeError("alignment returned an unexpected IMU epoch")
    sample.role = role
    sample.init_state = init.state
    sample.alignment = dict(init.diagnostics)
    sample.metadata = {
        "geometry_seed": int(geometry_seed),
        "trial_seed": int(trial_seed),
        "start_time_s": float(start_time_s),
        "length_s": float(length_s),
        "alignment_history_s": float(pad),
        "imu_rate_hz": float(ds.imu_rate_hz),
        "gnss_rate_hz": float(ds.gnss_rate_hz),
        "imu_profile": ds.imu_profile.name,
        "scenario": ds.scenario,
        "simulate_seed": int(ds.seed),
        "simulate_geometry_seed": int(ds.geometry_seed),
    }
    return sample


def build_trajectory_pool(
    sim_cfg: SimConfig,
    filter_cfg: FilterConfig,
    *,
    role: str,
    geometry_seeds: Sequence[int],
    trial_seeds: Sequence[int],
    length_s: float,
    start_mode: str = "zero",
    start0_fraction: float = 0.0,
    start_rng_seed: Optional[int] = None,
    alignment_history_s: Optional[float] = None,
    progress: Optional[Any] = None,
) -> TrajectoryPool:
    """Build a list of simulated/aligned windows with validated seeds."""
    validate_seed_policy(role, geometry_seeds, trial_seeds)
    if role == "validation" and start_mode != "zero":
        raise ValueError("validation windows must start at t=0 (production/verification alignment)")
    rate_imu = float(sim_cfg.imu_rate_hz)
    rate_gnss = float(sim_cfg.gnss.rate_hz)
    hist = float(alignment_history_s) if alignment_history_s is not None else _alignment_history_s(filter_cfg, rate_gnss)
    starts = sample_start_times(
        len(geometry_seeds),
        float(length_s),
        start_mode=start_mode,
        start0_fraction=start0_fraction,
        rng_seed=start_rng_seed,
        template_duration_s=(MIXED_TEMPLATE_DURATION_S if sim_cfg.trajectory.scenario == "mixed" else float(length_s)),
    )
    samples: List[TrajectorySample] = []
    for i, (g, t, s) in enumerate(zip(geometry_seeds, trial_seeds, starts)):
        sample = make_trajectory_sample(
            sim_cfg,
            filter_cfg,
            role=role,
            geometry_seed=int(g),
            trial_seed=int(t),
            start_time_s=float(s),
            length_s=float(length_s),
            alignment_history_s=hist,
        )
        samples.append(sample)
        if progress is not None:
            progress(i + 1, len(geometry_seeds), sample)
    return TrajectoryPool(
        role=role,
        length_s=float(length_s),
        samples=samples,
        start_mode=start_mode,
        start_rng_seed=None if start_rng_seed is None else int(start_rng_seed),
        alignment_history_s=hist,
        imu_rate_hz=rate_imu,
        gnss_rate_hz=rate_gnss,
    )


def _stack_named(samples: Sequence[TrajectorySample], indices: Sequence[int], T: int, Tg: int) -> Dict[str, Any]:
    sel = [samples[i] for i in indices]
    s0 = sel[0]
    for s in sel[1:]:
        if s.imu.shape[1] != s0.imu.shape[1] or s.gnss_pv.shape[1] != s0.gnss_pv.shape[1]:
            raise ValueError("cannot batch samples with different channel shapes")
    first_t_imu = np.asarray(s0.t_imu[:T], dtype=np.float64)
    first_t_gnss = np.asarray(s0.t_gnss[:Tg], dtype=np.float64)
    for s in sel[1:]:
        if not np.allclose(s.t_imu[:T], first_t_imu, atol=1e-12, rtol=0.0):
            raise ValueError("batched samples have different IMU time axes")
        if not np.allclose(s.t_gnss[:Tg], first_t_gnss, atol=1e-12, rtol=0.0):
            raise ValueError("batched samples have different GNSS time axes")
    ref0 = s0.reference
    for s in sel[1:]:
        r = s.reference
        if not (
            abs(float(r.lat0_rad) - float(ref0.lat0_rad)) < 1e-12
            and abs(float(r.lon0_rad) - float(ref0.lon0_rad)) < 1e-12
            and abs(float(r.h0) - float(ref0.h0)) < 1e-9
        ):
            raise ValueError("batched samples have different reference origins")

    def arr(name: str, n_t: int) -> torch.Tensor:
        a = np.stack([np.asarray(getattr(s, name)[:n_t], dtype=np.float64) for s in sel], axis=0)
        return torch.from_numpy(a)

    imu = torch.from_numpy(np.stack([np.asarray(s.imu[:T], dtype=np.float64) for s in sel], axis=0))
    gnss = torch.from_numpy(np.stack([np.asarray(s.gnss_pv[:Tg], dtype=np.float64) for s in sel], axis=0))
    valid = torch.from_numpy(np.stack([np.asarray(s.gnss_valid[:Tg], dtype=bool) for s in sel], axis=0))

    def stack_state(attr: str) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(getattr(s.init_state, attr), dtype=torch.float64) for s in sel]
        )

    init_state = NavState(
        lat=stack_state("lat"),
        lon=stack_state("lon"),
        h=stack_state("h"),
        v=stack_state("v"),
        q=stack_state("q"),
        b_a=None,
        b_g=None,
    )
    return {
        "imu": imu,
        "gnss_pv": gnss,
        "gnss_valid": valid,
        "t_imu": torch.from_numpy(first_t_imu),
        "t_gnss": torch.from_numpy(first_t_gnss),
        "truth_p": arr("truth_p_ned", T),
        "truth_v": arr("truth_v_ned", T),
        "truth_q": arr("truth_q", T),
        "init_state": init_state,
        "reference": ref0,
        "dt_imu": float(first_t_imu[1] - first_t_imu[0]),
        "dt_gnss": float(first_t_gnss[1] - first_t_gnss[0]),
        "geometry_seeds": [int(s.geometry_seed) for s in sel],
        "trial_seeds": [int(s.trial_seed) for s in sel],
        "start_times_s": [float(s.start_time_s) for s in sel],
        "indices": [int(i) for i in indices],
        "length_s": float(T - 1) / (float(sel[0].metadata.get("imu_rate_hz", 50.0))),
        "n_imu": int(T),
        "n_gnss": int(Tg),
    }


def gather_batch(
    pool: TrajectoryPool,
    indices: Sequence[int],
    length_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Stack pool samples into batch-first tensors (CPU float64)."""
    if length_s is None:
        length_s = pool.length_s
    length_s = float(length_s)
    if length_s <= 0 or length_s > pool.length_s + 1e-9:
        raise ValueError(f"length_s {length_s} outside (0, {pool.length_s}]")
    T = int(round(length_s * pool.imu_rate_hz)) + 1
    Tg = int(round(length_s * pool.gnss_rate_hz)) + 1
    out = _stack_named(pool.samples, indices, T, Tg)
    return out


__all__ = [
    "TrajectorySample",
    "TrajectoryPool",
    "sample_start_times",
    "make_trajectory_sample",
    "build_trajectory_pool",
    "gather_batch",
    "MIXED_TEMPLATE_DURATION_S",
]
