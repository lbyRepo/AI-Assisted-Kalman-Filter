"""GNSS-to-IMU epoch mapping, outage masks, update-stride schedules and slicing."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from .data import SimDataset


def map_gnss_to_imu(
    t_gnss,
    t_imu,
    tolerance_s: Optional[float] = None,
    mode: str = "nearest",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map every GNSS epoch to an IMU-state index.

    Returns ``(index, mapped_time, time_error)``; index is -1 when the GNSS
    timestamp lies outside the IMU time axis or further than ``tolerance_s``
    from the selected IMU epoch.  No interpolation is performed.

    mode="nearest" (default): nearest IMU epoch.  mode="ceil": first IMU epoch
    at or after the GNSS timestamp (causal bracketing rule).
    """
    tg = np.atleast_1d(np.asarray(t_gnss, dtype=float))
    ti = np.asarray(t_imu, dtype=float)
    n = ti.size
    idx = np.full(tg.size, -1, dtype=np.int64)
    if n == 0:
        return idx, np.full(tg.size, np.nan), np.full(tg.size, np.nan)
    if mode == "nearest":
        pos = np.searchsorted(ti, tg, side="left")
        right = np.clip(pos, 0, n - 1)
        left = np.clip(pos - 1, 0, n - 1)
        d_right = np.abs(ti[right] - tg)
        d_left = np.abs(ti[left] - tg)
        choose_right = d_right < d_left  # tie -> earlier epoch (left)
        selected = np.where(choose_right, right, left)
    elif mode == "ceil":
        pos = np.searchsorted(ti, tg, side="left")
        selected = np.clip(pos, 0, n - 1)
    else:
        raise ValueError(f"unknown mapping mode {mode!r}")
    err = ti[selected] - tg
    ok = (tg >= ti[0] - 1e-9) & (tg <= ti[-1] + 1e-9)
    if tolerance_s is not None:
        ok &= np.abs(err) <= float(tolerance_s) + 1e-12
    idx[ok] = selected[ok]
    mapped = np.where(idx >= 0, ti[np.clip(idx, 0, n - 1)], np.nan)
    err_out = np.where(idx >= 0, err, np.nan)
    return idx, mapped, err_out


def build_outage_mask(t, intervals: Sequence[Sequence[float]]) -> np.ndarray:
    """Boolean valid mask: True outside all half-open outage intervals [a, b)."""
    t = np.asarray(t, dtype=float)
    valid = np.ones(t.size, dtype=bool)
    for seg in intervals:
        a, b = float(seg[0]), float(seg[1])
        if b < a:
            raise ValueError("outage interval end before start")
        valid &= ~((t >= a) & (t < b))
    return valid


def build_update_schedule(
    t_gnss,
    gnss_valid,
    stride_s: Optional[float],
    *,
    t0: Optional[float] = None,
    tolerance_s: float = 1e-6,
) -> np.ndarray:
    """Scheduled update mask on the GNSS epoch grid.

    ``stride_s`` None or <= 0 selects every valid GNSS epoch (no reduced
    schedule).  Otherwise an epoch is selected when its timestamp lies within
    ``tolerance_s`` of ``t0 + n*stride_s`` and GNSS is valid.  On uniform GNSS
    grids this selects every stride-th epoch; on irregular real-data grids the
    caller should pass an explicit mask (or stride None) rather than rely on
    grid coincidence.
    """
    tg = np.atleast_1d(np.asarray(t_gnss, dtype=float))
    valid = np.asarray(gnss_valid, dtype=bool)
    if valid.shape != tg.shape:
        raise ValueError("gnss_valid and t_gnss shapes differ")
    if stride_s is None or float(stride_s) <= 0.0:
        return valid.copy()
    stride = float(stride_s)
    anchor = float(tg[0] if t0 is None else t0)
    n = np.round((tg - anchor) / stride)
    scheduled = np.abs(tg - (anchor + n * stride)) <= tolerance_s
    return valid & scheduled


def sample_training_outages(
    rng: np.random.Generator,
    duration_s: float,
    *,
    duration_range: Tuple[float, float] = (10.0, 30.0),
    count: int = 1,
    start_margin_s: float = 10.0,
    end_margin_s: float = 5.0,
) -> List[List[float]]:
    """Sample non-overlapping random outage intervals for a training window."""
    duration_s = float(duration_s)
    lo, hi = float(duration_range[0]), float(duration_range[1])
    if lo <= 0 or hi < lo:
        raise ValueError("invalid outage duration range")
    if count <= 0:
        return []
    durations = rng.uniform(lo, hi, size=count)
    total = float(durations.sum())
    available = duration_s - start_margin_s - end_margin_s
    if total > available + 1e-9:
        raise ValueError("outages do not fit in the requested window with margins")
    # place intervals sequentially with random gaps in the available span
    slack = available - total
    gaps = rng.dirichlet(np.ones(count + 1)) * slack if count > 0 else np.array([0.0])
    out: List[List[float]] = []
    t = start_margin_s + float(gaps[0])
    for i, d in enumerate(durations):
        out.append([t, t + float(d)])
        t += float(d) + float(gaps[i + 1])
    return out


def slice_subtrajectories(
    dataset: SimDataset,
    length_s: float,
    *,
    starts_s: Optional[Sequence[float]] = None,
    n_random: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> List[SimDataset]:
    """Cut sub-trajectories from a parent sequence (times rebased to 0).

    The parent's reference origin and IMU/GNSS noise realisations are kept;
    position features are relative to the parent's per-sequence origin.  The
    IMU interval convention is preserved: the first IMU sample of a slice is the
    parent sample at the slice start epoch (not propagated), and later samples
    are used for the intervals ending at their timestamps.  Outage intervals are
    clipped and rebased; a slice that starts inside an outage carries that
    outage.
    """
    duration = float(dataset.t_truth[-1])
    length = float(length_s)
    if length <= 0 or length > duration + 1e-9:
        raise ValueError("length_s must be in (0, parent duration]")
    if starts_s is not None:
        starts = [float(x) for x in starts_s]
    elif n_random is not None:
        if rng is None:
            raise ValueError("rng is required when n_random is used")
        if n_random <= 0:
            return []
        starts = list(rng.uniform(0.0, duration - length, size=n_random))
    else:
        starts = list(np.arange(0.0, duration - length + 1e-9, length))
    out: List[SimDataset] = []
    for start in starts:
        if start < -1e-9 or start + length > duration + 1e-9:
            raise ValueError(f"slice start {start} does not fit in parent duration {duration}")
        end = start + length
        dt_truth = dataset.dt_truth
        dt_imu = dataset.dt_imu
        # time masks (inclusive endpoints)
        mt = (dataset.t_truth >= start - 1e-9) & (dataset.t_truth <= end + 1e-9)
        mi = (dataset.t_imu >= start - 1e-9) & (dataset.t_imu <= end + 1e-9)
        mg = (dataset.t_gnss >= start - 1e-9) & (dataset.t_gnss <= end + 1e-9)
        if mt.sum() < 2 or mi.sum() < 2 or mg.sum() < 1:
            raise ValueError("slice has too few samples")

        def sl(a):
            return a[mt]

        def sil(a):
            return a[mi]

        def sg(a):
            return a[mg]

        outage_new = []
        for a, b in dataset.outage_intervals:
            a2, b2 = max(float(a), start), min(float(b), end)
            if b2 > a2:
                outage_new.append([a2 - start, b2 - start])
        metadata = dict(dataset.metadata)
        metadata["slice"] = {"parent_seed": dataset.seed, "parent_geometry_seed": dataset.geometry_seed,
                             "start_s": start, "length_s": length}
        new = SimDataset(
            t_truth=sl(dataset.t_truth) - start,
            t_imu=sil(dataset.t_imu) - start,
            t_gnss=sg(dataset.t_gnss) - start,
            truth_lat=sl(dataset.truth_lat),
            truth_lon=sl(dataset.truth_lon),
            truth_h=sl(dataset.truth_h),
            truth_p_ned=sl(dataset.truth_p_ned),
            truth_v_ned=sl(dataset.truth_v_ned),
            truth_euler=sl(dataset.truth_euler),
            truth_q=sl(dataset.truth_q),
            truth_lat_imu=sil(dataset.truth_lat_imu),
            truth_lon_imu=sil(dataset.truth_lon_imu),
            truth_h_imu=sil(dataset.truth_h_imu),
            truth_p_ned_imu=sil(dataset.truth_p_ned_imu),
            truth_v_ned_imu=sil(dataset.truth_v_ned_imu),
            truth_euler_imu=sil(dataset.truth_euler_imu),
            truth_q_imu=sil(dataset.truth_q_imu),
            truth_lat_gnss=sg(dataset.truth_lat_gnss),
            truth_lon_gnss=sg(dataset.truth_lon_gnss),
            truth_h_gnss=sg(dataset.truth_h_gnss),
            truth_p_ned_gnss=sg(dataset.truth_p_ned_gnss),
            truth_v_ned_gnss=sg(dataset.truth_v_ned_gnss),
            truth_euler_gnss=sg(dataset.truth_euler_gnss),
            truth_omega_eb_gnss=sg(dataset.truth_omega_eb_gnss),
            imu_ideal=sil(dataset.imu_ideal),
            imu_raw=sil(dataset.imu_raw),
            bias_a_total=sil(dataset.bias_a_total),
            bias_g_total=sil(dataset.bias_g_total),
            bias_a_gm=sil(dataset.bias_a_gm),
            bias_g_gm=sil(dataset.bias_g_gm),
            bias_a_step=sil(dataset.bias_a_step),
            bias_g_step=sil(dataset.bias_g_step),
            bias_a_const=sil(dataset.bias_a_const),
            bias_g_const=sil(dataset.bias_g_const),
            gnss_pv=sg(dataset.gnss_pv),
            gnss_pv_true=sg(dataset.gnss_pv_true),
            gnss_valid=sg(dataset.gnss_valid),
            gnss_outlier=sg(dataset.gnss_outlier),
            gnss_noise=sg(dataset.gnss_noise),
            reference=dataset.reference,
            imu_profile=dataset.imu_profile,
            outage_intervals=outage_new,
            lever_arm_body=list(dataset.lever_arm_body),
            imu_rate_hz=dataset.imu_rate_hz,
            gnss_rate_hz=dataset.gnss_rate_hz,
            truth_rate_hz=dataset.truth_rate_hz,
            seed=dataset.seed,
            geometry_seed=dataset.geometry_seed,
            scenario=dataset.scenario,
            metadata=metadata,
        )
        out.append(new)
    return out


__all__ = [
    "map_gnss_to_imu",
    "build_outage_mask",
    "build_update_schedule",
    "sample_training_outages",
    "slice_subtrajectories",
]
