"""Allan deviation and IMU noise-parameter recovery helpers (NumPy).

Time-domain Allan analysis definition used here: for a rate/acceleration series
sampled at ``dt``, the overlapping Allan deviation at averaging time
``tau = m*dt`` is computed from all contiguous m-sample averages.  For white
noise with one-sided density N (equivalently ARW/VRW in rad/sqrt(s) or
m/s/sqrt(s)), ``sigma_A(tau) = N / sqrt(tau)``.  The simulated Gauss-Markov bias
is interpreted through its stationary 1-sigma and correlation time (see
docs/nav_imu_profiles.md).
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

# For sigma_A^2 = (C/tau)(1 - ...) of a first-order Gauss-Markov process, the
# Allan deviation peaks at tau ~= 1.89*tau_c with value ~= 0.664*sigma_GМ.
GM_PEAK_FACTOR = 0.664
GM_PEAK_TAU_FACTOR = 1.89


def allan_deviation(
    x: np.ndarray, dt: float, m_values: Optional[Iterable[int]] = None, overlap: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Overlapping (default) or non-overlapping Allan deviation.

    ``x`` may be (N,) or (N, K); returns ``tau (M,)`` and ``adev (M,)`` or
    ``(M, K)``.  Averaging factors m with 2m > N are skipped.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
        squeeze = True
    elif arr.ndim == 2:
        squeeze = False
    else:
        raise ValueError("x must be (N,) or (N,K)")
    n = arr.shape[0]
    if m_values is None:
        m_values = _default_m_values(n)
    m_values = [int(m) for m in m_values if 2 <= m <= n // 2]
    taus, adevs = [], []
    for m in m_values:
        dur = int(2 * m)
        if overlap:
            # cluster averages over all contiguous windows via cumulative sums
            cs = np.concatenate([np.zeros((1, arr.shape[1])), np.cumsum(arr, axis=0)], axis=0)
            a = (cs[m:] - cs[:-m]) / m  # (n-m+1, K)
            d = a[m:] - a[:-m]  # (n-2m+1, K)
            var = np.sum(d * d, axis=0) / (2.0 * d.shape[0])
        else:
            n_blocks = n // m
            blocks = arr[: n_blocks * m].reshape(n_blocks, m, arr.shape[1]).mean(axis=1)
            d = np.diff(blocks, axis=0)
            var = np.sum(d * d, axis=0) / (2.0 * d.shape[0])
        taus.append(m * dt)
        adevs.append(np.sqrt(np.maximum(var, 0.0)))
    taus_arr = np.asarray(taus, dtype=float)
    adev_arr = np.asarray(adevs, dtype=float)
    if squeeze:
        adev_arr = adev_arr[:, 0]
    return taus_arr, adev_arr


def _default_m_values(n: int) -> list[int]:
    mmax = max(2, n // 4)
    ks = np.arange(0.0, np.log2(mmax) + 1e-9, 0.5)
    ms = np.unique(np.floor(2.0 ** ks).astype(int))
    ms = ms[(ms >= 2) & (ms <= mmax)]
    return ms.tolist()


def estimate_arw(
    taus: np.ndarray, adev: np.ndarray, tau_min: float = 0.5, tau_max: float = 5.0
) -> float:
    """Estimate white-noise density N from the small-tau region: median(adev*sqrt(tau))."""
    sel = (taus >= tau_min) & (taus <= tau_max)
    if not np.any(sel):
        raise ValueError("no Allan points in the requested tau window")
    return float(np.median(adev[sel] * np.sqrt(taus[sel])))


def estimate_bi(
    taus: np.ndarray,
    adev: np.ndarray,
    tau_c: float,
    tau_min_factor: float = 0.5,
    tau_max_factor: float = 8.0,
    arw: Optional[float] = None,
) -> float:
    """Estimate GM stationary sigma from the peak of the white-noise-corrected ADEV.

    The white-noise contribution is estimated from the smallest-tau points (or
    supplied via ``arw``) and removed in variance.  The peak of the GM Allan
    deviation is divided by the theoretical factor 0.664.
    """
    if taus.size < 3:
        raise ValueError("not enough Allan points")
    n_est = (
        estimate_arw(taus, adev, tau_min=float(taus[0]), tau_max=float(min(taus[-1], max(taus[0] * 10.0, 5.0))))
        if arw is None
        else float(arw)
    )
    sel = (taus >= tau_min_factor * tau_c) & (taus <= tau_max_factor * tau_c)
    if not np.any(sel):
        sel = taus >= 0.5 * tau_c
    gm_var = adev[sel] ** 2 - (n_est**2) / taus[sel]
    gm_adev = np.sqrt(np.maximum(gm_var, 0.0))
    return float(np.max(gm_adev) / GM_PEAK_FACTOR)


def analyze_profile_noise(
    series: np.ndarray,
    dt: float,
    arw_tau_window: Tuple[float, float] = (0.5, 5.0),
) -> Dict[str, object]:
    """Compute Allan curves and ARW estimates for a (N,K) error series."""
    taus, adev = allan_deviation(series, dt)
    arw = [estimate_arw(taus, adev[:, k], *arw_tau_window) for k in range(adev.shape[1])]
    return {"taus": taus, "adev": adev, "arw_per_axis": arw}


__all__ = [
    "GM_PEAK_FACTOR",
    "GM_PEAK_TAU_FACTOR",
    "allan_deviation",
    "estimate_arw",
    "estimate_bi",
    "analyze_profile_noise",
]
