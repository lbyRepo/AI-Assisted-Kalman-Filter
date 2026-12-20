"""m-5: covariance positive-definiteness / min-eigenvalue gate check."""
from __future__ import annotations

import numpy as np

import mc_metrics as M


def _rows(n=10, min_eig=1.0, all_finite=True):
    rows = []
    for i in range(n):
        rows.append({
            "geometry_seed": 10000 + i // 2,
            "mse_2d": 0.01, "rms_2d_m": 0.1,
            "mse_3d": 0.04, "rms_3d_m": 0.2,
            "velocity_mse_3d": 0.0025, "velocity_rms_m_s": 0.05,
            "attitude_mse": 1e-4, "attitude_rms_rad": 0.01,
            "half1_mse_2d": 0.01, "half2_mse_2d": 0.01,
            "max_2d_error_m": 0.5,
            "cov_all_finite": all_finite, "cov_min_eig": min_eig,
            "cov_min_eig_scored": min_eig,
        })
    return rows


def test_covariance_diagnostics_pd_nonpd_and_nonfinite():
    P = np.stack([np.diag([1.0] * 15), np.diag([0.5] * 15)])
    t = np.array([0.0, 100.0])
    d = M.covariance_diagnostics(P, t)
    assert d["positive_definite"] is True
    assert abs(d["min_eigenvalue"] - 0.5) < 1e-12
    assert abs(d["min_eigenvalue_scored"] - 0.5) < 1e-12  # only t=100 is in the scored window
    P_bad = np.stack([np.diag([1.0] * 15), np.diag([-0.1] * 15)])
    d_bad = M.covariance_diagnostics(P_bad, t)
    assert d_bad["positive_definite"] is False
    assert d_bad["min_eigenvalue"] < 0
    P_nan = P.copy()
    P_nan[1, 0, 0] = np.nan
    d_nan = M.covariance_diagnostics(P_nan, t)
    assert d_nan["all_finite"] is False and d_nan["positive_definite"] is False


def test_gate_covariance_pd_passes_and_fails():
    rows = _rows(min_eig=1.0)
    slopes = np.zeros(10)
    g = M.simulation_aided_gate(rows, slopes, slopes, require_covariance_pd=True)
    assert g["covariance_check"]["required"] is True
    assert g["covariance_check"]["pass"] is True
    assert g["checks"]["covariance_pd"] is True
    assert g["pass"] is True
    rows_bad = _rows(min_eig=-1.0)
    g_bad = M.simulation_aided_gate(rows_bad, slopes, slopes, require_covariance_pd=True)
    assert g_bad["covariance_check"]["pass"] is False
    assert g_bad["checks"]["covariance_pd"] is False
    assert g_bad["pass"] is False
    # learned rows: no covariance fields required when PD check is disabled
    rows_learned = [{k: v for k, v in r.items() if not k.startswith("cov_")} for r in rows]
    g_l = M.simulation_aided_gate(rows_learned, slopes, slopes, require_covariance_pd=False)
    assert g_l["covariance_check"]["required"] is False
    assert g_l["checks"]["covariance_pd"] is True
    assert g_l["pass"] is True
    # conventional rows missing covariance fields fail if the check is required
    g_missing = M.simulation_aided_gate(rows_learned, slopes, slopes, require_covariance_pd=True)
    assert g_missing["checks"]["covariance_pd"] is False and g_missing["pass"] is False
