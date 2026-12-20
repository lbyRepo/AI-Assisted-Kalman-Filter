"""Tests for the no-drift slope-CI reporting and proposed D039 equivalence rule.

The accepted v0.5 criterion (95% CI of mean OLS slope contains 0) remains the
gate default; the equivalence rule is reported always and is only used as the
gate via the explicit no_drift_rule='equivalence' option after approval.
"""
from __future__ import annotations

import numpy as np
import mc_metrics as M

CLUSTERS = np.repeat(np.arange(5), 10)


def _gate_rows(n: int = 10):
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
            "cov_all_finite": True, "cov_min_eig": 1.0, "cov_min_eig_scored": 1.0,
        })
    return rows


def test_tiny_systematic_slope_splits_original_and_equivalence():
    slopes = np.full(50, 1.0e-4)
    nd = M.no_drift_diagnostics(slopes, slopes, CLUSTERS)
    assert nd["original_v05_pass"] is False  # CI excludes zero, though tiny
    assert nd["proposed_equivalence_pass"] is True
    ax = nd["n_axis"]
    assert ax["original_v05"]["ci_trial_contains_zero"] is False
    assert ax["proposed_equivalence"]["ci_trial"]["ci95_low"] > -0.002
    assert ax["proposed_equivalence"]["ci_trial"]["ci95_high"] < 0.002
    assert ax["proposed_equivalence"]["ci_cluster"]["ci95_low"] > -0.002
    assert ax["proposed_equivalence"]["ci_cluster"]["ci95_high"] < 0.002
    assert ax["proposed_equivalence"]["tost_p_low_cluster"] < 0.025
    assert ax["proposed_equivalence"]["tost_p_high_cluster"] < 0.025


def test_zero_slopes_pass_both_rules():
    slopes = np.zeros(50)
    nd = M.no_drift_diagnostics(slopes, slopes, CLUSTERS)
    assert nd["original_v05_pass"] is True
    assert nd["proposed_equivalence_pass"] is True


def test_large_slope_fails_both_rules():
    slopes = np.full(50, 5.0e-3)
    nd = M.no_drift_diagnostics(slopes, slopes, CLUSTERS)
    assert nd["original_v05_pass"] is False
    assert nd["proposed_equivalence_pass"] is False
    assert nd["n_axis"]["proposed_equivalence"]["magnitude_pass"] is False


def test_simulation_gate_rule_selection():
    rows = _gate_rows()
    slopes = np.full(10, 1.0e-4)
    g_v05 = M.simulation_aided_gate(rows, slopes, slopes, no_drift_rule="v0.5")
    g_eq = M.simulation_aided_gate(rows, slopes, slopes, no_drift_rule="equivalence")
    assert g_v05["drift_slopes"]["original_v05_pass"] is False
    assert g_v05["drift_slopes"]["proposed_equivalence_pass"] is True
    assert g_v05["checks"]["drift_slopes"] is False
    assert g_v05["pass"] is False
    assert g_eq["checks"]["drift_slopes"] is True
    assert g_eq["pass"] is True


def test_single_trial_diagnostics_are_computed_but_degenerate():
    nd = M.no_drift_diagnostics([1.0e-4], [1.0e-4], [10000])
    assert nd["n"] == 1
    assert nd["original_v05_pass"] is False
    assert nd["proposed_equivalence_pass"] is True
    assert nd["n_axis"]["mean"] == 1.0e-4


def test_d_axis_slope_is_diagnostic_only_not_gated():
    slopes = np.zeros(50)
    slopes_d = np.full(50, 0.01)  # far outside the N/E bound
    nd = M.no_drift_diagnostics(slopes, slopes, CLUSTERS, slopes_d=slopes_d)
    assert nd["proposed_equivalence_pass"] is True
    assert nd["d_axis_diagnostic"]["mean"] == 0.01
    assert nd["d_axis_diagnostic"]["magnitude_within_bound"] is False
    assert "not part of" in nd["d_axis_diagnostic"]["note"]
    rows = _gate_rows()
    g = M.simulation_aided_gate(
        rows, np.zeros(10), np.zeros(10), np.full(10, 0.01), no_drift_rule="equivalence"
    )
    assert g["drift_slopes"]["pass"] is True
    assert g["pass"] is True
    assert abs(g["drift_slopes"]["d_axis_diagnostic"]["mean"] - 0.01) < 1e-12
    assert g["drift_slopes"]["d_axis_diagnostic"]["magnitude_within_bound"] is False
