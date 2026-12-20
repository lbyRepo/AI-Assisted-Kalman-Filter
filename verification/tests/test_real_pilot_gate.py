"""Unit tests for real-pilot gate/consistency helpers (no raw data needed)."""
from __future__ import annotations

import mc_metrics as M
import protocol_constants as pc


def _passing_row():
    return {
        "rms_2d_m": 0.2,
        "rms_3d_m": 0.3,
        "velocity_rms_m_s": 0.05,
        "attitude_rms_rad": 0.01,
        "max_2d_error_m": 1.0,
        "half1_2d_rms_m": 0.2,
        "half2_2d_rms_m": 0.22,
        "slope_n_m_s": 0.001,
        "slope_e_m_s": -0.001,
    }


def test_real_aided_gate_passes_clean_row():
    g = M.real_aided_gate(_passing_row())
    assert g["pass"] is True
    assert all(g["checks"].values())


def test_real_aided_gate_rejects_tracking_and_drift_failures():
    for key, value in [
        ("rms_2d_m", 1.2),
        ("rms_3d_m", 1.6),
        ("velocity_rms_m_s", 0.3),
        ("attitude_rms_rad", 0.05),
        ("max_2d_error_m", 11.0),
        ("half2_2d_rms_m", 1.0),
        ("slope_n_m_s", 0.02),
        ("slope_e_m_s", -0.02),
    ]:
        row = _passing_row()
        row[key] = value
        assert M.real_aided_gate(row)["pass"] is False, key


def test_real_aided_gate_thresholds_match_protocol_constants():
    g = M.real_aided_gate(_passing_row())
    th = pc.REAL_AIDED_THRESHOLDS
    assert g["thresholds"]["per_sequence_2d_rms_m"] == th["per_sequence_2d_rms_m"]
    row = _passing_row()
    row["rms_2d_m"] = th["per_sequence_2d_rms_m"] + 1e-9
    assert g["pass"] and M.real_aided_gate(row)["pass"] is False


def test_consistency_aggregate_combines_counts_and_means():
    rows = [
        {
            "nis_stats": {"n": 10, "mean": 6.0, "fraction_above_0p95": 0.1, "fraction_above_0p999": 0.0},
            "nees_stats": {"n": 100, "mean": 9.0, "fraction_above_0p999": 0.0, "fraction_within_0p95": 0.95},
        },
        {
            "nis_stats": {"n": 10, "mean": 4.0, "fraction_above_0p95": 0.0, "fraction_above_0p999": 0.0},
            "nees_stats": {"n": 100, "mean": 11.0, "fraction_above_0p999": 0.01, "fraction_within_0p95": 0.9},
        },
    ]
    agg = M.consistency_aggregate(rows, dim=9)
    assert agg["nis_n"] == 20
    assert abs(agg["nis_mean"] - 5.0) < 1e-12
    assert agg["nees_n"] == 200
    assert abs(agg["nees_mean"] - 10.0) < 1e-12
    assert agg["nees_pass_mean"] is True
    assert agg["nees_pass_tail"] is True
