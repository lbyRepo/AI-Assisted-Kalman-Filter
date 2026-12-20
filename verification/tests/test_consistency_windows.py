"""Tests for windowed conventional-MBKF NIS/NEES diagnostics."""
from __future__ import annotations

import numpy as np
import consistency_windows as C


def test_window_stats_known_values():
    t_nis = np.arange(0.0, 300.0)
    nis = np.full(300, 6.0)
    used = np.ones(300, dtype=bool)
    used[120:180] = False  # simulated outage: no updates
    t_nees = np.arange(0.0, 300.0, 0.02)
    nees = np.full(len(t_nees), 15.0)
    s = C.window_stats(nis, used, t_nis, nees, t_nees, 60.0, 300.0)
    assert s["nis_n"] == 180  # 240 s window minus the 60 s simulated outage
    assert abs(s["nis_mean"] - 6.0) < 1e-12
    assert s["nees_n"] == 12000
    assert abs(s["nees_mean"] - 15.0) < 1e-12
    assert s["nees_fraction_within_0p95"] == 1.0
    out = C.window_stats(nis, used, t_nis, nees, t_nees, 120.0, 180.0)
    assert out["nis_n"] == 0
    assert out["nees_n"] == 3000


def test_aggregate_stats_bands():
    rows = [
        {"nis_n": 10, "nis_mean": 6.0, "nis_fraction_above_0p95": 0.1,
         "nis_fraction_above_0p999": 0.0, "nees_n": 100, "nees_mean": 15.0,
         "nees_fraction_above_0p999": 0.0, "nees_fraction_within_0p95": 0.95},
        {"nis_n": 10, "nis_mean": 5.0, "nis_fraction_above_0p95": 0.0,
         "nis_fraction_above_0p999": 0.0, "nees_n": 100, "nees_mean": 17.0,
         "nees_fraction_above_0p999": 0.01, "nees_fraction_within_0p95": 0.9},
    ]
    agg = C.aggregate_stats(rows)
    assert abs(agg["nis_mean"] - 5.5) < 1e-12
    assert abs(agg["nees_mean"] - 16.0) < 1e-12
    assert agg["nis_in_pre_registered_band"] is True
    assert agg["nees_in_pre_registered_band"] is True
