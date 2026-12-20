"""The learned filter must never get a fabricated claimed-sigma curve."""
from __future__ import annotations

import numpy as np
import pytest

import plot_mc


def _data(n=2, claimed=False):
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 300.0, 0.1)
    T = len(t)
    d = {
        "t_fig": t,
        "dp_fig": rng.normal(0, 0.1, size=(n, T, 3)),
        "dv_fig": rng.normal(0, 0.01, size=(n, T, 3)),
        "dpsi_fig": rng.normal(0, 0.001, size=(n, T, 3)),
    }
    if claimed:
        d["claimed_sigma_fig"] = np.abs(rng.normal(0.1, 0.01, size=(n, T, 9)))
    return d


def test_learned_plot_refuses_claimed_sigma(tmp_path):
    with pytest.raises(ValueError):
        plot_mc._component_figure(
            data=_data(claimed=True), filter_name="learned", quantity="position",
            out_path=tmp_path / "bad.png", outage_window=(120.0, 180.0),
        )


def test_learned_plot_without_claimed_sigma_and_conventional_plot(tmp_path):
    p1 = plot_mc._component_figure(
        data=_data(claimed=False), filter_name="learned", quantity="position",
        out_path=tmp_path / "learned.png", outage_window=(120.0, 180.0),
    )
    p2 = plot_mc._component_figure(
        data=_data(claimed=True), filter_name="conventional", quantity="position",
        out_path=tmp_path / "conventional.png", outage_window=(120.0, 180.0),
    )
    assert p1.exists() and p2.exists()


def test_learned_annotation_explicitly_states_no_covariance():
    a = plot_mc.LEARNED_ANNOTATION
    assert "No covariance P" in a
    assert "No claimed 1-sigma" in a
    assert "NEES" in a
