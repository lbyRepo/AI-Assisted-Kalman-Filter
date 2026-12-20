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


def test_reacquisition_caption_uses_run_count_not_hardcoded_50(tmp_path, monkeypatch):
    import csv

    monkeypatch.setattr(plot_mc.plt, "close", lambda fig: None)
    csv_path = tmp_path / "mc_paired_trials.csv"
    rows = [
        {"conventional_reacq_s": "10.0", "learned_reacq_s": "12.0",
         "conventional_reacq_censored": "False", "learned_reacq_censored": "False"},
        {"conventional_reacq_s": "20.0", "learned_reacq_s": "25.0",
         "conventional_reacq_censored": "False", "learned_reacq_censored": "False"},
        {"conventional_reacq_s": "60.0", "learned_reacq_s": "60.0",
         "conventional_reacq_censored": "True", "learned_reacq_censored": "True"},
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    paths = plot_mc.plot_reacquisition(tmp_path, csv_path)
    assert paths and paths[0].exists()
    fig = plot_mc.plt.gcf()
    texts = [fig.axes[0].get_title()] + [t.get_text() for t in fig.axes[0].texts]
    assert any("conventional 1/3" in t and "learned 1/3" in t for t in texts), texts
    assert all("/50" not in t for t in texts)
    plot_mc.plt.close(fig)
