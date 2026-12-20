import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from dlkf.nav.alignment import align_gnss_aided
from dlkf.nav.config import FilterConfig, SimConfig
from dlkf.nav.features import tree_batch_size
from dlkf.nav.runners import run_conventional, run_learned
from dlkf.nav.simulator import simulate
from dlkf.nav.state import NavState

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"
D = torch.float64


def T(x):
    return torch.as_tensor(x, dtype=D)


def _sim(duration=8.0, start=10.0, outages=(), seed=9501, geometry_seed=9001, profile="adis"):
    cfg = SimConfig.from_yaml(CFG / "sim_mixed.yaml")
    cfg.trajectory.duration_s = duration
    cfg.trajectory.start_time_s = start
    cfg.gnss.outages = [list(x) for x in outages]
    if profile == "bno":
        from dlkf.nav.config import ImuProfile

        cfg.imu = ImuProfile.from_yaml(CFG / "nav_imu_bno055.yaml")
    return simulate(cfg, seed=seed, geometry_seed=geometry_seed)


def _cfg_learned(stride=1.0, track=True):
    fl = FilterConfig.from_yaml(CFG / "nav_learned.yaml")
    fl.update_stride_s = stride
    fl.track_covariance = track
    return fl


def _cfg_conv():
    return FilterConfig.from_yaml(CFG / "nav_conventional.yaml")


class ZeroPolicy:
    def __init__(self):
        self.calls = 0
        self.batch_sizes = []

    def __call__(self, cnn, f30, hidden):
        self.calls += 1
        self.batch_sizes.append(int(cnn.shape[0]))
        b = cnn.shape[0]
        return (
            torch.zeros(b, 9, 6, dtype=cnn.dtype, device=cnn.device),
            torch.zeros(b, 6, dtype=cnn.dtype, device=cnn.device),
            hidden,
        )


class ConstGainPolicy(torch.nn.Module):
    def __init__(self, k=0.5):
        super().__init__()
        K = torch.zeros(9, 6, dtype=D)
        K[0:3, 0:3] = k * torch.eye(3, dtype=D)
        K[3:6, 3:6] = k * torch.eye(3, dtype=D)
        self.register_buffer("K0", K)
        self.calls = 0

    def forward(self, cnn, f30, hidden):
        self.calls += 1
        b = cnn.shape[0]
        c = torch.zeros(6, dtype=cnn.dtype, device=cnn.device)
        return self.K0.expand(b, 9, 6).to(cnn.dtype), c.expand(b, 6), hidden


def _run(ds, fl, policy, init=None, fc=None, update_mask=None, valid=None, **kw):
    fc = fc or _cfg_conv()
    if init is None:
        init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    v = ds.gnss_valid[None] if valid is None else valid
    return run_learned(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu,
        torch.as_tensor(ds.gnss_pv, dtype=D)[None], v, update_mask, policy, init.state, None,
        fl, ds.reference, t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss), P_init=init.P[None],
        store_features=True, **kw,
    )


def test_feature_semantics_and_cnn_window():
    fc = _cfg_conv()
    fl = _cfg_learned()
    ds = _sim(duration=8.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    pol = ConstGainPolicy(0.5)
    mask = torch.zeros((1, ds.t_gnss.size), dtype=torch.bool)
    mask[0, 0::2] = True  # every 2 s
    res = _run(ds, fl, pol, init=init, fc=fc, update_mask=mask)
    act = res.updates["active"][0]
    idx = act.nonzero().flatten().tolist()
    assert idx == [0, 2, 4, 6, 8]
    assert res.policy_call_count == 5 and pol.calls == 5
    f = res.features["features30"][0]
    u = res.updates
    # term-wise zero-filled history: first update has zero diffs and y_0 in group 3
    assert torch.allclose(f[idx[0], 0:18], torch.zeros(18, dtype=D), atol=0.0)
    assert torch.allclose(f[idx[0], 18:24], u["y"][0, idx[0]])
    assert torch.allclose(f[idx[0], 24:30], u["innovation"][0, idx[0]])
    # group 2 at update 2 = xpost_{1} - xpred_{1} = xpost_1
    assert torch.allclose(f[idx[1], 9:18], u["xpost"][0, idx[0], :9])
    # group 1 at update 2 = xpost_1 - 0 (term-wise zero fill)
    assert torch.allclose(f[idx[1], 0:9], u["xpost"][0, idx[0], :9])
    # group 1 at update 3 = xpost_2 - xpost_1; group 3 = y_3 - y_2
    assert torch.allclose(f[idx[2], 0:9], u["xpost"][0, idx[1], :9] - u["xpost"][0, idx[0], :9])
    assert torch.allclose(f[idx[2], 18:24], u["y"][0, idx[2]] - u["y"][0, idx[1]])
    # group 4 equals innovation at every active update
    for k in idx:
        assert torch.allclose(f[k, 24:30], u["innovation"][0, k])
    # inactive epochs have zero diagnostics/features
    assert torch.allclose(f[1], torch.zeros(30, dtype=D))
    # CNN windows: zero-padded at the beginning; raw IMU columns are the raw samples
    w0 = res.features["cnn_windows"][0, 0]
    assert torch.allclose(w0[:49], torch.zeros(49, 15, dtype=D))
    assert torch.allclose(w0[49, 9:], torch.as_tensor(ds.imu_raw[0], dtype=D))
    # at t=2 s (index 100) the window ends with the raw sample at that epoch
    w2 = res.features["cnn_windows"][0, 2]
    assert torch.allclose(w2[49, 9:], torch.as_tensor(ds.imu_raw[100], dtype=D))
    # and its 50 raw-IMU rows are samples [51..100] because previous 50-s windows
    # end at consecutive epochs and the window holds the last 50 rows
    assert torch.allclose(w2[:, 9:], torch.as_tensor(ds.imu_raw[51:101], dtype=D))
    # no normalisation: accel still around -9.81 in z
    assert float(w2[49, 11]) < -9.0


def test_policy_call_count_and_hidden_freeze_in_outage_batch():
    fl = _cfg_learned()
    fc = _cfg_conv()
    da = _sim(duration=8.0, seed=9501, geometry_seed=9001)
    db = _sim(duration=8.0, seed=9502, geometry_seed=9001)
    ref = da.reference
    inits = []
    for ds in (da, db):
        inits.append(align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ref, fc))
    state = NavState(
        lat=torch.stack([i.state.lat for i in inits]), lon=torch.stack([i.state.lon for i in inits]),
        h=torch.stack([i.state.h for i in inits]), v=torch.stack([i.state.v for i in inits]),
        q=torch.stack([i.state.q for i in inits]), b_a=torch.zeros(2, 3, dtype=D), b_g=torch.zeros(2, 3, dtype=D),
    )
    P = inits[0].P[None].expand(2, 15, 15)
    imu = torch.stack([torch.as_tensor(da.imu_raw, dtype=D), torch.as_tensor(db.imu_raw, dtype=D)])
    gnss = torch.stack([torch.as_tensor(da.gnss_pv, dtype=D), torch.as_tensor(db.gnss_pv, dtype=D)])
    valid = torch.ones(2, da.t_gnss.size, dtype=torch.bool)
    valid[1, 2] = False
    valid[1, 3] = False
    valid[1, 4] = False

    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.batch_sizes = []

        def forward(self, cnn, f30, hidden):
            if cnn.shape[0] == 0:
                raise AssertionError("policy called with empty batch")
            self.calls += 1
            self.batch_sizes.append(int(cnn.shape[0]))
            b = cnn.shape[0]
            # hidden is (B,1); count how often each sample is processed
            hidden = hidden + 1.0
            return (
                torch.zeros(b, 9, 6, dtype=cnn.dtype, device=cnn.device),
                torch.zeros(b, 6, dtype=cnn.dtype, device=cnn.device),
                hidden,
            )

    spy = Spy()
    hidden = torch.zeros(2, 1, dtype=D)
    res = run_learned(
        imu, da.dt_imu, gnss, valid, None, spy, state, hidden, fl, ref,
        t_imu=T(da.t_imu), t_gnss=T(da.t_gnss), P_init=P, store_features=False,
    )
    assert res.hidden.shape == (2, 1)
    assert res.hidden[0, 0].item() == pytest.approx(9.0)  # every valid epoch
    assert res.hidden[1, 0].item() == pytest.approx(6.0)  # three outage epochs skipped
    assert res.policy_calls_per_sample.tolist() == [9, 6]
    assert res.policy_call_count == 9
    # every call includes at least one active sample; sample 1 not passed at its outage epochs
    assert all(1 <= b <= 2 for b in spy.batch_sizes)
    assert res.updates["policy_called"][1, 2:5].sum().item() == 0
    assert res.updates["active"][1, 2:5].sum().item() == 0
    assert res.updates["active"][0].all()
    assert res.updates["policy_called_event"].sum().item() == 9


def test_outage_has_no_policy_call_and_stride_skips_are_not_called():
    fl = _cfg_learned(stride=2.0)
    fc = _cfg_conv()
    ds = _sim(duration=10.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    valid = ds.gnss_valid.copy()
    valid[4:7] = False
    counter = {"calls": 0, "times": []}

    class Counting(torch.nn.Module):
        def forward(self, cnn, f30, hidden):
            counter["calls"] += 1
            return (torch.zeros(cnn.shape[0], 9, 6, dtype=cnn.dtype, device=cnn.device),
                    torch.zeros(cnn.shape[0], 6, dtype=cnn.dtype, device=cnn.device), hidden)

    res = run_learned(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu, torch.as_tensor(ds.gnss_pv, dtype=D)[None],
        valid[None], None, Counting(), init.state, None, fl, ds.reference,
        t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss), P_init=init.P[None], store_features=False,
    )
    # default update schedule uses cfg.update_stride_s = 2 s: t = 0,2,4,6,8,10; 4 and 6 are in outage
    assert res.policy_call_count == 4 and counter["calls"] == 4
    active_idx = res.updates["active"][0].nonzero().flatten().tolist()
    assert active_idx == [0, 2, 8, 10]
    assert res.updates["policy_called_event"].tolist() == [True, False, True, False, False, False, False, False, True, False, True]
    # conventional default is every valid GNSS epoch, not the learned stride
    rc = run_conventional(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu, torch.as_tensor(ds.gnss_pv, dtype=D)[None],
        valid[None], None, init.state, fc, ds.reference, t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss),
        P_init=init.P[None], store_features=False,
    )
    assert rc.updates["active"][0].sum().item() == 8
    assert rc.policy_call_count == 0 and rc.hidden is None


def test_irregular_gnss_timestamps_are_mapped_not_interpolated():
    fl = _cfg_learned()
    fc = _cfg_conv()
    ds = _sim(duration=2.0, start=10.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv[:3], np.ones(3, dtype=bool), ds.t_gnss[:3], ds.reference, fc)
    t_gnss = torch.tensor([0.0, 0.031, 1.0], dtype=D)
    gnss = torch.as_tensor(ds.gnss_pv[:3], dtype=torch.float64)[None]
    valid = torch.ones(1, 3, dtype=torch.bool)
    res = run_learned(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu, gnss, valid, None, ZeroPolicy(),
        init.state, None, fl, ds.reference, t_imu=T(ds.t_imu), t_gnss=t_gnss,
        P_init=init.P[None], store_features=False,
    )
    assert res.gnss_to_imu.tolist() == [0, 2, 50]
    assert res.gnss_imu_time[1].item() == pytest.approx(0.04)
    assert res.gnss_time_error[1].item() == pytest.approx(0.009)
    assert res.updates["gnss_imu_index"].tolist() == [0, 2, 50]
    # strict tolerance rejects the 31 ms epoch
    fl2 = _cfg_learned()
    fl2.gnss_time_tolerance_s = 0.005
    res2 = run_learned(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu, gnss, valid, None, ZeroPolicy(),
        init.state, None, fl2, ds.reference, t_imu=T(ds.t_imu), t_gnss=t_gnss,
        P_init=init.P[None], store_features=False,
    )
    assert res2.gnss_to_imu.tolist() == [0, -1, 50]
    assert res2.updates["active"][0].tolist() == [True, False, True]
    assert res2.policy_call_count == 2
    # explicit mapping is echoed in the result
    res3 = run_learned(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu, gnss, valid, None, ZeroPolicy(),
        init.state, None, fl, ds.reference, t_imu=T(ds.t_imu), t_gnss=t_gnss,
        gnss_to_imu=torch.tensor([0, -1, 100]), P_init=init.P[None], store_features=False,
    )
    assert res3.gnss_to_imu.tolist() == [0, -1, 100]
    assert res3.gnss_to_imu_source == "provided"


def test_causality_future_inputs_do_not_change_earlier_features():
    fl = _cfg_learned()
    fc = _cfg_conv()
    ds = _sim(duration=6.0, start=10.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    imu = torch.as_tensor(ds.imu_raw, dtype=D)[None].clone()
    gnss = torch.as_tensor(ds.gnss_pv, dtype=D)[None].clone()
    valid = torch.ones(1, ds.t_gnss.size, dtype=torch.bool)
    r1 = run_learned(imu, ds.dt_imu, gnss, valid, None, ConstGainPolicy(), init.state, None, fl, ds.reference,
                     t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss), P_init=init.P[None], store_features=True)
    # corrupt future GNSS values after t=3 s and future IMU samples after t=3 s
    gnss2 = gnss.clone()
    gnss2[:, 4:, :] += 1e4
    imu2 = imu.clone()
    imu2[:, 151:, :] += 10.0
    r2 = run_learned(imu2, ds.dt_imu, gnss2, valid, None, ConstGainPolicy(), init.state, None, fl, ds.reference,
                     t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss), P_init=init.P[None], store_features=True)
    # all events up to t=3 s (indices 0..3) and all windows ending before 3 s must be identical
    assert torch.allclose(r1.features["features30"][0, :4], r2.features["features30"][0, :4])
    for j in range(4):
        assert torch.allclose(r1.features["cnn_windows"][0, j], r2.features["cnn_windows"][0, j])
    # states before the corruption time are identical
    k = int(round(3.0 / ds.dt_imu))
    assert torch.allclose(r1.p_ned[0, : k + 1], r2.p_ned[0, : k + 1])
    assert not torch.allclose(r1.p_ned[0, -1], r2.p_ned[0, -1])


def test_gradients_flow_to_policy_gain_correction_and_hidden():
    fl = _cfg_learned()
    fc = _cfg_conv()
    ds = _sim(duration=4.0, start=10.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    truth_p = torch.as_tensor(ds.truth_p_ned_imu, dtype=D)
    truth_v = torch.as_tensor(ds.truth_v_ned_imu, dtype=D)

    class ParamPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            K = torch.zeros(9, 6, dtype=D)
            K[0:3, 0:3] = 0.5 * torch.eye(3, dtype=D)
            K[3:6, 3:6] = 0.5 * torch.eye(3, dtype=D)
            self.register_buffer("K0", K)
            self.scale_k = torch.nn.Parameter(torch.tensor(0.8, dtype=D))
            self.mix_h = torch.nn.Parameter(torch.tensor(0.05, dtype=D))
            self.hidden_bias = torch.nn.Parameter(torch.tensor(1.0, dtype=D))

        def forward(self, cnn, f30, hidden):
            b = cnn.shape[0]
            if hidden is None:
                hidden = torch.zeros(b, 1, dtype=D, device=cnn.device)
            corr = torch.zeros(b, 6, dtype=D, device=cnn.device)
            corr[:, 0] = self.scale_k * hidden[:, 0] * 0.001
            corr[:, 1] = self.mix_h * hidden[:, 0] * 0.001
            hidden_new = hidden + self.hidden_bias
            return self.K0.expand(b, 9, 6) * self.scale_k, corr, hidden_new

    pol = ParamPolicy()
    hidden0 = torch.zeros(1, 1, dtype=D, requires_grad=True)
    res = run_learned(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu, torch.as_tensor(ds.gnss_pv, dtype=D)[None],
        torch.ones(1, ds.t_gnss.size, dtype=torch.bool), None, pol, init.state, hidden0, fl, ds.reference,
        t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss), P_init=init.P[None], store_features=False,
    )
    loss = ((res.p_ned[0] - truth_p) ** 2).sum() + 10.0 * ((res.v_ned[0] - truth_v) ** 2).sum()
    loss.backward()
    for name in ("scale_k", "mix_h", "hidden_bias"):
        g = getattr(pol, name).grad
        assert g is not None and torch.isfinite(g) and abs(float(g)) > 0.0, name
    assert pol.scale_k.grad is not None
    assert hidden0.grad is not None and hidden0.grad.shape == (1, 1)
    assert torch.isfinite(hidden0.grad).all()
    assert res.hidden.shape == (1, 1) and res.policy_call_count == 5


def test_finite_difference_gradient_through_learned_runner():
    fl = _cfg_learned()
    fc = _cfg_conv()
    ds = _sim(duration=3.0, start=10.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    truth_p = torch.as_tensor(ds.truth_p_ned_imu, dtype=D)
    truth_v = torch.as_tensor(ds.truth_v_ned_imu, dtype=D)

    class ScalarPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            K = torch.zeros(9, 6, dtype=D)
            K[0:3, 0:3] = 0.4 * torch.eye(3, dtype=D)
            K[3:6, 3:6] = 0.4 * torch.eye(3, dtype=D)
            self.register_buffer("K0", K)
            self.register_buffer("c0", torch.tensor([0.01, -0.005, 0.002, 0.0002, -0.0001, 0.0001], dtype=D))
            self.theta_k = torch.nn.Parameter(torch.tensor(1.0, dtype=D))
            self.theta_c = torch.nn.Parameter(torch.tensor(1.0, dtype=D))

        def forward(self, cnn, f30, hidden):
            b = cnn.shape[0]
            return (self.K0.expand(b, 9, 6) * self.theta_k,
                    self.c0.expand(b, 6) * self.theta_c, hidden)

    pol = ScalarPolicy()
    imu = torch.as_tensor(ds.imu_raw, dtype=D)[None]
    gnss = torch.as_tensor(ds.gnss_pv, dtype=D)[None]

    def make_loss():
        res = run_learned(
            imu, ds.dt_imu, gnss, torch.ones(1, ds.t_gnss.size, dtype=torch.bool), None, pol,
            init.state, None, fl, ds.reference, t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss),
            P_init=init.P[None], store_features=False,
        )
        return ((res.p_ned[0] - truth_p) ** 2).sum() + 10.0 * ((res.v_ned[0] - truth_v) ** 2).sum()

    loss = make_loss()
    loss.backward()
    auto = {name: getattr(pol, name).grad.clone() for name in ("theta_k", "theta_c")}
    h = 1e-5
    for name in ("theta_k", "theta_c"):
        p = getattr(pol, name)
        with torch.no_grad():
            old = p.item()
            p.fill_(old + h)
            lp = float(make_loss().item())
            p.fill_(old - h)
            lm = float(make_loss().item())
            p.fill_(old)
        fd = (lp - lm) / (2 * h)
        g = float(auto[name].item())
        assert abs(fd - g) <= 2e-3 * max(1.0, abs(fd), abs(g)) + 1e-7, (name, fd, g)


# ---------------------------------------------------------------------------
# Gate M diagnostic hook regression tests (default-OFF; task-6 only)
# ---------------------------------------------------------------------------
def _run_direct(ds, fl, policy, *, init, fc, hidden=None, valid=None, **kw):
    v = ds.gnss_valid[None] if valid is None else valid
    return run_learned(
        torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu,
        torch.as_tensor(ds.gnss_pv, dtype=D)[None], v, None, policy, init.state, hidden,
        fl, ds.reference, t_imu=T(ds.t_imu), t_gnss=T(ds.t_gnss), P_init=init.P[None],
        store_features=True, **kw,
    )


class _ConstCorrectionPolicy(torch.nn.Module):
    """Deterministic policy for testing the outage-only zero-held-correction hook."""

    def __init__(self, corr=(0.02, -0.01, 0.005, 0.0005, -0.0002, 0.0001), hidden_inc=1.0, gain=0.0):
        super().__init__()
        K = torch.zeros(9, 6, dtype=D)
        K[0:3, 0:3] = gain * torch.eye(3, dtype=D)
        K[3:6, 3:6] = gain * torch.eye(3, dtype=D)
        self.register_buffer("K0", K)
        self.register_buffer("c0", torch.tensor(corr, dtype=D))
        self.hidden_inc = float(hidden_inc)
        self.hidden_inputs = []
        self.calls = 0

    def forward(self, cnn, f30, hidden):
        self.calls += 1
        if hidden is not None:
            self.hidden_inputs.append(float(hidden.sum().item()))
        b = cnn.shape[0]
        hidden_new = hidden + self.hidden_inc if hidden is not None else hidden
        return (self.K0.expand(b, 9, 6).to(cnn.dtype),
                self.c0.expand(b, 6).to(cnn.dtype), hidden_new)


def _assert_tensor_values_equal(va, vb):
    """Exact value equality, treating NaN as equal (NaN payloads are irrelevant)."""
    if not torch.is_floating_point(va):
        assert torch.equal(va, vb)
        return
    assert torch.equal(torch.isnan(va), torch.isnan(vb))
    va0 = torch.nan_to_num(va, nan=0.0)
    vb0 = torch.nan_to_num(vb, nan=0.0)
    assert torch.equal(va0, vb0)


def _assert_run_bits_equal(a, b):
    for name in ("p_ned", "v_ned", "euler", "q_nb", "lat", "lon", "h",
                 "b_a", "b_g", "P_hist", "P_final", "hidden", "policy_calls_per_sample"):
        va, vb = getattr(a, name), getattr(b, name)
        if va is None or vb is None:
            assert va is None and vb is None, name
        else:
            _assert_tensor_values_equal(va, vb)
    for name in ("t_imu", "t_gnss", "gnss_to_imu", "gnss_imu_time", "gnss_time_error"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert a.policy_call_count == b.policy_call_count
    assert a.policy_call_times == b.policy_call_times
    assert set(a.updates.keys()) == set(b.updates.keys())
    for k, va in a.updates.items():
        vb = b.updates[k]
        if torch.is_tensor(va):
            _assert_tensor_values_equal(va, vb)
        elif isinstance(va, float) and math.isnan(va):
            assert isinstance(vb, float) and math.isnan(vb)
        else:
            assert va == vb, f"updates[{k}]"
    if a.features is not None:
        assert set(a.features.keys()) == set(b.features.keys())
        for k, va in a.features.items():
            vb = b.features[k]
            if torch.is_tensor(va):
                assert torch.equal(va, vb), f"features[{k}]"
            else:
                assert va == vb, f"features[{k}]"


def test_gate_m_hook_default_is_bit_identical_on_dev_seed():
    fl = _cfg_learned()
    fc = _cfg_conv()
    ds = _sim(duration=10.0, seed=9501, geometry_seed=9001, outages=((4.0, 6.0),))
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    p1, p2 = _ConstCorrectionPolicy(), _ConstCorrectionPolicy()
    hidden = torch.zeros(1, 1, dtype=D)
    r_default = _run_direct(ds, fl, p1, init=init, fc=fc, hidden=hidden)
    r_none = _run_direct(ds, fl, p2, init=init, fc=fc, hidden=hidden, diagnostic_zero_correction_interval_s=None)
    _assert_run_bits_equal(r_default, r_none)
    assert "diagnostic_zeroed_imu_indices" not in r_default.updates
    assert "diagnostic_zero_correction_interval_s" not in r_default.updates


def test_gate_m_hook_zeroes_only_held_correction_inside_outage():
    from dlkf.nav.core import LearnedFilter

    fl = _cfg_learned()
    fc = _cfg_conv()
    ds = _sim(duration=10.0, seed=9501, geometry_seed=9001, outages=((4.0, 6.0),))
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    hidden = torch.zeros(1, 1, dtype=D)
    p_norm = _ConstCorrectionPolicy()
    p_hook = _ConstCorrectionPolicy()
    r_norm = _run_direct(ds, fl, p_norm, init=init, fc=fc, hidden=hidden)
    r_hook = _run_direct(ds, fl, p_hook, init=init, fc=fc, hidden=hidden,
                         diagnostic_zero_correction_interval_s=(4.0, 6.0))

    # Pre-outage states are identical; no policy calls inside the outage; the
    # post-outage policy sees the frozen hidden state (one count per pre-outage call).
    i4 = int(round(4.0 / ds.dt_imu))
    i6 = int(round(6.0 / ds.dt_imu))
    assert torch.equal(r_hook.p_ned[:, : i4 + 1], r_norm.p_ned[:, : i4 + 1])
    assert r_hook.updates["policy_called_event"][(ds.t_gnss >= 4.0) & (ds.t_gnss < 6.0)].sum().item() == 0
    assert all(not (4.0 <= t < 6.0) for t in r_hook.policy_call_times)
    assert r_hook.policy_call_count == r_norm.policy_call_count
    assert torch.equal(r_hook.hidden, r_norm.hidden)
    # hidden input count before the outage is preserved into the first post-outage call
    pre_calls = sum(1 for t in r_hook.policy_call_times if t < 4.0)
    first_post = next(i for i, t in enumerate(r_hook.policy_call_times) if t >= 6.0)
    assert p_hook.hidden_inputs[first_post] == pytest.approx(float(pre_calls))

    # The hook zeroes exactly the propagation intervals with endpoint in (4, 6].
    z_idx = r_hook.updates["diagnostic_zeroed_imu_indices"].tolist()
    expected = [i for i in range(len(ds.t_imu)) if 4.0 < float(ds.t_imu[i]) <= 6.0]
    assert z_idx == expected and len(z_idx) > 0
    assert r_hook.updates["diagnostic_zero_correction_interval_s"].tolist() == [4.0, 6.0]

    # Inside the outage, the hook trajectory equals pure zero-correction propagation
    # from the state at t=4 s.
    st = NavState(
        lat=r_hook.lat[:, i4], lon=r_hook.lon[:, i4], h=r_hook.h[:, i4],
        v=r_hook.v_ned[:, i4], q=r_hook.q_nb[:, i4], b_a=None, b_g=None,
    )
    manual = LearnedFilter(fl, ds.reference, st, imu_correction=torch.zeros(1, 6, dtype=D),
                           track_covariance=False)
    imu = torch.as_tensor(ds.imu_raw, dtype=D)
    max_p = 0.0
    max_q = 0.0
    for i in range(i4 + 1, i6 + 1):
        manual.propagate(imu[i][None], ds.dt_imu)
        p_manual = manual.state.position_ned(ds.reference)
        max_p = max(max_p, float(torch.max(torch.abs(p_manual - r_hook.p_ned[:, i]))))
        max_q = max(max_q, float(torch.max(torch.abs(manual.state.q - r_hook.q_nb[:, i]))))
    assert max_p < 1e-10, max_p
    assert max_q < 1e-12, max_q
    # Normal run differs inside the outage (the held correction was actually used there).
    assert float(torch.max(torch.abs(r_norm.p_ned[:, i6] - r_hook.p_ned[:, i6]))) > 1e-3

    # The held correction resumes immediately after the outage: one more propagation
    # from the t=6 state with the normal correction matches the hook state at t=6.02.
    st6 = NavState(
        lat=r_hook.lat[:, i6], lon=r_hook.lon[:, i6], h=r_hook.h[:, i6],
        v=r_hook.v_ned[:, i6], q=r_hook.q_nb[:, i6], b_a=None, b_g=None,
    )
    c = torch.tensor([0.02, -0.01, 0.005, 0.0005, -0.0002, 0.0001], dtype=D)[None]
    after6 = LearnedFilter(fl, ds.reference, st6, imu_correction=c, track_covariance=False)
    after6.propagate(imu[i6 + 1][None], ds.dt_imu)
    assert torch.allclose(after6.state.position_ned(ds.reference), r_hook.p_ned[:, i6 + 1], atol=1e-10, rtol=0)
    assert torch.allclose(after6.state.q, r_hook.q_nb[:, i6 + 1], atol=1e-12, rtol=0)
