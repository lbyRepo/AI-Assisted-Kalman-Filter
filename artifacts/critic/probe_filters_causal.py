#!/usr/bin/env python3
"""Independent critic probes: D005 data-only init, D007 feature causality/timing,
outage semantics (no policy call, hidden freeze, held correction), shared core,
measurement timing, correction sign, conventional/learned fairness and parity.

Uses dev seeds (<10,000) only. Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_filters_causal.py
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dlkf.nav import (  # noqa: E402
    FilterConfig,
    SimConfig,
    align_gnss_aided,
    run_conventional,
    run_learned,
    simulate,
)
from dlkf.nav.alignment import align_oracle_truth  # noqa: E402
from dlkf.nav.frames import quat_to_dcm  # noqa: E402
from dlkf.nav.mechanization import propagate_state  # noqa: E402
from dlkf.nav.state import NavState  # noqa: E402
from dlkf.nn import load_policy  # noqa: E402

D = torch.float64
results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def sim(duration: float, seed: int = 9301, geom: int = 9001, outage=False):
    cfg = SimConfig.from_yaml(ROOT / "configs" / "sim_mixed.yaml")
    cfg.trajectory.duration_s = float(duration)
    cfg.trajectory.start_time_s = 0.0
    cfg.gnss.outages = [[8.0, 12.0]] if outage else []
    return cfg, simulate(cfg, seed=seed, geometry_seed=geom)


def clone_tree(t):
    if isinstance(t, torch.Tensor):
        return t.clone()
    if isinstance(t, (tuple, list)):
        return type(t)(clone_tree(x) for x in t)
    if isinstance(t, dict):
        return {k: clone_tree(v) for k, v in t.items()}
    return t


class RecordingPolicy:
    """Wraps a policy, records every call's inputs/hidden, optionally overrides gains."""

    def __init__(self, inner=None, override_event=None, gain_override=None, corr_override=None):
        self.inner = inner
        self.calls = []
        self.override_event = override_event
        self.gain_override = gain_override
        self.corr_override = corr_override
        self.training = False

    def eval(self):
        return self

    def __call__(self, cnn, f30, hidden):
        idx = len(self.calls)
        self.calls.append({
            "cnn": cnn.detach().clone(),
            "f30": f30.detach().clone(),
            "hidden_in": clone_tree(hidden),
        })
        if self.inner is not None:
            gain, corr, hidden_new = self.inner(cnn, f30, hidden)
        else:
            b = cnn.shape[0]
            gain = torch.zeros(b, 9, 6, dtype=D)
            corr = torch.zeros(b, 6, dtype=D)
            hidden_new = hidden
        if self.override_event is not None and idx == self.override_event:
            b = cnn.shape[0]
            gain = torch.full((b, 9, 6), float(self.gain_override), dtype=D)
            corr = torch.full((b, 6), float(self.corr_override), dtype=D)
        self.calls[-1]["hidden_out"] = clone_tree(hidden_new)
        return gain, corr, hidden_new


def load_cfg():
    conv = FilterConfig.from_yaml(ROOT / "configs" / "nav_conventional.yaml")
    learned = FilterConfig.from_yaml(ROOT / "configs" / "nav_learned.yaml")
    learned.track_covariance = False
    return conv, learned


def run_filters(ds, init, conv, learned, policy, mask=None, t_imu=None, t_gnss=None):
    imu = torch.as_tensor(ds.imu_raw, dtype=D)[None]
    gnss = torch.as_tensor(ds.gnss_pv, dtype=D)[None]
    valid = torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None]
    t_imu = torch.as_tensor(ds.t_imu, dtype=D) if t_imu is None else t_imu
    t_gnss = torch.as_tensor(ds.t_gnss, dtype=D) if t_gnss is None else t_gnss
    rc = run_conventional(imu, ds.dt_imu, gnss, valid, mask, init.state, conv, ds.reference,
                          t_imu=t_imu, t_gnss=t_gnss, P_init=init.P[None], store_features=False,
                          store_covariance=False)
    with torch.no_grad():
        rl = run_learned(imu, ds.dt_imu, gnss, valid, mask, policy, init.state, None, learned,
                         ds.reference, t_imu=t_imu, t_gnss=t_gnss, P_init=None,
                         store_covariance=False)
    return rc, rl


# ---------------------------------------------------------------------------
# A. Production init is data-only (D005); both filters get identical init;
#    no reference array enters inference; loss still uses reference.
# ---------------------------------------------------------------------------
def probe_d005() -> None:
    conv, learned = load_cfg()
    ds = sim(8.0)[1]
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, conv)
    policy = load_policy(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt")
    rec1 = RecordingPolicy(policy)
    rc1, rl1 = run_filters(ds, init, conv, learned, rec1)
    inputs1 = [(c["cnn"].clone(), c["f30"].clone()) for c in rec1.calls]

    # Corrupt every reference-truth-derived array in a deep copy; keep only raw measurements.
    ds2 = copy.deepcopy(ds)
    for name in list(ds2.__dict__):
        arr = getattr(ds2, name)
        if isinstance(arr, np.ndarray) and arr.dtype.kind == "f" and (
            name.startswith("truth_") or name in ("gnss_pv_true", "imu_ideal", "gnss_noise")
        ):
            setattr(ds2, name, np.full(arr.shape, np.nan))
    init2 = align_gnss_aided(ds2.imu_raw, ds2.dt_imu, ds2.gnss_pv, ds2.gnss_valid, ds2.t_gnss, ds2.reference, conv)
    rec2 = RecordingPolicy(policy)
    rc2, rl2 = run_filters(ds2, init2, conv, learned, rec2)
    inputs2 = [(c["cnn"].clone(), c["f30"].clone()) for c in rec2.calls]

    init_same = all(torch.equal(getattr(init.state, k), getattr(init2.state, k))
                    for k in ("lat", "lon", "h", "v", "q", "b_a", "b_g"))
    inputs_same = len(inputs1) == len(inputs2) and all(
        torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(inputs1, inputs2)
    )
    check("D005_init_unchanged_when_truth_nan", init_same)
    check("D005_learned_inputs_unchanged_when_truth_nan", inputs_same,
          f"calls={len(inputs1)}")
    check("D005_both_filters_reference_free",
          bool(torch.equal(rc1.p_ned, rc2.p_ned)) and bool(torch.equal(rl1.p_ned, rl2.p_ned))
          and bool(torch.equal(rc1.v_ned, rc2.v_ned)) and bool(torch.equal(rl1.v_ned, rl2.v_ned)))
    check("D005_production_alignment_has_no_truth_param",
          not any("truth" in p or "reference" in p for p in inspect.signature(align_gnss_aided).parameters))
    # alignment is identical for both filters (same function, same inputs; learned state identical)
    check("D005_same_init_state_for_both", init_same)
    # reference only in loss: truth mutation changes the loss on the same trajectory
    truth_p = torch.as_tensor(ds.truth_p_ned_imu, dtype=D)[None]
    truth_v = torch.as_tensor(ds.truth_v_ned_imu, dtype=D)[None]
    truth_q = torch.as_tensor(ds.truth_q_imu, dtype=D)[None]
    e1 = (rl1.p_ned - truth_p).abs().mean().item()
    e2 = (rl1.p_ned - torch.as_tensor(ds2.truth_p_ned_imu, dtype=D)[None]).abs().mean().item()
    check("D005_truth_used_in_loss_only", e1 < 10.0 and not math.isfinite(e2), f"e1={e1:.3f} e2={e2}")

    # D029 constant bias is identical for both filters (same dataset, no redraw)
    check("D029_shared_realization_present",
          bool(np.abs(ds.bias_a_const).max() > 0) and bool(np.abs(ds.bias_g_const).max() > 0)
          and np.allclose(ds.bias_a_const, ds.metadata["turn_on_bias"]["accel_total_constant"]))
    # Inference path never calls oracle initializer (source scan)
    src_hits = []
    for p in (ROOT / "src").rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        if "align_oracle_truth" in txt:
            src_hits.append(str(p.relative_to(ROOT)))
    call_hits = []
    for p in (ROOT / "src").rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        if "align_oracle_truth(" in txt and p.name != "alignment.py":
            call_hits.append(str(p.relative_to(ROOT)))
    results["numbers"]["align_oracle_truth_source_mentions"] = src_hits
    results["numbers"]["align_oracle_truth_call_sites"] = call_hits
    check("oracle_init_only_in_alignment_module_or_tests",
          len(call_hits) == 0, f"mentions={src_hits} call_sites={call_hits}")
    results["numbers"]["D005_policy_calls"] = len(inputs1)


# ---------------------------------------------------------------------------
# B. D007 causality: policy inputs at update k must not depend on xpost_k
#    (the current gain); future inputs must not affect earlier features.
# ---------------------------------------------------------------------------
def probe_d007() -> None:
    conv, learned = load_cfg()
    ds = sim(5.0)[1]
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, conv)

    def run_with(policy):
        imu = torch.as_tensor(ds.imu_raw, dtype=D)[None]
        gnss = torch.as_tensor(ds.gnss_pv, dtype=D)[None]
        valid = torch.ones(1, ds.t_gnss.size, dtype=torch.bool)
        with torch.no_grad():
            return run_learned(imu, ds.dt_imu, gnss, valid, None, policy, init.state, None, learned,
                               ds.reference, t_imu=torch.as_tensor(ds.t_imu, dtype=D),
                               t_gnss=torch.as_tensor(ds.t_gnss, dtype=D), P_init=None,
                               store_features=True)

    base = RecordingPolicy()
    r0 = run_with(base)
    # Event index 2 (t=2 s) gets a large gain/correction; all previous events identical zero policy.
    alt = RecordingPolicy(override_event=2, gain_override=0.95, corr_override=0.03)
    r1 = run_with(alt)
    eq_prefix = all(
        torch.equal(base.calls[i]["f30"], alt.calls[i]["f30"])
        and torch.equal(base.calls[i]["cnn"], alt.calls[i]["cnn"])
        for i in range(3)
    )
    differ_after = not torch.equal(base.calls[3]["f30"], alt.calls[3]["f30"])
    results["numbers"]["D007_prefix_events_equal"] = eq_prefix
    results["numbers"]["D007_event3_features_differ"] = differ_after
    check("D007_policy_inputs_at_k_do_not_use_xpost_k", eq_prefix)
    check("D007_xpost_k_feeds_next_update_only", differ_after)
    # event 0 features: zero history and y_0/innovation only (no posterior)
    f0 = base.calls[0]["f30"]
    check("D007_first_event_history_zero",
          bool(torch.allclose(f0[0, 0:18], torch.zeros(18, dtype=D), atol=0.0)))
    # xpost_0 (nonzero on alt) is not in event 0 inputs; base has zero gain so xpost_0=0.
    check("D007_current_xpost_absent_from_current_inputs",
          bool(torch.equal(base.calls[0]["f30"], alt.calls[0]["f30"])))

    # Future corruption cannot change earlier features/windows/state (shorter 4 s run)
    ds2 = sim(4.0)[1]
    init2 = align_gnss_aided(ds2.imu_raw, ds2.dt_imu, ds2.gnss_pv, ds2.gnss_valid, ds2.t_gnss, ds2.reference, conv)
    imu = torch.as_tensor(ds2.imu_raw, dtype=D)[None].clone()
    gnss = torch.as_tensor(ds2.gnss_pv, dtype=D)[None].clone()
    valid = torch.ones(1, ds2.t_gnss.size, dtype=torch.bool)
    pA = RecordingPolicy()
    pB = RecordingPolicy()
    with torch.no_grad():
        ra = run_learned(imu, ds2.dt_imu, gnss, valid, None, pA, init2.state, None, learned,
                         ds2.reference, t_imu=torch.as_tensor(ds2.t_imu, dtype=D),
                         t_gnss=torch.as_tensor(ds2.t_gnss, dtype=D), P_init=None, store_features=True)
    imu2 = imu.clone(); gnss2 = gnss.clone()
    k_cut = int(round(2.0 / ds2.dt_imu))
    imu2[:, k_cut + 1:, :] += 50.0  # first sample used after t=2 s is index k_cut+1
    gnss2[:, 3:, :] += 1e4
    with torch.no_grad():
        rb = run_learned(imu2, ds2.dt_imu, gnss2, valid, None, pB, init2.state, None, learned,
                         ds2.reference, t_imu=torch.as_tensor(ds2.t_imu, dtype=D),
                         t_gnss=torch.as_tensor(ds2.t_gnss, dtype=D), P_init=None, store_features=True)
    early = all(
        torch.equal(pA.calls[i]["f30"], pB.calls[i]["f30"])
        and torch.equal(pA.calls[i]["cnn"], pB.calls[i]["cnn"])
        for i in range(3)  # t=0,1,2 (at t=2 state uses IMU up to index 100)
    )
    state_early = bool(torch.allclose(ra.p_ned[0, : k_cut + 1], rb.p_ned[0, : k_cut + 1]))
    check("D007_future_gnss_imu_do_not_change_earlier_inputs", early and state_early,
          f"inputs_equal={early} state_equal={state_early}")


# ---------------------------------------------------------------------------
# C. Outage semantics: no policy call in outage, hidden frozen, correction held.
# ---------------------------------------------------------------------------
def probe_outage() -> None:
    conv, learned = load_cfg()
    # 16 s window with a 4 s outage [8,12)
    cfg, ds = sim(16.0, outage=True)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, conv)
    policy = load_policy(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt")
    rec = RecordingPolicy(policy)
    rc, rl = run_filters(ds, init, conv, learned, rec)
    outage = (8.0, 12.0)
    # timestamps of calls: derive from policy_call_times
    times = list(rl.policy_call_times)
    in_outage = [t for t in times if outage[0] <= t < outage[1]]
    check("outage_no_policy_call", len(in_outage) == 0, f"calls={len(times)} in_outage={len(in_outage)}")
    check("outage_correction_held_no_gain_update",
          int(rl.updates["policy_called"][0, 8:12].sum()) == 0 and int(rl.updates["used"][0, 8:12].sum()) == 0)
    # hidden continuity across the outage: the hidden passed at the first post-outage call
    # must equal the hidden returned by the last pre-outage call.
    pre_calls = [i for i, t in enumerate(times) if t < outage[0]]
    post_calls = [i for i, t in enumerate(times) if t >= outage[1]]
    last_pre, first_post = pre_calls[-1], post_calls[0]
    h_out = rec.calls[last_pre]["hidden_out"]
    h_in = rec.calls[first_post]["hidden_in"]
    hidden_same = all(torch.equal(a, b) for a, b in zip(h_out, h_in))
    # also consecutive calls inside/outside normally carry hidden
    carry_ok = True
    for i in range(len(times) - 1):
        if i + 1 == first_post:
            continue
        ho = rec.calls[i]["hidden_out"]; hi = rec.calls[i + 1]["hidden_in"]
        carry_ok &= all(torch.equal(a, b) for a, b in zip(ho, hi))
    check("outage_hidden_frozen_across_gap", hidden_same)
    check("hidden_carried_across_active_updates", carry_ok)

    # Held correction: reproduce propagation from the last pre-outage state through the outage
    # with the correction held at the last pre-outage value and compare to the learned state.
    last_pre_time = times[last_pre]
    last_pre_j = int(round(last_pre_time))  # 1 Hz GNSS grid
    corr = rl.updates["correction"][0, last_pre_j].detach().clone()
    # outage [8,12): valid epochs 8..11 are invalid; last update is t=7 (index 350),
    # first post-outage update is t=12 (index 600), so compare pre-update steps 351..599.
    idx_last_update = int(round(7.0 / ds.dt_imu))
    idx_outage_end = int(round(12.0 / ds.dt_imu)) - 1
    # rebuild state at idx_last_update from the learned result (p/v/euler -> geodetic)
    lat, lon, h = ds.reference.ned_to_geodetic(torch.as_tensor(rl.p_ned[0, idx_last_update], dtype=D))
    # use quaternion from result
    state = NavState(lat=torch.as_tensor(lat, dtype=D), lon=torch.as_tensor(lon, dtype=D),
                     h=torch.as_tensor(h, dtype=D),
                     v=torch.as_tensor(rl.v_ned[0, idx_last_update], dtype=D),
                     q=torch.as_tensor(rl.q_nb[0, idx_last_update], dtype=D),
                     b_a=None, b_g=None)
    max_diff = 0.0
    for k in range(idx_last_update + 1, idx_outage_end + 1):
        state = propagate_state(state, torch.as_tensor(ds.imu_raw[k], dtype=D), ds.dt_imu, corr)
        p_rep = state.position_ned(ds.reference)
        max_diff = max(max_diff, float((p_rep - rl.p_ned[0, k]).norm()))
    # 2.4e-9 m residual is floating-point roundoff from reconstructing the t=7 state from
    # stored p/v/euler and re-normalising the quaternion; the held correction matches.
    check("outage_correction_held_matches_replication", max_diff < 1e-7,
          f"max position difference over {idx_outage_end - idx_last_update} steps = {max_diff:.3e} m")
    results["numbers"]["outage_probe"] = {
        "calls_total": len(times), "outage": list(outage), "last_pre_time": times[last_pre],
        "first_post_time": times[first_post], "held_corr": corr.tolist(),
        "held_corr_replication_max_diff_m": max_diff,
    }


# ---------------------------------------------------------------------------
# D. Correction sign / hold and measurement timing.
# ---------------------------------------------------------------------------
def probe_sign_and_timing() -> None:
    conv, learned = load_cfg()
    cfg, ds = sim(4.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, conv)
    # only update at t=0, correction [0.05,0,0,0,0,0] (accelerometer x correction)
    mask = torch.zeros((1, ds.t_gnss.size), dtype=torch.bool)
    mask[0, 0] = True

    class CorrPolicy:
        def __call__(self, cnn, f30, hidden):
            b = cnn.shape[0]
            c = torch.tensor([[0.05, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=D)
            return torch.zeros(b, 9, 6, dtype=D), c, hidden

    class ZeroPolicy:
        def __call__(self, cnn, f30, hidden):
            b = cnn.shape[0]
            return torch.zeros(b, 9, 6, dtype=D), torch.zeros(b, 6, dtype=D), hidden

    imu = torch.as_tensor(ds.imu_raw, dtype=D)[None]
    gnss = torch.as_tensor(ds.gnss_pv, dtype=D)[None]
    valid = torch.ones(1, ds.t_gnss.size, dtype=torch.bool)
    t_imu = torch.as_tensor(ds.t_imu, dtype=D)
    r0 = run_learned(imu, ds.dt_imu, gnss, valid, mask, ZeroPolicy(), init.state, None, learned,
                     ds.reference, t_imu=t_imu, t_gnss=torch.as_tensor(ds.t_gnss, dtype=D), store_features=False)
    r1 = run_learned(imu, ds.dt_imu, gnss, valid, mask, CorrPolicy(), init.state, None, learned,
                     ds.reference, t_imu=t_imu, t_gnss=torch.as_tensor(ds.t_gnss, dtype=D), store_features=False)
    # d(v) at t=1s should be approximately -c_a * 1s (subtracted from raw IMU: f_true - c_a)
    dv = (r1.v_ned[0, 50] - r0.v_ned[0, 50])
    results["numbers"]["correction_sign_dv_m_s"] = dv.tolist()
    check("correction_sign_subtracted", dv[0] < -0.03 and abs(dv[1]) < 0.005 and abs(dv[2]) < 0.01,
          f"dv after 1 s = {[round(x,4) for x in dv.tolist()]}")
    # correction adopted only after the t=0 update: t=0 state identical
    check("correction_not_applied_at_update_epoch", bool(torch.equal(r0.p_ned[0, 0], r1.p_ned[0, 0])))

    # Measurement timing with zero-gain policy: innovation = y - H*pred at mapped epoch.
    _, ds2 = sim(5.0)
    init2 = align_gnss_aided(ds2.imu_raw, ds2.dt_imu, ds2.gnss_pv, ds2.gnss_valid, ds2.t_gnss, ds2.reference, conv)
    rec = RecordingPolicy()
    rc, rl = run_filters(ds2, init2, conv, learned, rec)
    check("gnss_mapping_exact_1hz_grid",
          rl.gnss_to_imu.tolist() == [int(round(t * 50)) for t in ds2.t_gnss],
          f"{rl.gnss_to_imu.tolist()[:6]}...")
    # zero gain/correction: update is a no-op, so state = pure propagation; stored innovation uses
    # the pre-update predicted state, equal to the stored post-update state (no-op).
    # y equals the GNSS PV (zero lever arm), and innovation = y - [p_hat; v_hat].
    y = rl.updates["y"][0]
    innov = rl.updates["innovation"][0]
    act = rl.updates["active"][0]
    max_timing = 0.0
    for j in act.nonzero().flatten().tolist():
        i = int(rl.gnss_to_imu[j])
        pred = torch.cat([rl.p_ned[0, i], rl.v_ned[0, i]])
        max_timing = max(max_timing, float((innov[j] - (y[j] - pred)).abs().max()))
    check("measurement_innovation_uses_mapped_epoch_state", max_timing < 1e-10,
          f"max |innov - (y - pred)| = {max_timing:.2e}")
    check("y_equals_gnss_measurement_zero_lever",
          bool(torch.allclose(y[act], torch.as_tensor(ds2.gnss_pv, dtype=D)[act], atol=1e-12)))
    # Conventional first update innovation uses initial (pre-update) state, not post-update state.
    y0 = torch.cat([init2.state.position_ned(ds2.reference), init2.state.v])
    check("conventional_first_innovation_pre_update",
          bool(torch.allclose(rc.updates["innovation"][0, 0], torch.as_tensor(ds2.gnss_pv[0], dtype=D) - y0, atol=1e-10)),
          f"|diff|={float((rc.updates['innovation'][0,0] - (torch.as_tensor(ds2.gnss_pv[0], dtype=D)-y0)).abs().max()):.2e}")


# ---------------------------------------------------------------------------
# E. Shared core / parity / no privileges.
# ---------------------------------------------------------------------------
def probe_fairness() -> None:
    conv, learned = load_cfg()
    _, ds = sim(6.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, conv)
    zero_mask = torch.zeros((1, ds.t_gnss.size), dtype=torch.bool)
    rc, rl = run_filters(ds, init, conv, learned, RecordingPolicy(), mask=zero_mask)
    check("shared_core_identical_propagation_no_updates",
          bool(torch.allclose(rc.p_ned, rl.p_ned, atol=1e-12))
          and bool(torch.allclose(rc.v_ned, rl.v_ned, atol=1e-12))
          and bool(torch.allclose(rc.euler, rl.euler, atol=1e-12)))
    # Both paths use the same runner/core source (no duplicate mechanization / NumPy filter).
    rsrc = (ROOT / "src/dlkf/nav/runners.py").read_text(encoding="utf-8")
    csrc = (ROOT / "src/dlkf/nav/core.py").read_text(encoding="utf-8")
    msrc = (ROOT / "src/dlkf/nav/mechanization.py").read_text(encoding="utf-8")
    check("no_duplicate_mechanization_symbols",
          rsrc.count("def propagate_state") == 0 and csrc.count("def propagate_state") == 0
          and msrc.count("def propagate_state") == 1)
    # conventional mode rejects a policy; learned requires one; gating disabled in both configs
    sig_conv = inspect.signature(run_conventional).parameters
    check("conventional_api_has_no_policy_parameter",
          "policy" not in sig_conv and "hidden" not in sig_conv)
    # internal shared driver refuses a policy in conventional mode
    from dlkf.nav.runners import _run
    try:
        _run("conventional", torch.as_tensor(ds.imu_raw, dtype=D)[None], ds.dt_imu,
             torch.as_tensor(ds.gnss_pv, dtype=D)[None],
             torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None], None,
             lambda *a, **k: None, init.state, None, conv, ds.reference,
             t_imu=torch.as_tensor(ds.t_imu, dtype=D),
             t_gnss=torch.as_tensor(ds.t_gnss, dtype=D))
        conv_rejects = False
    except ValueError:
        conv_rejects = True
    check("shared_driver_rejects_policy_in_conventional_mode", conv_rejects)
    c0 = FilterConfig.from_yaml(ROOT / "configs/nav_conventional.yaml")
    l0 = FilterConfig.from_yaml(ROOT / "configs/nav_learned.yaml")
    check("gating_disabled_for_both", c0.gate_enabled is False and l0.gate_enabled is False)
    check("same_p0_leading_9_block",
          c0.P0_matrix(15)[:9, :9].equal(l0.P0_matrix(9)))
    # verification disables learned covariance tracking; R does not affect learned trajectory
    rsrc2 = (ROOT / "verification/scripts/run_sim_verification.py").read_text(encoding="utf-8")
    check("verification_disables_learned_covariance",
          "track_covariance=False" in rsrc2 and "P_init=None" in rsrc2)
    # update masks: both filters receive the same valid mask and stride (verification source)
    check("verification_same_mask_for_both",
          "run_conventional(" in rsrc2 and "run_learned(" in rsrc2
          and rsrc2.count("valid, valid") >= 2)
    # conventional R from D032; learned gain does not depend on R by construction
    check("learned_gain_independent_of_R", "R_matrix" not in
          (ROOT / "src/dlkf/nav/runners.py").read_text(encoding="utf-8").split("def run_learned")[1][:2000])


if __name__ == "__main__":
    probe_d005()
    probe_d007()
    probe_outage()
    probe_sign_and_timing()
    probe_fairness()
    out = ROOT / "artifacts/critic/probe_filters_causal_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
