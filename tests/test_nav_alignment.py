import math
from pathlib import Path

import numpy as np
import torch

from dlkf.nav.alignment import align_gnss_aided, align_oracle_truth
from dlkf.nav.config import FilterConfig, SimConfig
from dlkf.nav.runners import run_conventional, run_learned
from dlkf.nav.simulator import simulate
from dlkf.nav.state import NavState

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs"


def _sim(duration=20.0, start=0.0, outages=(), geometry_seed=9001):
    cfg = SimConfig.from_yaml(CFG / "sim_mixed.yaml")
    cfg.trajectory.duration_s = duration
    cfg.trajectory.start_time_s = start
    cfg.gnss.outages = [list(x) for x in outages]
    return simulate(cfg, seed=9501, geometry_seed=geometry_seed)


def test_alignment_stationary_start_uses_gnss_and_prior():
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    ds = _sim()
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    d = init.diagnostics
    assert d["oracle"] is False
    assert d["yaw_source"] == "prior" and d["gnss_index"] == 0 and d["imu_index"] == 0
    assert abs(d["roll_rad"]) < 0.02 and abs(d["pitch_rad"]) < 0.02
    # position/velocity from the first valid GNSS PV (zero lever arm)
    assert torch.allclose(init.state.position_ned(ds.reference), torch.tensor(ds.gnss_pv[0, :3]), atol=1e-8)
    assert torch.allclose(init.state.v, torch.tensor(ds.gnss_pv[0, 3:6]), atol=1e-8)
    # biases start at zero; P is the configured P0
    assert torch.allclose(init.state.b_a, torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(init.state.b_g, torch.zeros(3, dtype=torch.float64))
    assert torch.allclose(init.P, fc.P0_matrix(15))


def test_alignment_uses_velocity_heading_when_moving():
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    ds = _sim(duration=10.0, start=20.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    d = init.diagnostics
    assert d["yaw_source"] == "gnss_velocity_heading"
    assert d["gnss_speed_m_s"] > 5.0
    truth_yaw = float(ds.truth_euler_gnss[0, 2])
    truth_yaw = (truth_yaw + math.pi) % (2 * math.pi) - math.pi
    err = (d["yaw_rad"] - truth_yaw + math.pi) % (2 * math.pi) - math.pi
    assert abs(err) < 0.03
    # partial GNSS antenna velocity heading agrees with truth even with noise
    assert abs(init.state.v[0].item() - ds.truth_v_ned_imu[0, 0]) < 0.5


def test_alignment_selects_first_valid_gnss_epoch():
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    ds = _sim(duration=10.0)
    valid = ds.gnss_valid.copy()
    valid[:3] = False
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, valid, ds.t_gnss, ds.reference, fc)
    assert init.gnss_index == 3 and init.imu_index == 3 * int(round(1.0 / ds.dt_imu))
    # driver can start at the alignment epoch
    res = run_conventional(
        ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], valid[None], None,
        init.state, fc, ds.reference, t_imu=ds.t_imu, t_gnss=ds.t_gnss,
        P_init=init.P[None], start_imu_index=init.imu_index, store_features=False,
    )
    assert res.t_imu[0].item() == 3.0 and res.p_ned.shape[1] == len(ds.t_imu) - init.imu_index
    assert torch.isfinite(res.p_ned).all()


def test_production_path_never_reads_reference_truth():
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    fl = FilterConfig.from_yaml(CFG / "nav_learned.yaml")
    ds = _sim(duration=8.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)

    class ZeroPolicy:
        def __call__(self, cnn, f30, hidden):
            b = cnn.shape[0]
            return (
                torch.zeros(b, 9, 6, dtype=cnn.dtype, device=cnn.device),
                torch.zeros(b, 6, dtype=cnn.dtype, device=cnn.device),
                hidden,
            )

    def run():
        rc = run_conventional(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None], None,
                              init.state, fc, ds.reference, t_imu=ds.t_imu, t_gnss=ds.t_gnss,
                              P_init=init.P[None], store_features=False)
        rl = run_learned(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None], None,
                         ZeroPolicy(), init.state, None, fl, ds.reference, t_imu=ds.t_imu,
                         t_gnss=ds.t_gnss, P_init=init.P[None], store_features=False)
        return rc, rl

    rc1, rl1 = run()
    # Corrupt every reference array. Production code receives none of them.
    for name in list(ds.__dict__):
        arr = getattr(ds, name)
        if isinstance(arr, np.ndarray) and arr.dtype.kind == "f" and (
            name.startswith("truth_") or name in ("gnss_pv_true", "imu_ideal", "gnss_noise")
        ):
            setattr(ds, name, np.full(arr.shape, np.nan))
    init2 = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    assert torch.equal(init.state.lat, init2.state.lat)
    rc2 = run_conventional(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None], None,
                           init.state, fc, ds.reference, t_imu=ds.t_imu, t_gnss=ds.t_gnss,
                           P_init=init.P[None], store_features=False)
    rl2 = run_learned(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None], None,
                      ZeroPolicy(), init.state, None, fl, ds.reference, t_imu=ds.t_imu,
                      t_gnss=ds.t_gnss, P_init=init.P[None], store_features=False)
    assert torch.allclose(rc1.p_ned, rc2.p_ned) and torch.allclose(rc1.v_ned, rc2.v_ned)
    assert torch.allclose(rl1.p_ned, rl2.p_ned) and torch.allclose(rl1.v_ned, rl2.v_ned)
    # the alignment function has no truth/reference-data argument at all
    import inspect

    params = inspect.signature(align_gnss_aided).parameters
    assert not any("truth" in p or "reference" in p for p in params)


def test_both_filters_share_identical_initialization_and_mechanization():
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    fl = FilterConfig.from_yaml(CFG / "nav_learned.yaml")
    ds = _sim(duration=6.0)
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    # no updates: both must propagate the same nominal state from the same init
    zero_mask = torch.zeros((1, ds.t_gnss.size), dtype=torch.bool)
    rc = run_conventional(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None], zero_mask,
                          init.state, fc, ds.reference, t_imu=ds.t_imu, t_gnss=ds.t_gnss,
                          P_init=init.P[None], store_features=False)
    class P:
        def __call__(self, cnn, f30, hidden):
            raise AssertionError("policy must not be called when no update is active")

    rl = run_learned(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None], zero_mask,
                     P(), init.state, None, fl, ds.reference, t_imu=ds.t_imu, t_gnss=ds.t_gnss,
                     P_init=init.P[None], store_features=False)
    assert torch.allclose(rc.p_ned, rl.p_ned, atol=1e-12)
    assert torch.allclose(rc.v_ned, rl.v_ned, atol=1e-12)
    assert torch.allclose(rc.euler, rl.euler, atol=1e-12)
    assert rc.policy_call_count == 0 and rl.policy_call_count == 0


def test_oracle_initializer_is_labelled_test_only():
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    ds = _sim(duration=5.0)
    init = align_oracle_truth(ds, fc, imu_index=0)
    assert init.diagnostics["oracle"] is True
    truth = ds.truth_state_imu(0)
    assert torch.allclose(init.state.lat, truth.lat) and torch.allclose(init.state.q, truth.q)
    assert torch.allclose(init.P, fc.P0_matrix(15))


def test_d029_constant_turn_on_realization_is_shared_by_both_filters():
    """Both filters consume the same D029 constant-bias realization; no redraw."""
    fc = FilterConfig.from_yaml(CFG / "nav_conventional.yaml")
    fl = FilterConfig.from_yaml(CFG / "nav_learned.yaml")
    ds = _sim(duration=4.0)
    assert np.abs(ds.bias_a_const).max() > 0.0
    assert np.abs(ds.bias_g_const).max() > 0.0
    assert np.allclose(ds.bias_a_const, ds.metadata["turn_on_bias"]["accel_total_constant"])
    assert np.allclose(ds.bias_g_const, ds.metadata["turn_on_bias"]["gyro_total_constant"])
    init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss, ds.reference, fc)
    zero_mask = torch.zeros((1, ds.t_gnss.size), dtype=torch.bool)

    class Zero:
        def __call__(self, cnn, f30, hidden):
            b = cnn.shape[0]
            return (torch.zeros(b, 9, 6, dtype=cnn.dtype), torch.zeros(b, 6, dtype=cnn.dtype), hidden)

    rc = run_conventional(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None],
                          zero_mask, init.state, fc, ds.reference, t_imu=ds.t_imu, t_gnss=ds.t_gnss,
                          P_init=init.P[None], store_features=False)
    rl = run_learned(ds.imu_raw[None], ds.dt_imu, ds.gnss_pv[None], ds.gnss_valid[None],
                     zero_mask, Zero(), init.state, None, fl, ds.reference, t_imu=ds.t_imu,
                     t_gnss=ds.t_gnss, P_init=init.P[None], store_features=False)
    assert torch.allclose(rc.p_ned, rl.p_ned, atol=1e-12)
    assert torch.allclose(rc.v_ned, rl.v_ned, atol=1e-12)
    # no policy calls, no measurement feedback: the common D029 constant bias drives both
    assert rc.policy_call_count == 0 and rl.policy_call_count == 0
    assert torch.linalg.vector_norm(rc.v_ned[0, -1] - torch.as_tensor(ds.truth_v_ned_imu[-1], dtype=torch.float64)).item() > 1e-6
