#!/usr/bin/env python3
"""Gate M wrapper/hook integration self-test (DIAGNOSTIC; task-6 pre-flight).

Checks, on the frozen checkpoints and a small dev-seed simulation:
  * K_init definition: initial.pt outputs constant K_init and zero correction;
  * wrapper definitions: learned_normal, K_init, freeze_gain, zero_correction,
    zero_held_correction_at_outage, zero_policy;
  * default-off hook integration: zeroed interval/count/times, no policy calls
    inside outage, hidden freeze, and normal correction resumption post-outage.

This is not an intervention result and not Gate V evidence.  Output is labelled
DIAGNOSTIC — NOT GATE V under artifacts/logs/nav_gate_m/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dlkf.nav import FilterConfig, SimConfig, align_gnss_aided, run_learned, simulate  # noqa: E402
from dlkf.nav.core import LearnedFilter  # noqa: E402
from dlkf.nav.state import NavState  # noqa: E402
from dlkf.nn.checkpoints import load_policy  # noqa: E402
import nav_gate_m_policies as P  # noqa: E402

D = torch.float64


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tensor_list(h):
    out = []
    if h is None:
        return out
    if torch.is_tensor(h):
        return [h]
    for x in h:
        out.extend(_tensor_list(x))
    return out


def hidden_equal(a, b) -> bool:
    la, lb = _tensor_list(a), _tensor_list(b)
    return len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))


def hidden_is_none(a) -> bool:
    return len(_tensor_list(a)) == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "artifacts" / "logs" / "nav_gate_m"))
    ap.add_argument("--out", default="selftest.json")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    checks: dict[str, bool] = {}
    details: dict = {}
    checks["best_checkpoint_sha"] = sha256(P.CHECKPOINT_BEST) == (
        "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779"
    )
    checks["initial_checkpoint_sha"] = sha256(P.CHECKPOINT_INITIAL) == (
        "39938e6ea54b0058b12b85a8f6e7193fd88d0bc1002022a80a50a3290a5701a5"
    )

    torch.set_num_threads(4)
    with torch.no_grad():
        trained = load_policy(P.CHECKPOINT_BEST, dtype=torch.float64, device="cpu")
        initial = load_policy(P.CHECKPOINT_INITIAL, dtype=torch.float64, device="cpu")
        trained.eval()
        initial.eval()
        g = torch.Generator().manual_seed(20261221)
        dummy_cnn = torch.randn((2, 50, 15), generator=g, dtype=D)
        dummy_f30 = torch.randn((2, 30), generator=g, dtype=D)
        dummy_cnn2 = torch.randn((2, 50, 15), generator=g, dtype=D)
        dummy_f302 = torch.randn((2, 30), generator=g, dtype=D)

        ki1, ci1, hi1 = initial(dummy_cnn, dummy_f30, None)
        ki2, ci2, hi2 = initial(dummy_cnn2, dummy_f302, None)
        kt1, ct1, ht1 = trained(dummy_cnn, dummy_f30, None)
        k_init_matrix = ki1[0].detach().clone()
        diag = torch.diagonal(k_init_matrix).detach().cpu().tolist()
        details["K_init_diag"] = diag
        details["K_init_att_absmax"] = float(k_init_matrix[6:9].abs().max().item())
        details["K_init_all_batch_constant"] = bool(torch.equal(ki1, ki2))
        checks["initial_gain_constant_and_matches_K_init_diag"] = (
            bool(torch.equal(ki1, ki2))
            and abs(diag[0] - 0.972973) < 1e-5
            and abs(diag[4] - 0.990099) < 1e-5
        )
        checks["initial_correction_zero"] = bool(torch.all(ci1 == 0) and torch.all(ci2 == 0))

        # --- wrapper definition checks (direct call on the frozen checkpoints)
        def call_wrapper(v):
            wp = P.VariantPolicy(v, trained_policy=trained, initial_policy=initial, k_init=k_init_matrix)
            K, c, h = wp(dummy_cnn, dummy_f30, None)
            return wp, K, c, h

        wp_ln, K_ln, c_ln, h_ln = call_wrapper("learned_normal")
        checks["learned_normal_matches_trained"] = (
            torch.equal(K_ln, kt1) and torch.equal(c_ln, ct1) and hidden_equal(h_ln, ht1)
        )
        wp_ki, K_ki, c_ki, h_ki = call_wrapper("K_init")
        checks["K_init_definition"] = (
            bool(torch.allclose(K_ki, k_init_matrix.expand_as(K_ki), atol=0, rtol=0))
            and bool(torch.all(c_ki == 0))
            and hidden_equal(h_ki, hi1)
        )
        wp_fg, K_fg, c_fg, h_fg = call_wrapper("freeze_gain")
        checks["freeze_gain_definition"] = (
            bool(torch.allclose(K_fg, k_init_matrix.expand_as(K_fg), atol=0, rtol=0))
            and torch.equal(c_fg, ct1)
            and hidden_equal(h_fg, ht1)
        )
        wp_zc, K_zc, c_zc, h_zc = call_wrapper("zero_correction")
        checks["zero_correction_definition"] = (
            torch.equal(K_zc, kt1) and bool(torch.all(c_zc == 0)) and hidden_equal(h_zc, ht1)
        )
        wp_zh, K_zh, c_zh, h_zh = call_wrapper("zero_held_correction_at_outage")
        checks["zero_held_wrapper_matches_learned_normal"] = (
            torch.equal(K_zh, K_ln) and torch.equal(c_zh, c_ln) and hidden_equal(h_zh, h_ln)
        )
        wp_zp, K_zp, c_zp, h_zp = call_wrapper("zero_policy")
        checks["zero_policy_definition"] = (
            bool(torch.all(K_zp == 0)) and bool(torch.all(c_zp == 0)) and h_zp is None
        )
        details["wrapper_definitions"] = {
            "K_init_att_absmax": details["K_init_att_absmax"],
            "initial_correction_zero": checks["initial_correction_zero"],
        }

        # --- actual hook integration on a short dev-seed simulation (8 s; outage [4,6))
        sim_cfg = SimConfig.from_yaml(ROOT / "configs" / "sim_mixed.yaml")
        sim_cfg.trajectory.duration_s = 8.0
        sim_cfg.trajectory.start_time_s = 0.0
        sim_cfg.gnss.outages = [[4.0, 6.0]]
        ds = simulate(sim_cfg, seed=9501, geometry_seed=9001)
        fl = FilterConfig.from_yaml(ROOT / "configs" / "nav_learned.yaml")
        fl.track_covariance = False
        fl.gate_enabled = False
        init = align_gnss_aided(
            ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss,
            ds.reference, fl, t_imu=ds.t_imu,
        )
        imu = torch.as_tensor(ds.imu_raw, dtype=D)[None]
        gnss = torch.as_tensor(ds.gnss_pv, dtype=D)[None]
        valid = torch.as_tensor(ds.gnss_valid, dtype=torch.bool)[None]
        hook_pol = P.VariantPolicy(
            "zero_held_correction_at_outage", trained_policy=trained, initial_policy=initial,
            k_init=k_init_matrix,
        )
        res = run_learned(
            imu, ds.dt_imu, gnss, valid, valid, hook_pol, init.state, None, fl,
            ds.reference, t_imu=torch.as_tensor(ds.t_imu, dtype=D),
            t_gnss=torch.as_tensor(ds.t_gnss, dtype=D), P_init=None,
            start_imu_index=init.imu_index, store_features=False, store_covariance=False,
            diagnostic_zero_correction_interval_s=(4.0, 6.0),
        )
        zi = res.updates["diagnostic_zeroed_imu_indices"].cpu().numpy()
        t_all = torch.as_tensor(ds.t_imu, dtype=D).cpu().numpy()
        z_times = t_all[zi] if len(zi) else np.array([])
        call_times = np.asarray(res.policy_call_times, dtype=float)
        outage_calls = int(np.sum((call_times >= 4.0) & (call_times < 6.0)))
        checks["hook_300s_style_count_for_8s_test"] = bool(len(zi) == 100)
        checks["hook_zeroed_times_bounds"] = bool(
            len(zi) > 0 and abs(float(z_times[0]) - 4.02) < 1e-9 and abs(float(z_times[-1]) - 6.0) < 1e-9
        )
        checks["hook_no_policy_calls_in_outage"] = outage_calls == 0
        # hidden freeze: first post-outage call hidden input equals last pre-outage call output
        pre_idx = [k for k, t in enumerate(res.policy_call_times) if t < 4.0]
        post_idx = [k for k, t in enumerate(res.policy_call_times) if t >= 6.0]
        checks["hook_hidden_freeze"] = bool(
            pre_idx and post_idx
            and hook_pol.hidden_in_fp[post_idx[0]] == hook_pol.hidden_out_fp[pre_idx[-1]]
        )
        # correction resumption: from the first post-outage update, normal policy c applies.
        first_post_call = post_idx[0]
        t_post = float(res.policy_call_times[first_post_call])
        j_post = int(np.argmin(np.abs(ds.t_gnss - t_post)))
        i_post = int(res.gnss_to_imu[j_post].item())
        st = NavState(
            lat=res.lat[0:1, i_post], lon=res.lon[0:1, i_post], h=res.h[0:1, i_post],
            v=res.v_ned[0:1, i_post], q=res.q_nb[0:1, i_post], b_a=None, b_g=None,
        )
        c_post = torch.as_tensor(hook_pol.c_used[first_post_call][0], dtype=D)[None]
        manual = LearnedFilter(fl, ds.reference, st, imu_correction=c_post, track_covariance=False)
        manual.propagate(imu[0, i_post + 1][None], ds.dt_imu)
        p_err = float(torch.max(torch.abs(manual.state.position_ned(ds.reference) - res.p_ned[0:1, i_post + 1])).item())
        q_err = float(torch.max(torch.abs(manual.state.q - res.q_nb[0:1, i_post + 1])).item())
        checks["hook_post_outage_correction_resumption"] = bool(p_err < 1e-10 and q_err < 1e-12)
        details["hook_integration"] = {
            "zeroed_count": int(len(zi)),
            "zeroed_first_time_s": float(z_times[0]) if len(z_times) else None,
            "zeroed_last_time_s": float(z_times[-1]) if len(z_times) else None,
            "outage_policy_calls": outage_calls,
            "first_post_outage_call_time_s": t_post,
            "post_outage_propagation_error_m": p_err,
            "post_outage_q_error": q_err,
            "policy_calls": int(res.policy_call_count),
        }
        details["checkpoint_hashes"] = {
            "best": sha256(P.CHECKPOINT_BEST),
            "initial": sha256(P.CHECKPOINT_INITIAL),
        }
        details["code_hashes"] = {
            "runners.py": sha256(ROOT / "src/dlkf/nav/runners.py"),
            "policies.py": sha256(ROOT / "scripts/nav_gate_m_policies.py"),
            "selftest.py": sha256(Path(__file__).resolve()),
        }

    all_pass = all(bool(v) for v in checks.values())
    out = {
        "diagnostic_not_gate_v": True,
        "label": "DIAGNOSTIC — NOT GATE V",
        "artifact": "Gate M wrapper/hook integration self-test",
        "all_checks_pass": all_pass,
        "checks": checks,
        "details": details,
        "note": "Pre-flight wrapper/hook integration test on frozen checkpoints and a short dev-seed simulation; not an intervention result; not Gate V evidence.",
    }
    outpath = outdir / args.out
    outpath.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"all_checks_pass": all_pass, "checks": checks}, indent=2))
    print("wrote", outpath)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
