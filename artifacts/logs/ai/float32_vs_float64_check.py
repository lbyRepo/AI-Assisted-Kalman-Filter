"""Reproduce the float32-vs-float64 non-equivalence check for CPU training (D018/D033)."""
import json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from dlkf.nav import SimConfig, FilterConfig, simulate, align_gnss_aided, run_learned
from dlkf.nn.train import initial_kalman_gain_bias

D = torch.float64
cfg = SimConfig.from_yaml(ROOT / "configs/ai_sim_train.yaml")
cfg.trajectory.duration_s = 20.0
cfg.trajectory.start_time_s = 0.0
cfg.gnss.outages = []
ds = simulate(cfg, seed=3001, geometry_seed=1001)
fc = FilterConfig.from_yaml(ROOT / "configs/nav_learned.yaml")
fc.track_covariance = False
init = align_gnss_aided(ds.imu_raw, ds.dt_imu, ds.gnss_pv, ds.gnss_valid, ds.t_gnss,
                        ds.reference, fc)
K_init = initial_kalman_gain_bias(fc)

class ConstPolicy(torch.nn.Module):
    def __init__(self, K):
        super().__init__()
        self.register_buffer("K", K)
    def forward(self, cnn, f30, hidden):
        b = cnn.shape[0]
        z = torch.zeros(b, 6, dtype=cnn.dtype, device=cnn.device)
        return self.K.to(cnn.dtype).expand(b, 9, 6), z, hidden

def run(dtype, K):
    imu = torch.as_tensor(ds.imu_raw, dtype=dtype)[None]
    gnss = torch.as_tensor(ds.gnss_pv, dtype=dtype)[None]
    valid = torch.ones(1, ds.gnss_pv.shape[0], dtype=torch.bool)
    truth = torch.as_tensor(ds.truth_p_ned_imu, dtype=dtype)
    policy = ConstPolicy(K)
    state = init.state.to(dtype=dtype)
    res = run_learned(imu, ds.dt_imu, gnss, valid, None, policy, state, None, fc,
                      ds.reference, t_imu=torch.as_tensor(ds.t_imu),
                      t_gnss=torch.as_tensor(ds.t_gnss), P_init=None, store_features=False)
    err = (truth - res.p_ned[0]).detach()  # frozen e = true - estimate
    return {
        "mean_squared_position_error_m2": float((err ** 2).mean().item()),
        "final_position_error_ned_m": [float(x) for x in err[-1]],
        "initial_position_error_ned_m": [float(x) for x in err[0]],
        "finite": bool(torch.isfinite(res.p_ned).all().item()),
    }

out = {
    "question": "Is CPU float32 numerically equivalent to the CPU float64 navigation reference for training?",
    "answer": "No. Training/inference uses CPU float64 only.",
    "sign_convention": "e = true - estimate (contracts §3, D003, verification §4.4; M-1 corrected)",
    "errata_M1_archive": "artifacts/logs/ai/errata_M1_estimate_minus_truth/ (original estimate-truth outputs)",
    "setup": {
        "sim_config": "configs/ai_sim_train.yaml (ADIS16465 + D029 stress draw), duration 20 s, start 0, no outage",
        "trial_seed": 3001, "geometry_seed": 1001, "filter_config": "configs/nav_learned.yaml, track_covariance false",
        "initialisation": "align_gnss_aided (data-only, at t=0)",
        "loss_metric": "mean squared NED position error over all 20 s IMU epochs vs reference truth",
        "policies": {"zero_policy": "K=0, correction=0 (pure propagation, no GNSS updates effect)",
                     "K_init_policy": "constant one-step MBKF-like gain at P0/R (H=[I6 0]), correction=0"},
    },
    "results": {
        "zero_policy": {"float64": run(D, torch.zeros(9, 6, dtype=D)),
                        "float32": run(torch.float32, torch.zeros(9, 6, dtype=D))},
        "K_init_policy": {"float64": run(D, K_init), "float32": run(torch.float32, K_init)},
    },
    "notes": [
        "float32 geodetic lat/lon (and mechanisation increments) lose metre-level position precision; the initial state conversion alone produces ~1 m error.",
        "MPS cannot run float64; MPS float32 is not equivalent and was also much slower for the sequential nav loop.",
        "Config validation rejects training.dtype != float64 and device != cpu.",
    ],
}
print(json.dumps(out, indent=2))
(Root := ROOT / "artifacts/logs/ai/float32_vs_float64_check.json").write_text(
    json.dumps(out, indent=2) + "\n")
