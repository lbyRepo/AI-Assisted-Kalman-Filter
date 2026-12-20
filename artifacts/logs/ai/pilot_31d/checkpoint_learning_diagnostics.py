"""Diagnostic: did the pilot learn anything beyond the initial K_init gain bias?"""
import json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from dlkf.nn.checkpoints import load_checkpoint
from dlkf.nn.config import load_ai_config, load_filter_config
from dlkf.nn.train import initial_kalman_gain_bias

cfg = load_ai_config(ROOT / "configs/ai_pilot_31d.yaml")
fc = load_filter_config(cfg)
K_init = initial_kalman_gain_bias(fc)

def stats(path):
    ck = load_checkpoint(path)
    sd = ck["state_dict"]
    gain_bias = sd["gain_head.bias"].reshape(9, 6)
    row = {
        "checkpoint": str(Path(path).relative_to(ROOT)),
        "best_epoch": ck.get("best_epoch"),
        "best_metric": ck.get("best_metric"),
        "training": ck.get("training"),
        "gain_bias_delta_from_K_init_max_abs": float((gain_bias - K_init).abs().max().item()),
        "gain_bias_delta_from_K_init_fro": float(torch.linalg.vector_norm(gain_bias - K_init).item()),
        "gain_bias_p_diag": [float(x) for x in torch.diag(gain_bias[0:3, 0:3])],
        "gain_bias_v_diag": [float(x) for x in torch.diag(gain_bias[3:6, 3:6])],
        "gain_bias_att_absmax": float(gain_bias[6:9].abs().max().item()),
        "accel_head_bias": [float(x) for x in sd["accel_head.bias"]],
        "gyro_head_bias": [float(x) for x in sd["gyro_head.bias"]],
        "gain_head_weight_fro": float(torch.linalg.vector_norm(sd["gain_head.weight"]).item()),
        "accel_head_weight_fro": float(torch.linalg.vector_norm(sd["accel_head.weight"]).item()),
        "gyro_head_weight_fro": float(torch.linalg.vector_norm(sd["gyro_head.weight"]).item()),
        "fc1_weight_fro": float(torch.linalg.vector_norm(sd["fc1.weight"]).item()),
        "lstm_ih0_weight_fro": float(torch.linalg.vector_norm(sd["lstm.weight_ih_l0"]).item()),
        "cnn_conv0_weight_fro": (float(torch.linalg.vector_norm(sd["cnn.convs.0.weight"]).item())
                                  if "cnn.convs.0.weight" in sd else None),
    }
    return row

out = {
    "K_init": K_init.tolist(),
    "initial": stats(ROOT / "artifacts/checkpoints/ai/pilot_31d/initial.pt"),
    "best": stats(ROOT / "artifacts/checkpoints/ai/pilot_31d/best.pt"),
    "interpretation": (
        "The initial policy has zero head weights and gain bias K_init (zero correction). "
        "The trained best policy has non-zero head weights (input-dependent gain/correction) and "
        "a changed gain bias/correction biases; the initial-vs-best validation comparisons "
        "quantify whether this extra learning improves the filtered trajectory."
    ),
}
path = ROOT / "artifacts/logs/ai/pilot_31d/checkpoint_learning_diagnostics.json"
path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(json.dumps(out, indent=2, sort_keys=True))
