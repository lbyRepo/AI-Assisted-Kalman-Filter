#!/usr/bin/env python3
"""Training-vs-validation overfitting diagnostics from saved AI pilot logs.

Reads ONLY saved logs under ``artifacts/logs/ai/<run>/`` (epochs.jsonl,
validation.jsonl, history_summary.json, summary.json, config_used.yaml) and
the frozen checkpoints (hash check only).  No training, no reruns, no new seeds,
no verification-seed use, and no modification of frozen results.

Outputs (under ``artifacts/logs/ai/overfit_check/`` and mirrored to each run's
``overfit_check/`` directory):
  * pilot_30d_overfit_check.png/.pdf  (primary 30-D; 31-D is a supplementary figure)
  * overfit_curves_30d.csv/.json
  * pilot_31d_overfit_supplement.png/.pdf
  * overfit_curves_31d.csv/.json

Definitions used for the directly comparable curves
---------------------------------------------------
Training total unweighted loss = sum of ``loss_components_mean`` position,
velocity and attitude from epochs.jsonl (unweighted Smooth-L1, beta=1; the
per-epoch mean of the per-step values).  Validation total unweighted loss =
``loss_components.total_unweighted`` from validation.jsonl (same unweighted
P+V+A definition; eval mode).  ``loss_weighted_mean`` is deliberately NOT
used for comparison because training optimises the adaptive weighted loss.

The task is diagnostic only; see ``overfit_report.md`` / docs/ai_overfit_check.md
for the verdict and caveats.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import yaml

COMPONENTS = ("position", "velocity", "attitude")
PHASE_KEYS = ("warm_up", "length_ramp", "outage_phase")
PHASE_FILL = {
    "warm_up": "#F1E8FF",
    "length_ramp": "#FFF4D6",
    "outage_phase": "#E4F1FB",
}

# Colour-blind-friendly series palette.
C_TRAIN_RAW = "#6C8EBF"
C_TRAIN_MA = "#1F4E79"
C_VAL = "#C0392B"
C_BEST = "#111111"
C_FINAL = "#2E7D32"
C_GAP_RAW = "#6A3D9A"
C_GAP_MA = "#B07AA1"

RUN_SPECS = {
    "pilot_30d": {
        "role": "primary verification candidate (paper-consistent 30-D; D040)",
        "figure": "pilot_30d_overfit_check",
        "title": "Primary 30-D DLKF pilot: training vs validation loss",
    },
    "pilot_31d": {
        "role": "reported ablation/sensitivity (31-D CNN-scalar; D040)",
        "figure": "pilot_31d_overfit_supplement",
        "title": "Supplementary 31-D ablation/sensitivity: training vs validation loss",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_root(start: Path) -> Path:
    for p in (start, *start.parents):
        if (p / "src" / "dlkf" / "nn" / "train.py").is_file() and (p / "artifacts" / "logs" / "ai").is_dir():
            return p
    raise RuntimeError(f"could not find repository root from {start}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _slope(xs: list[int] | np.ndarray, ys: list[float] | np.ndarray) -> float | None:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if x.size < 2 or float(np.ptp(x)) == 0.0:
        return None
    return float(np.polyfit(x, y, 1)[0])


def _fmean(xs: list[float]) -> float:
    return float(np.mean(np.asarray(xs, dtype=float)))


def _fstd(xs: list[float]) -> float:
    return float(np.std(np.asarray(xs, dtype=float), ddof=1)) if len(xs) > 1 else 0.0


def _phase_for(epoch: int, short_epochs: int, outage_from: int) -> str:
    if epoch < short_epochs:
        return "warm_up"
    if epoch < outage_from:
        return "length_ramp"
    return "outage_phase"


def _trailing_mean(values: list[float], window: int = 5) -> list[float]:
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(float(np.mean(values[lo : i + 1])))
    return out


def load_run(root: Path, run: str) -> dict[str, Any]:
    log_dir = root / "artifacts" / "logs" / "ai" / run
    epochs = _read_jsonl(log_dir / "epochs.jsonl")
    validation = [v for v in _read_jsonl(log_dir / "validation.jsonl") if v.get("event") == "validation"]
    summary = json.loads((log_dir / "summary.json").read_text())
    history = json.loads((log_dir / "history_summary.json").read_text())
    cfg = yaml.safe_load((log_dir / "config_used.yaml").read_text())

    if not epochs or not validation:
        raise RuntimeError(f"{run}: missing epochs/validation logs")
    if history.get("epochs") != epochs or history.get("validation") != _read_jsonl(log_dir / "validation.jsonl"):
        raise RuntimeError(f"{run}: history_summary.json does not match epochs.jsonl/validation.jsonl")
    if int(summary["epochs_completed"]) != len(epochs):
        raise RuntimeError(f"{run}: epochs_completed mismatch")

    # Phase definition from the saved run config (fallback values match this pilot).
    tr_cfg = cfg["training"]
    warm = tr_cfg["warmup"]
    short_epochs = int(warm.get("short_epochs", 20))
    outage_from = int(tr_cfg["outages"].get("enabled_from_epoch", 40))
    ramp_end = int(warm.get("ramp_end_epoch", 40))
    if outage_from != ramp_end:
        raise RuntimeError(f"{run}: expected outage_from_epoch == ramp_end_epoch for this saved pilot")
    short_len = float(warm.get("short_length_s", 20.0))
    dur = [float(x) for x in tr_cfg["outages"].get("duration_range_s", [10.0, 30.0])]
    stride = [float(x) for x in tr_cfg["outages"].get("update_stride_s_range", [2.0, 5.0])]
    ramp_lengths = [float(e["length_s"]) for e in epochs if short_epochs <= int(e["epoch"]) < outage_from]
    ramp_start_len = min(ramp_lengths) if ramp_lengths else short_len
    ramp_end_len = max(ramp_lengths) if ramp_lengths else float(cfg["data"]["length_s"])
    phase_labels = {
        "warm_up": f"warm-up ({short_len:g} s, no outage)",
        "length_ramp": f"length ramp ({ramp_start_len:g}->{ramp_end_len:g} s, no outage)",
        "outage_phase": f"{float(cfg['data']['length_s']):g} s + outages ({dur[0]:g}-{dur[1]:g} s, stride {stride[0]:g}-{stride[1]:g} s)",
    }
    phase_figure_labels = {
        "warm_up": f"warm-up\n({short_len:g} s, no outage)",
        "length_ramp": f"length ramp\n({ramp_start_len:g}->{ramp_end_len:g} s, no outage)",
        "outage_phase": f"{float(cfg['data']['length_s']):g} s + outages\n({dur[0]:g}-{dur[1]:g} s, stride {stride[0]:g}-{stride[1]:g} s)",
    }
    phases = {
        "warm_up": [0, short_epochs - 1],
        "length_ramp": [short_epochs, outage_from - 1],
        "outage_phase": [outage_from, int(epochs[-1]["epoch"])],
    }

    # Per-epoch training rows.
    rows: list[dict[str, Any]] = []
    train_by_epoch: dict[int, dict[str, Any]] = {}
    train_totals: list[float] = []
    for e in epochs:
        ep = int(e["epoch"])
        comps = {k: float(e["loss_components_mean"][k]) for k in COMPONENTS}
        total = float(sum(comps.values()))
        row = {
            "epoch": ep,
            "phase": _phase_for(ep, short_epochs, outage_from),
            "phase_label": phase_labels[_phase_for(ep, short_epochs, outage_from)],
            "length_s": float(e["length_s"]),
            "outages_enabled": bool(e["outages_enabled"]),
            "train_position": comps["position"],
            "train_velocity": comps["velocity"],
            "train_attitude": comps["attitude"],
            "train_total_unweighted": total,
            "train_loss_weighted_mean": float(e["loss_weighted_mean"]),
            "train_grad_norm_mean": float(e["grad_norm_mean"]),
            "train_grad_norm_max": float(e["grad_norm_max"]),
            "train_weights_mean": {k: float(e["weights_mean"][k]) for k in COMPONENTS},
        }
        rows.append(row)
        train_by_epoch[ep] = row
        train_totals.append(total)
    ma5 = _trailing_mean(train_totals, window=5)
    for row, m in zip(rows, ma5):
        row["train_total_ma5"] = float(m)
        row["train_components_ma5"] = {
            k: _fmean([r[f"train_{k}"] for r in rows[max(0, row["epoch"] - 4) : row["epoch"] + 1]]) for k in COMPONENTS
        }

    # Validation rows aligned to training epochs.
    val_by_epoch: dict[int, dict[str, Any]] = {}
    for v in validation:
        ep = int(v["epoch"])
        c = v["loss_components"]
        comps = {k: float(c[k]) for k in COMPONENTS}
        total = float(c["total_unweighted"])
        if abs(total - sum(comps.values())) > 1e-9:
            raise RuntimeError(f"{run}: validation total_unweighted != sum components at epoch {ep}")
        val_by_epoch[ep] = {
            "epoch": ep,
            "phase": _phase_for(ep, short_epochs, outage_from),
            "phase_label": phase_labels[_phase_for(ep, short_epochs, outage_from)],
            "validation_position": comps["position"],
            "validation_velocity": comps["velocity"],
            "validation_attitude": comps["attitude"],
            "validation_total_unweighted": total,
            "all_metrics": v.get("metrics", {}),
            "active_updates": v.get("active_updates"),
            "num_samples": v.get("num_samples"),
            "validation_geometry_seeds": v.get("validation_geometry_seeds"),
            "validation_trial_seeds": v.get("validation_trial_seeds"),
        }

    # Match training and validation at actual validation epochs.
    val_epochs = sorted(val_by_epoch)
    for ep in val_epochs:
        row = train_by_epoch.get(ep)
        if row is None:
            raise RuntimeError(f"{run}: validation epoch {ep} has no matching training row")
        val = val_by_epoch[ep]
        row.update(
            {
                "is_validation_epoch": True,
                "validation_position": val["validation_position"],
                "validation_velocity": val["validation_velocity"],
                "validation_attitude": val["validation_attitude"],
                "validation_total_unweighted": val["validation_total_unweighted"],
                "validation_minus_train_total": float(val["validation_total_unweighted"] - row["train_total_unweighted"]),
                "validation_minus_train_ma5": float(val["validation_total_unweighted"] - row["train_total_ma5"]),
                "validation_over_train_ratio": float(val["validation_total_unweighted"] / row["train_total_unweighted"]),
            }
        )
    for row in rows:
        row.setdefault("is_validation_epoch", False)
        for k in (
            "validation_position",
            "validation_velocity",
            "validation_attitude",
            "validation_total_unweighted",
            "validation_minus_train_total",
            "validation_minus_train_ma5",
            "validation_over_train_ratio",
        ):
            row.setdefault(k, None)

    # Best/final validation epochs.
    best_epoch = int(summary["best_epoch"])
    best_val = float(summary["best_metric"])
    argmin = min(validation, key=lambda v: float(v["metric_value"]))
    if int(argmin["epoch"]) != best_epoch or abs(float(argmin["metric_value"]) - best_val) > 1e-12:
        raise RuntimeError(f"{run}: summary best_epoch/best_metric does not match validation.jsonl minimum")
    final_epoch = int(epochs[-1]["epoch"])
    if final_epoch not in val_by_epoch:
        raise RuntimeError(f"{run}: no validation record at final epoch {final_epoch}")
    final_val = float(val_by_epoch[final_epoch]["validation_total_unweighted"])

    for row in rows:
        row["is_best_epoch"] = row["epoch"] == best_epoch
        row["is_final_epoch"] = row["epoch"] == final_epoch
    for ep, val in val_by_epoch.items():
        val["is_best_epoch"] = ep == best_epoch
        val["is_final_epoch"] = ep == final_epoch
        val["is_initial_validation"] = ep == 0 and bool(tr_cfg.get("evaluation", {}).get("evaluate_initial", True))

    # Matched validation points (with gaps etc.).
    validation_points: list[dict[str, Any]] = []
    for ep in val_epochs:
        row = train_by_epoch[ep]
        val = val_by_epoch[ep]
        pt = {
            "epoch": ep,
            "phase": val["phase"],
            "phase_label": val["phase_label"],
            "validation_position": val["validation_position"],
            "validation_velocity": val["validation_velocity"],
            "validation_attitude": val["validation_attitude"],
            "validation_total_unweighted": val["validation_total_unweighted"],
            "training_position": row["train_position"],
            "training_velocity": row["train_velocity"],
            "training_attitude": row["train_attitude"],
            "training_total_unweighted": row["train_total_unweighted"],
            "training_total_ma5": row["train_total_ma5"],
            "validation_minus_train_total": row["validation_minus_train_total"],
            "validation_minus_train_ma5": row["validation_minus_train_ma5"],
            "validation_over_train_ratio": row["validation_over_train_ratio"],
            "is_best_epoch": val["is_best_epoch"],
            "is_final_epoch": val["is_final_epoch"],
            "is_initial_validation": val["is_initial_validation"],
        }
        validation_points.append(pt)

    # ------------------------------------------------------------------ metrics
    def row_at(ep: int) -> dict[str, Any]:
        return train_by_epoch[ep]

    tb = row_at(best_epoch)
    tf = row_at(final_epoch)
    gap_best = float(best_val - tb["train_total_unweighted"])
    gap_final = float(final_val - tf["train_total_unweighted"])
    gap_ma5_best = float(best_val - tb["train_total_ma5"])
    gap_ma5_final = float(final_val - tf["train_total_ma5"])
    best_to_final = {
        "best_epoch": best_epoch,
        "final_epoch": final_epoch,
        "validation_best": best_val,
        "validation_final": final_val,
        "validation_delta": float(final_val - best_val),
        "validation_pct_of_best": float((final_val - best_val) / best_val * 100.0),
        "training_at_best": float(tb["train_total_unweighted"]),
        "training_at_final": float(tf["train_total_unweighted"]),
        "training_delta": float(tf["train_total_unweighted"] - tb["train_total_unweighted"]),
        "training_pct": float((tf["train_total_unweighted"] - tb["train_total_unweighted"]) / tb["train_total_unweighted"] * 100.0),
        "training_ma5_at_best": float(tb["train_total_ma5"]),
        "training_ma5_at_final": float(tf["train_total_ma5"]),
        "training_ma5_delta": float(tf["train_total_ma5"] - tb["train_total_ma5"]),
        "training_ma5_pct": float((tf["train_total_ma5"] - tb["train_total_ma5"]) / tb["train_total_ma5"] * 100.0),
        "gap_raw_at_best": gap_best,
        "gap_raw_at_final": gap_final,
        "gap_raw_delta": float(gap_final - gap_best),
        "gap_ma5_at_best": gap_ma5_best,
        "gap_ma5_at_final": gap_ma5_final,
        "gap_ma5_delta": float(gap_ma5_final - gap_ma5_best),
        "ratio_at_best": float(best_val / tb["train_total_unweighted"]),
        "ratio_at_final": float(final_val / tf["train_total_unweighted"]),
    }

    # Late phase: training epochs >= outage_from; validation points >= outage_from.
    late_train_epochs = list(range(outage_from, final_epoch + 1))
    late_train_vals = [row_at(e)["train_total_unweighted"] for e in late_train_epochs]
    late_train_ma5 = [row_at(e)["train_total_ma5"] for e in late_train_epochs]
    # For the trailing-5 mean, use epochs whose window is fully inside the outage phase.
    late_ma5_epochs = [e for e in late_train_epochs if e >= outage_from + 4]
    late_ma5_vals = [row_at(e)["train_total_ma5"] for e in late_ma5_epochs]
    late_val = [v for v in validation if int(v["epoch"]) >= outage_from]
    late_val_epochs = [int(v["epoch"]) for v in late_val]
    late_val_vals = [float(v["metric_value"]) for v in late_val]
    late_gap_raw = [val_by_epoch[e]["validation_total_unweighted"] - row_at(e)["train_total_unweighted"] for e in late_val_epochs]
    late_gap_ma5 = [val_by_epoch[e]["validation_total_unweighted"] - row_at(e)["train_total_ma5"] for e in late_val_epochs]
    late_phase = {
        "training_epoch_range": [outage_from, final_epoch],
        "validation_epochs": late_val_epochs,
        "training_total": {
            "start": float(late_train_vals[0]),
            "end": float(late_train_vals[-1]),
            "delta": float(late_train_vals[-1] - late_train_vals[0]),
            "pct": float((late_train_vals[-1] - late_train_vals[0]) / late_train_vals[0] * 100.0),
            "slope_per_epoch": _slope(late_train_epochs, late_train_vals),
            "min": float(np.min(late_train_vals)),
            "max": float(np.max(late_train_vals)),
            "mean": _fmean(late_train_vals),
            "ma5_epoch_range": [late_ma5_epochs[0], late_ma5_epochs[-1]],
            "ma5_start": float(late_ma5_vals[0]),
            "ma5_end": float(late_ma5_vals[-1]),
            "ma5_slope_per_epoch": _slope(late_ma5_epochs, late_ma5_vals),
        },
        "validation_total": {
            "mean": _fmean(late_val_vals),
            "std": _fstd(late_val_vals),
            "min": float(np.min(late_val_vals)),
            "max": float(np.max(late_val_vals)),
            "slope_per_epoch": _slope(late_val_epochs, late_val_vals),
            "first_epoch": int(late_val_epochs[0]),
            "first": float(late_val_vals[0]),
            "last_epoch": int(late_val_epochs[-1]),
            "last": float(late_val_vals[-1]),
        },
        "gap_raw": {
            "mean": _fmean(late_gap_raw),
            "std": _fstd(late_gap_raw),
            "min": float(np.min(late_gap_raw)),
            "max": float(np.max(late_gap_raw)),
            "slope_per_epoch": _slope(late_val_epochs, late_gap_raw),
        },
        "gap_ma5": {
            "mean": _fmean(late_gap_ma5),
            "std": _fstd(late_gap_ma5),
            "min": float(np.min(late_gap_ma5)),
            "max": float(np.max(late_gap_ma5)),
            "slope_per_epoch": _slope(late_val_epochs, late_gap_ma5),
        },
    }

    # Post-best window.
    post_val = [v for v in validation_points if int(v["epoch"]) > best_epoch]
    post_val_epochs = [int(v["epoch"]) for v in post_val]
    post_val_vals = [float(v["validation_total_unweighted"]) for v in post_val]
    post_train_epochs = list(range(best_epoch, final_epoch + 1))
    post_train_vals = [row_at(e)["train_total_unweighted"] for e in post_train_epochs]
    post_best = {
        "best_epoch": best_epoch,
        "validation_points_after_best": post_val_epochs,
        "validation_values_after_best": post_val_vals,
        "post_best_validation_monotonic_rise": bool(
            len(post_val_vals) >= 2 and all(b > a for a, b in zip(post_val_vals[:-1], post_val_vals[1:]))
        ),
        "validation_endpoint_delta": float(final_val - best_val),
        "training_endpoint_delta": float(tf["train_total_unweighted"] - tb["train_total_unweighted"]),
        "training_ols_slope_per_epoch": _slope(post_train_epochs, post_train_vals),
        "validation_ols_slope_per_epoch": _slope(post_val_epochs, post_val_vals),
        "note": "Only actual validation epochs after best are listed. With two post-best points the OLS slope is not a trend estimate; use the endpoint values and the late-phase (44-79) regression in late_phase.",
    }

    # Components at best/final (absolute and relative gap).
    def component_compare(ep: int) -> dict[str, Any]:
        tr = row_at(ep)
        va = val_by_epoch[ep]
        out = {}
        for k in COMPONENTS:
            t = float(tr[f"train_{k}"])
            v = float(va[f"validation_{k}"])
            out[k] = {
                "training": t,
                "validation": v,
                "gap_abs": float(v - t),
                "ratio_val_over_train": float(v / t),
                "gap_fraction_of_total_gap": None,  # filled below
            }
        total_gap = sum(out[k]["gap_abs"] for k in COMPONENTS)
        for k in COMPONENTS:
            out[k]["gap_fraction_of_total_gap"] = float(out[k]["gap_abs"] / total_gap) if total_gap else None
        return out

    comp_best = component_compare(best_epoch)
    comp_final = component_compare(final_epoch)

    # Phase transitions and boundary jumps.
    b19, b20, b39, b40 = row_at(19), row_at(20), row_at(39), row_at(40)
    v39 = float(val_by_epoch[39]["validation_total_unweighted"]) if 39 in val_by_epoch else None
    v44 = float(val_by_epoch[44]["validation_total_unweighted"]) if 44 in val_by_epoch else None
    phase_transitions = {
        "warm_up_to_ramp_epoch": short_epochs,
        "ramp_to_outage_epoch": outage_from,
        "training_at_epoch_19": float(b19["train_total_unweighted"]),
        "training_at_epoch_20": float(b20["train_total_unweighted"]),
        "training_at_epoch_39": float(b39["train_total_unweighted"]),
        "training_at_epoch_40": float(b40["train_total_unweighted"]),
        "training_jump_40_vs_39_pct": float((b40["train_total_unweighted"] - b39["train_total_unweighted"]) / b39["train_total_unweighted"] * 100.0),
        "validation_at_epoch_39": v39,
        "validation_at_next_eval_after_40": v44,
        "validation_change_39_to_first_post40_eval_pct": (
            float((v44 - v39) / v39 * 100.0) if v39 is not None and v44 is not None else None
        ),
        "validation_epochs_after_40": [e for e in val_epochs if e >= outage_from],
    }

    # Explicit classic-overfitting signature check.
    validation_rises_after_best = bool(final_val > best_val)
    training_falls_after_best = bool(tf["train_total_unweighted"] < tb["train_total_unweighted"])
    best_far_before_final = bool(final_epoch - best_epoch >= 10)
    gap_slope_raw = late_phase["gap_raw"]["slope_per_epoch"]
    gap_slope_ma5 = late_phase["gap_ma5"]["slope_per_epoch"]
    gap_slope_positive = bool(
        (gap_slope_raw is not None and gap_slope_raw > 0.0)
        or (gap_slope_ma5 is not None and gap_slope_ma5 > 0.0)
    )
    post_best_monotonic = bool(post_best["post_best_validation_monotonic_rise"])
    classic_signature = bool(
        best_far_before_final
        and validation_rises_after_best
        and training_falls_after_best
        and gap_slope_positive
        and post_best_monotonic
    )
    diagnostic_flags = {
        "best_far_before_final_ge_10_epochs": best_far_before_final,
        "validation_rises_best_to_final": validation_rises_after_best,
        "training_falls_best_to_final_raw": training_falls_after_best,
        "post_best_validation_points": post_val_epochs,
        "post_best_validation_monotonic_rise": post_best_monotonic,
        "late_phase_gap_slope_raw": gap_slope_raw,
        "late_phase_gap_slope_ma5": gap_slope_ma5,
        "late_phase_gap_slope_positive": gap_slope_positive,
        "late_phase_validation_slope_negative": bool(
            late_phase["validation_total"]["slope_per_epoch"] is not None
            and late_phase["validation_total"]["slope_per_epoch"] < 0.0
        ),
        "late_phase_training_slope_negative": bool(
            late_phase["training_total"]["slope_per_epoch"] is not None
            and late_phase["training_total"]["slope_per_epoch"] < 0.0
        ),
        "training_ma5_final_below_best": bool(tf["train_total_ma5"] < tb["train_total_ma5"]),
        "classic_overfitting_signature": classic_signature,
        "weak_nonmonotonic_late_signal": bool(
            validation_rises_after_best and training_falls_after_best and not classic_signature
        ),
    }

    # Source and checkpoint hashes.
    source_paths = [
        "epochs.jsonl",
        "validation.jsonl",
        "history_summary.json",
        "summary.json",
        "config_used.yaml",
    ]
    source_hashes: dict[str, str] = {}
    for name in source_paths:
        p = log_dir / name
        if not p.is_file():
            raise RuntimeError(f"{run}: missing source {p}")
        source_hashes[str(p.relative_to(root))] = sha256_file(p)
    ckpt_best = root / "artifacts" / "checkpoints" / "ai" / run / "best.pt"
    ckpt_last = root / "artifacts" / "checkpoints" / "ai" / run / "last.pt"
    checkpoint_hashes = {
        str(ckpt_best.relative_to(root)): sha256_file(ckpt_best) if ckpt_best.is_file() else None,
        str(ckpt_last.relative_to(root)): sha256_file(ckpt_last) if ckpt_last.is_file() else None,
    }

    metadata = {
        "run_id": run,
        "role": RUN_SPECS[run]["role"],
        "primary_or_supplementary": "primary" if run == "pilot_30d" else "supplementary",
        "analysis_date": "2026-12-21",
        "scope": "Saved pilot logs only; no training, retraining, reruns, new seeds, or verification-seed use.",
        "selection_metric": str(summary.get("selection_metric")),
        "paper_scale": bool(summary.get("paper_scale")),
        "epochs_completed": int(summary["epochs_completed"]),
        "global_steps": int(summary["global_steps"]),
        "dataset_trajectories": int(summary["dataset_trajectories"]),
        "dataset_simulated_hours": float(summary["dataset_simulated_hours"]),
        "batch_size": int(summary["batch_size"]),
        "best_epoch": best_epoch,
        "best_validation_total_unweighted": best_val,
        "best_checkpoint": summary.get("checkpoint_best"),
        "last_checkpoint": summary.get("checkpoint_last"),
        "last_val_epoch": int(summary["last_val_epoch"]),
        "run_config_hash_recorded": summary.get("config_hash"),
        "checkpoint_hashes": checkpoint_hashes,
        "source_hashes": source_hashes,
        "history_summary_consistent_with_jsonl": True,
        "training_protocol": {
            "data_length_s": float(cfg["data"]["length_s"]),
            "warmup_short_epochs": short_epochs,
            "warmup_short_length_s": short_len,
            "ramp_end_epoch": ramp_end,
            "outage_enabled_from_epoch": outage_from,
            "outage_duration_range_s": dur,
            "update_stride_range_s": stride,
            "start_mode": cfg["data"]["training"].get("start_mode"),
            "start0_fraction": cfg["data"]["training"].get("start0_fraction"),
            "geometry_seed_start": int(cfg["data"]["training"].get("geometry_seed_start", -1)),
            "trial_seed_start": int(cfg["data"]["training"].get("trial_seed_start", -1)),
            "num_samples": int(cfg["data"]["training"].get("num_samples", -1)),
            "dropout_rate": float(cfg["model"].get("dropout", 0.0)),
            "note": "Training losses are logged during optimization with the model in train mode (dropout active); they are means over the epoch's training batches.",
        },
        "validation_protocol": {
            "length_s": float(cfg["data"]["validation"]["length_s"]),
            "outage_intervals_s": cfg["data"]["validation"].get("outage_intervals_s"),
            "stride_s": float(cfg["data"]["validation"].get("stride_s", 1.0)),
            "geometry_seeds": cfg["data"]["validation"].get("geometry_seeds"),
            "trial_seeds": cfg["data"]["validation"].get("trial_seeds"),
            "evaluate_initial": bool(tr_cfg.get("evaluation", {}).get("evaluate_initial", True)),
            "val_every_epochs": int(tr_cfg.get("evaluation", {}).get("val_every_epochs", 5)),
            "note": "Validation is eval/no-grad on fixed 120 s windows with outage [60,90) s and stride 1 s; markers are the actual evaluation epochs in validation.jsonl.",
        },
        "phases": phases,
        "phase_labels": phase_labels,
    }
    definitions = {
        "training_total_unweighted": "sum of epochs.jsonl loss_components_mean position + velocity + attitude (unweighted Smooth-L1, beta=1; mean over training batches in the epoch)",
        "validation_total_unweighted": "validation.jsonl loss_components.total_unweighted (= position + velocity + attitude; unweighted Smooth-L1, beta=1; eval mode)",
        "training_total_ma5": "trailing 5-epoch mean of training_total_unweighted over the current and previous 4 epochs (min 1 for early epochs); visual/trend aid only",
        "validation_minus_train_total": "validation_total_unweighted - training_total_unweighted at the matched epoch",
        "validation_minus_train_ma5": "validation_total_unweighted - training_total_ma5 at the matched epoch",
        "validation_over_train_ratio": "validation_total_unweighted / training_total_unweighted at the matched epoch",
        "best_epoch": "epoch of minimum validation_total_unweighted (pre-registered selection metric; best.pt)",
        "final_epoch": "last training epoch (79); last.pt saved there",
        "gap": "validation - training; positive means validation loss is higher",
    }

    analysis: dict[str, Any] = {
        "metadata": metadata,
        "definitions": definitions,
        "epochs": rows,
        "validation_points": validation_points,
        "best_to_final": best_to_final,
        "late_phase": late_phase,
        "post_best": post_best,
        "component_comparison_at_best": comp_best,
        "component_comparison_at_final": comp_final,
        "phase_transitions": phase_transitions,
        "diagnostic_flags": diagnostic_flags,
        "source_hashes": source_hashes,
    }
    return analysis


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _shade_phases(ax: plt.Axes, phases: dict[str, list[int]]) -> None:
    for key in PHASE_KEYS:
        lo, hi = phases[key]
        if hi >= lo:
            ax.axvspan(lo, hi + 1, color=PHASE_FILL[key], alpha=0.75, lw=0, zorder=0)


def _mark_guides(ax: plt.Axes, best_epoch: int, final_epoch: int, short_epochs: int, outage_from: int, *, final_line: bool = True) -> None:
    for x in (short_epochs, outage_from):
        ax.axvline(x, color="#666666", lw=0.75, ls="-", alpha=0.65, zorder=1)
    ax.axvline(best_epoch, color=C_BEST, lw=1.15, ls="--", alpha=0.9, zorder=1.2)
    if final_line:
        ax.axvline(final_epoch, color=C_FINAL, lw=1.05, ls=":", alpha=0.9, zorder=1.2)


def _plot_total_full(ax: plt.Axes, a: dict[str, Any]) -> None:
    rows = a["epochs"]
    ep = [r["epoch"] for r in rows]
    tr = [r["train_total_unweighted"] for r in rows]
    ma = [r["train_total_ma5"] for r in rows]
    vp = a["validation_points"]
    vx = [p["epoch"] for p in vp]
    vy = [p["validation_total_unweighted"] for p in vp]
    meta = a["metadata"]
    phases = meta["phases"]
    _shade_phases(ax, phases)
    _mark_guides(ax, meta["best_epoch"], meta["epochs_completed"] - 1, meta["training_protocol"]["warmup_short_epochs"], meta["training_protocol"]["outage_enabled_from_epoch"])
    ax.plot(ep, tr, color=C_TRAIN_RAW, lw=0.85, alpha=0.65, marker=".", ms=2.2, zorder=2, label="train raw")
    ax.plot(ep, ma, color=C_TRAIN_MA, lw=2.05, zorder=3, label="train trailing 5-epoch mean")
    ax.plot(vx, vy, color=C_VAL, lw=1.45, ls=(0, (4, 2)), marker="o", ms=4.8, zorder=5, label="validation actual")
    # Highlight best and final validation points.
    b = [p for p in vp if p["is_best_epoch"]][0]
    f = [p for p in vp if p["is_final_epoch"]][0]
    ax.plot([b["epoch"]], [b["validation_total_unweighted"]], marker="*", ms=13, color="black", zorder=7)
    ax.plot([f["epoch"]], [f["validation_total_unweighted"]], marker="s", ms=5.5, color=C_FINAL, zorder=6)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 5.2)
    ax.set_yticks([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.set_xlim(-1, meta["epochs_completed"])
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    ax.set_ylabel("unweighted total loss (log scale)")
    ax.set_title("(a) Total unweighted loss - full history (log scale)", loc="left", fontweight="bold")
    # Phase labels at the top of the panel (shading identifies phases).
    labels = meta["phase_labels"]
    for key, x in (("warm_up", 9.5), ("length_ramp", 29.5), ("outage_phase", 59.5)):
        ax.text(
            x,
            0.965,
            {
                "warm_up": "warm-up\n20 s, no outage",
                "length_ramp": "length ramp\n22->60 s, no outage",
                "outage_phase": "60 s + outages\n(10-30 s, stride 2-5 s)",
            }[key],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.1,
            color="#444444",
            zorder=8,
        )
    # Transition labels just to the right of each boundary line, below the curves.
    ax.text(20.8, 0.058, "ep 20", fontsize=7.0, color="#555555", ha="left", va="bottom", zorder=8)
    ax.text(40.8, 0.058, "ep 40", fontsize=7.0, color="#555555", ha="left", va="bottom", zorder=8)


def _plot_total_late(ax: plt.Axes, a: dict[str, Any]) -> None:
    rows = a["epochs"]
    meta = a["metadata"]
    best_epoch = meta["best_epoch"]
    final_epoch = meta["epochs_completed"] - 1
    outage_from = meta["training_protocol"]["outage_enabled_from_epoch"]
    short_epochs = meta["training_protocol"]["warmup_short_epochs"]
    r = [x for x in rows if x["epoch"] >= outage_from]
    ep = [x["epoch"] for x in r]
    tr = [x["train_total_unweighted"] for x in r]
    ma = [x["train_total_ma5"] for x in r]
    vp = [x for x in a["validation_points"] if x["epoch"] >= outage_from]
    vx = [p["epoch"] for p in vp]
    vy = [p["validation_total_unweighted"] for p in vp]
    ax.axvspan(outage_from, final_epoch + 1, color=PHASE_FILL["outage_phase"], alpha=0.75, lw=0, zorder=0)
    ax.axvline(best_epoch, color=C_BEST, lw=1.15, ls="--", alpha=0.9, zorder=1.2)
    ax.axvline(final_epoch, color=C_FINAL, lw=1.05, ls=":", alpha=0.9, zorder=1.2)
    ax.plot(ep, tr, color=C_TRAIN_RAW, lw=0.9, alpha=0.7, marker=".", ms=2.5, zorder=2)
    # Start the trailing-5 line once its window lies fully inside the outage phase (ep 44+).
    ma_start = outage_from + 4
    ma_plot = [(e, v) for e, v in zip(ep, ma) if e >= ma_start]
    ax.plot([x[0] for x in ma_plot], [x[1] for x in ma_plot], color=C_TRAIN_MA, lw=2.05, zorder=3)
    ax.plot(vx, vy, color=C_VAL, lw=1.5, ls=(0, (4, 2)), marker="o", ms=5.2, zorder=5)
    b = [p for p in vp if p["is_best_epoch"]][0]
    f = [p for p in vp if p["is_final_epoch"]][0]
    ax.plot([b["epoch"]], [b["validation_total_unweighted"]], marker="*", ms=13, color="black", zorder=7)
    ax.plot([f["epoch"]], [f["validation_total_unweighted"]], marker="s", ms=5.5, color=C_FINAL, zorder=6)
    ax.set_xlim(outage_from - 0.8, final_epoch + 1.2)
    ax.set_xticks(list(range(outage_from, final_epoch + 2, 5)))
    all_vals = tr + [v for e, v in ma_plot] + vy
    ylo = min(all_vals) - 0.025
    yhi = max(all_vals) + 0.055
    ax.set_ylim(ylo, yhi)
    ax.set_ylabel("unweighted total loss (linear)")
    ax.set_title("(b) Outage phase (ep 40-79) - linear scale", loc="left", fontweight="bold")
    # Annotate the best and final checkpoints near the points; deltas are in the report.
    bf = a["best_to_final"]
    if best_epoch == final_epoch:
        ax.annotate(
            f"best = final ep {best_epoch}\nval {bf['validation_best']:.4f}, train {bf['training_at_best']:.4f}",
            xy=(b["epoch"], b["validation_total_unweighted"]),
            xytext=(final_epoch - 11.0, yhi - 0.085),
            fontsize=7.8,
            ha="left",
            arrowprops=dict(arrowstyle="->", color=C_BEST, lw=0.9, shrinkA=2, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.93),
            zorder=10,
        )
    else:
        ax.annotate(
            f"best ep {best_epoch}\nval {bf['validation_best']:.4f}, train {bf['training_at_best']:.4f}",
            xy=(b["epoch"], b["validation_total_unweighted"]),
            xytext=(best_epoch - 8.0, yhi - 0.085),
            fontsize=7.8,
            ha="left",
            arrowprops=dict(arrowstyle="->", color=C_BEST, lw=0.9, shrinkA=2, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.93),
            zorder=10,
        )
        ax.annotate(
            f"final ep {final_epoch}\nval {bf['validation_final']:.4f}, train {bf['training_at_final']:.4f}",
            xy=(f["epoch"], f["validation_total_unweighted"]),
            xytext=(final_epoch - 10.0, ylo + 0.19),
            fontsize=7.8,
            ha="left",
            arrowprops=dict(arrowstyle="->", color=C_FINAL, lw=0.9, shrinkA=2, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.93),
            zorder=10,
        )
    ax.grid(True, alpha=0.25)


def _plot_component(ax: plt.Axes, a: dict[str, Any], component: str, letter: str, ylabel: str) -> None:
    rows = a["epochs"]
    ep = [r["epoch"] for r in rows]
    tr = [r[f"train_{component}"] for r in rows]
    vp = a["validation_points"]
    vx = [p["epoch"] for p in vp]
    vy = [p[f"validation_{component}"] for p in vp]
    meta = a["metadata"]
    _shade_phases(ax, meta["phases"])
    _mark_guides(
        ax,
        meta["best_epoch"],
        meta["epochs_completed"] - 1,
        meta["training_protocol"]["warmup_short_epochs"],
        meta["training_protocol"]["outage_enabled_from_epoch"],
        final_line=False,
    )
    ax.plot(ep, tr, color=C_TRAIN_RAW, lw=0.85, alpha=0.65, marker=".", ms=2.0, zorder=2)
    ax.plot(vx, vy, color=C_VAL, lw=1.35, ls=(0, (4, 2)), marker="o", ms=4.2, zorder=5)
    best_pt = [p for p in vp if p["is_best_epoch"]][0]
    ax.plot([best_pt["epoch"]], [best_pt[f"validation_{component}"]], marker="*", ms=11, color="black", zorder=7)
    ax.set_yscale("log")
    ax.set_xlim(-1, meta["epochs_completed"])
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    ax.set_ylabel(ylabel)
    ax.set_title(f"({letter}) {component.capitalize()} component (log scale)", loc="left", fontweight="bold")


def _plot_gap(ax: plt.Axes, a: dict[str, Any]) -> None:
    meta = a["metadata"]
    vp = a["validation_points"]
    vx = [p["epoch"] for p in vp]
    gap_raw = [p["validation_minus_train_total"] for p in vp]
    gap_ma = [p["validation_minus_train_ma5"] for p in vp]
    _shade_phases(ax, meta["phases"])
    _mark_guides(
        ax,
        meta["best_epoch"],
        meta["epochs_completed"] - 1,
        meta["training_protocol"]["warmup_short_epochs"],
        meta["training_protocol"]["outage_enabled_from_epoch"],
        final_line=True,
    )
    ax.plot(vx, gap_raw, color=C_GAP_RAW, lw=1.2, marker="o", ms=4.3, zorder=5, label="gap (raw train)")
    ax.plot(vx, gap_ma, color=C_GAP_MA, lw=1.2, ls="--", zorder=4, label="gap (trailing-5 mean train)")
    ax.set_yscale("log")
    ax.set_xlim(-1, meta["epochs_completed"])
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    ax.set_ylabel("validation - training total (log scale)")
    ax.set_title("(f) Generalization gap: validation minus training", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.1, framealpha=0.9)
    ax.text(
        0.985,
        0.05,
        "Gap drops when training adopts 60 s + outages (ep 40);\nlate raw gap is stable, not widening (see report).",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dddddd", alpha=0.9),
        zorder=8,
    )


def plot_run(a: dict[str, Any], out_png: Path, out_pdf: Path) -> None:
    meta = a["metadata"]
    run = meta["run_id"]
    best_epoch = meta["best_epoch"]
    final_epoch = meta["epochs_completed"] - 1
    short_epochs = meta["training_protocol"]["warmup_short_epochs"]
    outage_from = meta["training_protocol"]["outage_enabled_from_epoch"]

    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 10.0,
            "axes.labelsize": 8.8,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.7,
            "grid.color": "#cccccc",
            "grid.alpha": 0.3,
        }
    )
    fig = plt.figure(figsize=(15.2, 13.2))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.12, 1.0, 1.0],
        hspace=0.42,
        wspace=0.20,
        left=0.070,
        right=0.985,
        top=0.875,
        bottom=0.095,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    _plot_total_full(ax_a, a)
    _plot_total_late(ax_b, a)
    _plot_component(ax_c, a, "position", "c", "position loss (log scale)")
    _plot_component(ax_d, a, "velocity", "d", "velocity loss (log scale)")
    _plot_component(ax_e, a, "attitude", "e", "attitude loss (log scale)")
    _plot_gap(ax_f, a)

    # Figure-level title and shared legend.
    fig.suptitle(RUN_SPECS[run]["title"], x=0.5, y=0.985, ha="center", va="top", fontsize=14.0, fontweight="bold")
    fig.text(
        0.5,
        0.956,
        f"Saved logs only | best checkpoint ep {best_epoch} marked | 31-D is supplementary"
        if run == "pilot_30d"
        else f"Saved logs only | supplementary to primary 30-D | best checkpoint ep {best_epoch} marked",
        ha="center",
        va="top",
        fontsize=9.0,
        color="#444444",
    )
    handles = [
        Line2D([0], [0], color=C_TRAIN_RAW, lw=1.0, alpha=0.75, marker=".", ms=4, label="train total (raw)"),
        Line2D([0], [0], color=C_TRAIN_MA, lw=2.1, label="train total (trailing 5-epoch mean)"),
        Line2D([0], [0], color=C_VAL, lw=1.4, ls=(0, (4, 2)), marker="o", ms=4.8, label="validation total (actual eval markers)"),
        Line2D([0], [0], color=C_BEST, lw=1.1, ls="--", marker="*", ms=11, label="best checkpoint epoch"),
        Line2D([0], [0], color=C_FINAL, lw=1.0, ls=":", marker="s", ms=5, label="final epoch (79)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=5,
        frameon=False,
        columnspacing=1.5,
        handlelength=2.0,
        fontsize=8.4,
    )
    footer = (
        "Definitions: training total = sum of logged unweighted P/V/A component means; validation total = logged total_unweighted. Both are unweighted Smooth-L1 (beta=1). "
        "Training: ep 0-19 warm-up 20 s; ep 20-39 length ramp 22->60 s; ep 40-79 60 s + random outages (10-30 s, stride 2-5 s); t=0-start windows, train mode (dropout active).\n"
        "Validation is fixed across epochs: 6 x 120 s windows, outage [60,90) s, stride 1 s, eval/no-grad. Markers are actual validation epochs 0,4,9,...,79; connecting lines are guides only. "
        "Ep 0 validation is initial K_init before training; training epoch 0 is after 2 optimizer steps.\n"
        "No training, retraining, reruns, or new seeds; saved pilot logs only. Raw and trailing-5-epoch training series are shown separately; best/final gaps use matched raw training epochs. "
        "Trailing-5 mean and all metrics: overfit_curves_*.json; source hashes are recorded there."
    )
    fig.text(0.5, 0.014, footer, ha="center", va="bottom", fontsize=6.9, color="#333333", linespacing=1.35)
    # Suppress x tick labels only on the top row?  Keep all epoch axes labelled for standalone reading.
    for ax in (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f):
        ax.set_xlabel("epoch")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.18, metadata={"Software": "dlkf overfit_check"})
    fig.savefig(
        out_pdf,
        bbox_inches="tight",
        pad_inches=0.18,
        metadata={"Title": RUN_SPECS[run]["title"], "Author": "ai-engineer", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


# ---------------------------------------------------------------------------
# Data export
# ---------------------------------------------------------------------------
def write_csv(a: dict[str, Any], out_csv: Path) -> None:
    metadata = a["metadata"]
    fields = [
        "run",
        "role",
        "epoch",
        "phase",
        "phase_label",
        "length_s",
        "outages_enabled",
        "train_position",
        "train_velocity",
        "train_attitude",
        "train_total_unweighted",
        "train_total_ma5",
        "train_loss_weighted_mean",
        "is_validation_epoch",
        "validation_position",
        "validation_velocity",
        "validation_attitude",
        "validation_total_unweighted",
        "validation_minus_train_total",
        "validation_minus_train_ma5",
        "validation_over_train_ratio",
        "is_best_epoch",
        "is_final_epoch",
        "is_initial_validation",
    ]
    val_set = {p["epoch"] for p in a["validation_points"]}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in a["epochs"]:
            ep = row["epoch"]
            vp = next((p for p in a["validation_points"] if p["epoch"] == ep), None)
            out = {
                "run": metadata["run_id"],
                "role": metadata["role"],
                "epoch": ep,
                "phase": row["phase"],
                "phase_label": row["phase_label"],
                "length_s": f"{row['length_s']:.6g}",
                "outages_enabled": int(row["outages_enabled"]),
                "train_position": f"{row['train_position']:.12g}",
                "train_velocity": f"{row['train_velocity']:.12g}",
                "train_attitude": f"{row['train_attitude']:.12g}",
                "train_total_unweighted": f"{row['train_total_unweighted']:.12g}",
                "train_total_ma5": f"{row['train_total_ma5']:.12g}",
                "train_loss_weighted_mean": f"{row['train_loss_weighted_mean']:.12g}",
                "is_validation_epoch": int(ep in val_set),
                "validation_position": f"{vp['validation_position']:.12g}" if vp else "",
                "validation_velocity": f"{vp['validation_velocity']:.12g}" if vp else "",
                "validation_attitude": f"{vp['validation_attitude']:.12g}" if vp else "",
                "validation_total_unweighted": f"{vp['validation_total_unweighted']:.12g}" if vp else "",
                "validation_minus_train_total": f"{vp['validation_minus_train_total']:.12g}" if vp else "",
                "validation_minus_train_ma5": f"{vp['validation_minus_train_ma5']:.12g}" if vp else "",
                "validation_over_train_ratio": f"{vp['validation_over_train_ratio']:.12g}" if vp else "",
                "is_best_epoch": int(ep == metadata["best_epoch"]),
                "is_final_epoch": int(ep == metadata["epochs_completed"] - 1),
                "is_initial_validation": int(ep == 0 and ep in val_set),
            }
            w.writerow(out)


def write_json(a: dict[str, Any], out_json: Path, *, figure_stem: str) -> None:
    payload = {
        "analysis": "overfit_check",
        "figure_stem": figure_stem,
        "figure_png": f"{figure_stem}.png",
        "figure_pdf": f"{figure_stem}.pdf",
        "csv": f"overfit_curves_{a['metadata']['run_id'].replace('pilot_', '')}.csv",
        **a,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")


def mirror_outputs(root: Path, run: str, outputs: list[Path], script_path: Path) -> None:
    dst_dir = root / "artifacts" / "logs" / "ai" / run / "overfit_check"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in outputs:
        dest = dst_dir / src.name
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
    # Keep the generating script with each run's diagnostics as well.
    for target in (
        root / "artifacts" / "logs" / "ai" / "overfit_check" / "overfit_check.py",
        root / "artifacts" / "logs" / "ai" / "pilot_30d" / "overfit_check" / "overfit_check.py",
        root / "artifacts" / "logs" / "ai" / "pilot_31d" / "overfit_check" / "overfit_check.py",
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        if script_path.resolve() != target.resolve():
            shutil.copy2(script_path, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None, help="central output directory (default: artifacts/logs/ai/overfit_check)")
    parser.add_argument("--runs", nargs="+", default=["pilot_30d", "pilot_31d"], choices=sorted(RUN_SPECS))
    parser.add_argument("--no-mirror", action="store_true", help="do not mirror outputs into each run's overfit_check/ directory")
    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    root = find_root(script_path.parent)
    out_dir = (args.out_dir if args.out_dir is not None else root / "artifacts" / "logs" / "ai" / "overfit_check").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_analyses: dict[str, dict[str, Any]] = {}
    for run in args.runs:
        a = load_run(root, run)
        all_analyses[run] = a
        spec = RUN_SPECS[run]
        png = out_dir / f"{spec['figure']}.png"
        pdf = out_dir / f"{spec['figure']}.pdf"
        csv_path = out_dir / f"overfit_curves_{run.replace('pilot_', '')}.csv"
        json_path = out_dir / f"overfit_curves_{run.replace('pilot_', '')}.json"
        plot_run(a, png, pdf)
        write_csv(a, csv_path)
        write_json(a, json_path, figure_stem=spec["figure"])
        outs = [png, pdf, csv_path, json_path]
        if not args.no_mirror:
            mirror_outputs(root, run, outs, script_path)
        bf = a["best_to_final"]
        flags = a["diagnostic_flags"]
        print(
            f"[{run}] best ep {bf['best_epoch']} val {bf['validation_best']:.6f}; "
            f"final ep {bf['final_epoch']} val {bf['validation_final']:.6f} ({bf['validation_pct_of_best']:+.2f}% vs best); "
            f"train {bf['training_at_best']:.6f}->{bf['training_at_final']:.6f} ({bf['training_pct']:+.2f}%); "
            f"raw gap {bf['gap_raw_at_best']:.6f}->{bf['gap_raw_at_final']:.6f}; "
            f"ma5 gap {bf['gap_ma5_at_best']:.6f}->{bf['gap_ma5_at_final']:.6f}; "
            f"classic_overfit_signature={flags['classic_overfitting_signature']}"
        )
        print(f"[{run}] wrote {png.name}, {pdf.name}, {csv_path.name}, {json_path.name}")
        if not args.no_mirror:
            print(f"[{run}] mirrored to artifacts/logs/ai/{run}/overfit_check/")
    print(f"central out-dir: {out_dir}")


if __name__ == "__main__":
    main()
