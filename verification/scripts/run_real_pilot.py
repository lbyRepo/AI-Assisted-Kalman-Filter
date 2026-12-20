#!/usr/bin/env python3
"""Real-data i2Nav-Robot pilot runner (Gate V, secondary/limited).

Implements the pre-registered real-pilot protocol (see verification/protocol.md
§3.5, §3.6, §5): 50 Hz decimated ADIS16465 data, OEM7 positions-only GNSS with a
causal backward-difference velocity stream, constant full 6x6 R with within-epoch
p-v cross-covariance from the reported GNSS standard deviations, the officially
calibrated lever arm, data-only initialization at the first moving GNSS epoch,
300 s windows with a 60 s burn-in, and the qualified-five fully-aided gate.

The learned filter is the frozen pilot-scale checkpoint (loaded with
dlkf.nn.load_policy, eval mode, CPU float64); its diagnostic covariance is
disabled (track_covariance=False) and no covariance/NIS/NEES claim is made for
it.  The conventional MBKF uses the frozen D032 baseline Q/P0 with only R and
the lever arm overridden for the real stream; its NIS/NEES consistency is
reported separately.

No final run should be started before Gate C acceptance, the frozen pilot
checkpoint and the frozen D032 baseline.  Use --dry-run for data-only
preparation checks (no filters run).  The optional real outage mode is only
allowed after a passing fully-aided summary.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))

from dlkf.nav import FilterConfig, align_gnss_aided, run_conventional, run_learned  # noqa: E402
from dlkf.nav.frames import dcm_to_quat  # noqa: E402
import i2nav_prep as P  # noqa: E402
import mc_metrics as M  # noqa: E402
import protocol_constants as pc  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> Dict[str, Any]:
    def run(args):
        try:
            out = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=10)
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None

    commit = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--porcelain"])
    return {"commit": commit, "dirty": bool(status), "status_lines": (status or "").splitlines()[:100]}


class ZeroPolicy:
    """Smoke-only zero policy (never a real-pilot verification result)."""

    training = False

    def eval(self):
        return self

    def __call__(self, cnn_window, features30, hidden):
        b = cnn_window.shape[0]
        return (
            torch.zeros(b, 9, 6, dtype=cnn_window.dtype, device=cnn_window.device),
            torch.zeros(b, 6, dtype=cnn_window.dtype, device=cnn_window.device),
            hidden,
        )


def load_policy(args):
    if args.policy == "zero":
        return ZeroPolicy(), {"policy_mode": "zero_dummy_smoke", "checkpoint": None}
    from dlkf.nn import load_policy as ai_load_policy, load_checkpoint

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    policy = ai_load_policy(args.checkpoint, dtype=torch.float64, device="cpu")
    return policy, {
        "policy_mode": "checkpoint",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(pathlib.Path(args.checkpoint)),
        "checkpoint_created_utc": ckpt.get("created_utc"),
        "training": ckpt.get("training"),
        "selection_metric": ckpt.get("selection_metric"),
        "best_epoch": ckpt.get("best_epoch"),
        "best_metric": ckpt.get("best_metric"),
        "run_config_name": (ckpt.get("run_config") or {}).get("name"),
        "model_config": ckpt.get("model_config"),
    }


def write_csv(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not isinstance(r[k], (dict, list)):
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def save_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Data preparation for one sequence
# ---------------------------------------------------------------------------
def build_sequence_run(
    seq: str, args, conv_base: FilterConfig, learned_base: FilterConfig
) -> Dict[str, Any]:
    p = P.prepare_sequence(
        seq, pilot_duration_s=float(args.pilot_duration), burnin_s=float(args.burnin)
    )
    gnss = p["gnss"]
    t0 = float(p["first_valid_gnss_time_rel"])
    t1 = min(float(t0 + args.pilot_duration), float(p["truth_rel"][-1, 0]))
    gmask = (gnss["t_gnss"] >= t0) & (gnss["t_gnss"] < t1)
    t_gnss = gnss["t_gnss"][gmask].copy()
    pv = gnss["gnss_pv"][gmask].copy()
    valid = gnss["gnss_valid"][gmask].copy()
    if not bool(valid[0]):
        raise ValueError(f"{seq}: first selected GNSS epoch is not valid")
    imask = (p["t_imu"] >= t0 - 2.0) & (p["t_imu"] <= t1)
    t_imu = p["t_imu"][imask].copy()
    imu_rates = p["imu"]["imu_rates"][imask].copy()
    R = np.asarray(p["R_metadata"]["R"], dtype=float)
    lever = tuple(float(x) for x in p["lever_arm_body"])
    conv_cfg = dataclasses.replace(
        conv_base, R=R.tolist(), lever_arm_body=lever
    )
    conv_cfg.validate()
    learned_cfg = dataclasses.replace(
        learned_base, R=R.tolist(), lever_arm_body=lever, track_covariance=False
    )
    learned_cfg.validate()
    outage_window = None
    if args.mode == "outage":
        outage_window = (t0 + 120.0, t0 + 180.0)
        in_out = (t_gnss >= outage_window[0]) & (t_gnss < outage_window[1])
        valid = valid & ~in_out
        pv[~valid] = np.nan
    init = align_gnss_aided(
        imu_rates, p["imu"]["dt_imu"], pv, valid, t_gnss, gnss["ref"], conv_cfg,
        t_imu=t_imu,
    )
    t_gnss_valid = t_gnss[valid]
    return {
        "seq": seq,
        "prep": p,
        "t0": t0,
        "t1": t1,
        "t_imu": t_imu,
        "imu_rates": imu_rates,
        "t_gnss": t_gnss,
        "gnss_pv": pv,
        "valid": valid,
        "ref": gnss["ref"],
        "conv_cfg": conv_cfg,
        "learned_cfg": learned_cfg,
        "init": init,
        "R": R,
        "R_meta": p["R_metadata"],
        "lever": lever,
        "outage_window": outage_window,
        "scoring_start": float(p["scoring_window_rel"][0]),
        "scoring_end": float(p["scoring_window_rel"][1]),
    }


# ---------------------------------------------------------------------------
# One sequence run
# ---------------------------------------------------------------------------
def run_sequence(seq: str, args, conv_base, learned_base, policy, policy_meta) -> Dict[str, Any]:
    d = build_sequence_run(seq, args, conv_base, learned_base)
    p = d["prep"]
    init = d["init"]
    t_imu = d["t_imu"]
    t_gnss = d["t_gnss"]
    imu_t = torch.as_tensor(d["imu_rates"], dtype=torch.float64)[None]
    gnss_t = torch.as_tensor(d["gnss_pv"], dtype=torch.float64)[None]
    valid_t = torch.as_tensor(d["valid"], dtype=torch.bool)[None]
    ti_t = torch.as_tensor(t_imu, dtype=torch.float64)
    tg_t = torch.as_tensor(t_gnss, dtype=torch.float64)
    rc = run_conventional(
        imu_t, p["imu"]["dt_imu"], gnss_t, valid_t, valid_t, init.state, d["conv_cfg"],
        d["ref"], t_imu=ti_t, t_gnss=tg_t, P_init=init.P[None],
        start_imu_index=init.imu_index, store_features=False, store_covariance=True,
    )
    with torch.no_grad():
        rl = run_learned(
            imu_t, p["imu"]["dt_imu"], gnss_t, valid_t, valid_t, policy, init.state, None,
            d["learned_cfg"], d["ref"], t_imu=ti_t, t_gnss=tg_t, P_init=None,
            start_imu_index=init.imu_index, store_features=False, store_covariance=False,
        )
    if args.mode == "outage":
        a, b = d["outage_window"]
        for x in rl.policy_call_times:
            if a <= x < b:
                raise RuntimeError(f"{seq}: learned policy called inside the artificial outage")

    # Truth at the output IMU epochs (constant evaluation-frame offset from prep).
    tr = P.truth_at_times(
        p["truth_rel"], rc.t_imu.cpu().numpy(), np.asarray(p["frame_alignment"]["offset_ned_m"])
    )
    if not bool(np.all(tr["valid"])):
        raise RuntimeError(f"{seq}: truth does not cover the pilot output window")
    truth_p = torch.as_tensor(tr["pos_ned"], dtype=torch.float64)
    truth_v = torch.as_tensor(tr["vel_ned"], dtype=torch.float64)
    truth_q = dcm_to_quat(torch.as_tensor(tr["rot_nb"], dtype=torch.float64))
    out: Dict[str, Any] = {
        "sequence": seq,
        "truth_type": p["truth_type"],
        "qualified": seq in pc.QUALIFIED_REAL_SEQUENCES,
        "descriptive_only": seq not in pc.QUALIFIED_REAL_SEQUENCES,
        "mode": args.mode,
        "t0": d["t0"],
        "t1": d["t1"],
        "outage_window": d["outage_window"],
        "scoring_window": [d["scoring_start"], d["scoring_end"]],
        "window_counts": p["window_counts"],
        "R": d["R"].tolist(),
        "R_sigma_pos_ned_m": p["R_metadata"]["sigma_pos_ned_m"],
        "R_sigma_vel_ned_m_s": p["R_metadata"]["sigma_vel_ned_m_s"],
        "R_quantile": p["R_metadata"]["quantile"],
        "lever_arm_body": list(d["lever"]),
        "init_diagnostics": init.diagnostics,
        "init_sha256": hashlib.sha256(
            np.concatenate([
                np.asarray(init.state.lat, dtype=float).reshape(-1),
                np.asarray(init.state.lon, dtype=float).reshape(-1),
                np.asarray(init.state.h, dtype=float).reshape(-1),
                np.asarray(init.state.v, dtype=float).reshape(-1),
                np.asarray(init.state.q, dtype=float).reshape(-1),
                np.asarray(init.state.b_a, dtype=float).reshape(-1),
                np.asarray(init.state.b_g, dtype=float).reshape(-1),
                init.P.detach().cpu().numpy().reshape(-1),
            ]).tobytes()
        ).hexdigest(),
        "policy_calls_inside_outage": int(0),
        "policy_calls": int(rl.policy_call_count),
        "filters": {},
    }
    if args.mode == "outage":
        a, b = d["outage_window"]
        out["policy_calls_inside_outage"] = int(
            sum(1 for x in rl.policy_call_times if a <= x < b)
        )
    for name, res in (("conventional", rc), ("learned", rl)):
        err = M.pva_errors(res.p_ned[0], res.v_ned[0], res.q_nb[0], truth_p, truth_v, truth_q)
        if args.mode == "outage":
            ow = d["outage_window"]
            m = M.outage_metrics(
                err, res.t_imu, outage_window=ow, pre_window=(d["t0"] + 60.0, ow[0])
            )
            reacq = M.reacquisition(
                err, res.t_imu, d["t_gnss"], res.updates["used"][0].cpu().numpy(),
                res.gnss_to_imu.cpu().numpy(), res.start_imu_index,
                pre_or_aided_2d_rms=m["pre_outage_aided_2d_rms_m"], outage_end=ow[1],
            )
            m.update(reacq)
        else:
            m = M.aided_metrics(err, res.t_imu, start_s=d["scoring_start"], end_s=d["scoring_end"])
            m["gate"] = M.real_aided_gate(m)
        m["filter"] = name
        m["sequence"] = seq
        if name == "conventional":
            nis = res.updates["nis"][0].cpu().numpy()
            used = res.updates["used"][0].cpu().numpy()
            m["nis_stats"] = M.nis_stats(nis, d["t_gnss"], used, start_s=d["scoring_start"])
            nees = M.nees_9d_from_pva(rc, truth_q, truth_v, truth_p, start_imu_index=0)
            m["nees_stats"] = M.nees_stats_dim(
                nees["nees"].cpu().numpy(), rc.t_imu.cpu().numpy(), 9, start_s=d["scoring_start"]
            )
        out["filters"][name] = m
        fig_idx = np.arange(0, err["dp"].shape[0], 5)
        npz = {
            "t_fig": res.t_imu.cpu().numpy()[fig_idx],
            "dp_fig": err["dp"].cpu().numpy()[fig_idx],
            "dv_fig": err["dv"].cpu().numpy()[fig_idx],
            "dpsi_fig": err["dpsi"].cpu().numpy()[fig_idx],
            "reacquisition_time_s": np.array([m.get("reacquisition_time_s", np.nan)]),
            "reacquisition_censored": np.array([bool(m.get("reacquisition_censored", False))]),
        }
        if name == "conventional":
            P15 = res.P_hist[0].cpu().numpy()
            sd = np.sqrt(np.maximum(np.diagonal(P15, axis1=1, axis2=2)[:, :9], 0.0))
            npz["claimed_sigma_fig"] = sd[fig_idx]
            npz["t_imu_full"] = res.t_imu.cpu().numpy()
            npz["nis"] = nis
            npz["nis_used"] = used
            npz["t_gnss"] = d["t_gnss"].copy()
            npz["nees"] = nees["nees"].cpu().numpy()
        out.setdefault("npz", {})[name] = npz
    out["figdata_dir"] = str(ROOT / "artifacts" / "verification" / "real_pilot" / "figdata" / args.mode)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["fully_aided", "outage"], default="fully_aided")
    ap.add_argument("--policy", choices=["checkpoint", "zero"], default="checkpoint")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--sequences", default=",".join(pc.ALL_REAL_SEQUENCES))
    ap.add_argument("--pilot-duration", type=float, default=pc.REAL_PILOT_DURATION_S)
    ap.add_argument("--burnin", type=float, default=pc.REAL_BURNIN_S)
    ap.add_argument("--outdir", default=str(ROOT / "artifacts" / "verification" / "real_pilot"))
    ap.add_argument("--dry-run", action="store_true", help="prepare data/init only; run no filters")
    ap.add_argument("--confirm-full-aided-pass", action="store_true",
                    help="required to run --mode outage after a passing fully-aided summary")
    ap.add_argument("--confirm-exploratory-approval", action="store_true",
                    help="D037 B: required attestation that Gate C and critic approval for the non-gate-qualified exploratory real-pilot outage were obtained")
    ap.add_argument("--torch-threads", type=int, default=4)
    args = ap.parse_args()
    if not args.dry_run and args.policy == "checkpoint" and not args.checkpoint:
        ap.error("--checkpoint is required for --policy checkpoint")
    torch.set_num_threads(int(args.torch_threads))
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sequences = [s.strip() for s in args.sequences.split(",") if s.strip()]

    if args.mode == "outage" and not args.dry_run:
        gate_path = outdir / "real_fully_aided_summary.json"
        if not args.confirm_full_aided_pass:
            raise SystemExit(
                "refusing --mode outage: pass --confirm-full-aided-pass after reviewing the "
                "qualifying fully-aided summary"
            )
        if not args.confirm_exploratory_approval:
            raise SystemExit(
                "refusing --mode outage: D037 B exploratory real-pilot outage requires Gate C "
                "and critic approval; pass --confirm-exploratory-approval to attest"
            )
        if not gate_path.exists():
            raise SystemExit(f"refusing --mode outage: {gate_path} does not exist; run --mode fully_aided first")
        gs = json.loads(gate_path.read_text(encoding="utf-8"))
        if not bool(gs.get("qualified_learned_gate_pass", False)):
            raise SystemExit("refusing --mode outage: the qualified learned fully-aided gate did not pass")
    conv_path = ROOT / "configs" / "nav_conventional.yaml"
    learned_path = ROOT / "configs" / "nav_learned.yaml"
    conv_sha = file_sha256(conv_path)
    if conv_sha != pc.CONVENTIONAL_BASELINE_SHA256:
        raise SystemExit(
            f"conventional baseline hash mismatch: {conv_sha} != frozen D032 {pc.CONVENTIONAL_BASELINE_SHA256}"
        )
    conv_base = FilterConfig.from_yaml(conv_path)
    learned_base = FilterConfig.from_yaml(learned_path)

    policy, policy_meta = (None, {"policy_mode": "dry_run"}) if args.dry_run else load_policy(args)
    protocol_sha = file_sha256(pc.PROTOCOL_PATH)
    run_info = {
        "created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable] + sys.argv),
        "cwd": str(pathlib.Path.cwd()),
        "git": git_state(),
        "environment": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "numpy": np.__version__, "torch_threads": int(torch.get_num_threads()),
            "device": "cpu", "dtype": "float64",
        },
        "mode": args.mode,
        "dry_run": bool(args.dry_run),
        "analysis_status": (
            "dry_run" if args.dry_run else
            ("zero_policy_smoke_NOT_A_GATE_V_RESULT" if args.policy == "zero" else
             ("EXPLORATORY_NOT_GATE_QUALIFIED_D037_B" if args.mode == "outage" else
              "candidate_real_pilot_fully_aided_pending_Gate_C"))
        ),
        "zero_policy_smoke": bool(args.policy == "zero"),
        "gate_qualified_real_pilot_outage_under_current_protocol": False,
        "exploratory_d037_b": bool(args.mode == "outage"),
        "d038_baseline_consistency_status": "pending",
        "sequences": sequences,
        "qualified_sequences": list(pc.QUALIFIED_REAL_SEQUENCES),
        "stress_sequence": pc.STRESS_REAL_SEQUENCE,
        "pilot_duration_s": float(args.pilot_duration),
        "burnin_s": float(args.burnin),
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_sha256": protocol_sha,
        "config_hashes": {
            "configs/nav_conventional.yaml": conv_sha,
            "configs/nav_learned.yaml": file_sha256(learned_path),
        },
        "conventional_baseline_d032_sha256": pc.CONVENTIONAL_BASELINE_SHA256,
        "policy": policy_meta,
        "learned_config_overrides": {"track_covariance": False},
        "notes": [
            "Real pilot is secondary/limited; the 50-run simulation is the primary claim.",
            "Qualified five use the same OEM7 receiver for test GNSS and reference truth (correlated-reference caveat).",
            "building00 is descriptive stress-only; not part of the pass/fail gate.",
            "No real-data training or real-data normalization; zero-shot simulation-trained pilot checkpoint.",
            "Learned filter has no covariance/NIS/NEES claim; diagnostic covariance disabled.",
            "No final run before Gate C, frozen pilot checkpoint, frozen D032 baseline and D038 baseline-consistency resolution.",
            "D037: no gate-qualified real-pilot outage under the current protocol; any real-pilot outage is exploratory B (not Gate V-qualified).",
        ],
    }
    save_json(outdir / f"run_info_real_{args.mode}.json", run_info)

    outcomes: List[Dict[str, Any]] = []
    for seq in sequences:
        if args.dry_run:
            d = build_sequence_run(seq, args, conv_base, learned_base)
            p = d["prep"]
            info = {
                "sequence": seq,
                "truth_type": p["truth_type"],
                "qualified": seq in pc.QUALIFIED_REAL_SEQUENCES,
                "pilot_start_abs_sow_s": p["window_counts"]["pilot_start_abs_sow_s"],
                "pilot_window_s": [d["t0"], d["t1"]],
                "gnss_epochs_pilot": int(len(d["t_gnss"])),
                "gnss_valid_pilot": int(d["valid"].sum()),
                "imu_epochs_trimmed": int(len(d["t_imu"])),
                "init_yaw_source": d["init"].diagnostics.get("yaw_source"),
                "init_gnss_index": d["init"].gnss_index,
                "init_imu_index": d["init"].imu_index,
                "scoring_window": [d["scoring_start"], d["scoring_end"]],
                "R": d["R"].tolist(),
        "R_sigma_pos_ned_m": p["R_metadata"]["sigma_pos_ned_m"],
                "R_sigma_vel_ned_m_s": p["R_metadata"]["sigma_vel_ned_m_s"],
                "R_min_eigenvalue": p["R_metadata"]["min_eigenvalue"],
                "window_counts": p["window_counts"],
            }
            outcomes.append(info)
            print(seq, info["pilot_start_abs_sow_s"], info["gnss_valid_pilot"], info["init_yaw_source"],
                  "R sigma", info["R_sigma_pos_ned_m"])
            continue
        out = run_sequence(seq, args, conv_base, learned_base, policy, policy_meta)
        fig_dir = outdir / "figdata" / args.mode
        fig_dir.mkdir(parents=True, exist_ok=True)
        for fname, npz in out.get("npz", {}).items():
            np.savez_compressed(fig_dir / f"seq_{seq}_{fname}.npz", **npz)
        out.pop("npz", None)
        outcomes.append(out)
        for name in ("conventional", "learned"):
            m = out["filters"][name]
            print(f"{seq} {args.mode} {name}: 2D={m.get('rms_2d_m', float('nan')):.3f} m "
                  f"3D={m.get('rms_3d_m', float('nan')):.3f} m")
    if args.dry_run:
        save_json(outdir / "real_pilot_dry_run.json", {
            "run_info": run_info, "prepared": outcomes,
        })
        print(f"wrote {outdir / 'real_pilot_dry_run.json'}")
        return 0

    # ---- summary ----------------------------------------------------------
    rows = []
    for o in outcomes:
        for name, m in o["filters"].items():
            row = {k: v for k, v in m.items() if not isinstance(v, (dict, list))}
            row.update({
                "sequence": o["sequence"], "truth_type": o["truth_type"],
                "qualified": o["qualified"], "mode": o["mode"],
                "filter": name,
                "gate_pass": m.get("gate", {}).get("pass") if isinstance(m.get("gate"), dict) else "",
            })
            if name == "conventional":
                nis = m.get("nis_stats", {})
                nees = m.get("nees_stats", {})
                row.update({
                    "nis_mean": nis.get("mean", np.nan), "nis_n": nis.get("n", np.nan),
                    "nis_fraction_above_0p999": nis.get("fraction_above_0p999", np.nan),
                    "nees_mean": nees.get("mean", np.nan), "nees_n": nees.get("n", np.nan),
                    "nees_fraction_above_0p999": nees.get("fraction_above_0p999", np.nan),
                })
            rows.append(row)
    write_csv(outdir / f"real_{args.mode}_metrics.csv", rows)

    qualified = [o for o in outcomes if o["qualified"]]
    summary: Dict[str, Any] = {
        "run_info": run_info,
        "analysis_status": run_info.get("analysis_status"),
        "zero_policy_smoke": bool(args.policy == "zero"),
        "gate_qualified_real_pilot_outage_under_current_protocol": False,
        "exploratory_d037_b": bool(args.mode == "outage"),
        "per_sequence": outcomes,
        "qualified_sequences": [o["sequence"] for o in qualified],
        "stress_sequences": [o["sequence"] for o in outcomes if not o["qualified"]],
        "primary_independent_evidence": False,
        "note": "Real pilot is secondary/limited (correlated-reference caveat); simulation is the primary independent evidence. D037: no gate-qualified real-pilot outage; exploratory B only after Gate C + critic approval. D038: baseline consistency regrid pending.",
    }
    if args.policy == "zero":
        summary["NOT_A_GATE_V_RESULT"] = "zero dummy policy smoke only; no AI checkpoint used; not a learned-filter result"
    if args.mode == "outage":
        summary["label"] = "EXPLORATORY — NOT GATE-QUALIFIED (D037 B); correlated OEM7 reference; pilot-scale learned model; not part of the primary claim"
    if args.mode == "fully_aided":
        for name in ("conventional", "learned"):
            gates = {o["sequence"]: o["filters"][name].get("gate", {}) for o in outcomes}
            qualified_pass = all(
                gates[o["sequence"]].get("pass", False) for o in qualified
            ) if qualified else False
            summary[f"qualified_{name}_gate_pass"] = bool(qualified_pass)
            summary[f"all_{name}_gates"] = gates
        summary["qualified_learned_gate_pass"] = bool(summary.get("qualified_learned_gate_pass", False))
        summary["conventional_consistency"] = M.consistency_aggregate(
            [o["filters"]["conventional"] for o in qualified], dim=9
        )
        summary["conventional_consistency_pass"] = bool(
            summary["conventional_consistency"].get("nis_pass_mean", False)
            and summary["conventional_consistency"].get("nis_pass_tail", False)
            and summary["conventional_consistency"].get("nees_pass_mean", False)
            and summary["conventional_consistency"].get("nees_pass_tail", False)
        )
        save_json(outdir / "real_fully_aided_summary.json", summary)
        print("qualified learned gate pass:", summary["qualified_learned_gate_pass"])
        print("qualified conventional gate pass:", summary["qualified_conventional_gate_pass"])
        print("conventional consistency pass:", summary["conventional_consistency_pass"])
    else:
        gp = outdir / "real_fully_aided_summary.json"
        if gp.exists():
            summary["fully_aided_gate_summary_sha256"] = file_sha256(gp)
            summary["fully_aided_gate_summary"] = str(gp)
        save_json(outdir / "real_outage_summary.json", summary)
        print(f"wrote {outdir / 'real_outage_summary.json'}")
    print(f"wrote {outdir / f'real_{args.mode}_metrics.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
