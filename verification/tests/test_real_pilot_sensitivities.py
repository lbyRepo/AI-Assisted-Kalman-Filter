"""M-3/D031: real-pilot S1 diagonal-R and S2 position-only/velocity-inflated sensitivities.

S1/S2 are conventional-only; the learned 9x6 interface is unchanged and the learned filter is
not run. S3 quality-screened GNSS is omitted per lead-approved D044.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

import i2nav_prep as P
import protocol_constants as pc
import run_real_pilot as RP

CODES = {
    "run_info": "run_info_real_fully_aided.json",
    "metrics": "real_fully_aided_metrics.csv",
    "summary": "real_fully_aided_summary.json",
    "dry_run": "real_pilot_dry_run.json",
    "figdata": "fully_aided",
}


def _synthetic_p():
    std = np.tile(np.array([0.06, 0.055, 0.13]), (300, 1))
    full = P.metadata_R(std, include_cross=True)
    diag = P.metadata_R(std, include_cross=False)
    return {"R_metadata": full, "R_metadata_diagonal": diag}


def test_sensitivity_R_primary_s1_s2_construction():
    p = _synthetic_p()
    R0, m0 = RP.sensitivity_R(p, "none")
    assert np.allclose(R0, np.asarray(p["R_metadata"]["R"]))
    assert m0["include_within_epoch_pv_cross"] is True
    R1, m1 = RP.sensitivity_R(p, "s1_diag_r")
    assert np.allclose(R1, np.asarray(p["R_metadata_diagonal"]["R"]))
    assert np.allclose(R1[:3, 3:], 0.0) and np.allclose(R1[3:, :3], 0.0)  # R_pv = 0
    assert np.allclose(R1[:3, :3], R0[:3, :3]) and np.allclose(R1[3:, 3:], R0[3:, 3:])
    assert "diagonal R" in m1["construction"]
    assert RP.learned_enabled("s1_diag_r") is False
    R2, m2 = RP.sensitivity_R(p, "s2_pos_only")
    factor = float(pc.S2_VELOCITY_VARIANCE_INFLATION)
    assert factor == 1.0e6
    assert np.allclose(R2[:3, :3], R0[:3, :3])  # R_pp unchanged
    assert np.allclose(R2[:3, 3:], R0[:3, 3:])  # R_pv retained at nominal
    assert np.allclose(R2[3:, :3], R0[3:, :3])
    assert np.allclose(R2[3:, 3:], R0[3:, 3:] * factor)
    # velocity-inflated R remains PD; minimum eigenvalue stays positive
    eig = np.linalg.eigvalsh(0.5 * (R2 + R2.T))
    assert eig.min() > 0 and m2["min_eigenvalue"] == float(eig.min())
    assert "velocity variance block" in m2["construction"] and "1e+06" in m2["construction"]
    assert RP.learned_enabled("s2_pos_only") is False
    assert RP.learned_enabled("none") is True


def test_output_names_keep_sensitivity_and_primary_separate():
    primary = argparse.Namespace(mode="fully_aided", sensitivity="none")
    assert RP.output_names(primary) == CODES
    for sens in ("s1_diag_r", "s2_pos_only"):
        args = argparse.Namespace(mode="fully_aided", sensitivity=sens)
        names = RP.output_names(args)
        assert names["summary"] != CODES["summary"]
        assert names["metrics"] != CODES["metrics"]
        assert names["run_info"] != CODES["run_info"]
        assert names["dry_run"] != CODES["dry_run"]
        assert names["figdata"] != CODES["figdata"]
        assert names["summary"] == f"real_fully_aided_sensitivity_{sens}_summary.json"


def test_s3_omission_and_sensitivity_constants():
    assert pc.S3_QUALITY_SCREENED_GNSS_STATUS == "omitted_per_D044"
    assert "D044" in pc.S3_OMISSION_RATIONALE
    assert "raw GNSS remains the primary stream" in pc.S3_OMISSION_RATIONALE
    assert pc.D031_SENSITIVITIES == ("s1_diag_r", "s2_pos_only")


def _run(cmd, cwd, env):
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


def test_sensitivity_outage_is_refused(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pc.ROOT / "src")
    cmd = [sys.executable, str(pc.ROOT / "verification" / "scripts" / "run_real_pilot.py"),
           "--mode", "outage", "--sensitivity", "s1_diag_r", "--sequences", "street00",
           "--outdir", str(tmp_path / "out")]
    r = _run(cmd, pc.ROOT, env)
    assert r.returncode != 0
    assert "conventional-only and fully-aided only" in (r.stdout + r.stderr)


def test_sensitivity_dry_runs_record_s1_s2_and_do_not_run_learned(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pc.ROOT / "src")
    for sens in ("s1_diag_r", "s2_pos_only"):
        outdir = tmp_path / sens
        cmd = [sys.executable, str(pc.ROOT / "verification" / "scripts" / "run_real_pilot.py"),
               "--mode", "fully_aided", "--sensitivity", sens, "--sequences", "street00",
               "--dry-run", "--outdir", str(outdir)]
        r = _run(cmd, pc.ROOT, env)
        assert r.returncode == 0, r.stderr
        assert (outdir / f"real_pilot_dry_run_sensitivity_{sens}.json").exists()
        assert not (outdir / "real_pilot_dry_run.json").exists()
        assert not (outdir / "real_fully_aided_summary.json").exists()
        j = json.loads((outdir / f"real_pilot_dry_run_sensitivity_{sens}.json").read_text())
        ri = j["run_info"]
        assert ri["sensitivity"] == sens
        assert ri["learned_filter_run"] is False
        assert ri["conventional_only"] is True
        assert ri["s3_quality_screened_gnss"] == "omitted_per_D044"
        assert ri["policy"]["policy_mode"] == "conventional_sensitivity_only"
        assert "primary_30d" in ri["ai_config_hash_trace"]
        assert ri["ai_config_hash_trace"]["primary_30d"]["checkpoint_sha256"] == pc.PRIMARY_MODEL_CHECKPOINT_SHA256
        assert "comment-only" in ri["ai_config_hash_trace"]["primary_30d"]["note"]
        assert "pending" not in ri["d038_baseline_consistency_status"].lower()
        prep = j["prepared"][0]
        assert prep["sensitivity"] == sens
        if sens == "s1_diag_r":
            assert np.allclose(np.asarray(prep["R"])[:3, 3:], 0.0)
            assert "diagonal R" in prep["R_construction"]
        else:
            assert prep["R_construction"].startswith("primary full 6x6 R with velocity variance block")
            assert prep["R_min_eigenvalue"] > 0
        # run_info file is sensitivity-specific and never the primary run_info name
        assert (outdir / f"run_info_real_fully_aided_sensitivity_{sens}.json").exists()
        assert not (outdir / "run_info_real_fully_aided.json").exists()
