"""M-2/lead hardening: final-like mode-both refusal, two-step gate, dev-seed and zero-policy guards."""
from __future__ import annotations

import os
import subprocess
import sys

import protocol_constants as pc

RUNNER = pc.ROOT / "verification" / "scripts" / "run_sim_verification.py"


def _run(extra, tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pc.ROOT / "src")
    cmd = [sys.executable, str(RUNNER), "--outdir", str(tmp_path / "out")] + extra
    return subprocess.run(cmd, cwd=pc.ROOT, env=env, capture_output=True, text=True)


def test_final_like_mode_both_refused(tmp_path):
    r = _run(["--mode", "both", "--policy", "checkpoint",
              "--checkpoint", str(pc.ROOT / pc.PRIMARY_MODEL_CHECKPOINT)], tmp_path)
    assert r.returncode != 0
    assert "refusing final --mode both" in (r.stdout + r.stderr)
    assert "two-step" in (r.stdout + r.stderr)


def test_final_like_outage_requires_confirm_and_gate_summary(tmp_path):
    r = _run(["--mode", "outage", "--policy", "checkpoint",
              "--checkpoint", str(pc.ROOT / pc.PRIMARY_MODEL_CHECKPOINT)], tmp_path)
    assert r.returncode != 0
    assert "refusing final outage run" in (r.stdout + r.stderr)
    # confirm without a gate summary must also be refused (two-step plan)
    r2 = _run(["--mode", "outage", "--policy", "checkpoint",
               "--checkpoint", str(pc.ROOT / pc.PRIMARY_MODEL_CHECKPOINT),
               "--confirm-aided-gate"], tmp_path)
    assert r2.returncode != 0
    assert "does not exist" in (r2.stdout + r2.stderr)


def test_dev_pairs_must_be_below_10000(tmp_path):
    for pair in ("10000:9301", "9001:20000", "20000:10000"):
        r = _run(["--mode", "fully_aided", "--policy", "zero", "--dev-pair", pair], tmp_path)
        assert r.returncode != 0, pair
        assert "dev geometry/trial seeds must both be <10000" in (r.stdout + r.stderr)


def test_zero_policy_without_dev_pairs_refused(tmp_path):
    r = _run(["--mode", "fully_aided", "--policy", "zero", "--trial-indices", "0-49"], tmp_path)
    assert r.returncode != 0
    assert "refusing --policy zero without --dev-pair/--dev-pairs" in (r.stdout + r.stderr)
