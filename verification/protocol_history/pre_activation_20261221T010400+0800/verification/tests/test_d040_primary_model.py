"""D040: frozen 30-D primary learned checkpoint; 31-D ablation/sensitivity only, no separate 50-pair run."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import protocol_constants as pc


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_primary_30d_frozen_and_31d_sensitivity_only():
    assert pc.PRIMARY_MODEL_FROZEN is True
    assert pc.NO_SEPARATE_31D_50PAIR_RUN is True
    p30 = pc.ROOT / pc.PRIMARY_MODEL_CHECKPOINT
    p31 = pc.ROOT / pc.ABLATION_MODEL_CHECKPOINT
    assert _sha(p30) == pc.PRIMARY_MODEL_CHECKPOINT_SHA256 == "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779"
    assert _sha(p31) == pc.ABLATION_MODEL_CHECKPOINT_SHA256 == "1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757"
    assert pc.model_checkpoint_role(pc.PRIMARY_MODEL_CHECKPOINT_SHA256) == "primary_30d"
    assert pc.model_checkpoint_role(pc.ABLATION_MODEL_CHECKPOINT_SHA256) == "ablation_sensitivity_31d"
    assert pc.model_checkpoint_role("0" * 64) == "other"


def test_v06_draft_records_d040_30d_primary_no_31d_50pair():
    text = pc.PROTOCOL_DRAFT_PATH.read_text(encoding="utf-8")
    norm = " ".join(text.split())
    for item in [
        "D040",
        "frozen primary 30-D checkpoint",
        "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779",
        "c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04",
        "1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757",
        "7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f",
        "no separate 31-D 50-pair run",
        "D006",
        "31-D sensitivity/ablation",
        "both pilot results",
    ]:
        assert item in text or item in norm, f"v0.6 draft missing D040 item: {item}"
    draft_h = hashlib.sha256(pc.PROTOCOL_DRAFT_PATH.read_bytes()).hexdigest()
    arch_h = hashlib.sha256(pc.V06_REVIEWED_DRAFT_PATH.read_bytes()).hexdigest()
    assert draft_h == arch_h == pc.V06_REVIEWED_DRAFT_SHA256


def test_runner_refuses_31d_final_50pair_run(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pc.ROOT / "src")
    cmd = [
        sys.executable, str(pc.ROOT / "verification" / "scripts" / "run_sim_verification.py"),
        "--mode", "fully_aided", "--policy", "checkpoint",
        "--checkpoint", str(pc.ROOT / pc.ABLATION_MODEL_CHECKPOINT),
        "--outdir", str(tmp_path / "out"),
    ]
    r = subprocess.run(cmd, cwd=pc.ROOT, env=env, capture_output=True, text=True)
    assert r.returncode != 0
    assert "D040 requires the frozen primary 30-D checkpoint" in (r.stdout + r.stderr)
    assert "31-D is sensitivity only" in (r.stdout + r.stderr)
