"""D039 review archive and approval-gate tests."""
from __future__ import annotations

import hashlib
import json

import pytest

import approval_guard as AG
import protocol_constants as pc


def test_reviewed_draft_archive_and_defaults():
    assert pc.D039_REVIEWED_DRAFT_PATH.exists()
    h = hashlib.sha256(pc.D039_REVIEWED_DRAFT_PATH.read_bytes()).hexdigest()
    assert h == pc.D039_REVIEWED_DRAFT_SHA256
    assert h == "ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46"
    text = pc.D039_REVIEWED_DRAFT_PATH.read_text(encoding="utf-8")
    assert "4.12 Proposed no-drift equivalence amendment" in text
    assert "NOT in force" in text
    if pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED:
        assert pc.D039_APPROVAL_PATH.exists()
        meta = AG.load_d039_approval(
            protocol_path=pc.PROTOCOL_PATH,
            approval_path=pc.D039_APPROVAL_PATH,
            approved_flag=True,
            protocol_version=pc.PROTOCOL_VERSION,
            reviewed_draft_path=pc.D039_REVIEWED_DRAFT_PATH,
            reviewed_draft_sha256=pc.D039_REVIEWED_DRAFT_SHA256,
        )
        assert meta["approved"] is True
    else:
        # Approval JSON may exist as a pending pre-activation authorization; flag false is authoritative.
        pass
    tmpl = json.loads(pc.D039_APPROVAL_TEMPLATE_PATH.read_text(encoding="utf-8"))
    assert tmpl["approved"] is False
    assert tmpl["critic_approved"] is False
    assert tmpl["lead_approved"] is False
    assert tmpl["reviewed_draft_sha256"] == pc.D039_REVIEWED_DRAFT_SHA256


def test_approval_guard_requires_flag_file_hashes_and_both_approvals(tmp_path):
    proto = tmp_path / "protocol_v0.6_test.md"
    proto.write_text("# Protocol v0.6\n\n### 4.12 Proposed no-drift equivalence amendment\n", encoding="utf-8")
    ap = tmp_path / "approval.json"
    base = {
        "amendment": "D039 no-drift equivalence rule (v0.6 §4.12)",
        "approved": True,
        "critic_approved": True,
        "lead_approved": True,
        "critic": "critic",
        "lead": "lead",
        "approval_date": "2026-12-21",
        "protocol_version": "v0.6",
        "protocol_sha256": hashlib.sha256(proto.read_bytes()).hexdigest(),
        "reviewed_draft_sha256": pc.D039_REVIEWED_DRAFT_SHA256,
        "no_drift_section": "4.12",
        "notes": "test only",
    }
    ap.write_text(json.dumps(base), encoding="utf-8")
    kwargs = dict(
        protocol_path=proto, approval_path=ap, protocol_version="v0.6",
        reviewed_draft_path=pc.D039_REVIEWED_DRAFT_PATH,
        reviewed_draft_sha256=pc.D039_REVIEWED_DRAFT_SHA256,
    )
    with pytest.raises(ValueError):
        AG.load_d039_approval(approved_flag=False, **kwargs)
    meta = AG.load_d039_approval(approved_flag=True, **kwargs)
    assert meta["approved"] is True and meta["critic_approved"] is True and meta["lead_approved"] is True
    assert meta["approval_sha256"] == hashlib.sha256(ap.read_bytes()).hexdigest()
    # protocol hash mismatch
    proto.write_text(proto.read_text(encoding="utf-8") + "changed\n", encoding="utf-8")
    with pytest.raises(ValueError):
        AG.load_d039_approval(approved_flag=True, **kwargs)
    # restore hash but remove critic approval
    proto.write_text("# Protocol v0.6\n\n### 4.12 Proposed no-drift equivalence amendment\n", encoding="utf-8")
    ap.write_text(json.dumps({**base, "critic_approved": False}), encoding="utf-8")
    with pytest.raises(ValueError):
        AG.load_d039_approval(approved_flag=True, **kwargs)
    # reviewed draft mismatch
    ap.write_text(json.dumps({**base, "reviewed_draft_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError):
        AG.load_d039_approval(approved_flag=True, **kwargs)
    # missing approval file
    ap.unlink()
    with pytest.raises(ValueError):
        AG.load_d039_approval(approved_flag=True, **kwargs)


def test_v06_guard_defaults_archive_and_template():
    if pc.V06_PROTOCOL_APPROVED:
        assert pc.V06_APPROVAL_PATH.exists()
        meta = AG.load_v06_acceptance(
            protocol_path=pc.PROTOCOL_PATH,
            approval_path=pc.V06_APPROVAL_PATH,
            approved_flag=True,
            protocol_version=pc.PROTOCOL_VERSION,
            reviewed_draft_path=pc.V06_REVIEWED_DRAFT_PATH,
            reviewed_draft_sha256=pc.V06_REVIEWED_DRAFT_SHA256,
        )
        assert meta["approved"] is True and meta["gate_c_accepted"] is True
    else:
        # Approval JSON may exist as a pending pre-activation authorization; flag false is authoritative.
        pass
    assert pc.V06_REVIEWED_DRAFT_PATH.exists()
    h = hashlib.sha256(pc.V06_REVIEWED_DRAFT_PATH.read_bytes()).hexdigest()
    assert h == pc.V06_REVIEWED_DRAFT_SHA256
    text = pc.V06_REVIEWED_DRAFT_PATH.read_text(encoding="utf-8")
    assert "4.13 D038 fallback diagnostic-gate amendment" in text
    assert "NOT in force" in text
    tmpl = json.loads(pc.V06_APPROVAL_TEMPLATE_PATH.read_text(encoding="utf-8"))
    assert tmpl["approved"] is False
    assert tmpl["critic_approved"] is False
    assert tmpl["lead_approved"] is False
    assert tmpl["gate_c_accepted"] is False
    assert tmpl["diagnostic_gate_section"] == "4.13"
    assert tmpl["reviewed_draft_sha256"] == pc.V06_REVIEWED_DRAFT_SHA256


def test_v06_acceptance_guard_requires_approval_hashes_and_gate_c(tmp_path):
    proto = tmp_path / "protocol_v0.6_test.md"
    proto.write_text("# Protocol v0.6\n\n### 4.13 D038 fallback diagnostic-gate amendment and v0.6 acceptance\n", encoding="utf-8")
    ap = tmp_path / "v06_acceptance.json"
    base = {
        "amendment": "v0.6 protocol acceptance",
        "approved": True,
        "critic_approved": True,
        "lead_approved": True,
        "gate_c_accepted": True,
        "critic": "critic",
        "lead": "lead",
        "approval_date": "2026-12-21",
        "protocol_version": "v0.6",
        "protocol_sha256": hashlib.sha256(proto.read_bytes()).hexdigest(),
        "reviewed_draft_sha256": pc.V06_REVIEWED_DRAFT_SHA256,
        "diagnostic_gate_section": "4.13",
        "notes": "test only",
    }
    ap.write_text(json.dumps(base), encoding="utf-8")
    kwargs = dict(
        protocol_path=proto, approval_path=ap, protocol_version="v0.6",
        reviewed_draft_path=pc.V06_REVIEWED_DRAFT_PATH,
        reviewed_draft_sha256=pc.V06_REVIEWED_DRAFT_SHA256,
    )
    with pytest.raises(ValueError):
        AG.load_v06_acceptance(approved_flag=False, **kwargs)
    with pytest.raises(ValueError):
        AG.load_v06_acceptance(approved_flag=True, **{**kwargs, "protocol_version": "v0.5"})
    meta = AG.load_v06_acceptance(approved_flag=True, **kwargs)
    assert meta["approved"] and meta["gate_c_accepted"] and meta["lead_approved"]
    assert meta["approval_sha256"] == hashlib.sha256(ap.read_bytes()).hexdigest()
    # missing explicit Gate C acceptance
    ap.write_text(json.dumps({**base, "gate_c_accepted": False}), encoding="utf-8")
    with pytest.raises(ValueError):
        AG.load_v06_acceptance(approved_flag=True, **kwargs)
    # protocol hash mismatch
    ap.write_text(json.dumps(base), encoding="utf-8")
    proto.write_text(proto.read_text(encoding="utf-8") + "changed\n", encoding="utf-8")
    with pytest.raises(ValueError):
        AG.load_v06_acceptance(approved_flag=True, **kwargs)
    # reviewed draft mismatch
    proto.write_text("# Protocol v0.6\n\n### 4.13 D038 fallback diagnostic-gate amendment and v0.6 acceptance\n", encoding="utf-8")
    ap.write_text(json.dumps({**base, "reviewed_draft_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError):
        AG.load_v06_acceptance(approved_flag=True, **kwargs)
    # missing approval file
    ap.unlink()
    with pytest.raises(ValueError):
        AG.load_v06_acceptance(approved_flag=True, **kwargs)


def test_runner_refuses_unapproved_v06_and_d039_equivalence(tmp_path):
    """Pre-acceptance refusal test; state-aware so it does not run after activation."""
    import os
    import subprocess
    import sys

    if pc.V06_PROTOCOL_APPROVED and pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED:
        pytest.skip("v0.6 and D039 are activated; pre-acceptance refusal test not applicable")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pc.ROOT / "src")
    base = [sys.executable, str(pc.ROOT / "verification" / "scripts" / "run_sim_verification.py"),
            "--mode", "fully_aided", "--policy", "zero", "--dev-pair", "9001:9301",
            "--outdir", str(tmp_path / "out")]
    if not pc.V06_PROTOCOL_APPROVED:
        r = subprocess.run(base + ["--admissibility-rule", "v0.6"], cwd=pc.ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode != 0
        assert "v0.6 protocol approval flag is not set" in (r.stdout + r.stderr)
    if not pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED:
        r = subprocess.run(base + ["--no-drift-rule", "equivalence"], cwd=pc.ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode != 0
        assert "D039 equivalence flag is not set" in (r.stdout + r.stderr)
