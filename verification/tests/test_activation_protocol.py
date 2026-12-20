"""Activation procedure tests (non-destructive; temp-root activation; no verification data)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil

import pytest

import activate_protocol as AP
import protocol_constants as pc


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pre_activation_snapshot_contains_no_data_and_preserves_target(tmp_path):
    live_before = _sha(pc.PROTOCOL_PATH)
    target_before = _sha(pc.ROOT / AP.TARGET_REL)
    snap = AP.snapshot_pre_activation(pc.ROOT, tmp_path / "snap_pre")
    manifest = json.loads((snap / "manifest.json").read_text())
    assert manifest["target_sha256"] == AP.TARGET_SHA
    assert manifest["v05_sha256"] == AP.V05_SHA
    assert manifest["d039_archive_sha256"] == AP.D039_ARCHIVE_SHA
    assert _sha(snap / AP.TARGET_REL) == AP.TARGET_SHA
    assert _sha(snap / AP.V05_SNAPSHOT_REL) == AP.V05_SHA
    assert not any("artifacts/verification" in k or "artifacts/critic" in k for k in manifest["files"])
    assert _sha(pc.PROTOCOL_PATH) == live_before
    assert _sha(pc.ROOT / AP.TARGET_REL) == target_before


def test_activation_refuses_without_confirm_and_current_state_is_consistent(tmp_path):
    live_before = _sha(pc.PROTOCOL_PATH)
    with pytest.raises(SystemExit):
        AP.activate(pc.ROOT, confirm_lead_approval=False)
    assert _sha(pc.PROTOCOL_PATH) == live_before
    st = AP.readiness(pc.ROOT)
    assert st["target_sha256"] == AP.TARGET_SHA
    if pc.PROTOCOL_VERSION == "v0.5":
        # Pre-activation: ready only if complete pending approval records are present; not active yet.
        assert st["already_activated"] is False
        if st["ready"]:
            assert st["v06_approval_present"] is True
        else:
            assert st["errors"]
    else:
        assert st["already_activated"] is True
        assert st["ready"] is True
        assert st["v06_approval_present"] is True


def _make_temp_root(tmp_path, *, with_d039: bool):
    """Build a synthetic PRE-ACTIVATION root from the preserved pre-activation snapshot.

    Always uses v0.5 live/constants so the test is state-independent even after real activation.
    """
    root = tmp_path / ("root_d039" if with_d039 else "root_v06")
    pre = pc.ROOT / "verification/protocol_history/pre_activation_snapshot_20261221"
    for rel in [
        AP.TARGET_REL, AP.DRAFT_REL, AP.D039_ARCHIVE_REL, AP.V05_SNAPSHOT_REL,
        AP.LIVE_REL, AP.CONSTANTS_REL, "verification/scripts/approval_guard.py",
    ]:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = (pre / rel) if (pre / rel).exists() else (pc.ROOT / rel)
        shutil.copy2(src, dst)
    apdir = root / "verification" / "protocol_approvals"
    apdir.mkdir(parents=True, exist_ok=True)
    tmpl = json.loads((pc.ROOT / AP.V06_TEMPLATE_REL).read_text())
    tmpl.update({
        "approved": True, "critic_approved": True, "lead_approved": True, "gate_c_accepted": True,
        "critic": "critic", "lead": "lead", "approval_date": "2026-12-21",
        "protocol_version": "v0.6", "protocol_sha256": AP.TARGET_SHA,
        "reviewed_draft_sha256": AP.TARGET_SHA, "diagnostic_gate_section": "4.13",
        "s3_omission": "S3 omitted per lead-approved D044",
        "d031_sensitivities": ["s1_diag_r", "s2_pos_only"],
        "gate_a_certification": "docs/reports/gate_a_certification.md",
        "critic_report": "docs/critic_report.md",
        "critic_report_sha256": AP.CRITIC_REPORT_SHA,
        "gate_c_accepted_is_temporary_activation_authorization": True,
        "gate_c_final_acceptance_contingent_on_critic_activation_reaudit": True,
        "no_final_like_or_verification_seed_runs_between_activation_and_final_closure": True,
        "gate_c_flag_alone_not_final_acceptance": True,
        "notes": AP.TEMPORARY_GATE_C_SUBSTANCE,
    })
    (root / AP.V06_APPROVAL_REL).write_text(json.dumps(tmpl, indent=2) + "\n")
    if with_d039:
        d = json.loads((pc.ROOT / "verification/protocol_approvals/D039_no_drift_equivalence_approval.template.json").read_text())
        d.update({
            "approved": True, "critic_approved": True, "lead_approved": True,
            "critic": "critic", "lead": "lead", "approval_date": "2026-12-21",
            "protocol_version": "v0.6", "protocol_sha256": AP.TARGET_SHA,
            "reviewed_draft_sha256": AP.D039_ARCHIVE_SHA, "no_drift_section": "4.12",
        })
        (root / AP.D039_APPROVAL_REL).write_text(json.dumps(d, indent=2) + "\n")
    return root


def test_temp_root_activation_v06_and_optional_d039(tmp_path):
    for with_d039 in (False, True):
        root = _make_temp_root(tmp_path, with_d039=with_d039)
        st = AP.readiness(root)
        assert st["ready"] is True, st["errors"]
        assert st["already_activated"] is False
        rec = AP.activate(root, confirm_lead_approval=True, snapshot_dir=root / "snap_pre")
        # frozen target unchanged; live is byte-identical target; approval record authoritative
        assert _sha(root / AP.TARGET_REL) == AP.TARGET_SHA
        assert _sha(root / AP.LIVE_REL) == AP.TARGET_SHA
        assert (root / AP.LIVE_REL).read_bytes() == (root / AP.TARGET_REL).read_bytes()
        c = (root / AP.CONSTANTS_REL).read_text()
        assert 'PROTOCOL_VERSION = "v0.6"' in c
        assert "V06_PROTOCOL_APPROVED = True" in c
        assert ("D039_NO_DRIFT_EQUIVALENCE_APPROVED = True" in c) is with_d039
        assert rec["d039_active"] is with_d039
        assert rec["live_is_byte_identical_to_frozen_target"] is True
        assert (root / AP.ACTIVATION_RECORD_REL).exists()
        assert (root / "snap_pre" / "manifest.json").exists()
        post = AP.readiness(root)
        assert post["already_activated"] is True and post["ready"] is True, post["errors"]
        # no final-run artifacts created by activation
        assert not (root / "artifacts").exists()
        # a second activation must be refused
        with pytest.raises(SystemExit):
            AP.activate(root, confirm_lead_approval=True)


def test_ai_config_hash_trace_and_d038_metadata_closed():
    import consistency_windows as C
    import run_real_pilot as RP

    tr = pc.ai_config_hash_trace()
    assert tr["primary_30d"]["run_recorded_sha256"] == "c220cb951c28fa0e16085e3080b706d57177aabad88053dc7deb4c7071115d04"
    assert tr["ablation_31d"]["run_recorded_sha256"] == "7e6d3717e3bb90ef62bf3d8c0e3738a9f16e223c38f42f957978ee1fe1297b7f"
    assert tr["primary_30d"]["checkpoint_sha256"] == pc.PRIMARY_MODEL_CHECKPOINT_SHA256
    assert tr["primary_30d"]["checkpoint_sha256_authoritative"] is True
    assert _sha(pc.ROOT / "configs/ai_pilot_30d.yaml") == tr["primary_30d"]["current_file_sha256"]
    assert _sha(pc.ROOT / "configs/ai_pilot_31d.yaml") == tr["ablation_31d"]["current_file_sha256"]
    assert "comment-only" in tr["primary_30d"]["note"]
    assert "pending" not in pc.CONVENTIONAL_BASELINE_STATUS.lower()
    assert "D038 failed/closed" in pc.D038_STATUS and "D032 remains final" in pc.D038_STATUS
    assert "D038 pending" not in pathlib.Path(C.__file__).read_text(encoding="utf-8")


def test_temporary_gate_c_safeguards_required_in_approval_and_activation_record(tmp_path):
    root = _make_temp_root(tmp_path, with_d039=False)
    rec = json.loads((root / AP.V06_APPROVAL_REL).read_text())
    # Missing safeguard field must fail readiness.
    bad = dict(rec)
    bad.pop("gate_c_accepted_is_temporary_activation_authorization")
    (root / AP.V06_APPROVAL_REL).write_text(json.dumps(bad, indent=2))
    st = AP.readiness(root)
    assert st["ready"] is False
    assert any("gate_c_accepted_is_temporary_activation_authorization" in e for e in st["errors"])
    # Missing exact notes substance must fail validation.
    bad2 = dict(rec)
    bad2["notes"] = "Gate C recommended; activation approved."
    errs = AP.validate_v06_record(bad2)
    assert any("temporary-gate_c safeguard phrase" in e for e in errs)
    # Restore valid record, activate, and check activation metadata carries exact substance.
    (root / AP.V06_APPROVAL_REL).write_text(json.dumps(rec, indent=2))
    act = AP.activate(root, confirm_lead_approval=True, snapshot_dir=root / "snap_pre")
    assert act["gate_c_acceptance_status"]["gate_c_accepted_flag_in_v06_approval"] is True
    assert act["gate_c_acceptance_status"]["flag_alone_not_final_acceptance"] is True
    assert act["gate_c_acceptance_status"]["critic_report_sha256"] == AP.CRITIC_REPORT_SHA
    assert "TEMPORARY activation-authorization value" in act["gate_c_acceptance_status"]["substance"]
    assert "contingent on the critic's activation re-audit" in act["gate_c_acceptance_status"]["substance"]
    assert act["gate_c_acceptance_status"]["final_gate_c_acceptance_recorded_separately_by_orchestrator"] is True


def test_activated_state_records_and_ordering_evidence_are_consistent():
    """State-aware check of live/approval/activation records and preserved first-attempt evidence."""
    target = pc.ROOT / AP.TARGET_REL
    assert _sha(target) == AP.TARGET_SHA
    if not pc.V06_PROTOCOL_APPROVED:
        # Pending approval records may exist pre-activation; no activation record may exist yet.
        assert not (pc.ROOT / AP.ACTIVATION_RECORD_REL).exists()
        return
    assert pc.PROTOCOL_VERSION == "v0.6"
    assert _sha(pc.PROTOCOL_PATH) == AP.TARGET_SHA
    rec = json.loads((pc.ROOT / AP.V06_APPROVAL_REL).read_text())
    assert rec["approved"] and rec["critic_approved"] and rec["lead_approved"] and rec["gate_c_accepted"]
    for k in (
        "gate_c_accepted_is_temporary_activation_authorization",
        "gate_c_final_acceptance_contingent_on_critic_activation_reaudit",
        "no_final_like_or_verification_seed_runs_between_activation_and_final_closure",
        "gate_c_flag_alone_not_final_acceptance",
    ):
        assert rec[k] is True
    assert "TEMPORARY activation-authorization value" in rec["notes"]
    assert "the flag alone must not be cited as Gate C acceptance" in rec["notes"]
    act = json.loads((pc.ROOT / AP.ACTIVATION_RECORD_REL).read_text())
    gcs = act["gate_c_acceptance_status"]
    assert gcs["flag_alone_not_final_acceptance"] is True
    assert gcs["critic_report_sha256"] == AP.CRITIC_REPORT_SHA
    assert "TEMPORARY activation-authorization value" in gcs["substance"]
    assert act["live_is_byte_identical_to_frozen_target"] is True
    # first-attempt/rollback evidence preserved distinctly
    att = pc.ROOT / "verification/protocol_history/activation_attempt_20261221T010222"
    assert (att / "first_activation_evidence.json").exists()
    assert (att / "ACTIVATION_RECORD.json").exists()
    assert (att / "README.md").exists()


def test_m13_script_notes_reflect_active_gate_c_and_rules():
    import consistency_windows as C
    import mc_metrics as M
    import run_real_pilot as RP

    src_rp = pathlib.Path(RP.__file__).read_text(encoding="utf-8")
    assert "pending_Gate_C" not in src_rp
    assert "D049" in src_rp
    assert pc.REAL_PILOT_PRIMARY_STATUS.endswith("D049")
    src_cw = pathlib.Path(C.__file__).read_text(encoding="utf-8")
    assert "not in force" not in src_cw
    assert "active v0.6" in src_cw
    src_mm = pathlib.Path(M.__file__).read_text(encoding="utf-8")
    assert "proposed D039" not in src_mm
    assert "D039 equivalence rule is active" in src_mm
