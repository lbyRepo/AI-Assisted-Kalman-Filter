#!/usr/bin/env python3
"""State-aware v0.6/D039 activation helper (no verification data consumed).

Workflow: fixes -> critic re-audit + full Gate C report + v0.6/D039 recommendation -> lead
approvals -> verification activation -> critic activation re-audit -> Gate C acceptance -> Gate V.

Design:
- The frozen v0.6 target archive `V06_critic_review_1c4f8064.md` (SHA-256 1c4f8064...) is NEVER
  edited. The accepted live protocol is a byte-identical copy of that target; the approval
  records, activation record and run metadata are authoritative for acceptance (D041).
- D039 (§4.12) is activated only if a complete D039 approval record exists; otherwise it stays
  inactive.
- A pre-activation snapshot (protocol/test code/approval state; NO data/results) is written
  before activation.
- No final 50-pair/real-pilot runs are performed or triggered here; activation does not consume
  verification seeds or verification/real-pilot result data.
- This script is NOT run until lead approval; `--check` reports readiness, `--activate` requires
  an explicit `--confirm-lead-approval`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
from typing import Any, Dict, List

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET_REL = "verification/protocol_drafts/V06_critic_review_1c4f8064.md"
TARGET_SHA = "1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c"
DRAFT_REL = "verification/protocol_drafts/protocol_v0.6_draft.md"
V05_SNAPSHOT_REL = "verification/protocol_history/protocol_v0.5.md"
V05_SHA = "66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8"
D039_ARCHIVE_REL = "verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md"
D039_ARCHIVE_SHA = "ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46"
LIVE_REL = "verification/protocol.md"
CONSTANTS_REL = "verification/scripts/protocol_constants.py"
V06_APPROVAL_REL = "verification/protocol_approvals/V06_protocol_acceptance.json"
V06_TEMPLATE_REL = "verification/protocol_approvals/V06_protocol_acceptance.template.json"
D039_APPROVAL_REL = "verification/protocol_approvals/D039_no_drift_equivalence_approval.json"
ACTIVATION_RECORD_REL = "verification/protocol_approvals/ACTIVATION_RECORD.json"
GATE_A_CERT_REL = "docs/reports/gate_a_certification.md"
CRITIC_REPORT_SHA = "591bdb555c8ee4cdeab2ad33a1b290e3aef4116deedaa701bc78959ad3716c7f"
TEMPORARY_GATE_C_SUBSTANCE = (
    "`gate_c_accepted=true` is a TEMPORARY activation-authorization value, for a Gate C whose "
    "critic report (SHA 591bdb55…) recommends acceptance and whose lead approval of v0.6/D039 is "
    "recorded; final Gate C acceptance remains contingent on the critic's activation re-audit; no "
    "final-like or verification-seed runs occurred between activation and final closure; the flag "
    "alone must not be cited as Gate C acceptance."
)


def _sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(root: pathlib.Path) -> Dict[str, Any]:
    def run(args):
        try:
            r = subprocess.run(args, cwd=str(root), capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:
            return None
    commit = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--porcelain"])
    return {"commit": commit, "dirty": bool(status), "status_lines": (status or "").splitlines()[:100]}


def _load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_v06_record(rec: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    for key in ("approved", "critic_approved", "lead_approved", "gate_c_accepted"):
        if rec.get(key) is not True:
            errs.append(f"v0.6 approval missing truthful {key}=true")
    for key in ("critic", "lead", "approval_date"):
        if not isinstance(rec.get(key), str) or not rec.get(key).strip():
            errs.append(f"v0.6 approval missing {key}")
    if rec.get("protocol_version") != "v0.6":
        errs.append("v0.6 approval protocol_version must be 'v0.6'")
    if rec.get("diagnostic_gate_section") != "4.13":
        errs.append("v0.6 approval must reference §4.13")
    if rec.get("protocol_sha256") != TARGET_SHA:
        errs.append("v0.6 approval protocol_sha256 must equal the frozen target hash (accepted live = target bytes)")
    if rec.get("reviewed_draft_sha256") != TARGET_SHA:
        errs.append("v0.6 approval reviewed_draft_sha256 must equal the frozen target hash")
    if "D044" not in str(rec.get("s3_omission", "")):
        errs.append("v0.6 approval must record the lead-approved S3 omission (D044)")
    sens = rec.get("d031_sensitivities")
    if not isinstance(sens, list) or not {"s1_diag_r", "s2_pos_only"}.issubset(set(sens)):
        errs.append("v0.6 approval must record scheduled D031 S1/S2 sensitivities")
    if not str(rec.get("gate_a_certification", "")).strip():
        errs.append("v0.6 approval must reference Gate A certification")
    # Lead-required temporary-gate_c safeguards (never cite gate_c_accepted alone as final acceptance).
    for key in (
        "gate_c_accepted_is_temporary_activation_authorization",
        "gate_c_final_acceptance_contingent_on_critic_activation_reaudit",
        "no_final_like_or_verification_seed_runs_between_activation_and_final_closure",
        "gate_c_flag_alone_not_final_acceptance",
    ):
        if rec.get(key) is not True:
            errs.append(f"v0.6 approval missing safeguard {key}=true")
    if rec.get("critic_report_sha256") != CRITIC_REPORT_SHA:
        errs.append("v0.6 approval critic_report_sha256 must equal SHA 591bdb55…")
    notes = str(rec.get("notes", ""))
    for phrase in (
        "TEMPORARY activation-authorization value",
        "final Gate C acceptance remains contingent on the critic's activation re-audit",
        "no final-like or verification-seed runs occurred between activation and final closure",
        "the flag alone must not be cited as Gate C acceptance",
        "591bdb55",
    ):
        if phrase not in notes:
            errs.append(f"v0.6 approval notes missing temporary-gate_c safeguard phrase: {phrase!r}")
    return errs


def validate_d039_record(rec: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    for key in ("approved", "critic_approved", "lead_approved"):
        if rec.get(key) is not True:
            errs.append(f"D039 approval missing truthful {key}=true")
    for key in ("critic", "lead", "approval_date"):
        if not isinstance(rec.get(key), str) or not rec.get(key).strip():
            errs.append(f"D039 approval missing {key}")
    if rec.get("no_drift_section") != "4.12":
        errs.append("D039 approval must reference §4.12")
    if rec.get("protocol_version") != "v0.6":
        errs.append("D039 approval protocol_version must be 'v0.6'")
    if rec.get("protocol_sha256") != TARGET_SHA:
        errs.append("D039 approval protocol_sha256 must equal the frozen target hash")
    if rec.get("reviewed_draft_sha256") != D039_ARCHIVE_SHA:
        errs.append("D039 approval reviewed_draft_sha256 must equal the reviewed D039 archive hash")
    return errs


def readiness(root: pathlib.Path) -> Dict[str, Any]:
    target = root / TARGET_REL
    draft = root / DRAFT_REL
    live = root / LIVE_REL
    constants = root / CONSTANTS_REL
    out: Dict[str, Any] = {"root": str(root), "errors": [], "ready": False, "already_activated": False}
    if not target.exists():
        out["errors"].append(f"frozen target absent: {target}")
        return out
    out["target_sha256"] = _sha(target)
    if out["target_sha256"] != TARGET_SHA:
        out["errors"].append("frozen target hash mismatch")
    if not draft.exists() or _sha(draft) != TARGET_SHA:
        out["errors"].append("protocol_v0.6_draft.md is not byte-identical to frozen target")
    if not live.exists():
        out["errors"].append("live protocol absent")
        return out
    live_sha = _sha(live)
    out["live_sha256"] = live_sha
    constants_text = constants.read_text(encoding="utf-8") if constants.exists() else ""
    out["constants_version_v05"] = 'PROTOCOL_VERSION = "v0.5"' in constants_text
    out["constants_version_v06"] = 'PROTOCOL_VERSION = "v0.6"' in constants_text
    out["constants_v06_flag_true"] = "V06_PROTOCOL_APPROVED = True" in constants_text
    out["constants_d039_flag_true"] = "D039_NO_DRIFT_EQUIVALENCE_APPROVED = True" in constants_text
    # Already activated state
    if live_sha == TARGET_SHA and out["constants_version_v06"]:
        out["already_activated"] = True
        v06 = root / V06_APPROVAL_REL
        out["v06_approval_present"] = v06.exists()
        if v06.exists():
            errs = validate_v06_record(_load_json(v06))
            if errs:
                out["errors"].extend(errs)
            out["v06_approval"] = _load_json(v06)
        out["d039_flag"] = out["constants_d039_flag_true"]
        out["d039_approval_present"] = (root / D039_APPROVAL_REL).exists()
        out["ready"] = not out["errors"]
        return out
    # Pre-activation state
    if live_sha != V05_SHA:
        out["errors"].append("pre-activation live protocol is not accepted v0.5")
    if not out["constants_version_v05"]:
        out["errors"].append("pre-activation constants PROTOCOL_VERSION is not v0.5")
    if out["constants_v06_flag_true"] or out["constants_d039_flag_true"]:
        out["errors"].append("pre-activation approval flag(s) unexpectedly true")
    v06p = root / V06_APPROVAL_REL
    out["v06_approval_present"] = v06p.exists()
    if not v06p.exists():
        out["errors"].append(f"v0.6 approval record absent: {v06p}")
    else:
        rec = _load_json(v06p)
        out["v06_approval"] = rec
        out["errors"].extend(validate_v06_record(rec))
    d039p = root / D039_APPROVAL_REL
    out["d039_approval_present"] = d039p.exists()
    out["d039_will_activate"] = False
    if d039p.exists():
        rec = _load_json(d039p)
        out["d039_approval"] = rec
        errs = validate_d039_record(rec)
        out["errors"].extend(errs)
        out["d039_will_activate"] = not errs
    # required history/archives
    if not (root / V05_SNAPSHOT_REL).exists() or _sha(root / V05_SNAPSHOT_REL) != V05_SHA:
        out["errors"].append("v0.5 snapshot missing or hash mismatch")
    if not (root / D039_ARCHIVE_REL).exists() or _sha(root / D039_ARCHIVE_REL) != D039_ARCHIVE_SHA:
        out["errors"].append("D039 reviewed archive missing or hash mismatch")
    n_errors = len(out["errors"])
    out["ready"] = n_errors == 0
    return out


def snapshot_pre_activation(root: pathlib.Path, out_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Capture protocol/test/approval state (NO data/results) before activation."""
    ts = dt.datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    out_dir = pathlib.Path(out_dir) if out_dir else root / "verification" / "protocol_history" / f"pre_activation_{ts}"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"pre-activation snapshot directory already exists and is non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [
        LIVE_REL, CONSTANTS_REL, V05_SNAPSHOT_REL, TARGET_REL, DRAFT_REL, D039_ARCHIVE_REL,
        "verification/scripts/approval_guard.py",
        "verification/tests/test_protocol.py",
        "verification/tests/test_d039_approval.py",
        "verification/tests/test_d040_primary_model.py",
        "verification/tests/test_runner_guards.py",
    ]
    manifest: Dict[str, Any] = {
        "created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "purpose": "pre-activation snapshot (protocol/test/approval state only; no verification data or results)",
        "git": _git(root),
        "target_sha256": TARGET_SHA,
        "v05_sha256": V05_SHA,
        "d039_archive_sha256": D039_ARCHIVE_SHA,
        "files": {},
        "approval_records": {},
    }
    for rel in files:
        src = root / rel
        if src.exists():
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest["files"][rel] = _sha(src)
    for rel in (V06_APPROVAL_REL, V06_TEMPLATE_REL, D039_APPROVAL_REL, "verification/protocol_approvals/README.md"):
        src = root / rel
        if src.exists():
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest["approval_records"][rel] = _sha(src)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_dir


def activate(root: pathlib.Path, *, confirm_lead_approval: bool, snapshot_dir: pathlib.Path | None = None) -> Dict[str, Any]:
    if not confirm_lead_approval:
        raise SystemExit("refusing activation without --confirm-lead-approval")
    st = readiness(root)
    if st.get("already_activated"):
        raise SystemExit("protocol already appears activated; refusing duplicate activation")
    if not st["ready"]:
        raise SystemExit("refusing activation; readiness errors: " + "; ".join(st["errors"]))
    snap = snapshot_pre_activation(root, snapshot_dir)
    target = root / TARGET_REL
    live = root / LIVE_REL
    constants = root / CONSTANTS_REL
    # Accepted live protocol = byte-identical frozen target (D041); approvals/run metadata authoritative.
    live.write_bytes(target.read_bytes())
    text = constants.read_text(encoding="utf-8")
    text = text.replace('PROTOCOL_VERSION = "v0.5"', 'PROTOCOL_VERSION = "v0.6"')
    if "PROTOCOL_V06_SHA256" not in text:
        text = text.replace(
            'PROTOCOL_V05_SHA256 = "66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8"',
            'PROTOCOL_V05_SHA256 = "66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8"\n'
            f'PROTOCOL_V06_SHA256 = "{TARGET_SHA}"',
        )
    text = text.replace("V06_PROTOCOL_APPROVED = False", "V06_PROTOCOL_APPROVED = True")
    d039_active = bool(st.get("d039_will_activate"))
    if d039_active:
        text = text.replace("D039_NO_DRIFT_EQUIVALENCE_APPROVED = False", "D039_NO_DRIFT_EQUIVALENCE_APPROVED = True")
    constants.write_text(text, encoding="utf-8")
    record: Dict[str, Any] = {
        "created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "activated",
        "mode": "frozen target byte-identical; approval records/activation record/run metadata authoritative (D041)",
        "frozen_target": TARGET_REL,
        "frozen_target_sha256": TARGET_SHA,
        "accepted_live_protocol": LIVE_REL,
        "accepted_live_protocol_sha256": _sha(live),
        "live_is_byte_identical_to_frozen_target": _sha(live) == TARGET_SHA,
        "v06_approval": {
            "path": V06_APPROVAL_REL,
            "sha256": _sha(root / V06_APPROVAL_REL),
            "record": st.get("v06_approval"),
        },
        "d039_active": d039_active,
        "d039_approval": (
            {"path": D039_APPROVAL_REL, "sha256": _sha(root / D039_APPROVAL_REL), "record": st.get("d039_approval")}
            if d039_active else {"status": "inactive; no complete approval record"}
        ),
        "gate_a_certification": GATE_A_CERT_REL,
        "gate_c_acceptance_status": {
            "status": "TEMPORARY activation-authorization only; final Gate C acceptance PENDING critic activation re-audit and separate orchestrator closure",
            "gate_c_accepted_flag_in_v06_approval": True,
            "critic_report": "docs/critic_report.md",
            "critic_report_sha256": CRITIC_REPORT_SHA,
            "substance": TEMPORARY_GATE_C_SUBSTANCE,
            "flag_alone_not_final_acceptance": True,
            "no_final_like_or_verification_seed_runs_between_activation_and_final_closure": True,
            "final_gate_c_acceptance_recorded_separately_by_orchestrator": True,
        },
        "pre_activation_snapshot": str(snap),
        "note": "No verification seeds, real-pilot or verification result data consumed. Final 50-pair/real-pilot runs still require Gate C acceptance and the approved run workflow.",
    }
    recpath = root / ACTIVATION_RECORD_REL
    recpath.parent.mkdir(parents=True, exist_ok=True)
    recpath.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    # post-check
    post = readiness(root)
    if not (post.get("already_activated") and post.get("ready")):
        raise SystemExit(f"post-activation validation failed: {post.get('errors')}")
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--check", action="store_true", help="report activation readiness; no writes")
    ap.add_argument("--snapshot", action="store_true", help="write pre-activation snapshot only; no activation")
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--activate", action="store_true", help="activate accepted v0.6 (+D039 if approved); requires lead approval")
    ap.add_argument("--confirm-lead-approval", action="store_true")
    args = ap.parse_args()
    root = pathlib.Path(args.root)
    if args.snapshot:
        d = snapshot_pre_activation(root, pathlib.Path(args.snapshot_dir) if args.snapshot_dir else None)
        print(json.dumps({"snapshot": str(d)}, indent=2))
        return 0
    if args.activate:
        rec = activate(root, confirm_lead_approval=args.confirm_lead_approval,
                       snapshot_dir=pathlib.Path(args.snapshot_dir) if args.snapshot_dir else None)
        print(json.dumps(rec, indent=2))
        return 0
    st = readiness(root)
    print(json.dumps(st, indent=2, default=str))
    if args.check:
        return 0 if st.get("ready") else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
