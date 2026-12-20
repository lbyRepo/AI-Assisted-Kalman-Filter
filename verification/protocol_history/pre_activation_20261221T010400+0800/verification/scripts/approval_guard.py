#!/usr/bin/env python3
"""Guards for activating the D039 no-drift equivalence amendment.

The v0.5 protocol criterion is the default gate.  The D039 equivalence rule
may only be used after critic and lead approval before the formal 50-pair
data, recorded against the accepted protocol hash and the exact reviewed v0.6
draft archive.  Activation requires BOTH the explicit code flag
(``protocol_constants.D039_NO_DRIFT_EQUIVALENCE_APPROVED = True``, set only
after approval) AND a complete approval JSON file with matching hashes.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_d039_approval(
    *,
    protocol_path: pathlib.Path,
    approval_path: pathlib.Path,
    approved_flag: bool,
    protocol_version: str,
    reviewed_draft_path: pathlib.Path,
    reviewed_draft_sha256: str,
    amendment_marker: str = "4.12 Proposed no-drift equivalence amendment",
) -> Dict[str, Any]:
    """Validate and return D039 approval metadata; raise ValueError otherwise."""
    if not approved_flag:
        raise ValueError("D039 equivalence flag is not set; accepted v0.5 criterion remains the gate")
    protocol_path = pathlib.Path(protocol_path)
    approval_path = pathlib.Path(approval_path)
    reviewed_draft_path = pathlib.Path(reviewed_draft_path)
    if protocol_version == "v0.5":
        raise ValueError("accepted protocol is still v0.5; the D039 amendment is not accepted")
    live = protocol_path.read_text(encoding="utf-8")
    if amendment_marker not in live:
        raise ValueError("accepted protocol does not contain the D039 §4.12 amendment")
    if not reviewed_draft_path.exists():
        raise ValueError(f"reviewed D039 draft archive absent: {reviewed_draft_path}")
    if _sha256(reviewed_draft_path) != reviewed_draft_sha256:
        raise ValueError("reviewed D039 draft archive hash mismatch")
    if not approval_path.exists():
        raise ValueError(f"D039 approval file absent: {approval_path}")
    try:
        ap = json.loads(approval_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"D039 approval file unreadable: {exc}") from exc
    for key in ("approved", "critic_approved", "lead_approved"):
        if ap.get(key) is not True:
            raise ValueError(f"D039 approval missing truthful {key}=true")
    for key in ("approval_date", "critic", "lead"):
        if not isinstance(ap.get(key), str) or not ap.get(key).strip():
            raise ValueError(f"D039 approval missing {key}")
    if ap.get("no_drift_section") != "4.12":
        raise ValueError("D039 approval must reference §4.12")
    if ap.get("protocol_version") != protocol_version:
        raise ValueError(
            f"D039 approval protocol_version {ap.get('protocol_version')!r} != accepted {protocol_version!r}"
        )
    if ap.get("protocol_sha256") != _sha256(protocol_path):
        raise ValueError("D039 approval protocol hash does not match the accepted protocol")
    if ap.get("reviewed_draft_sha256") != reviewed_draft_sha256:
        raise ValueError("D039 approval reviewed-draft hash does not match the archived reviewed draft")
    return {
        "approved": True,
        "critic_approved": True,
        "lead_approved": True,
        "approved_by": [ap.get("critic"), ap.get("lead")],
        "approval_date": ap.get("approval_date"),
        "protocol_version": protocol_version,
        "protocol_sha256": ap.get("protocol_sha256"),
        "reviewed_draft_sha256": reviewed_draft_sha256,
        "reviewed_draft_path": str(reviewed_draft_path),
        "no_drift_section": "4.12",
        "approval_path": str(approval_path),
        "approval_sha256": _sha256(approval_path),
        "notes": ap.get("notes", ""),
    }


def load_v06_acceptance(
    *,
    protocol_path: pathlib.Path,
    approval_path: pathlib.Path,
    approved_flag: bool,
    protocol_version: str,
    reviewed_draft_path: pathlib.Path,
    reviewed_draft_sha256: str,
    amendment_marker: str = "4.13 D038 fallback diagnostic-gate amendment",
) -> Dict[str, Any]:
    """Validate and return v0.6 protocol acceptance metadata; raise ValueError otherwise.

    Acceptance covers the v0.6 protocol including the proposed D038 fallback
    diagnostic-gate amendment; D039 (§4.12) remains separate and inactive unless
    separately approved.  Requires critic review/Gate C acceptance and lead
    acceptance before the formal 50-pair data.
    """
    if not approved_flag:
        raise ValueError(
            "v0.6 protocol approval flag is not set; accepted v0.5 protocol and stronger gate remain in force"
        )
    if protocol_version != "v0.6":
        raise ValueError(f"accepted protocol version is {protocol_version!r}, not v0.6")
    protocol_path = pathlib.Path(protocol_path)
    approval_path = pathlib.Path(approval_path)
    reviewed_draft_path = pathlib.Path(reviewed_draft_path)
    live = protocol_path.read_text(encoding="utf-8")
    if amendment_marker not in live:
        raise ValueError("accepted protocol does not contain the D038 fallback diagnostic-gate amendment")
    if not reviewed_draft_path.exists():
        raise ValueError(f"reviewed v0.6 draft archive absent: {reviewed_draft_path}")
    if _sha256(reviewed_draft_path) != reviewed_draft_sha256:
        raise ValueError("reviewed v0.6 draft archive hash mismatch")
    if not approval_path.exists():
        raise ValueError(f"v0.6 acceptance record absent: {approval_path}")
    try:
        ap = json.loads(approval_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"v0.6 acceptance record unreadable: {exc}") from exc
    for key in ("approved", "critic_approved", "lead_approved", "gate_c_accepted"):
        if ap.get(key) is not True:
            raise ValueError(f"v0.6 acceptance missing truthful {key}=true")
    for key in ("approval_date", "critic", "lead"):
        if not isinstance(ap.get(key), str) or not ap.get(key).strip():
            raise ValueError(f"v0.6 acceptance missing {key}")
    if ap.get("diagnostic_gate_section") != "4.13":
        raise ValueError("v0.6 acceptance must reference §4.13")
    if ap.get("protocol_version") != "v0.6":
        raise ValueError("v0.6 acceptance protocol_version must be 'v0.6'")
    if ap.get("protocol_sha256") != _sha256(protocol_path):
        raise ValueError("v0.6 acceptance protocol hash does not match the accepted protocol")
    if ap.get("reviewed_draft_sha256") != reviewed_draft_sha256:
        raise ValueError("v0.6 acceptance reviewed-draft hash does not match the archived reviewed draft")
    return {
        "approved": True,
        "critic_approved": True,
        "lead_approved": True,
        "gate_c_accepted": True,
        "approved_by": [ap.get("critic"), ap.get("lead")],
        "approval_date": ap.get("approval_date"),
        "protocol_version": "v0.6",
        "protocol_sha256": ap.get("protocol_sha256"),
        "reviewed_draft_sha256": reviewed_draft_sha256,
        "reviewed_draft_path": str(reviewed_draft_path),
        "diagnostic_gate_section": "4.13",
        "approval_path": str(approval_path),
        "approval_sha256": _sha256(approval_path),
        "notes": ap.get("notes", ""),
    }
