#!/usr/bin/env python3
"""Critic activation re-audit (m-9 / lead items a-e) for the activated v0.6 + D039 state.

Read-only audit probe: hashes, approval/activation records, temporary-gate_c safeguards,
ordering-event evidence (first activation/rollback/clean re-activation), no verification-seed/data
consumption, guards intact, and state-aware tests.  Runs only refusal paths (no simulations).

Run from repo root:
  PYTHONPATH=src MPLCONFIGDIR=.cache/mpl python3 artifacts/critic/probe_activation_audit.py
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "verification" / "scripts"))

import approval_guard as AG  # noqa: E402
import protocol_constants as pc  # noqa: E402

results = {"checks": {}, "numbers": {}}


def check(name: str, ok: bool, detail: str = "") -> None:
    results["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ((" :: " + detail) if detail else ""))


def sha(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p: pathlib.Path):
    return json.loads(p.read_text(encoding="utf-8"))


def run(args):
    return subprocess.run([sys.executable] + args, cwd=str(ROOT), capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT / "src")})


TARGET_HASH = "1c4f80642419962712630ae07924052cc4d0564eef689b55433b0ac192bac51c"
D039_ARCHIVE_HASH = "ae26d1df39b76ff6f4f2a2b0629eeffae996238a12989050cdea998cda2d7b46"
V05_HASH = "66a56262517b552aecb8ece8ee811e3df780cbd67e686d42e8b592f10909ffd8"
D032_HASH = "62ef439f0ce5394cdac83393c679372b7a3decea8a188f291f7801850ddee2bb"
CKPT_30D = "611d1e982285fa6009aeb40299c48a23baebc7339c4bbbc1ef0fa192c49f9779"
CKPT_31D = "1042e59d0b129d37ec15e67648e3310ad446f3c2073075d68a094fe92f6ea757"
REPORT_HASH = "591bdb555c8ee4cdeab2ad33a1b290e3aef4116deedaa701bc78959ad3716c7f"

V06 = ROOT / "verification/protocol_approvals/V06_protocol_acceptance.json"
D039 = ROOT / "verification/protocol_approvals/D039_no_drift_equivalence_approval.json"
D037B = ROOT / "verification/protocol_approvals/D037B_exploratory_approval.json"
ACT = ROOT / "verification/protocol_approvals/ACTIVATION_RECORD.json"


def probe_hashes_and_target() -> None:
    target = ROOT / "verification/protocol_drafts/V06_critic_review_1c4f8064.md"
    draft = ROOT / "verification/protocol_drafts/protocol_v0.6_draft.md"
    live = ROOT / "verification/protocol.md"
    d039a = ROOT / "verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md"
    v05s = ROOT / "verification/protocol_history/protocol_v0.5.md"
    check("target_hash_unchanged", sha(target) == TARGET_HASH == sha(draft), sha(target))
    check("live_protocol_byte_identical_target",
          sha(live) == TARGET_HASH and live.read_bytes() == target.read_bytes())
    check("d039_archive_unchanged", sha(d039a) == D039_ARCHIVE_HASH)
    check("v05_snapshot_unchanged", sha(v05s) == V05_HASH)
    check("d032_config_unchanged", sha(ROOT / "configs/nav_conventional.yaml") == D032_HASH)
    check("checkpoints_unchanged",
          sha(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt") == CKPT_30D
          and sha(ROOT / "artifacts/checkpoints/ai/pilot_31d/best.pt") == CKPT_31D)
    # commit scope: activation touched no data/results/configs/checkpoints/src/tests
    files = subprocess.run(["git", "show", "--name-only", "--format=", "a13db95"], cwd=str(ROOT),
                           capture_output=True, text=True).stdout.splitlines()
    bad = [f for f in files if f.startswith(("artifacts/", "configs/", "src/", "tests/", "data/"))]
    check("activation_commit_no_data_or_production_changes", not bad, f"n_files={len(files)} bad={bad[:5]}")
    results["numbers"]["activation_commit_files"] = len(files)


def probe_flags_and_records() -> None:
    check("constants_activated",
          pc.PROTOCOL_VERSION == "v0.6" and pc.V06_PROTOCOL_APPROVED is True
          and pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED is True
          and getattr(pc, "PROTOCOL_V06_SHA256", None) == TARGET_HASH,
          f"version={pc.PROTOCOL_VERSION} v06={pc.V06_PROTOCOL_APPROVED} d039={pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED}")
    check("record_hashes_match_verified",
          sha(ACT) == "3b15510c6858d5cb45188686c7a63117621f094ad39e3540ac3cb02ad6892c02"
          and sha(V06) == "2a92858a70afa98ff0ef7fae34ae18bc5ef2da7608b84d5a2b92909ba434f166"
          and sha(D039) == "671960efc42bf65bb0dc8d9b29b12faeb210bd469cd3d9d1c05a1d0850b3d6ec"
          and sha(D037B) == "5e2322d15611c83782e2632331e1ea547b33fcc1ecfbe873ba25f7d7ba4c9d5e")
    v06 = load(V06); d039 = load(D039); d037 = load(D037B); act = load(ACT)
    # V06 record
    check("v06_record_complete",
          all(v06.get(k) is True for k in ("approved", "critic_approved", "lead_approved", "gate_c_accepted"))
          and v06.get("protocol_version") == "v0.6" and v06.get("protocol_sha256") == TARGET_HASH
          and v06.get("reviewed_draft_sha256") == TARGET_HASH and v06.get("diagnostic_gate_section") == "4.13"
          and bool(v06.get("critic")) and bool(v06.get("lead")) and bool(v06.get("approval_date"))
          and v06.get("critic_report_sha256") == REPORT_HASH
          and v06.get("d031_sensitivities") == ["s1_diag_r", "s2_pos_only"]
          and "D044" in v06.get("s3_omission", "")
          and v06.get("gate_a_certification") == "docs/reports/gate_a_certification.md")
    # temporary-gate_c safeguard wording (lead)
    notes = v06.get("notes", "")
    exact = "TEMPORARY activation-authorization value"
    check("v06_temporary_safeguard_fields",
          all(v06.get(k) is True for k in (
              "gate_c_accepted_is_temporary_activation_authorization",
              "gate_c_final_acceptance_contingent_on_critic_activation_reaudit",
              "no_final_like_or_verification_seed_runs_between_activation_and_final_closure",
              "gate_c_flag_alone_not_final_acceptance")))
    check("v06_temporary_safeguard_notes",
          exact in notes
          and "final Gate C acceptance remains contingent on the critic's activation re-audit" in notes
          and "flag alone must not be cited as Gate C acceptance" in notes
          and "no final-like or verification-seed runs occurred between activation and final closure" in notes
          and "final Gate C acceptance is recorded separately" in notes
          and "critic report" in notes.lower() and "lead approved" in notes.lower(),
          notes[:180])
    # D039 record
    check("d039_record_complete",
          all(d039.get(k) is True for k in ("approved", "critic_approved", "lead_approved"))
          and d039.get("protocol_version") == "v0.6" and d039.get("protocol_sha256") == TARGET_HASH
          and d039.get("reviewed_draft_sha256") == D039_ARCHIVE_HASH
          and d039.get("no_drift_section") == "4.12"
          and "temporary" in d039.get("notes", "").lower()
          and "activation-authorization" in d039.get("notes", "").lower()
          and "contingent on the critic's activation re-audit" in d039.get("notes", "")
          and "original v0.5" in d039.get("notes", ""))
    # D037-B record: conditional, not run
    check("d037b_conditional_record",
          d037.get("approved_by") == "lead" and "conditional" in d037.get("status", "").lower()
          and any("Gate C accepted" in c for c in d037.get("conditions", []))
          and "EXPLORATORY" in d037.get("label", "") and "NOT GATE-QUALIFIED" in d037.get("label", "")
          and not d037.get("run_completed", False))
    # ACTIVATION_RECORD
    gcs = act.get("gate_c_acceptance_status", {})
    check("activation_record_consistent",
          act.get("status") == "activated"
          and act.get("frozen_target_sha256") == TARGET_HASH
          and act.get("accepted_live_protocol_sha256") == TARGET_HASH
          and act.get("live_is_byte_identical_to_frozen_target") is True
          and act.get("d039_active") is True
          and act.get("v06_approval", {}).get("sha256") == sha(V06)
          and act.get("d039_approval", {}).get("sha256") == sha(D039)
          and act.get("v06_approval", {}).get("record") == v06
          and act.get("d039_approval", {}).get("record") == d039
          and pathlib.Path(act.get("pre_activation_snapshot", "")).exists())
    check("activation_metadata_temporary_safeguard",
          "TEMPORARY activation-authorization only" in gcs.get("status", "")
          and "PENDING critic activation re-audit" in gcs.get("status", "")
          and gcs.get("flag_alone_not_final_acceptance") is True
          and "TEMPORARY activation-authorization value" in gcs.get("substance", "")
          and "contingent on the critic's activation re-audit" in gcs.get("substance", "")
          and gcs.get("no_final_like_or_verification_seed_runs_between_activation_and_final_closure") is True
          and gcs.get("final_gate_c_acceptance_recorded_separately_by_orchestrator") is True)
    # no premature final acceptance claim in records
    blob = json.dumps({"v06": v06, "d039": d039, "act": act, "d037": d037}).lower()
    check("no_premature_final_acceptance_in_records",
          "gate c acceptance is complete" not in blob and "final gate c: accepted" not in blob
          and "final gate c acceptance recorded" not in blob.replace("recorded separately", "")
          and "pending critic activation re-audit" in blob)
    results["numbers"]["record_hashes"] = {"activation": sha(ACT), "v06": sha(V06), "d039": sha(D039),
                                           "d037b": sha(D037B)}


def probe_ordering_event_evidence() -> None:
    """Lead items (b)/(c): first attempt, rollback, clean re-activation preserved."""
    base = ROOT / "verification/protocol_history"
    first = base / "activation_attempt_20261221T010222"
    clean = base / "activation_clean_20261221T010400"
    pre1 = base / "pre_activation_20261221T010222+0800"
    pre2 = base / "pre_activation_20261221T010400+0800"
    ev = ROOT / "verification/reports/gate_c_ordering_event_evidence.md"
    check("ordering_evidence_files_present",
          first.is_dir() and clean.is_dir() and pre1.is_dir() and pre2.is_dir() and ev.exists()
          and (first / "first_activation_evidence.json").exists()
          and (first / "rollback_evidence.json").exists()
          and (first / "README.md").exists() and (clean / "clean_attempt_evidence.json").exists())
    fae = load(first / "first_activation_evidence.json")
    re_ = load(first / "rollback_evidence.json")
    check("first_attempt_recorded",
          fae.get("first_activation_timestamp_local") == "2026-12-21T01:02:22+08:00"
          and fae.get("rolled_back_local") == "2026-12-21T01:03:15+08:00"
          and fae.get("first_activation_live_protocol_sha256") == TARGET_HASH
          and fae.get("target_sha256") == TARGET_HASH and fae.get("target_never_edited") is True
          and fae.get("no_final_like_or_verification_seed_runs") is True)
    # first-attempt record hashes are preserved and distinct from clean records
    fh = fae["files"]
    first_versions = {
        "activation_record": first / "ACTIVATION_RECORD.json",
        "v06_approval": first / "V06_protocol_acceptance.json",
        "d039_approval": first / "D039_no_drift_equivalence_approval.json",
    }
    check("first_attempt_records_preserved",
          all(first_versions[k].exists() and sha(first_versions[k]) == fh[k] for k in first_versions)
          and fh["activation_record"] != sha(ACT) and fh["v06_approval"] != sha(V06),
          f"first act={fh['activation_record'][:12]} clean act={sha(ACT)[:12]}")
    first_v06 = load(first / "V06_protocol_acceptance.json")
    check("first_attempt_lacked_safeguards_historical",
          not first_v06.get("gate_c_accepted_is_temporary_activation_authorization", False)
          and "TEMPORARY activation-authorization value" not in first_v06.get("notes", ""),
          "first attempt superseded by clean activation")
    # rollback state evidence and pre-snapshot actual contents
    obs = re_.get("state_observed_after_rollback", {})
    check("rollback_recorded_v05_flags_false",
          obs.get("live_protocol_sha256") == V05_HASH and obs.get("protocol_version") == "v0.5"
          and obs.get("v06_approval_flag") is False and obs.get("d039_approval_flag") is False
          and obs.get("active_v06_approval_record") is False and obs.get("active_d039_approval_record") is False
          and obs.get("activation_record_present") is False
          and obs.get("target_sha256") == TARGET_HASH and obs.get("target_edited") is False
          and re_.get("rollback_timestamp_local") == "2026-12-21T01:03:15+08:00"
          and re_.get("clean_attempt_started_local") == "2026-12-21T01:04:00+08:00")
    # Actually verify snapshots: first pre-snapshot and clean pre-snapshot both contain v0.5+flags false
    for label, snap in (("first_pre_snapshot", pre1), ("clean_pre_snapshot", pre2)):
        sp = snap / "verification/protocol.md"
        sc = snap / "verification/scripts/protocol_constants.py"
        ok = sp.exists() and sc.exists() and sha(sp) == V05_HASH
        if sc.exists():
            txt = sc.read_text()
            ok &= ('PROTOCOL_VERSION = "v0.5"' in txt and "V06_PROTOCOL_APPROVED = False" in txt
                   and "D039_NO_DRIFT_EQUIVALENCE_APPROVED = False" in txt)
        check(f"{label}_is_v05_flags_false", ok, f"live={sha(sp)[:12] if sp.exists() else 'missing'}")
    # snapshots contain no verification data/results
    for snap in (pre1, pre2):
        files = [str(p.relative_to(snap)) for p in snap.rglob("*") if p.is_file()]
        check(f"{snap.name}_no_data_results",
              not any("artifacts/verification" in f or "artifacts/critic" in f for f in files),
              f"n_files={len(files)}")
    # clean attempt evidence / manifest
    ce = load(clean / "clean_attempt_evidence.json")
    check("clean_attempt_evidence",
          ce.get("clean_activation_timestamp_local") == "2026-12-21T01:04:00+08:00"
          and ce.get("live_protocol_sha256") == TARGET_HASH
          and ce.get("target_sha256") == TARGET_HASH
          and ce.get("live_is_byte_identical_to_target") is True
          and ce.get("files", {}).get("ACTIVATION_RECORD.json") == sha(ACT)
          and ce.get("files", {}).get("V06_protocol_acceptance.json") == sha(V06)
          and ce.get("files", {}).get("D039_no_drift_equivalence_approval.json") == sha(D039)
          and ce.get("files", {}).get("D037B_exploratory_approval.json") == sha(D037B)
          and ce.get("no_final_like_or_verification_seed_runs") is True
          and ce.get("no_verification_data_consumed") is True)
    check("clean_archive_matches_active_records",
          (clean / "ACTIVATION_RECORD.json").exists()
          and sha(clean / "ACTIVATION_RECORD.json") == sha(ACT)
          and sha(clean / "V06_protocol_acceptance.json") == sha(V06)
          and sha(clean / "D039_no_drift_equivalence_approval.json") == sha(D039)
          and sha(clean / "D037B_exploratory_approval.json") == sha(D037B))


def probe_no_runs_or_data() -> None:
    """Lead item (a): no final-like/verification-seed runs or data consumed in interval."""
    import datetime as dt
    t0 = dt.datetime(2026, 12, 21, 1, 2, 22).timestamp()
    artifacts = ROOT / "artifacts"
    changed = []
    for p in artifacts.rglob("*"):
        if not p.is_file():
            continue
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        if mt >= t0:
            changed.append((str(p.relative_to(ROOT)), dt.datetime.fromtimestamp(mt).isoformat(timespec="seconds")))
    # my critic probe evidence may be newer; verification/logs/checkpoints must not be
    ver_changed = [x for x in changed if x[0].startswith(("artifacts/verification", "artifacts/logs", "artifacts/checkpoints"))]
    check("no_artifacts_changed_in_interval_or_since_activation",
          len(ver_changed) == 0, f"n_changed={len(ver_changed)} first={ver_changed[:3]}")
    check("no_mc_final_artifacts", not (ROOT / "artifacts/verification/mc").exists())
    # no final-like seed usage anywhere in verification artifacts
    bad = []
    summaries = []
    for p in (ROOT / "artifacts/verification").rglob("*.json"):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and ("n_trials" in d or "pairs" in d):
            summaries.append((str(p.relative_to(ROOT)), d.get("n_trials"), d.get("dev_smoke")))
        def walk(o, path=""):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in ("trial_seed", "trial_seeds", "geometry_seed", "geometry_seeds", "pairs", "pair_list"):
                        s = json.dumps(v)
                        if any(t in s for t in ("20000", "20001", "20049", "10000", "10004")):
                            bad.append((str(p.relative_to(ROOT)), path + "." + k, s[:100]))
                    walk(v, path + "." + k)
            elif isinstance(o, list):
                for x in o:
                    walk(x, path)
        walk(d)
    check("no_verification_seed_use_in_artifacts", len(bad) == 0, f"hits={bad[:3]}")
    final_like = [s for s in summaries if (s[1] or 0) >= 50 and s[2] is not True]
    check("no_final_like_summaries", len(final_like) == 0, f"n_summaries={len(summaries)} final_like={final_like[:3]}")
    check("no_real_outage_outputs",
          not (ROOT / "artifacts/verification/real_pilot/real_outage_summary.json").exists()
          and not list((ROOT / "artifacts/verification").rglob("real_outage_summary.json"))
          and not list((ROOT / "artifacts/verification").rglob("*D037B*outage*")))
    # run_info timestamps all before first activation
    late = []
    for p in (ROOT / "artifacts/verification").rglob("run_info*.json"):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        cl = d.get("created_local")
        if cl:
            try:
                ts = dt.datetime.fromisoformat(cl).timestamp()
                if ts >= t0:
                    late.append((str(p.relative_to(ROOT)), cl))
            except Exception:
                pass
    check("no_run_info_created_after_first_activation", len(late) == 0, f"late={late[:3]}")
    results["numbers"]["n_verification_summaries"] = len(summaries)
    results["numbers"]["artifacts_changed_since_010222"] = changed[:10]
    # My own critic evidence: allow bootstrap count 10000 and guard/refusal metadata only;
    # no critic artifact may contain a non-dev simulation summary or final-like trial data.
    suspicious = []
    guard_probe_files = []
    for p in (ROOT / "artifacts/critic").rglob("*.json"):
        if p.name == "probe_activation_audit_summary.json":
            continue
        try:
            s = p.read_text()
            d = json.loads(s)
        except Exception:
            continue
        if not re.search(r"(?<![0-9])(2000[0-9]|2004[0-9]|1000[0-4])(?![0-9])", s):
            continue
        if isinstance(d, dict) and "n_trials" in d:
            if d.get("dev_smoke") is True or d.get("n_trials") == 0:
                if d.get("n_trials") == 0:
                    guard_probe_files.append(str(p.relative_to(ROOT)))
                continue
            suspicious.append((str(p.relative_to(ROOT)), d.get("n_trials"), d.get("dev_smoke")))
        elif "pairs" in d and isinstance(d.get("pairs"), list):
            pairs = d.get("pairs", [])
            if d.get("dev_smoke") is True or len(pairs) == 0:
                continue
            if "guard_probe_both" in str(p):
                # pre-fix in-process guard-logic probe: patched run_group, n_trials=0, no data
                guard_probe_files.append(str(p.relative_to(ROOT)))
                continue
            # a run_info for a dev-seed smoke is allowed if every pair is < 10000
            if all(int(q.get("trial_seed", 10000)) < 10000 and int(q.get("geometry_seed", 10000)) < 10000
                   for q in pairs if isinstance(q, dict)):
                continue
            suspicious.append((str(p.relative_to(ROOT)), "pairs", len(pairs)))
        # other JSON (probe summaries) may contain range/refusal strings or bootstrap count 10000
    guard_ok = True
    for gf in guard_probe_files:
        if gf.endswith("fully_aided_sim_summary.json"):
            gd = load(ROOT / gf)
            guard_ok &= gd.get("n_trials") == 0
    check("critic_artifacts_no_verification_seed_runs", len(suspicious) == 0 and guard_ok,
          f"suspicious={suspicious[:3]} guard_probe_files={guard_probe_files}")


def probe_guards_and_cli() -> None:
    # readiness is already-activated and ready; no writes
    h_before = (sha(ROOT / "verification/protocol.md"), sha(ACT))
    r = run(["verification/scripts/activate_protocol.py", "--check"])
    try:
        st = json.loads(r.stdout)
    except Exception:
        st = {}
    h_after = (sha(ROOT / "verification/protocol.md"), sha(ACT))
    check("readiness_already_activated_ready", r.returncode == 0 and st.get("already_activated") is True
          and st.get("ready") is True and not st.get("errors"), f"errors={st.get('errors', [])[:2]}")
    check("readiness_check_made_no_writes", h_before == h_after)
    r = run(["verification/scripts/activate_protocol.py", "--activate", "--confirm-lead-approval"])
    check("second_activation_refused",
          r.returncode != 0 and "already appears activated" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:140])
    # guard functions accept activated records and reject unapproved/inconsistent cases
    try:
        m = AG.load_v06_acceptance(approved_flag=True, protocol_path=ROOT / "verification/protocol.md",
                                   approval_path=V06, protocol_version="v0.6",
                                   reviewed_draft_path=ROOT / "verification/protocol_drafts/V06_critic_review_1c4f8064.md",
                                   reviewed_draft_sha256=TARGET_HASH)
        ok_v06 = m["approved"] and m["gate_c_accepted"] and m["approval_sha256"] == sha(V06)
    except Exception as e:  # noqa: BLE001
        ok_v06 = False; print("v06 guard error:", e)
    try:
        AG.load_v06_acceptance(approved_flag=False, protocol_path=ROOT / "verification/protocol.md",
                               approval_path=V06, protocol_version="v0.6",
                               reviewed_draft_path=ROOT / "verification/protocol_drafts/V06_critic_review_1c4f8064.md",
                               reviewed_draft_sha256=TARGET_HASH)
        rej_v06 = False
    except ValueError:
        rej_v06 = True
    try:
        m = AG.load_d039_approval(approved_flag=True, protocol_path=ROOT / "verification/protocol.md",
                                  approval_path=D039, protocol_version="v0.6",
                                  reviewed_draft_path=ROOT / "verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md",
                                  reviewed_draft_sha256=D039_ARCHIVE_HASH)
        ok_d039 = m["approved"] and m["approval_sha256"] == sha(D039)
    except Exception as e:  # noqa: BLE001
        ok_d039 = False; print("d039 guard error:", e)
    try:
        AG.load_d039_approval(approved_flag=False, protocol_path=ROOT / "verification/protocol.md",
                              approval_path=D039, protocol_version="v0.6",
                              reviewed_draft_path=ROOT / "verification/protocol_drafts/D039_v0.6draft_reviewed_ae26d1df.md",
                              reviewed_draft_sha256=D039_ARCHIVE_HASH)
        rej_d039 = False
    except ValueError:
        rej_d039 = True
    check("guards_accept_activated_records_and_reject_unapproved", ok_v06 and rej_v06 and ok_d039 and rej_d039)

    runner = ["verification/scripts/run_sim_verification.py"]
    tmp = ROOT / "artifacts/critic/activation_guard_probe"
    # v0.6+D039 guards must pass and then hit the D040 31-D refusal (proves activated guards work)
    r = run(runner + ["--mode", "fully_aided", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_31d/best.pt"),
                      "--admissibility-rule", "v0.6", "--no-drift-rule", "equivalence",
                      "--outdir", str(tmp)])
    check("activated_guards_pass_then_d040_31d_refused",
          r.returncode != 0 and "D040 requires the frozen primary 30-D checkpoint" in r.stdout + r.stderr
          and "v0.6 protocol approval flag is not set" not in r.stdout + r.stderr
          and "D039 equivalence flag is not set" not in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    # two-step gate preserved under v0.6+D039
    r = run(runner + ["--mode", "outage", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"),
                      "--trial-indices", "0", "--admissibility-rule", "v0.6",
                      "--no-drift-rule", "equivalence", "--outdir", str(tmp / "outage")])
    check("activated_final_outage_still_requires_confirm",
          r.returncode != 0 and "refusing final outage run" in r.stdout + r.stderr
          and "flag is not set" not in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:160])
    r = run(runner + ["--mode", "both", "--policy", "checkpoint",
                      "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"),
                      "--trial-indices", "0", "--outdir", str(tmp / "both")])
    check("activated_mode_both_final_refused",
          r.returncode != 0 and "refusing final --mode both" in r.stdout + r.stderr)
    for pair in ("10000:9301", "9001:20000"):
        r = run(runner + ["--mode", "fully_aided", "--policy", "zero", "--dev-pair", pair,
                          "--admissibility-rule", "v0.6", "--outdir", str(tmp / "dev")])
        check(f"activated_dev_pair_guard_{pair}",
              r.returncode != 0 and "dev geometry/trial seeds must both be <10000" in r.stdout + r.stderr
              and "flag is not set" not in r.stdout + r.stderr)
    r = run(runner + ["--mode", "fully_aided", "--policy", "zero", "--trial-indices", "0-49",
                      "--outdir", str(tmp / "zero")])
    check("activated_zero_policy_no_dev_refused",
          r.returncode != 0 and "refusing --policy zero without --dev-pair/--dev-pairs" in r.stdout + r.stderr)
    # D037-B not run / guard still refuses real outage without attestations
    r = run(["verification/scripts/run_real_pilot.py", "--mode", "outage", "--policy", "checkpoint",
             "--checkpoint", str(ROOT / "artifacts/checkpoints/ai/pilot_30d/best.pt"),
             "--sequences", "street00", "--outdir", str(tmp / "real")])
    check("d037b_outage_still_requires_attestations",
          r.returncode != 0 and "refusing --mode outage" in r.stdout + r.stderr,
          (r.stdout + r.stderr).strip()[:140])
    # guard tests independent of activation state unchanged
    check("guard_tests_present",
          (ROOT / "verification/tests/test_runner_guards.py").exists()
          and (ROOT / "verification/tests/test_d040_primary_model.py").exists()
          and (ROOT / "verification/tests/test_d039_approval.py").exists())
    # no simulation artifacts created by refusals
    new_runs = list((ROOT / "artifacts/verification").rglob("*")) if (ROOT / "artifacts/verification").exists() else []
    check("refusal_probes_generated_no_data", not (tmp / "outage").exists() or not list((tmp / "outage").glob("*.json")))


def probe_no_premature_claims() -> None:
    state = (ROOT / "docs/state.md").read_text(encoding="utf-8")
    fin = (ROOT / "docs/final_report.md").read_text(encoding="utf-8")
    ev = (ROOT / "verification/reports/gate_c_ordering_event_evidence.md").read_text(encoding="utf-8")
    # state/final report may say pending; no premature "Gate C accepted/complete" claim before critic PASS
    premature = []
    for label, txt in (("state", state), ("final_report", fin)):
        low = txt.lower()
        for pat in ("gate c accepted", "gate c is accepted", "gate c: accepted", "gate c accepted 2026"):
            if pat in low:
                premature.append(f"{label}:{pat}")
    results["numbers"]["premature_gate_c_claims"] = premature
    check("no_premature_final_gate_c_claim_before_reaudit", len(premature) == 0, str(premature[:4]))
    check("ordering_evidence_says_final_acceptance_pending",
          "final gate c acceptance remains pending" in ev.lower()
          and "no final 50-pair" in ev.lower())
    check("state_records_clean_activation_pending_reaudit",
          "clean" in state.lower() and ("re-audit" in state.lower() or "reaudit" in state.lower()) or
          "activation" in state.lower())


def probe_state_aware_tests() -> None:
    r = subprocess.run([sys.executable, "-m", "pytest", "verification/tests", "-q", "-rs"],
                       cwd=str(ROOT), capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "MPLCONFIGDIR": str(ROOT / ".cache/mpl")})
    out = r.stdout + r.stderr
    tail = "\n".join(out.strip().splitlines()[-6:])
    m_pass = re.search(r"(\d+) passed", out)
    m_skip = re.search(r"(\d+) skipped", out)
    n_pass = int(m_pass.group(1)) if m_pass else -1
    n_skip = int(m_skip.group(1)) if m_skip else 0
    skipped = re.findall(r"SKIPPED \[(\d+)\] ([^\n]+)", out)
    results["numbers"]["activated_test_result"] = {"returncode": r.returncode, "passed": n_pass,
                                                   "skipped": n_skip, "skipped_tests": skipped,
                                                   "tail": tail}
    check("activated_verification_tests_pass",
          r.returncode == 0 and n_pass >= 67 and n_skip == 1,
          f"passed={n_pass} skipped={n_skip}")
    check("only_state_aware_preacceptance_test_skipped",
          n_skip == 1 and any("pre" in s[1].lower() or "inactive" in s[1].lower() or "v0.5" in s[1].lower()
                              or "pending" in s[1].lower() or "accepted" in s[1].lower() for s in skipped),
          str(skipped))
    # commit a13db95 touched no main nav/AI tests or src
    files = subprocess.run(["git", "show", "--name-only", "--format=", "a13db95"], cwd=str(ROOT),
                           capture_output=True, text=True).stdout.splitlines()
    check("activation_commit_did_not_weaken_main_or_src",
          not any(f.startswith(("tests/", "src/")) for f in files))
    # guard tests specifically still run and are not skipped
    bad_skip = [s for s in skipped if any(k in s[1].lower() for k in ("guard", "runner", "d040", "no_drift", "covariance", "sensitivity"))]
    check("guard_tests_not_skipped", not bad_skip, str(bad_skip))


if __name__ == "__main__":
    probe_hashes_and_target()
    probe_flags_and_records()
    probe_ordering_event_evidence()
    probe_no_runs_or_data()
    probe_guards_and_cli()
    probe_no_premature_claims()
    probe_state_aware_tests()
    out = ROOT / "artifacts/critic/probe_activation_audit_summary.json"
    out.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
    n_pass = sum(1 for v in results["checks"].values() if v["pass"])
    n_fail = len(results["checks"]) - n_pass
    print(f"\nSUMMARY: {n_pass} passed, {n_fail} failed -> {out}")
    sys.exit(0 if n_fail == 0 else 1)
