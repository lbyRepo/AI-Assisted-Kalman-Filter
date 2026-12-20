"""Pre-registration checks: seeds, outage window, thresholds, plot contract."""
from __future__ import annotations

import hashlib
import pathlib

import approval_guard as AG
import protocol_constants as pc


def test_trial_seeds_are_50_unique_frozen_verification_seeds():
    assert len(pc.TRIAL_SEEDS) == 50
    assert len(set(pc.TRIAL_SEEDS)) == 50
    assert min(pc.TRIAL_SEEDS) == 20000
    assert max(pc.TRIAL_SEEDS) == 20049
    assert list(pc.TRIAL_SEEDS) == list(range(20000, 20050))
    assert len(pc.GEOMETRY_SEEDS) == 5
    assert list(pc.GEOMETRY_SEEDS) == list(range(10000, 10005))


def test_seed_mapping_covers_geometries_ten_times_each_and_is_unique():
    pairs = pc.trial_pairs()
    assert len(pairs) == 50
    assert len({p["trial_seed"] for p in pairs}) == 50
    counts = {g: 0 for g in pc.GEOMETRY_SEEDS}
    for p in pairs:
        counts[p["geometry_seed"]] += 1
    assert all(v == 10 for v in counts.values())
    # geometry blocks are ten consecutive trial seeds, fixed mapping
    assert pairs[0] == {"trial_index": 0, "trial_seed": 20000, "geometry_seed": 10000}
    assert pairs[9] == {"trial_index": 9, "trial_seed": 20009, "geometry_seed": 10000}
    assert pairs[10] == {"trial_index": 10, "trial_seed": 20010, "geometry_seed": 10001}
    assert pairs[49] == {"trial_index": 49, "trial_seed": 20049, "geometry_seed": 10004}


def test_verification_seeds_are_disjoint_from_training_and_validation_ranges():
    for s in pc.TRIAL_SEEDS:
        assert s >= 20000 and not (9000 <= s <= 9999) and s >= 10000
    for s in pc.GEOMETRY_SEEDS:
        assert s >= 10000 and not (9000 <= s <= 9999)
        assert s >= 10000
    # training seeds are < 10000 in the frozen policy; verification seeds are >= 10000
    assert min(pc.GEOMETRY_SEEDS) > 9999
    assert min(pc.TRIAL_SEEDS) > 9999


def test_outage_and_burnin_ordering():
    assert pc.TRAJECTORY_DURATION_S == 300.0
    assert pc.OUTAGE_WINDOW_S == (120.0, 180.0)
    assert pc.OUTAGE_START_S > pc.AIDED_SCORING_START_S
    assert pc.OUTAGE_END_S < pc.TRAJECTORY_DURATION_S
    assert pc.AIDED_SCORING_END_S == pc.TRAJECTORY_DURATION_S
    assert pc.REACQ_CENSOR_S == 60.0
    assert pc.REACQ_EPOCHS == 5
    assert pc.IMU_RATE_HZ == 50.0 and pc.GNSS_RATE_HZ == 1.0
    assert pc.CNN_WINDOW_SAMPLES == 50


def test_bootstrap_seeds_and_resamples_frozen():
    assert pc.BOOTSTRAP_RESAMPLES == 10000
    assert pc.BOOTSTRAP_SEED == 20261220
    assert pc.CLUSTER_BOOTSTRAP_SEED == 20261221


def test_conservative_thresholds_are_sane_and_pre_registered():
    t = pc.SIM_AIDED_THRESHOLDS
    assert 0 < t["aggregate_2d_rms_m"] <= t["aggregate_3d_rms_m"]
    assert t["per_run_2d_rms_m"] > t["aggregate_2d_rms_m"]
    assert t["max_2d_error_m"] > t["per_run_2d_rms_m"]
    assert t["aggregate_velocity_rms_m_s"] > 0
    assert t["aggregate_attitude_rms_rad"] > 0
    r = pc.REAL_AIDED_THRESHOLDS
    assert r["max_2d_error_m"] > r["per_sequence_2d_rms_m"]
    assert r["drift_slope_abs_m_s"] > 0
    assert pc.NIS_MEAN_RANGE[0] < 6 < pc.NIS_MEAN_RANGE[1]
    assert pc.NEES_MEAN_RANGE_15[0] < 15 < pc.NEES_MEAN_RANGE_15[1]
    assert pc.NEES_MEAN_RANGE_9[0] < 9 < pc.NEES_MEAN_RANGE_9[1]
    assert pc.TAIL_FRACTION_MAX == 0.005


def test_real_pilot_subset_has_six_sequences_and_five_qualified():
    assert len(pc.ALL_REAL_SEQUENCES) == 6
    assert set(pc.ALL_REAL_SEQUENCES) == {
        "building00", "building02", "playground00", "street00", "street01", "street02"
    }
    assert len(pc.QUALIFIED_REAL_SEQUENCES) == 5
    assert "building00" not in pc.QUALIFIED_REAL_SEQUENCES
    assert pc.STRESS_REAL_SEQUENCE == "building00"
    assert tuple(pc.LEVER_ARM_BODY_FRD) == (0.0, -0.07, -0.365)


def test_protocol_records_requirements_and_no_covariance_label():
    text = pathlib.Path(pc.PROTOCOL_PATH).read_text(encoding="utf-8")
    required = [
        "D026",
        "D029",
        "D030",
        "D031",
        "60 s",
        "reacquisition",
        "20 000",
        "10 000",
        "empirical 1σ",
        "sqrt(diag(P))",
        "No covariance P",
        "Sensor Fusion with Extended Kalman Filters",
        "lbyrepo/SensorFusionDemo",
        "MIT",
        "NEES",
        "NIS",
        "within-epoch p–v cross-covariance",
        "GM",
        "on/off",
        "uniform",
    ]
    for item in required:
        assert item in text, f"protocol missing required statement: {item}"
    # The learned filter must never be assigned a claimed covariance in the spec.
    assert "Never draw a red claimed bound for the learned filter" in text
    assert pc.PLOT_LEARNED_LABEL.split(":")[0] in text


def test_frozen_d032_baseline_hash_matches_config():
    import hashlib

    p = pc.ROOT / "configs" / "nav_conventional.yaml"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == pc.CONVENTIONAL_BASELINE_SHA256


def test_accepted_v04_protocol_snapshot_hash_preserved():
    import hashlib

    p = pc.ROOT / "verification" / "protocol_history" / "protocol_v0.4.md"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == pc.PROTOCOL_V04_SHA256


def test_protocol_v05_records_d032_d035_and_gate_status():
    """D032/D035 content persists in the live accepted protocol; gate-status wording is state-aware."""
    text = pc.PROTOCOL_PATH.read_text(encoding="utf-8")
    norm = " ".join(text.split())
    for item in [
        pc.PROTOCOL_VERSION,
        pc.CONVENTIONAL_BASELINE_SHA256,
        "D035",
        "start_mode: zero",
        "1.67 h",
        "60 s windows",
        "out-of-distribution",
        "pilot-scale",
        "Mid-trajectory",
        "align_oracle_truth",
        "62ef439f",
    ]:
        assert item in text or item in norm, f"accepted protocol missing: {item}"
    if pc.PROTOCOL_VERSION == "v0.5":
        assert "Gate A is not yet certified" in norm
        assert "Gate C has not yet been created" in norm
    else:
        assert pc.PROTOCOL_VERSION == "v0.6"
        assert "Gate A" in text and "Gate C" in text


def test_protocol_history_records_accepted_v04_and_live_v05_hash():
    text = (pc.ROOT / "verification" / "protocol_history" / "README.md").read_text(encoding="utf-8")
    assert pc.PROTOCOL_V04_SHA256 in text
    import hashlib

    live = hashlib.sha256(pc.PROTOCOL_PATH.read_bytes()).hexdigest()
    assert live in text


def test_accepted_v05_snapshot_hash_preserved_and_is_live():
    snap = pc.ROOT / "verification" / "protocol_history" / "protocol_v0.5.md"
    assert hashlib.sha256(snap.read_bytes()).hexdigest() == pc.PROTOCOL_V05_SHA256
    live = hashlib.sha256(pc.PROTOCOL_PATH.read_bytes()).hexdigest()
    if pc.PROTOCOL_VERSION == "v0.5":
        assert live == pc.PROTOCOL_V05_SHA256
        assert pc.V06_PROTOCOL_APPROVED is False
    else:
        assert pc.PROTOCOL_VERSION == "v0.6"
        assert pc.V06_PROTOCOL_APPROVED is True
        assert live == pc.V06_REVIEWED_DRAFT_SHA256


def test_v06_draft_for_critic_review_and_not_the_live_protocol():
    text = pc.PROTOCOL_DRAFT_PATH.read_text(encoding="utf-8")
    norm = " ".join(text.split())
    assert pc.PROTOCOL_DRAFT_VERSION == "v0.6"
    assert "DRAFT" in text and "FOR CRITIC REVIEW" in text
    for item in [
        "D038 fallback diagnostic-gate amendment",
        "D032 remains the final",
        "D038",
        "D039",
        "SEPARATE, INACTIVE" if False else "separate, INACTIVE",
        "D037",
        "no gate-qualified real-pilot outage",
        "tracking/no-divergence/no-drift",
        "both** filters",
        "mandatory conventional-only diagnostics",
        "no baseline covariance-consistency claim",
        "v0.5 is the current accepted protocol",
        "not in force",
        "D032",
    ]:
        assert item in text or item in norm, f"v0.6 draft missing: {item}"
    # History-preserving: before activation live is accepted v0.5; after activation live is the
    # byte-identical frozen v0.6 target with flags/approval records authoritative.
    live = pc.PROTOCOL_PATH.read_text(encoding="utf-8")
    if pc.PROTOCOL_VERSION == "v0.5":
        assert "v0.6 DRAFT" not in live
        assert "4.13 D038 fallback diagnostic-gate amendment" not in live
        assert pc.V06_PROTOCOL_APPROVED is False
    else:
        assert pc.PROTOCOL_VERSION == "v0.6"
        assert pc.V06_PROTOCOL_APPROVED is True
        assert "4.13 D038 fallback diagnostic-gate amendment" in live
        assert hashlib.sha256(pc.PROTOCOL_PATH.read_bytes()).hexdigest() == pc.V06_REVIEWED_DRAFT_SHA256


def test_evidence_records_exist_and_preserve_early_smoke_and_nees_numbers():
    smoke = (pc.ROOT / "verification" / "protocol_history" / "real_pilot_smoke_evidence_D036.md").read_text()
    nees = (pc.ROOT / "verification" / "protocol_history" / "nees_diagnostic_evidence_D038.md").read_text()
    assert "2.94" in smoke and "112.8" in smoke and "0.119" in smoke
    assert "not a Gate V result" in smoke
    assert "41.40" in nees and "62.21" in nees and "31.44" in nees and "15.67" in nees
    assert "no learned filter" in nees


def test_v06_draft_contains_d039_no_drift_equivalence_wording_only():
    draft = pc.PROTOCOL_DRAFT_PATH.read_text(encoding="utf-8")
    norm = " ".join(draft.split())
    for item in [
        "4.12 Proposed no-drift equivalence amendment",
        "D039",
        "NOT in force",
        "20261220",
        "20261221",
        "trial-level",
        "trajectory-clustered",
        "TOST",
        "α = 0.025",
        "original v0.5",
        "N and E",
        "10,000",
    ]:
        assert item in draft or item in norm, f"v0.6 draft missing D039 item: {item}"
    # State-aware: pre-activation live v0.5 lacks §4.12; activated live v0.6 target contains it.
    live = pc.PROTOCOL_PATH.read_text(encoding="utf-8")
    if pc.PROTOCOL_VERSION == "v0.5":
        assert "4.12 Proposed no-drift" not in live
        assert "95 % paired" in live
        assert "must contain 0" in live
    else:
        assert "4.12 Proposed no-drift" in live
        assert "95 % paired" in live


def test_d039_equivalence_state_consistent_with_live_protocol():
    live = pc.PROTOCOL_PATH.read_text(encoding="utf-8")
    if pc.D039_NO_DRIFT_EQUIVALENCE_APPROVED:
        assert pc.PROTOCOL_VERSION == "v0.6"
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
        # An approval record may exist as a pending pre-activation authorization; presence alone
        # does not activate D039 (flag false and live protocol state are authoritative).
        if pc.PROTOCOL_VERSION == "v0.5":
            assert "must contain 0" in live
            assert "D039" not in live
        else:
            # Target contains the separate/inactive §4.12 wording; D039 is not active.
            assert "4.12 Proposed no-drift" in live
            assert "must contain 0" in live
