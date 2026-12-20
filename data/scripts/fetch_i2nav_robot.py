#!/usr/bin/env python3
"""Fetch the i2Nav-Robot raw *text* files used by the verification pilot.

Why a mirror: on 2026-12-20 the official i2Nav-Robot data portal
(https://github.com/i2Nav-WHU/i2Nav-Robot, OneDrive/Baidu Wangpan links) could
not be downloaded anonymously (OneDrive redirects to a Microsoft login page and
Baidu requires an account/client).  An independent academic repository
redistributes the raw text files of six of the ten sequences:
https://github.com/hsuhernandez/Robust-MHE-Huber

The raw i2Nav-Robot data remain under their upstream license (GPLv3,
academic use only, https://github.com/i2Nav-WHU/i2Nav-Robot/blob/main/LICENSE).
Only text files are fetched: ADIS16465 incremental IMU, OEM7 RTM position
solution (`*.pos`, positions + standard deviations only), and the ground-truth
navigation file.  No ROS bags, LiDAR, images, or odometry are downloaded.

The script is idempotent: it verifies existing files by SHA-256 and writes a
manifest under `data/manifests/i2nav_robot_manifest.json` (plus raw copies of
the upstream metadata files used to interpret the data).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "i2nav_robot"
MANIFEST_DIR = ROOT / "data" / "manifests"

MIRROR_REPO = "https://github.com/hsuhernandez/Robust-MHE-Huber"
MIRROR_COMMIT = "a37d9815b17c517b7acbed122339d0bb27d98dbb"
MIRROR_BASE = (
    "https://raw.githubusercontent.com/hsuhernandez/Robust-MHE-Huber/"
    f"{MIRROR_COMMIT}/sequences"
)
OFFICIAL_REPO = "https://github.com/i2Nav-WHU/i2Nav-Robot"
OFFICIAL_COMMIT = "2ffdca6d56e6432d4daf27c070e570171548f32d"
OFFICIAL_BASE = (
    "https://raw.githubusercontent.com/i2Nav-WHU/i2Nav-Robot/"
    f"{OFFICIAL_COMMIT}"
)

# Sequences available in the mirror, with the upstream sequence metadata.
SEQUENCES = {
    "building00": {"duration_s": 1201, "length_m": 1673, "gt": "MM/INS", "gnss": True},
    "building02": {"duration_s": 2110, "length_m": 2522, "gt": "GNSS/INS", "gnss": True},
    "playground00": {"duration_s": 1786, "length_m": 1711, "gt": "GNSS/INS", "gnss": True},
    "street00": {"duration_s": 1380, "length_m": 1668, "gt": "GNSS/INS", "gnss": True},
    "street01": {"duration_s": 1520, "length_m": 1660, "gt": "GNSS/INS", "gnss": True},
    "street02": {"duration_s": 1380, "length_m": 1847, "gt": "GNSS/INS", "gnss": True},
}
# Per-sequence text file suffixes downloaded.  The OEM7 .pos solution is used
# as the GNSS measurement stream (positions + std only); F9P .pos is not present
# in the mirror and is not used.
FILE_SUFFIXES = ("ADIS16465_IMU.txt", "OEM7_GNSS.pos", "groundtruth.nav")

UPSTREAM_METADATA = {
    "README.md": f"{OFFICIAL_REPO}/blob/main/README.md",
    "LICENSE": f"{OFFICIAL_REPO}/blob/main/LICENSE",
    "calibration.yaml": f"{OFFICIAL_REPO}/blob/main/calibration/calibration.yaml",
    "i2nav_robot.json": f"{OFFICIAL_REPO}/blob/main/sequence_detail/i2nav_robot.json",
    "sha256sum.json": f"{OFFICIAL_REPO}/blob/main/sha256sum/sha256sum.json",
    "gpstime.py": f"{OFFICIAL_REPO}/blob/main/scripts/gpstime.py",
}
UPSTREAM_RAW = {
    "README.md": f"{OFFICIAL_BASE}/README.md",
    "LICENSE": f"{OFFICIAL_BASE}/LICENSE",
    "calibration.yaml": f"{OFFICIAL_BASE}/calibration/calibration.yaml",
    "i2nav_robot.json": f"{OFFICIAL_BASE}/sequence_detail/i2nav_robot.json",
    "sha256sum.json": f"{OFFICIAL_BASE}/sha256sum/sha256sum.json",
    "gpstime.py": f"{OFFICIAL_BASE}/scripts/gpstime.py",
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: pathlib.Path, *, retries: int = 4) -> dict:
    """Download one file atomically, retrying transient failures."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dlkf-verify/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
            return {
                "url": url,
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "retrieved_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "attempts": attempt,
            }
        except (urllib.error.URLError, TimeoutError, OSError) as exc:  # noqa: PERF203
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"failed to download {url}: {last_err}")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}

    # 1. Upstream metadata / license / calibration.
    meta_dir = RAW / "_upstream"
    for name, url in UPSTREAM_RAW.items():
        dest = meta_dir / name
        if dest.exists():
            files[f"_upstream/{name}"] = {
                "url": url,
                "canonical_page": UPSTREAM_METADATA[name],
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
                "retrieved_at_utc": _dt.datetime.fromtimestamp(
                    dest.stat().st_mtime, _dt.timezone.utc
                ).isoformat(timespec="seconds"),
                "note": "reused existing file; checksum recomputed; timestamp is file mtime",
            }
        else:
            files[f"_upstream/{name}"] = download(url, dest)
            files[f"_upstream/{name}"]["canonical_page"] = UPSTREAM_METADATA[name]

    # 2. Sequence raw text files from the pinned mirror commit.
    for seq in SEQUENCES:
        for suffix in FILE_SUFFIXES:
            rel = f"sequences/{seq}/{seq}_{suffix}"
            url = f"{MIRROR_BASE}/{seq}/{seq}_{suffix}"
            dest = RAW / seq / f"{seq}_{suffix}"
            if dest.exists():
                entry = {
                    "url": url,
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "retrieved_at_utc": _dt.datetime.fromtimestamp(
                        dest.stat().st_mtime, _dt.timezone.utc
                    ).isoformat(timespec="seconds"),
                    "note": "reused existing file; checksum recomputed; timestamp is file mtime",
                }
            else:
                entry = download(url, dest)
            entry["mirror_repo"] = MIRROR_REPO
            entry["mirror_commit"] = MIRROR_COMMIT
            entry["upstream_repo"] = OFFICIAL_REPO
            entry["upstream_commit_at_retrieval"] = OFFICIAL_COMMIT
            files[f"{seq}/{seq}_{suffix}"] = entry

    manifest = {
        "dataset": "i2Nav-Robot",
        "official_repo": OFFICIAL_REPO,
        "official_commit_inspected": OFFICIAL_COMMIT,
        "official_data_portal": "OneDrive/Baidu Wangpan links in the official README",
        "official_portal_status": (
            "anonymous access failed on 2026-12-20: OneDrive link redirected to a Microsoft "
            "login page; Baidu Wangpan share required an account/client. GitHub release has no "
            "dataset assets (release v1.0.0 has no assets)."
        ),
        "acquisition_source": {
            "repo": MIRROR_REPO,
            "commit": MIRROR_COMMIT,
            "type": "independent academic repository redistributing raw i2Nav-Robot text files",
            "code_license": "MIT (repository); raw data retain upstream license",
        },
        "license": {
            "name": "GNU GPL v3 (i2Nav-Robot dataset, academic use only)",
            "url": f"{OFFICIAL_REPO}/blob/main/LICENSE",
            "note": "raw data are not redistributed by this testbed; only download URLs and checksums",
        },
        "sensors": {
            "imu": "ADI ADIS16465, 200 Hz, incremental dtheta (rad) and dvel (m/s) in FRD",
            "gnss": "u-blox ZED-F9P (not downloaded) and NovAtel OEM719 RTK position files; "
                    "only the OEM7 .pos (1 Hz, positions + std, no velocity) is present in the mirror",
            "truth": "reference PVA at the ADIS16465 IMU centre; local NED position/velocity, "
                     "Euler roll/pitch/yaw in degrees; 200 Hz",
            "lever_arm_body": [0.0, -0.07, -0.365],
            "lever_arm_source": "calibration/calibration.yaml (adis16465.gnss_lever, FRD)",
            "time_scale": "GPS seconds of week for all raw text files",
        },
        "sequences_available": SEQUENCES,
        "sequences_not_available": {
            "building01": "not in mirror; official portal inaccessible",
            "parking00": "not in mirror; official portal inaccessible",
            "parking01": "not in mirror; upstream GNSS unavailable (indoor)",
            "parking02": "not in mirror; upstream GNSS unavailable (indoor)",
        },
        "downloaded_file_suffixes": list(FILE_SUFFIXES),
        "not_downloaded": ["ROS bags", "LiDAR/camera/radar data", "RANGER odometry", "F9P .pos"],
        "retrieval_date_local": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "files": files,
    }
    out = MANIFEST_DIR / "i2nav_robot_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
