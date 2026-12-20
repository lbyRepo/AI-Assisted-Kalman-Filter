"""Dataset container and NPZ I/O for simulated navigation data.

Conventions
-----------
* All timestamps are seconds on one monotonic GPS-like axis, zero at the start
  of the sequence (no leap seconds).
* ``imu_raw`` / ``imu_ideal`` are (N_imu, 6) arrays ordered
  ``[f_x, f_y, f_z, omega_x, omega_y, omega_z]`` (FRD, m/s^2, rad/s).
  Sample k >= 1 is the interval-averaged value over (t_{k-1}, t_k] and is used
  to propagate the state from t_{k-1} to t_k.  Sample 0 is the instantaneous
  value at t_imu[0] and is only used for the initial CNN-window row.
* Truth PVA at 100 Hz (or truth_rate_hz) and at the IMU epochs is stored in
  geodetic + NED form.  ``p_ned`` arrays are relative to ``reference``.
* GNSS PV are at the antenna in reference-NED; ``gnss_valid`` is False during
  outages (the measurements in an outage are NaN and must never be used).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .config import ImuProfile
from .state import NavState, ReferenceFrame


@dataclass
class SimDataset:
    # time axes (seconds since sequence start)
    t_truth: np.ndarray
    t_imu: np.ndarray
    t_gnss: np.ndarray
    # truth at truth rate
    truth_lat: np.ndarray
    truth_lon: np.ndarray
    truth_h: np.ndarray
    truth_p_ned: np.ndarray
    truth_v_ned: np.ndarray
    truth_euler: np.ndarray
    truth_q: np.ndarray
    # truth at IMU epochs
    truth_lat_imu: np.ndarray
    truth_lon_imu: np.ndarray
    truth_h_imu: np.ndarray
    truth_p_ned_imu: np.ndarray
    truth_v_ned_imu: np.ndarray
    truth_euler_imu: np.ndarray
    truth_q_imu: np.ndarray
    # truth at GNSS epochs (convenience for scoring)
    truth_lat_gnss: np.ndarray
    truth_lon_gnss: np.ndarray
    truth_h_gnss: np.ndarray
    truth_p_ned_gnss: np.ndarray
    truth_v_ned_gnss: np.ndarray
    truth_euler_gnss: np.ndarray
    truth_omega_eb_gnss: np.ndarray
    # IMU data
    imu_ideal: np.ndarray
    imu_raw: np.ndarray
    bias_a_total: np.ndarray
    bias_g_total: np.ndarray
    bias_a_gm: np.ndarray
    bias_g_gm: np.ndarray
    bias_a_step: np.ndarray
    bias_g_step: np.ndarray
    bias_a_const: np.ndarray
    bias_g_const: np.ndarray
    # GNSS data (antenna, reference NED)
    gnss_pv: np.ndarray
    gnss_pv_true: np.ndarray
    gnss_valid: np.ndarray
    gnss_outlier: np.ndarray
    gnss_noise: np.ndarray
    # metadata
    reference: ReferenceFrame
    imu_profile: ImuProfile
    outage_intervals: List[List[float]]
    lever_arm_body: List[float]
    imu_rate_hz: float
    gnss_rate_hz: float
    truth_rate_hz: float
    seed: int
    geometry_seed: int
    scenario: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dt_imu(self) -> float:
        return float(self.t_imu[1] - self.t_imu[0])

    @property
    def dt_truth(self) -> float:
        return float(self.t_truth[1] - self.t_truth[0])

    def truth_state_imu(self, index: int) -> NavState:
        """Truth NavState at IMU epoch *index* (oracle-test use only)."""
        def tt(a):
            return torch.as_tensor(a, dtype=torch.float64)

        return NavState(
            lat=tt(self.truth_lat_imu[index]),
            lon=tt(self.truth_lon_imu[index]),
            h=tt(self.truth_h_imu[index]),
            v=tt(self.truth_v_ned_imu[index]),
            q=tt(self.truth_q_imu[index]),
            b_a=torch.zeros(3, dtype=torch.float64),
            b_g=torch.zeros(3, dtype=torch.float64),
        )

    def numeric_arrays(self) -> Dict[str, np.ndarray]:
        """Dictionary of all numeric arrays (for NPZ storage)."""
        out = {}
        for name, value in self.__dict__.items():
            if isinstance(value, np.ndarray):
                out[name] = value
        return out

    def to_npz(self, path: str | Path) -> str:
        """Save to a compressed NPZ and return the SHA-256 checksum."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.numeric_arrays()
        meta = {
            "reference": self.reference.to_dict(),
            "imu_profile": self.imu_profile.to_dict(),
            "outage_intervals": self.outage_intervals,
            "lever_arm_body": self.lever_arm_body,
            "imu_rate_hz": self.imu_rate_hz,
            "gnss_rate_hz": self.gnss_rate_hz,
            "truth_rate_hz": self.truth_rate_hz,
            "seed": self.seed,
            "geometry_seed": self.geometry_seed,
            "scenario": self.scenario,
            "metadata": self.metadata,
        }
        arrays["metadata_json"] = np.array(json.dumps(meta, sort_keys=True))
        np.savez_compressed(path, **arrays)
        return file_sha256(path)

    @classmethod
    def from_npz(cls, path: str | Path) -> "SimDataset":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"]))
            arrays = {k: z[k] for k in z.files if k != "metadata_json"}
        arrays["reference"] = ReferenceFrame.from_dict(meta["reference"])
        arrays["imu_profile"] = ImuProfile.from_dict(meta["imu_profile"])
        arrays["outage_intervals"] = meta["outage_intervals"]
        arrays["lever_arm_body"] = meta["lever_arm_body"]
        arrays["imu_rate_hz"] = meta["imu_rate_hz"]
        arrays["gnss_rate_hz"] = meta["gnss_rate_hz"]
        arrays["truth_rate_hz"] = meta["truth_rate_hz"]
        arrays["seed"] = meta["seed"]
        arrays["geometry_seed"] = meta["geometry_seed"]
        arrays["scenario"] = meta["scenario"]
        arrays["metadata"] = meta.get("metadata", {})
        return cls(**arrays)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_dataset(dataset: SimDataset, path: str | Path) -> str:
    """Save a SimDataset to NPZ and return its SHA-256 checksum."""
    return dataset.to_npz(path)


def load_dataset(path: str | Path) -> SimDataset:
    """Load a SimDataset written by :func:`save_dataset`."""
    return SimDataset.from_npz(path)


__all__ = ["SimDataset", "file_sha256", "save_dataset", "load_dataset"]
