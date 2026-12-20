"""Configuration dataclasses and YAML loaders for the navigation core/simulator.

All physical quantities are stored in SI units after loading.  IMU profile YAML
files may use datasheet-style units (deg/s/sqrt(Hz), deg/sqrt(hr), ug/sqrt(Hz),
...); the converters are in :func:`_parse_axis_profile` and are documented in
``docs/nav_imu_profiles.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

G0 = 9.80665  # standard gravity used for ug <-> m/s^2 conversions only
DEG = math.pi / 180.0
ARW_PER_HR_TO_RAD_S_SQRTHZ = DEG / 60.0  # (deg/sqrt(hr)) -> (rad/s/sqrt(Hz))
DEG_S_SQRTHZ_TO_RAD_S_SQRTHZ = DEG
UG_TO_M_S2 = 1e-6 * G0


def gm_driving_psd(bias_instability: float, gm_tau_s: float) -> float:
    """Driving white-noise PSD of a stationary first-order Gauss-Markov bias.

    For ``db/dt = -b/tau + w`` with stationary variance ``sigma^2`` the white
    driving noise has one-sided PSD ``q = 2*sigma^2/tau`` (units: (bias units)^2
    per second, i.e. the same units as the filter's bias random-walk PSD used in
    ``Q = q*dt``).  This is *not* the low-frequency PSD of the bias process
    itself (which is ``2*sigma^2*tau``); the filter bias state is a random walk,
    so its process-noise PSD is the driving-noise PSD.
    """
    return 2.0 * float(bias_instability) ** 2 / float(gm_tau_s)


def _check_unknown(d: Dict[str, Any], known: Sequence[str], label: str) -> None:
    unknown = sorted(set(d) - set(known))
    if unknown:
        raise ValueError(f"unknown key(s) in {label}: {unknown}")


def _as_vec3(value, label: str) -> List[float]:
    if isinstance(value, (int, float)):
        return [float(value)] * 3
    v = [float(x) for x in value]
    if len(v) != 3:
        raise ValueError(f"{label} must be a scalar or length-3 list, got {value!r}")
    return v


# ---------------------------------------------------------------------------
# IMU profile
# ---------------------------------------------------------------------------
@dataclass
class StepBiasSpec:
    """On/off step-bias process in body axes (independent axes in random mode).

    Random mode
    -----------
    Each axis independently alternates between off and on states.  Off and on
    durations are drawn uniformly from ``off_duration_s`` / ``on_duration_s``.
    An on event draws a constant amplitude from either ``uniform`` on
    [-amplitude_max, amplitude_max] or ``normal`` with standard deviation
    ``amplitude_max``.  The initial state is on with probability
    ``initial_on_probability``.

    Events mode
    -----------
    ``events`` is a list of ``{"t_on": s, "t_off": s, "amplitude": [x,y,z]}``
    entries (all axes switch together).  Used for unit tests and deterministic
    experiments.
    """

    mode: str = "none"  # none | random | events
    amplitude_max: float = 0.0
    amplitude_distribution: str = "uniform"  # uniform | normal
    on_duration_s: Tuple[float, float] = (20.0, 90.0)
    off_duration_s: Tuple[float, float] = (30.0, 150.0)
    initial_on_probability: float = 0.25
    events: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "StepBiasSpec":
        if d is None:
            return cls()
        d = dict(d)
        _check_unknown(
            d,
            [
                "mode",
                "amplitude_max",
                "amplitude_distribution",
                "on_duration_s",
                "off_duration_s",
                "initial_on_probability",
                "events",
            ],
            "step_bias",
        )
        on = tuple(float(x) for x in d.get("on_duration_s", (20.0, 90.0)))
        off = tuple(float(x) for x in d.get("off_duration_s", (30.0, 150.0)))
        if len(on) != 2 or len(off) != 2:
            raise ValueError("on_duration_s and off_duration_s must each be [min, max]")
        events = []
        for ev in d.get("events", []):
            ev = dict(ev)
            _check_unknown(ev, ["t_on", "t_off", "amplitude"], "step_bias event")
            amp = ev["amplitude"]
            if isinstance(amp, (int, float)):
                amp = [float(amp)] * 3
            events.append({"t_on": float(ev["t_on"]), "t_off": float(ev["t_off"]), "amplitude": [float(x) for x in amp]})
        return cls(
            mode=str(d.get("mode", "none")),
            amplitude_max=float(d.get("amplitude_max", 0.0)),
            amplitude_distribution=str(d.get("amplitude_distribution", "uniform")),
            on_duration_s=on,
            off_duration_s=off,
            initial_on_probability=float(d.get("initial_on_probability", 0.25)),
            events=events,
        )


@dataclass
class AxisNoiseSpec:
    """One 3-axis sensor error model in SI units.

    white_noise_density : (m/s^2)/sqrt(Hz) for accel, (rad/s)/sqrt(Hz) for gyro
    bias_instability    : 1-sigma stationary standard deviation of the
                          first-order Gauss-Markov bias (m/s^2 or rad/s)
    gm_tau_s            : Gauss-Markov correlation time [s]
    step_bias           : on/off step bias spec
    turn_on_bias        : fixed constant turn-on bias vector in body FRD
    random_turn_on_bias_max : optional D029 stress feature.  If > 0, the
                          simulator draws a per-trial constant body-axis bias,
                          independent per axis, uniformly on
                          [-max, +max] (SI units: m/s^2 accel, rad/s gyro), and
                          adds it to ``turn_on_bias``.  The draw uses dedicated
                          trial-seed RNG streams, independent of GM/white/step/
                          GNSS draws, and is recorded in dataset metadata and in
                          the ``bias_*_const`` component.  Default 0 = off.
    """

    white_noise_density: float
    bias_instability: float
    gm_tau_s: float
    step_bias: StepBiasSpec = field(default_factory=StepBiasSpec)
    turn_on_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    random_turn_on_bias_max: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "white_noise_density": self.white_noise_density,
            "bias_instability": self.bias_instability,
            "gm_tau_s": self.gm_tau_s,
            "step_bias": {
                "mode": self.step_bias.mode,
                "amplitude_max": self.step_bias.amplitude_max,
                "amplitude_distribution": self.step_bias.amplitude_distribution,
                "on_duration_s": list(self.step_bias.on_duration_s),
                "off_duration_s": list(self.step_bias.off_duration_s),
                "initial_on_probability": self.step_bias.initial_on_probability,
                "events": self.step_bias.events,
            },
            "turn_on_bias": list(self.turn_on_bias),
            "random_turn_on_bias_max": self.random_turn_on_bias_max,
        }


@dataclass
class ImuProfile:
    name: str
    accel: AxisNoiseSpec
    gyro: AxisNoiseSpec
    sources: List[str] = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ImuProfile":
        d = dict(d)
        _check_unknown(d, ["name", "accel", "gyro", "sources", "notes", "description"], "imu profile")
        return cls(
            name=str(d.get("name", "unnamed")),
            accel=_parse_axis_profile("accel", d["accel"]),
            gyro=_parse_axis_profile("gyro", d["gyro"]),
            sources=[str(x) for x in d.get("sources", [])],
            notes=str(d.get("notes", d.get("description", ""))),
        )

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> "ImuProfile":
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping at top level")
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "accel": self.accel.to_dict(),
            "gyro": self.gyro.to_dict(),
            "sources": list(self.sources),
            "notes": self.notes,
        }


def _parse_axis_profile(kind: str, d: Dict[str, Any]) -> AxisNoiseSpec:
    """Parse an accel/gyro profile with datasheet-style or SI unit keys."""
    d = dict(d)
    if kind == "accel":
        noise_keys = {
            "noise_density_ug_sqrtHz": 1e-6 * G0,
            "noise_density_m_s2_sqrtHz": 1.0,
            "noise_density": 1.0,
            "white_noise_density": 1.0,
            "velocity_random_walk_m_s_sqrthr": 1.0 / 60.0,
        }
        bi_keys = {
            "bias_instability_ug": 1e-6 * G0,
            "bias_instability_m_s2": 1.0,
            "bias_instability": 1.0,
        }
        turn_keys = {
            "turn_on_bias_m_s2": 1.0,
            "turn_on_bias_mg": 1e-3 * G0,
            "turn_on_bias": 1.0,
        }
        random_turn_keys = {
            "random_turn_on_bias_max": 1.0,
            "random_turn_on_bias_max_m_s2": 1.0,
        }
    elif kind == "gyro":
        noise_keys = {
            "rate_noise_density_deg_s_sqrtHz": DEG,
            "noise_density_rad_s_sqrtHz": 1.0,
            "noise_density": 1.0,
            "white_noise_density": 1.0,
            "angle_random_walk_deg_sqrthr": ARW_PER_HR_TO_RAD_S_SQRTHZ,
        }
        bi_keys = {
            "bias_instability_deg_per_hr": DEG / 3600.0,
            "bias_instability_rad_s": 1.0,
            "bias_instability": 1.0,
        }
        turn_keys = {
            "turn_on_bias_rad_s": 1.0,
            "turn_on_bias_deg_s": DEG,
            "turn_on_bias": 1.0,
        }
        random_turn_keys = {
            "random_turn_on_bias_max": 1.0,
            "random_turn_on_bias_max_rad_s": 1.0,
        }
    else:
        raise ValueError(kind)

    allowed = (
        list(noise_keys)
        + list(bi_keys)
        + list(turn_keys)
        + list(random_turn_keys)
        + ["gm_tau_s", "step_bias", "note", "source", "sources"]
    )
    _check_unknown(d, allowed, f"{kind} profile")

    def pick(keys, label):
        found = [k for k in keys if k in d]
        if len(found) != 1:
            raise ValueError(
                f"{kind}: exactly one of {list(keys)} required for {label}, got {found or 'none'}"
            )
        k = found[0]
        return float(d[k]) * keys[k], k

    noise, _noise_key = pick(noise_keys, "white-noise density")
    bi, _bi_key = pick(bi_keys, "bias instability")
    turn = [0.0, 0.0, 0.0]
    found_turn = [k for k in turn_keys if k in d]
    if len(found_turn) > 1:
        raise ValueError(f"{kind}: multiple turn-on bias keys {found_turn}")
    if found_turn:
        k = found_turn[0]
        turn = _as_vec3(d[k], f"{kind}.{k}")
        turn = [x * turn_keys[k] for x in turn]
    if "gm_tau_s" not in d:
        raise ValueError(f"{kind}: gm_tau_s is required")
    random_max = 0.0
    found_random = [k for k in random_turn_keys if k in d]
    if len(found_random) > 1:
        raise ValueError(f"{kind}: multiple random turn-on bias keys {found_random}")
    if found_random:
        k = found_random[0]
        random_max = float(d[k]) * random_turn_keys[k]
        if random_max < 0.0:
            raise ValueError(f"{kind}: random_turn_on_bias_max must be non-negative")
    return AxisNoiseSpec(
        white_noise_density=float(noise),
        bias_instability=float(bi),
        gm_tau_s=float(d["gm_tau_s"]),
        step_bias=StepBiasSpec.from_dict(d.get("step_bias")),
        turn_on_bias=tuple(turn),  # type: ignore[arg-type]
        random_turn_on_bias_max=float(random_max),
    )


# ---------------------------------------------------------------------------
# Filter configuration
# ---------------------------------------------------------------------------
@dataclass
class FilterConfig:
    """Navigation filter configuration (conventional 15-state or learned 9-state).

    Process-noise fields are continuous-time one-sided PSDs (frozen contract):

    * ``q_accel``      : accelerometer white-noise PSD [(m/s^2)^2/Hz = m^2/s^3]
    * ``q_accel_bias`` : accelerometer bias random-walk PSD [m^2/s^5]
    * ``q_gyro``       : gyroscope white-noise PSD [(rad/s)^2/Hz = rad^2/s]
    * ``q_gyro_bias``  : gyroscope bias random-walk PSD [rad^2/s^3]

    Discrete process noise per propagation step dt:
    ``Q_pp=q_a dt^3/3 I, Q_pv=q_a dt^2/2 I, Q_vv=q_a dt I, Q_psi=q_g dt I,
    Q_ba=q_ba dt I, Q_bg=q_bg dt I`` (zero cross-blocks otherwise).
    """

    name: str = "conventional"
    q_accel: float = 5.087e-8
    q_accel_bias: float = 2.4927363590471992e-11
    q_gyro: float = 1.904e-9
    q_gyro_bias: float = 1.8803544431278306e-12
    gnss_pos_std_m: float = 0.5
    gnss_vel_std_m_s: float = 0.05
    R: Optional[List[List[float]]] = None
    gate_enabled: bool = False
    gate_probability: float = 0.999
    lever_arm_body: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    p0_diag: List[float] = field(
        default_factory=lambda: [
            9.0, 9.0, 9.0,  # position variance [m^2]
            0.25, 0.25, 0.25,  # velocity variance [(m/s)^2]
            0.001218, 0.001218, 0.12187,  # attitude variance [rad^2]: 2,2,20 deg
            0.0025, 0.0025, 0.0025,  # accel bias variance [(m/s^2)^2]
            2.5e-5, 2.5e-5, 2.5e-5,  # gyro bias variance [(rad/s)^2]
        ]
    )
    update_stride_s: float = 1.0
    window_samples: int = 50
    track_covariance: bool = True
    gnss_nominal_rate_hz: float = 1.0
    gnss_time_tolerance_s: Optional[float] = None
    # data-only initial alignment (production path); the yaw prior is used only
    # when GNSS velocity is below the threshold (stationary/start).
    alignment_static_window_s: float = 1.0
    alignment_yaw_prior_rad: float = 0.0
    alignment_yaw_speed_threshold_m_s: float = 1.0
    initial_imu_correction: Tuple[float, float, float, float, float, float] = (
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FilterConfig":
        d = dict(d)
        _check_unknown(d, [f.name for f in fields(cls)], "filter config")
        if "p0_diag" in d:
            d["p0_diag"] = [float(x) for x in d["p0_diag"]]
        if "lever_arm_body" in d:
            d["lever_arm_body"] = tuple(_as_vec3(d["lever_arm_body"], "lever_arm_body"))
        if "initial_imu_correction" in d:
            d["initial_imu_correction"] = tuple(float(x) for x in d["initial_imu_correction"])
            if len(d["initial_imu_correction"]) != 6:
                raise ValueError("initial_imu_correction must have 6 entries")
        cfg = cls(**d)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> "FilterConfig":
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping at top level")
        return cls.from_dict(data)

    def validate(self) -> None:
        for name in ("q_accel", "q_accel_bias", "q_gyro", "q_gyro_bias"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.gnss_pos_std_m <= 0 or self.gnss_vel_std_m_s <= 0:
            raise ValueError("GNSS standard deviations must be positive")
        if len(self.p0_diag) not in (9, 15):
            raise ValueError("p0_diag must contain 9 or 15 entries")
        if self.R is not None:
            R = self.R
            if len(R) != 6 or any(len(row) != 6 for row in R):
                raise ValueError("R must be a 6x6 matrix")
        if not (0.0 < self.gate_probability < 1.0):
            raise ValueError("gate_probability must be in (0,1)")
        if self.window_samples <= 0:
            raise ValueError("window_samples must be positive")

    @property
    def gate_threshold(self) -> float:
        """Chi-square NIS threshold for 6 measurements."""
        from scipy.stats import chi2

        return float(chi2.ppf(self.gate_probability, df=6))

    def R_matrix(self, dtype=None, device=None):
        import torch

        if self.R is not None:
            return torch.tensor(self.R, dtype=dtype or torch.float64, device=device)
        if dtype is None:
            dtype = torch.float64
        diag = [self.gnss_pos_std_m ** 2] * 3 + [self.gnss_vel_std_m_s ** 2] * 3
        return torch.diag(torch.tensor(diag, dtype=dtype, device=device))

    def P0_matrix(self, state_dim: int, dtype=None, device=None):
        import torch

        if dtype is None:
            dtype = torch.float64
        if len(self.p0_diag) < state_dim:
            raise ValueError(f"p0_diag has {len(self.p0_diag)} entries, need {state_dim}")
        return torch.diag(torch.tensor(self.p0_diag[:state_dim], dtype=dtype, device=device))

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


# ---------------------------------------------------------------------------
# Simulator configuration
# ---------------------------------------------------------------------------
@dataclass
class TrajectoryConfig:
    scenario: str = "mixed"  # mixed | static
    duration_s: float = 300.0
    start_time_s: float = 0.0
    origin_lat_deg: float = 52.0
    origin_lon_deg: float = 9.95
    origin_h_m: float = 100.0
    geometry_seed: Optional[int] = None
    initial_yaw_rad: float = 0.0
    truth_rate_hz: float = 100.0
    speed_scale_range: Tuple[float, float] = (0.85, 1.1)
    time_jitter_s: float = 1.5

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrajectoryConfig":
        d = dict(d)
        _check_unknown(d, [f.name for f in fields(cls)], "trajectory config")
        if "speed_scale_range" in d:
            d["speed_scale_range"] = tuple(float(x) for x in d["speed_scale_range"])
        return cls(**d)


@dataclass
class GnssSimConfig:
    rate_hz: float = 1.0
    pos_std_m: Any = 0.5  # scalar or [N,E,D]
    vel_std_m_s: Any = 0.05  # scalar or [N,E,D]
    lever_arm_body: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    outages: List[List[float]] = field(default_factory=list)
    corr_time_s: float = 0.0  # 0 => white noise; >0 => first-order GM error
    outlier_probability: float = 0.0
    outlier_scale: float = 10.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GnssSimConfig":
        d = dict(d)
        _check_unknown(d, [f.name for f in fields(cls)], "gnss config")
        if "lever_arm_body" in d:
            d["lever_arm_body"] = tuple(_as_vec3(d["lever_arm_body"], "lever_arm_body"))
        d["outages"] = [[float(a), float(b)] for a, b in d.get("outages", [])]
        return cls(**d)

    def pos_std_vec(self) -> List[float]:
        return _as_vec3(self.pos_std_m, "pos_std_m")

    def vel_std_vec(self) -> List[float]:
        return _as_vec3(self.vel_std_m_s, "vel_std_m_s")


@dataclass
class SimConfig:
    trajectory: TrajectoryConfig
    gnss: GnssSimConfig
    imu: ImuProfile
    imu_rate_hz: float = 50.0
    seed_note: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SimConfig":
        d = dict(d)
        _check_unknown(d, ["trajectory", "gnss", "imu", "imu_rate_hz", "seed_note"], "sim config")
        imu = d.get("imu")
        if isinstance(imu, dict):
            imu = ImuProfile.from_dict(imu)
        if not isinstance(imu, ImuProfile):
            raise ValueError("sim config requires an 'imu' profile (or imu_profile path in YAML)")
        return cls(
            trajectory=TrajectoryConfig.from_dict(d.get("trajectory", {})),
            gnss=GnssSimConfig.from_dict(d.get("gnss", {})),
            imu=imu,
            imu_rate_hz=float(d.get("imu_rate_hz", 50.0)),
            seed_note=str(d.get("seed_note", "")),
        )

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> "SimConfig":
        path = Path(path)
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping at top level")
        data = dict(data)
        if "imu_profile" in data:
            prof = data.pop("imu_profile")
            if "imu" in data:
                raise ValueError("specify either imu or imu_profile, not both")
            prof_path = Path(prof)
            if not prof_path.is_absolute():
                candidate = path.parent / prof_path
                if candidate.exists():
                    prof_path = candidate
            data["imu"] = ImuProfile.from_yaml(prof_path)
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


__all__ = [
    "StepBiasSpec",
    "AxisNoiseSpec",
    "ImuProfile",
    "FilterConfig",
    "TrajectoryConfig",
    "GnssSimConfig",
    "SimConfig",
]
