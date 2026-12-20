"""Stochastic IMU error generation: white noise, Gauss-Markov bias, on/off steps.

Model (body axes, independent axes, all SI):

  measurement[k] = truth[k] + [fixed turn-on bias + D029 random constant turn-on draw]
                   + GM_bias[k] + step_bias[k] + white[k]

The D029 random constant turn-on draw is an optional profile feature
(``AxisNoiseSpec.random_turn_on_bias_max``): independent per axis, uniform on
[-max, +max], per trial seed, drawn from a dedicated stream independent of the
GM/white/step draws.  It is added to any fixed ``turn_on_bias`` and is constant
for the whole generated sequence.

* white noise: one-sided noise density N; per-sample std = N / sqrt(dt).
  For the gyro N is the rate-noise density [rad/s/sqrt(Hz)], equivalently the
  angle random walk [rad/sqrt(s)].  For the accelerometer N is the acceleration
  noise density [m/s^2/sqrt(Hz)], equivalently the velocity random walk
  [m/s/sqrt(s)].
* GM bias: stationary first-order Gauss-Markov process with 1-sigma stationary
  standard deviation ``bias_instability`` and correlation time ``gm_tau_s``:
  ``b[k] = phi b[k-1] + sigma sqrt(1-phi^2) w[k]``, ``phi = exp(-dt/tau)``,
  initialised from N(0, sigma^2).
* step bias: on/off process with configurable amplitude/timing (see StepBiasSpec).
* turn-on bias: a constant per-axis vector = fixed ``turn_on_bias`` + optional
  per-trial random constant draw (profile feature, default off).

The Allan-deviation interpretation of ``bias_instability`` and the mapping to
the datasheet ``in-run bias stability`` is documented in docs/nav_imu_profiles.md.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .config import AxisNoiseSpec, ImuProfile, StepBiasSpec


def _draw_amplitude(rng: np.random.Generator, spec: StepBiasSpec) -> float:
    if spec.amplitude_distribution == "uniform":
        return float(rng.uniform(-spec.amplitude_max, spec.amplitude_max))
    if spec.amplitude_distribution == "normal":
        return float(rng.normal(0.0, spec.amplitude_max))
    raise ValueError(f"unknown amplitude distribution {spec.amplitude_distribution!r}")


def _step_events_for_axis(
    rng: np.random.Generator, spec: StepBiasSpec, n: int, dt: float
) -> np.ndarray:
    """Random on/off telegraph step bias for one axis, length n."""
    out = np.zeros(n)
    if spec.mode != "random" or spec.amplitude_max <= 0.0:
        return out
    total = n * dt
    # Initial state at t=0: on with probability initial_on_probability.
    if rng.random() < spec.initial_on_probability:
        dur = rng.uniform(*spec.on_duration_s)
        amp = _draw_amplitude(rng, spec)
        i_end = min(n, max(1, int(round(dur / dt))))
        out[0:i_end] = amp
        t = dur
    else:
        t = rng.uniform(*spec.off_duration_s)
    # Alternate on (amplitude drawn per event) and off intervals.
    while t < total:
        dur = rng.uniform(*spec.on_duration_s)
        amp = _draw_amplitude(rng, spec)
        i0 = int(round(t / dt))
        i1 = min(n, int(round((t + dur) / dt)))
        if i1 > i0:
            out[i0:i1] = amp
        t += dur
        dur = rng.uniform(*spec.off_duration_s)
        t += dur
    return out


def step_bias_series(
    spec: StepBiasSpec, n: int, dt: float, rng: Optional[np.random.Generator]
) -> np.ndarray:
    """Step-bias series (n,3) for a window of n samples covering [0, n*dt)."""
    out = np.zeros((n, 3))
    if spec.mode == "none":
        return out
    if spec.mode == "events":
        for ev in spec.events:
            amp = np.asarray(ev["amplitude"], dtype=float)
            if amp.shape != (3,):
                raise ValueError("step_bias event amplitude must have length 3")
            i0 = int(np.ceil(float(ev["t_on"]) / dt - 1e-9))
            i1 = int(np.ceil(float(ev["t_off"]) / dt - 1e-9))
            i0 = max(0, min(n, i0))
            i1 = max(0, min(n, i1))
            if i1 > i0:
                out[i0:i1] += amp
        return out
    if spec.mode == "random":
        if rng is None:
            raise ValueError("rng is required for random step bias")
        for axis in range(3):
            out[:, axis] = _step_events_for_axis(rng, spec, n, dt)
        return out
    raise ValueError(f"unknown step-bias mode {spec.mode!r}")


def gauss_markov_series(
    spec: AxisNoiseSpec, n: int, dt: float, rng: np.random.Generator
) -> np.ndarray:
    """Stationary first-order Gauss-Markov bias (n,3), one independent process per axis."""
    out = np.zeros((n, 3))
    sigma = float(spec.bias_instability)
    tau = float(spec.gm_tau_s)
    if sigma <= 0.0 or n == 0:
        return out
    if tau <= 0.0:
        # white-limit: independent draws at the stationary std
        return rng.normal(0.0, sigma, size=(n, 3))
    phi = float(np.exp(-dt / tau))
    q = sigma * np.sqrt(max(0.0, 1.0 - phi * phi))
    y0 = rng.normal(0.0, sigma, size=3)
    out[0] = y0
    if n == 1:
        return out
    w = rng.normal(0.0, 1.0, size=(n - 1, 3))
    if q <= 0.0:
        out[1:] = y0
        return out
    from scipy.signal import lfilter

    # Vectorised recursion y[k] = phi*y[k-1] + q*w[k] with stationary start.
    for axis in range(3):
        x0 = y0[axis] / q
        x, _ = lfilter([1.0], [1.0, -phi], w[:, axis], zi=[phi * x0])
        out[1:, axis] = q * x
    return out


def white_noise_series(
    spec: AxisNoiseSpec, n: int, dt: float, rng: np.random.Generator
) -> np.ndarray:
    """Discrete white noise (n,3) with per-sample std = noise_density / sqrt(dt)."""
    std = float(spec.white_noise_density) / np.sqrt(dt)
    return rng.normal(0.0, std, size=(n, 3))


def draw_random_turn_on_bias(spec: AxisNoiseSpec, rng: np.random.Generator) -> np.ndarray:
    """Draw the D029 per-trial constant turn-on bias (3,) from *rng*.

    If ``spec.random_turn_on_bias_max <= 0`` this returns zeros without consuming
    the RNG (so profiles that do not enable the feature keep their draw order).
    Otherwise each body axis is independent and uniform on [-A, +A].
    """
    a = float(getattr(spec, "random_turn_on_bias_max", 0.0))
    if a <= 0.0:
        return np.zeros(3)
    return rng.uniform(-a, a, size=3)


def generate_axis_error_components(
    spec: AxisNoiseSpec,
    n: int,
    dt: float,
    rng_white: np.random.Generator,
    rng_gm: np.random.Generator,
    rng_step: np.random.Generator,
    include_step: bool = True,
    include_turn_on: bool = True,
    turn_on_bias: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Generate all stochastic error components for one 3-axis sensor.

    ``turn_on_bias`` overrides the constant-per-run vector normally taken from
    ``spec.turn_on_bias`` (the simulator passes fixed bias + the D029 random
    constant draw).  The function itself does not draw the random feature.
    """
    white = white_noise_series(spec, n, dt, rng_white)
    gm = gauss_markov_series(spec, n, dt, rng_gm)
    step = (
        step_bias_series(spec.step_bias, n, dt, rng_step) if include_step else np.zeros((n, 3))
    )
    const_vec = (
        np.asarray(spec.turn_on_bias, dtype=float)
        if turn_on_bias is None
        else np.asarray(turn_on_bias, dtype=float)
    )
    if const_vec.shape != (3,):
        raise ValueError("turn_on_bias override must have shape (3,)")
    const = np.tile(const_vec, (n, 1)) if include_turn_on else np.zeros((n, 3))
    return {
        "white": white,
        "gm": gm,
        "step": step,
        "const": const,
        "total": white + gm + step + const,
        "bias_total": gm + step + const,
    }


def generate_static_error_series(
    profile: ImuProfile,
    n: int,
    dt: float,
    seed: int,
    include_step: bool = True,
    include_turn_on: bool = False,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Generate accel/gyro error components for a static series (Allan evidence).

    The first six spawned streams are the white/GM/step streams used since Gate
    N; two additional streams draw the D029 random constant turn-on bias when
    ``include_turn_on`` is true and the profile enables the feature.  With
    ``include_turn_on=False`` (used for ARW/BI Allan estimates) both fixed and
    random constant turn-on bias are excluded and the old stream mapping is
    unchanged.
    """
    ss = np.random.SeedSequence([int(seed), 77])
    children = ss.spawn(8)
    rngs = [np.random.default_rng(c) for c in children]
    accel_draw = draw_random_turn_on_bias(profile.accel, rngs[6])
    gyro_draw = draw_random_turn_on_bias(profile.gyro, rngs[7])
    accel_total = np.asarray(profile.accel.turn_on_bias, dtype=float) + accel_draw
    gyro_total = np.asarray(profile.gyro.turn_on_bias, dtype=float) + gyro_draw
    accel = generate_axis_error_components(
        profile.accel, n, dt, rngs[0], rngs[1], rngs[2],
        include_step=include_step, include_turn_on=include_turn_on,
        turn_on_bias=accel_total,
    )
    gyro = generate_axis_error_components(
        profile.gyro, n, dt, rngs[3], rngs[4], rngs[5],
        include_step=include_step, include_turn_on=include_turn_on,
        turn_on_bias=gyro_total,
    )
    return {
        "accel": accel,
        "gyro": gyro,
        "turn_on_draw": {"accel": accel_draw, "gyro": gyro_draw,
                          "accel_total": accel_total, "gyro_total": gyro_total},
    }


__all__ = [
    "white_noise_series",
    "gauss_markov_series",
    "step_bias_series",
    "draw_random_turn_on_bias",
    "generate_axis_error_components",
    "generate_static_error_series",
]
