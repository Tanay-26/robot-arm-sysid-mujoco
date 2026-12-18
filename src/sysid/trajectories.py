"""Scripted excitation trajectories in joint space.

System identification only works if the data *excites* the parameters you want
to estimate:

* viscous **damping** shows up in sustained motion -> needs persistent velocity,
* Coulomb **friction** shows up at direction reversals and near standstill,
* **inertia** shows up under high acceleration -> needs high-frequency content.

So the default battery mixes a multisine (broadband), a chirp (frequency
sweep), a step battery (reversals + settling) and a slow sinusoid (quasi-static,
dominated by gravity and friction).  Every generator is seeded, so a trajectory
is reproducible from ``(kind, seed)`` alone.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


def _stable_seed(kind: str, seed: int) -> int:
    """Process-independent seed for (kind, seed).

    ``hash()`` on a str is salted per interpreter run (PYTHONHASHSEED), so using
    it here would silently generate *different* commands every time the dataset
    was re-opened - the collected logs and the regenerated trajectories would
    no longer correspond.  blake2b is stable across runs and machines.
    """
    digest = hashlib.blake2b(f"{kind}:{int(seed)}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2**32)


@dataclass(frozen=True)
class Trajectory:
    """A commanded joint-space reference sampled at the control rate."""

    kind: str
    seed: int
    dt: float
    #: (T, n) commanded joint positions [rad]
    qpos: np.ndarray
    #: (T, n) commanded joint velocities [rad/s]
    qvel: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.kind}_seed{self.seed}"

    @property
    def n_steps(self) -> int:
        return int(self.qpos.shape[0])

    @property
    def n_joints(self) -> int:
        return int(self.qpos.shape[1])

    @property
    def duration(self) -> float:
        return self.n_steps * self.dt


def _clip_to_limits(q: np.ndarray, limits: np.ndarray, margin: float = 0.08) -> np.ndarray:
    """Keep the reference inside the joint range with a safety margin."""
    lo = limits[:, 0] + margin
    hi = limits[:, 1] - margin
    return np.clip(q, lo, hi)


def _home(limits: np.ndarray) -> np.ndarray:
    """Mid-range posture, used as the offset every trajectory oscillates about."""
    return 0.5 * (limits[:, 0] + limits[:, 1])


def multisine(
    rng: np.random.Generator,
    n: int,
    steps: int,
    dt: float,
    amplitude: float,
    limits: np.ndarray,
    n_harmonics: int = 5,
    f_lo: float = 0.3,
    f_hi: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum of randomly phased sinusoids - broadband, persistently exciting."""
    t = np.arange(steps) * dt
    freqs = np.linspace(f_lo, f_hi, n_harmonics)
    q = np.zeros((steps, n))
    dq = np.zeros((steps, n))
    for j in range(n):
        phases = rng.uniform(0, 2 * np.pi, size=n_harmonics)
        weights = rng.uniform(0.5, 1.0, size=n_harmonics)
        weights /= np.sum(weights)
        scale = amplitude * rng.uniform(0.7, 1.3)
        for f, p, w in zip(freqs, phases, weights, strict=True):
            q[:, j] += scale * w * np.sin(2 * np.pi * f * t + p)
            dq[:, j] += scale * w * 2 * np.pi * f * np.cos(2 * np.pi * f * t + p)
    return q, dq


def chirp(
    rng: np.random.Generator,
    n: int,
    steps: int,
    dt: float,
    amplitude: float,
    limits: np.ndarray,
    f0: float = 0.2,
    f1: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear frequency sweep, phase-offset per joint."""
    t = np.arange(steps) * dt
    T = max(t[-1], 1e-6)
    k = (f1 - f0) / T
    q = np.zeros((steps, n))
    dq = np.zeros((steps, n))
    for j in range(n):
        phase0 = rng.uniform(0, 2 * np.pi)
        scale = amplitude * rng.uniform(0.6, 1.2)
        inst_phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2) + phase0
        inst_freq = 2 * np.pi * (f0 + k * t)
        q[:, j] = scale * np.sin(inst_phase)
        dq[:, j] = scale * inst_freq * np.cos(inst_phase)
    return q, dq


def step_battery(
    rng: np.random.Generator,
    n: int,
    steps: int,
    dt: float,
    amplitude: float,
    limits: np.ndarray,
    n_steps_per_joint: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed square wave: direction reversals excite Coulomb friction."""
    q = np.zeros((steps, n))
    seg = max(steps // n_steps_per_joint, 1)
    for j in range(n):
        levels = rng.uniform(-amplitude, amplitude, size=n_steps_per_joint + 1)
        raw = np.repeat(levels, seg)[:steps]
        if raw.size < steps:  # pad the tail of the last segment
            raw = np.concatenate([raw, np.full(steps - raw.size, raw[-1])])
        q[:, j] = _smooth(raw, window=max(int(0.12 / dt), 3))
    dq = np.gradient(q, dt, axis=0)
    return q, dq


def sinusoid(
    rng: np.random.Generator,
    n: int,
    steps: int,
    dt: float,
    amplitude: float,
    limits: np.ndarray,
    f: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Slow single-tone motion: quasi-static, gravity + friction dominated."""
    t = np.arange(steps) * dt
    q = np.zeros((steps, n))
    dq = np.zeros((steps, n))
    for j in range(n):
        phase = rng.uniform(0, 2 * np.pi)
        scale = amplitude * rng.uniform(0.8, 1.2)
        q[:, j] = scale * np.sin(2 * np.pi * f * t + phase)
        dq[:, j] = scale * 2 * np.pi * f * np.cos(2 * np.pi * f * t + phase)
    return q, dq


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Zero-phase moving average (keeps the commanded signal differentiable)."""
    if window <= 1:
        return x
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="same")[pad : pad + x.size]


GENERATORS: dict[str, Callable[..., tuple[np.ndarray, np.ndarray]]] = {
    "multisine": multisine,
    "chirp": chirp,
    "step": step_battery,
    "sinusoid": sinusoid,
}


def make_trajectory(
    kind: str,
    seed: int,
    n_joints: int,
    limits: np.ndarray,
    duration: float,
    control_hz: float,
    amplitude: float,
) -> Trajectory:
    """Build one reproducible trajectory."""
    if kind not in GENERATORS:
        raise KeyError(f"unknown trajectory kind '{kind}'; valid: {sorted(GENERATORS)}")
    dt = 1.0 / control_hz
    steps = int(round(duration * control_hz))
    if steps < 2:
        raise ValueError("duration * control_hz must give at least 2 samples")
    rng = np.random.default_rng(_stable_seed(kind, seed))
    q, dq = GENERATORS[kind](rng, n_joints, steps, dt, amplitude, limits)
    q = _clip_to_limits(q + _home(limits), limits)
    return Trajectory(kind=kind, seed=seed, dt=dt, qpos=q, qvel=dq)


def build_battery(
    kinds: Sequence[str],
    seeds: Sequence[int],
    n_joints: int,
    limits: np.ndarray,
    duration: float,
    control_hz: float,
    amplitude: float,
) -> list[Trajectory]:
    """Cartesian product of trajectory kinds and seeds."""
    return [
        make_trajectory(kind, seed, n_joints, limits, duration, control_hz, amplitude)
        for kind in kinds
        for seed in seeds
    ]
