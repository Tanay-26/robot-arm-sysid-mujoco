"""Typed configuration objects, loaded from YAML.

Keeping configuration in one typed place (instead of scattering magic numbers
through the code) makes experiments reproducible: every result directory gets a
copy of the exact config that produced it.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ModelConfig:
    """Which MJCF to load and how far the 'real' robot drifts from nominal."""

    xml_path: str = "models/arm7dof.xml"
    #: parameter groups to identify, in vector order
    parameters: list[str] = field(
        default_factory=lambda: ["damping", "frictionloss", "armature"]
    )
    #: log-uniform perturbation half-width used to build the ground-truth plant
    perturbation: float = 0.6
    #: multiplicative search bounds around the nominal value
    bound_lo: float = 0.15
    bound_hi: float = 6.0


@dataclass
class TrajectoryConfig:
    """Scripted excitation signals sent to the joint-space controller."""

    kinds: list[str] = field(
        default_factory=lambda: ["multisine", "chirp", "step", "sinusoid"]
    )
    duration: float = 3.0
    control_hz: float = 100.0
    log_hz: float = 50.0
    amplitude: float = 0.30
    n_train_seeds: int = 4
    n_test_seeds: int = 3
    seed: int = 0


@dataclass
class ControllerConfig:
    """Fixed, *known* PD gains - the controller is not part of the unknowns."""

    kp: list[float] = field(default_factory=lambda: [120, 120, 100, 100, 60, 40, 20])
    kd: list[float] = field(default_factory=lambda: [12, 12, 10, 10, 6, 4, 2])
    torque_limit: float = 200.0
    gravity_compensation: bool = True


@dataclass
class NoiseConfig:
    """Encoder noise on the logged measurements (rad, std-dev)."""

    position_std: float = 2.0e-4
    velocity_std: float = 2.0e-3


@dataclass
class OptimConfig:
    """SciPy ``least_squares`` settings."""

    method: str = "trf"
    loss: str = "linear"
    f_scale: float = 1.0
    #: multiple-shooting arc length, in logged samples (25 @ 50 Hz = 0.5 s)
    shooting_window: int = 25
    x_scale: str = "jac"
    max_nfev: int = 300
    ftol: float = 1e-10
    xtol: float = 1e-12
    gtol: float = 1e-10
    diff_step: float = 1e-3
    #: multiplicative offset applied to the nominal guess before optimising
    init_jitter: float = 0.0
    verbose: int = 2


@dataclass
class PathsConfig:
    data_dir: str = "data"
    results_dir: str = "results"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_yaml(cls, path: str | Path | None) -> Config:
        if path is None:
            return cls()
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        sections = {
            "model": ModelConfig,
            "trajectory": TrajectoryConfig,
            "controller": ControllerConfig,
            "noise": NoiseConfig,
            "optim": OptimConfig,
            "paths": PathsConfig,
        }
        kwargs: dict[str, Any] = {}
        unknown_sections = set(raw) - set(sections)
        if unknown_sections:
            raise ValueError(f"unknown config section(s): {sorted(unknown_sections)}")
        for name, klass in sections.items():
            body = raw.get(name) or {}
            valid = {f.name for f in dataclasses.fields(klass)}
            bad = set(body) - valid
            if bad:
                raise ValueError(f"unknown key(s) in '{name}': {sorted(bad)}")
            kwargs[name] = klass(**body)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    # ------------------------------------------------------------------ paths
    def resolve(self, relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def xml(self) -> Path:
        return self.resolve(self.model.xml_path)

    @property
    def data(self) -> Path:
        return self.resolve(self.paths.data_dir)

    @property
    def results(self) -> Path:
        return self.resolve(self.paths.results_dir)
