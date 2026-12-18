"""Loading the arm and reading/writing its physical parameters.

The whole identification problem is expressed as a single vector ``theta``
built by concatenating *parameter groups*.  Each group is 7 numbers long (one
per joint / link):

====================  ===================  ======================================
group                 mjModel field        physical meaning
====================  ===================  ======================================
``damping``           ``dof_damping``      viscous joint damping   [N m s / rad]
``frictionloss``      ``dof_frictionloss`` Coulomb joint friction  [N m]
``armature``          ``dof_armature``     reflected rotor inertia [kg m^2]
``mass``              ``body_mass``        link mass               [kg]
====================  ===================  ======================================

Writing ``mass`` also rescales ``body_inertia`` by the same factor, which is
the correct behaviour for a body of fixed geometry and uniform density.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

#: groups the optimiser understands, in canonical order
PARAMETER_GROUPS: tuple[str, ...] = ("damping", "frictionloss", "armature", "mass")

#: lower clamp per group - keeps MuJoCo numerically sane during the search
_FLOOR: dict[str, float] = {
    "damping": 1e-4,
    "frictionloss": 0.0,
    "armature": 1e-4,
    "mass": 1e-3,
}


class UnknownParameterGroup(ValueError):
    """Raised when a config asks for a parameter group that does not exist."""


def load_model(xml_path: str | Path) -> mujoco.MjModel:
    """Load the MJCF and sanity-check that it is the arm we expect."""
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"MJCF not found: {xml_path}")
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    if model.nq != model.nv:
        raise ValueError("expected a model with only hinge joints (nq == nv)")
    if model.nu != model.nv:
        raise ValueError("expected one actuator per degree of freedom")
    return model


def joint_names(model: mujoco.MjModel) -> list[str]:
    return [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"joint{i + 1}"
        for i in range(model.njnt)
    ]


def _moving_body_ids(model: mujoco.MjModel) -> np.ndarray:
    """Body ids of the links that actually carry a joint (one per DoF)."""
    return np.asarray([model.jnt_bodyid[j] for j in range(model.njnt)], dtype=int)


def validate_groups(groups: Sequence[str]) -> tuple[str, ...]:
    out = tuple(groups)
    if not out:
        raise UnknownParameterGroup("at least one parameter group is required")
    bad = [g for g in out if g not in PARAMETER_GROUPS]
    if bad:
        raise UnknownParameterGroup(
            f"unknown parameter group(s) {bad}; valid: {list(PARAMETER_GROUPS)}"
        )
    if len(set(out)) != len(out):
        raise UnknownParameterGroup(f"duplicate parameter groups in {out}")
    return out


@dataclass(frozen=True)
class ParameterVector:
    """A theta vector plus the metadata needed to interpret it."""

    groups: tuple[str, ...]
    values: np.ndarray
    joints: tuple[str, ...]

    @property
    def n_joints(self) -> int:
        return len(self.joints)

    def labels(self) -> list[str]:
        return [f"{g}/{j}" for g in self.groups for j in self.joints]

    def by_group(self) -> dict[str, np.ndarray]:
        n = self.n_joints
        return {g: self.values[i * n : (i + 1) * n] for i, g in enumerate(self.groups)}

    def as_dict(self) -> dict[str, list[float]]:
        return {g: v.tolist() for g, v in self.by_group().items()}


def get_parameters(model: mujoco.MjModel, groups: Sequence[str]) -> np.ndarray:
    """Read ``theta`` out of an ``mjModel``."""
    groups = validate_groups(groups)
    bodies = _moving_body_ids(model)
    chunks: list[np.ndarray] = []
    for g in groups:
        if g == "damping":
            chunks.append(np.array(model.dof_damping, dtype=float))
        elif g == "frictionloss":
            chunks.append(np.array(model.dof_frictionloss, dtype=float))
        elif g == "armature":
            chunks.append(np.array(model.dof_armature, dtype=float))
        elif g == "mass":
            chunks.append(np.array(model.body_mass[bodies], dtype=float))
    return np.concatenate(chunks)


def set_parameters(
    model: mujoco.MjModel, theta: np.ndarray, groups: Sequence[str]
) -> None:
    """Write ``theta`` back into an ``mjModel`` (in place)."""
    groups = validate_groups(groups)
    theta = np.asarray(theta, dtype=float)
    n = model.nv
    if theta.size != n * len(groups):
        raise ValueError(
            f"theta has {theta.size} entries, expected {n * len(groups)} "
            f"for groups {groups}"
        )
    bodies = _moving_body_ids(model)
    for i, g in enumerate(groups):
        block = np.clip(theta[i * n : (i + 1) * n], _FLOOR[g], None)
        if g == "damping":
            model.dof_damping[:] = block
        elif g == "frictionloss":
            model.dof_frictionloss[:] = block
        elif g == "armature":
            model.dof_armature[:] = block
        elif g == "mass":
            old = np.array(model.body_mass[bodies], dtype=float)
            ratio = np.where(old > 0, block / np.maximum(old, 1e-12), 1.0)
            model.body_mass[bodies] = block
            # uniform-density body: inertia scales linearly with mass
            model.body_inertia[bodies] = model.body_inertia[bodies] * ratio[:, None]


def parameter_vector(model: mujoco.MjModel, groups: Sequence[str]) -> ParameterVector:
    groups = validate_groups(groups)
    return ParameterVector(
        groups=groups,
        values=get_parameters(model, groups),
        joints=tuple(joint_names(model)),
    )


def perturb_parameters(
    nominal: np.ndarray,
    rng: np.random.Generator,
    scale: float = 0.6,
) -> np.ndarray:
    """Build the hidden 'real robot' parameters.

    A log-uniform perturbation keeps every entry strictly positive and makes the
    error symmetric in the multiplicative sense (half / double are equally
    likely), which is how plant-parameter uncertainty actually behaves.
    """
    factors = np.exp(rng.uniform(-scale, scale, size=np.shape(nominal)))
    return np.asarray(nominal, dtype=float) * factors


def parameter_bounds(
    nominal: np.ndarray, lo: float = 0.15, hi: float = 6.0
) -> tuple[np.ndarray, np.ndarray]:
    """Multiplicative search box around the nominal values (absolute units)."""
    nominal = np.asarray(nominal, dtype=float)
    base = np.where(nominal > 0, nominal, 1.0)
    return base * lo, base * hi


def relative_error(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    truth = np.asarray(truth, dtype=float)
    denom = np.where(np.abs(truth) > 1e-9, np.abs(truth), 1e-9)
    return (np.asarray(estimate, dtype=float) - truth) / denom


def describe(model: mujoco.MjModel) -> dict[str, object]:
    """Small human-readable summary used in reports."""
    return {
        "n_joints": int(model.nv),
        "n_actuators": int(model.nu),
        "timestep": float(model.opt.timestep),
        "joints": joint_names(model),
        "total_mass": float(np.sum(model.body_mass)),
    }


def iter_group_blocks(
    groups: Iterable[str], values: np.ndarray, n: int
) -> Iterable[tuple[str, np.ndarray]]:
    for i, g in enumerate(groups):
        yield g, values[i * n : (i + 1) * n]
