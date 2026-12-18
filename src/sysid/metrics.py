"""Accuracy metrics: how far the simulation is from the real robot.

Two different errors are reported, and keeping them apart matters:

``tracking error``
    commanded minus achieved position *on one plant*.  It is a property of the
    controller and of the plant, and it is what the data-collection stage logs.

``simulation (model) error``
    simulated achieved position minus measured achieved position, with both
    driven by the same command.  This is the number system identification is
    supposed to reduce, and it is what "per-joint position error before and
    after identification" refers to.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .rollout import RolloutLog


@dataclass(frozen=True)
class JointError:
    joint: str
    rmse: float
    mae: float
    max_abs: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "joint": self.joint,
            "rmse": self.rmse,
            "mae": self.mae,
            "max_abs": self.max_abs,
        }


@dataclass
class ErrorReport:
    """Per-joint and aggregate error for a set of rollouts."""

    label: str
    per_joint: list[JointError]
    per_trajectory: dict[str, float]          # rollout name -> RMSE over all joints
    overall_rmse: float
    overall_mae: float

    @property
    def rmse_vector(self) -> np.ndarray:
        return np.array([j.rmse for j in self.per_joint])

    def worst_joints(self, k: int = 3) -> list[JointError]:
        return sorted(self.per_joint, key=lambda j: j.rmse, reverse=True)[:k]

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "overall_rmse": self.overall_rmse,
            "overall_mae": self.overall_mae,
            "per_joint": [j.to_dict() for j in self.per_joint],
            "per_trajectory": self.per_trajectory,
            "worst_joints": [j.joint for j in self.worst_joints()],
        }


def _stack(pairs: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate(pairs, axis=0)


def position_error(
    simulated: Sequence[RolloutLog],
    measured: Sequence[RolloutLog],
    label: str,
) -> ErrorReport:
    """Per-joint simulation error between paired rollouts."""
    if len(simulated) != len(measured):
        raise ValueError("simulated and measured rollout counts differ")
    if not simulated:
        raise ValueError("no rollouts to score")

    per_traj: dict[str, float] = {}
    diffs: list[np.ndarray] = []
    for sim, meas in zip(simulated, measured, strict=True):
        if sim.name != meas.name:
            raise ValueError(f"rollout mismatch: {sim.name} vs {meas.name}")
        if sim.q_act.shape != meas.q_act.shape:
            raise ValueError(f"shape mismatch on rollout {sim.name}")
        d = sim.q_act - meas.q_act
        diffs.append(d)
        per_traj[sim.name] = float(np.sqrt(np.mean(d**2)))

    all_d = _stack(diffs)
    joints = measured[0].joints or [f"j{i+1}" for i in range(all_d.shape[1])]
    per_joint = [
        JointError(
            joint=joints[j],
            rmse=float(np.sqrt(np.mean(all_d[:, j] ** 2))),
            mae=float(np.mean(np.abs(all_d[:, j]))),
            max_abs=float(np.max(np.abs(all_d[:, j]))),
        )
        for j in range(all_d.shape[1])
    ]
    return ErrorReport(
        label=label,
        per_joint=per_joint,
        per_trajectory=per_traj,
        overall_rmse=float(np.sqrt(np.mean(all_d**2))),
        overall_mae=float(np.mean(np.abs(all_d))),
    )


def tracking_error(logs: Sequence[RolloutLog], label: str) -> ErrorReport:
    """Per-joint commanded-vs-achieved error within a single set of rollouts."""
    per_traj: dict[str, float] = {}
    diffs: list[np.ndarray] = []
    for log in logs:
        d = log.tracking_error()
        diffs.append(d)
        per_traj[log.name] = float(np.sqrt(np.mean(d**2)))
    all_d = _stack(diffs)
    joints = logs[0].joints or [f"j{i+1}" for i in range(all_d.shape[1])]
    per_joint = [
        JointError(
            joint=joints[j],
            rmse=float(np.sqrt(np.mean(all_d[:, j] ** 2))),
            mae=float(np.mean(np.abs(all_d[:, j]))),
            max_abs=float(np.max(np.abs(all_d[:, j]))),
        )
        for j in range(all_d.shape[1])
    ]
    return ErrorReport(
        label=label,
        per_joint=per_joint,
        per_trajectory=per_traj,
        overall_rmse=float(np.sqrt(np.mean(all_d**2))),
        overall_mae=float(np.mean(np.abs(all_d))),
    )


@dataclass
class Comparison:
    """Before / after view of the same error metric."""

    before: ErrorReport
    after: ErrorReport

    def improvement_pct(self) -> np.ndarray:
        b = self.before.rmse_vector
        a = self.after.rmse_vector
        return 100.0 * (1.0 - a / np.where(b > 0, b, np.inf))

    def overall_improvement_pct(self) -> float:
        b = self.before.overall_rmse
        return float(100.0 * (1.0 - self.after.overall_rmse / b)) if b > 0 else 0.0

    def table(self) -> list[dict[str, object]]:
        rows = []
        imp = self.improvement_pct()
        for i, (jb, ja) in enumerate(
            zip(self.before.per_joint, self.after.per_joint, strict=True)
        ):
            rows.append(
                {
                    "joint": jb.joint,
                    "rmse_before": jb.rmse,
                    "rmse_after": ja.rmse,
                    "mae_before": jb.mae,
                    "mae_after": ja.mae,
                    "max_before": jb.max_abs,
                    "max_after": ja.max_abs,
                    "improvement_pct": float(imp[i]),
                }
            )
        return rows

    def worst_after(self, k: int = 3) -> list[str]:
        """Joints the identified model still fits worst - the headline finding."""
        return [j.joint for j in self.after.worst_joints(k)]

    def to_dict(self) -> dict[str, object]:
        return {
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "per_joint_table": self.table(),
            "overall_improvement_pct": self.overall_improvement_pct(),
            "worst_joints_after": self.worst_after(),
        }


def parameter_recovery(
    theta_hat: np.ndarray,
    theta_true: np.ndarray,
    theta_nominal: np.ndarray,
    labels: Sequence[str],
) -> list[dict[str, object]]:
    """Per-parameter recovery table (only available because truth is known)."""
    rows = []
    for i, name in enumerate(labels):
        true = float(theta_true[i])
        denom = abs(true) if abs(true) > 1e-9 else 1e-9
        rows.append(
            {
                "parameter": name,
                "nominal": float(theta_nominal[i]),
                "true": true,
                "identified": float(theta_hat[i]),
                "nominal_rel_err_pct": 100.0 * (theta_nominal[i] - true) / denom,
                "identified_rel_err_pct": 100.0 * (theta_hat[i] - true) / denom,
            }
        )
    return rows


def summarise_recovery(rows: Sequence[dict[str, object]]) -> dict[str, float]:
    nom = np.abs([r["nominal_rel_err_pct"] for r in rows])
    idn = np.abs([r["identified_rel_err_pct"] for r in rows])
    return {
        "median_abs_rel_err_nominal_pct": float(np.median(nom)),
        "median_abs_rel_err_identified_pct": float(np.median(idn)),
        "mean_abs_rel_err_nominal_pct": float(np.mean(nom)),
        "mean_abs_rel_err_identified_pct": float(np.mean(idn)),
    }
