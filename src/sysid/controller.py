"""Joint-space PD controller with optional gravity compensation.

The controller is deliberately *known and fixed*.  Given the same joint state
and the same set-point it produces exactly the same torque on the hidden "real"
plant and in every candidate simulation, so any difference in the achieved
trajectory can only come from the physical parameters being identified.

    tau = kp * (q_cmd - q) + kd * (dq_cmd - dq) + g_nominal(q, dq)

Note which model the feed-forward term uses: the controller's own *nominal*
model, never the plant it is driving.  A real controller only ever knows its
CAD model, and if the feed-forward used the true plant the gravity/Coriolis
mismatch - a large part of the signal that makes link masses identifiable -
would silently cancel out.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class PDController:
    kp: np.ndarray
    kd: np.ndarray
    torque_limit: float = 200.0
    gravity_compensation: bool = True
    #: nominal model used for the feed-forward term (None -> no feed-forward)
    nominal_model: mujoco.MjModel | None = None
    _nominal_data: mujoco.MjData | None = None

    def __post_init__(self) -> None:
        if self.gravity_compensation and self.nominal_model is None:
            raise ValueError(
                "gravity_compensation=True requires a nominal_model for feed-forward"
            )
        if self.nominal_model is not None:
            self._nominal_data = mujoco.MjData(self.nominal_model)

    @classmethod
    def from_config(
        cls, cfg, n_joints: int, nominal_model: mujoco.MjModel | None = None
    ) -> PDController:
        kp = np.asarray(cfg.kp, dtype=float)
        kd = np.asarray(cfg.kd, dtype=float)
        if kp.size != n_joints or kd.size != n_joints:
            raise ValueError(
                f"controller gains must have {n_joints} entries "
                f"(got kp={kp.size}, kd={kd.size})"
            )
        if np.any(kp < 0) or np.any(kd < 0):
            raise ValueError("PD gains must be non-negative")
        return cls(
            kp=kp,
            kd=kd,
            torque_limit=float(cfg.torque_limit),
            gravity_compensation=bool(cfg.gravity_compensation),
            nominal_model=nominal_model,
        )

    def feedforward(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Bias torque C(q,dq)dq + g(q) under the controller's nominal model."""
        if not self.gravity_compensation or self._nominal_data is None:
            return np.zeros_like(q)
        d = self._nominal_data
        d.qpos[:] = q
        d.qvel[:] = dq
        mujoco.mj_forward(self.nominal_model, d)
        return np.array(d.qfrc_bias, dtype=float)

    def compute(
        self,
        data: mujoco.MjData,
        q_cmd: np.ndarray,
        dq_cmd: np.ndarray,
    ) -> np.ndarray:
        """Torque for the current state, given a commanded set-point."""
        q = np.asarray(data.qpos, dtype=float)
        dq = np.asarray(data.qvel, dtype=float)
        tau = self.kp * (q_cmd - q) + self.kd * (dq_cmd - dq) + self.feedforward(q, dq)
        return np.clip(tau, -self.torque_limit, self.torque_limit)
