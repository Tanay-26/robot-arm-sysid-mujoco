"""Simulate a trajectory and log commanded vs achieved joint states.

One rollout = one scripted trajectory executed on one plant (either the hidden
"real" robot or a candidate model).  Everything downstream - identification,
metrics, plots - consumes :class:`RolloutLog` objects.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .controller import PDController
from .trajectories import Trajectory


@dataclass
class RolloutLog:
    """Time-aligned record of one executed trajectory."""

    kind: str
    seed: int
    dt: float                 # logging interval [s]
    t: np.ndarray             # (T,)
    q_cmd: np.ndarray         # (T, n) commanded joint positions
    q_act: np.ndarray         # (T, n) achieved joint positions
    dq_cmd: np.ndarray        # (T, n) commanded joint velocities
    dq_act: np.ndarray        # (T, n) achieved joint velocities
    tau: np.ndarray           # (T, n) applied joint torques
    joints: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.kind}_seed{self.seed}"

    @property
    def n_joints(self) -> int:
        return int(self.q_act.shape[1])

    def tracking_error(self) -> np.ndarray:
        """Commanded minus achieved position, (T, n)."""
        return self.q_cmd - self.q_act

    def to_npz(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            kind=self.kind,
            seed=self.seed,
            dt=self.dt,
            t=self.t,
            q_cmd=self.q_cmd,
            q_act=self.q_act,
            dq_cmd=self.dq_cmd,
            dq_act=self.dq_act,
            tau=self.tau,
            joints=np.array(self.joints, dtype=object),
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> RolloutLog:
        with np.load(path, allow_pickle=True) as z:
            return cls(
                kind=str(z["kind"]),
                seed=int(z["seed"]),
                dt=float(z["dt"]),
                t=z["t"],
                q_cmd=z["q_cmd"],
                q_act=z["q_act"],
                dq_cmd=z["dq_cmd"],
                dq_act=z["dq_act"],
                tau=z["tau"],
                joints=[str(s) for s in z["joints"].tolist()],
            )

    def to_csv(self, path: str | Path) -> None:
        """Flat CSV (one row per logged sample) for inspection in a spreadsheet."""
        import csv

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = self.joints or [f"j{i + 1}" for i in range(self.n_joints)]
        header = ["t"]
        for prefix in ("q_cmd", "q_act", "dq_cmd", "dq_act", "tau"):
            header += [f"{prefix}:{nm}" for nm in names]
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for i in range(self.t.size):
                row = [f"{self.t[i]:.6f}"]
                for arr in (self.q_cmd, self.q_act, self.dq_cmd, self.dq_act, self.tau):
                    row += [f"{v:.8f}" for v in arr[i]]
                w.writerow(row)


def simulate(
    model: mujoco.MjModel,
    trajectory: Trajectory,
    controller: PDController,
    log_hz: float | None = None,
    noise_rng: np.random.Generator | None = None,
    position_noise: float = 0.0,
    velocity_noise: float = 0.0,
    data: mujoco.MjData | None = None,
    reference: RolloutLog | None = None,
    restart_every: int | None = None,
) -> RolloutLog:
    """Run one trajectory on ``model`` and return the log.

    The arm always starts *at* the first commanded set-point with zero velocity,
    so the initial condition is identical for the real plant and for every
    candidate model - initial-state mismatch would otherwise be absorbed into
    the parameter estimate.

    Multiple shooting
    -----------------
    With ``reference`` and ``restart_every=W`` the simulation is re-initialised
    from the reference's measured state every ``W`` logged samples.  The rollout
    then predicts a sequence of short arcs instead of one long free-running
    trajectory.

    This matters: over a multi-second closed-loop horizon a 7-DoF arm is
    sensitive enough to its parameters that the output-error surface becomes
    badly non-convex, and least-squares stalls almost immediately.  Shooting
    over short windows keeps the residual locally smooth and nearly linear in
    the parameters, which is what Gauss-Newton needs.  Evaluation deliberately
    does *not* use shooting - it measures free-running accuracy.
    """
    if restart_every is not None:
        if reference is None:
            raise ValueError("restart_every requires a reference log")
        if restart_every < 1:
            raise ValueError("restart_every must be >= 1")

    data = data if data is not None else mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = trajectory.qpos[0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    sim_dt = float(model.opt.timestep)
    ctrl_dt = float(trajectory.dt)
    substeps = max(int(round(ctrl_dt / sim_dt)), 1)

    if reference is not None:
        decim = max(int(round(reference.dt / ctrl_dt)), 1)
        n_log_max = int(reference.q_act.shape[0])
    else:
        log_hz = log_hz or (1.0 / ctrl_dt)
        decim = max(int(round((1.0 / log_hz) / ctrl_dt)), 1)
        n_log_max = int(np.ceil(trajectory.n_steps / decim))

    q_cmd, q_act, dq_cmd, dq_act, taus, ts = [], [], [], [], [], []
    li = 0
    for k in range(trajectory.n_steps):
        qd = trajectory.qpos[k]
        dqd = trajectory.qvel[k]
        tau = controller.compute(data, qd, dqd)
        data.ctrl[:] = tau
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        if k % decim == 0:
            ts.append(k * ctrl_dt)
            q_cmd.append(qd.copy())
            dq_cmd.append(dqd.copy())
            q_act.append(data.qpos.copy())
            dq_act.append(data.qvel.copy())
            taus.append(tau.copy())
            if (
                restart_every is not None
                and li % restart_every == restart_every - 1
                and li + 1 < n_log_max
            ):
                # start the next shooting arc from the measured state
                data.qpos[:] = reference.q_act[li]
                data.qvel[:] = reference.dq_act[li]
                mujoco.mj_forward(model, data)
            li += 1
            if li >= n_log_max:
                break

    q_act_arr = np.asarray(q_act)
    dq_act_arr = np.asarray(dq_act)
    if noise_rng is not None and (position_noise > 0 or velocity_noise > 0):
        q_act_arr = q_act_arr + noise_rng.normal(0.0, position_noise, q_act_arr.shape)
        dq_act_arr = dq_act_arr + noise_rng.normal(0.0, velocity_noise, dq_act_arr.shape)

    from .model import joint_names

    return RolloutLog(
        kind=trajectory.kind,
        seed=trajectory.seed,
        dt=decim * ctrl_dt,
        t=np.asarray(ts),
        q_cmd=np.asarray(q_cmd),
        q_act=q_act_arr,
        dq_cmd=np.asarray(dq_cmd),
        dq_act=dq_act_arr,
        tau=np.asarray(taus),
        joints=joint_names(model),
    )


def simulate_battery(
    model: mujoco.MjModel,
    trajectories: Sequence[Trajectory],
    controller: PDController,
    **kwargs,
) -> list[RolloutLog]:
    data = mujoco.MjData(model)
    return [simulate(model, tr, controller, data=data, **kwargs) for tr in trajectories]


def logs_to_index(logs: Sequence[RolloutLog]) -> dict[str, RolloutLog]:
    return {log.name: log for log in logs}
