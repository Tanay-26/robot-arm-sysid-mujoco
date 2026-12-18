import mujoco
import numpy as np
import pytest

from sysid import model as M
from sysid.config import ControllerConfig
from sysid.controller import PDController


def test_gain_validation(arm):
    bad = ControllerConfig(kp=[1, 2], kd=[1, 2])
    with pytest.raises(ValueError, match="must have 7 entries"):
        PDController.from_config(bad, arm.nv, nominal_model=arm)
    neg = ControllerConfig(kp=[-1] * 7, kd=[1] * 7)
    with pytest.raises(ValueError, match="non-negative"):
        PDController.from_config(neg, arm.nv, nominal_model=arm)


def test_gravity_compensation_requires_model():
    with pytest.raises(ValueError, match="requires a nominal_model"):
        PDController(kp=np.ones(7), kd=np.ones(7), gravity_compensation=True)


def test_torque_is_clamped(arm):
    ctrl = PDController(kp=np.full(7, 1e6), kd=np.zeros(7), torque_limit=5.0,
                        gravity_compensation=False)
    data = mujoco.MjData(arm)
    tau = ctrl.compute(data, data.qpos + 10.0, np.zeros(7))
    assert np.all(np.abs(tau) <= 5.0 + 1e-9)


def _home(arm):
    """Mid-range posture - the zero vector is outside joint4's range."""
    limits = np.array(arm.jnt_range, dtype=float)
    return 0.5 * (limits[:, 0] + limits[:, 1])


def test_feedforward_holds_the_arm_static(cfg, arm):
    """With gravity compensation and zero error the arm should barely move."""
    ctrl = PDController.from_config(cfg.controller, arm.nv, nominal_model=M.load_model(cfg.xml))
    data = mujoco.MjData(arm)
    q0 = _home(arm)
    data.qpos[:] = q0
    mujoco.mj_forward(arm, data)
    for _ in range(250):
        data.ctrl[:] = ctrl.compute(data, q0, np.zeros(7))
        mujoco.mj_step(arm, data)
    assert np.max(np.abs(data.qpos - q0)) < 2e-2


def test_without_feedforward_the_arm_sags(cfg, arm):
    ctrl = PDController(kp=np.asarray(cfg.controller.kp, float) * 0.02,
                        kd=np.asarray(cfg.controller.kd, float) * 0.02,
                        gravity_compensation=False)
    data = mujoco.MjData(arm)
    q0 = _home(arm)
    data.qpos[:] = q0
    mujoco.mj_forward(arm, data)
    for _ in range(250):
        data.ctrl[:] = ctrl.compute(data, q0, np.zeros(7))
        mujoco.mj_step(arm, data)
    assert np.max(np.abs(data.qpos - q0)) > 2e-2
