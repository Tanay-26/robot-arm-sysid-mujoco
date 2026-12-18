import numpy as np
import pytest

from sysid import model as M
from sysid.config import Config
from sysid.controller import PDController
from sysid.trajectories import make_trajectory


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config()


@pytest.fixture(scope="session")
def arm(cfg):
    return M.load_model(cfg.xml)


@pytest.fixture
def fresh_arm(cfg):
    """A private copy - tests that mutate parameters must not leak into others."""
    return M.load_model(cfg.xml)


@pytest.fixture(scope="session")
def controller(cfg, arm):
    return PDController.from_config(cfg.controller, arm.nv, nominal_model=M.load_model(cfg.xml))


@pytest.fixture(scope="session")
def short_trajectory(cfg, arm):
    return make_trajectory(
        kind="multisine",
        seed=0,
        n_joints=arm.nv,
        limits=np.array(arm.jnt_range, dtype=float),
        duration=0.5,
        control_hz=cfg.trajectory.control_hz,
        amplitude=0.2,
    )
