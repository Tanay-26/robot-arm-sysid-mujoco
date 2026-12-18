"""The decisive test: can the optimiser recover known parameters?"""
import numpy as np
import pytest
from scipy.optimize import least_squares

from sysid import model as M
from sysid.config import Config, OptimConfig
from sysid.identify import _robust_cost, identify
from sysid.rollout import simulate
from sysid.trajectories import build_battery


@pytest.fixture(scope="module")
def tiny_problem():
    """Two parameter groups, two short rollouts - a few seconds to solve."""
    cfg = Config()
    cfg.optim = OptimConfig(verbose=0, max_nfev=80, shooting_window=10)
    groups = ("damping", "armature")
    nominal = M.load_model(cfg.xml)
    theta_nom = M.get_parameters(nominal, groups)
    theta_true = theta_nom * np.exp(
        np.random.default_rng(11).uniform(-0.4, 0.4, theta_nom.shape)
    )
    real = M.load_model(cfg.xml)
    M.set_parameters(real, theta_true, groups)

    from sysid.pipeline import build_controller

    ctrl = build_controller(cfg, nominal.nv)
    trajs = build_battery(
        ["multisine", "step"], [0, 1], nominal.nv,
        np.array(nominal.jnt_range, dtype=float), 1.0, 100.0, 0.25,
    )
    measured = [simulate(real, t, ctrl, log_hz=50.0) for t in trajs]
    return cfg, groups, theta_nom, theta_true, ctrl, trajs, measured


def test_recovers_known_parameters(tiny_problem):
    cfg, groups, theta_nom, theta_true, ctrl, trajs, measured = tiny_problem
    cand = M.load_model(cfg.xml)
    result, residual = identify(
        model=cand, groups=groups, trajectories=trajs, measurements=measured,
        controller=ctrl, log_hz=50.0, optim_cfg=cfg.optim, theta_true=theta_true,
    )
    rel = np.abs((result.theta_hat - theta_true) / theta_true)
    assert result.cost < result.cost_initial * 1e-2
    assert np.median(rel) < 0.05, f"median relative error {np.median(rel):.3f}"
    # the model is left holding the identified parameters
    assert np.allclose(M.get_parameters(cand, groups), result.theta_hat)
    assert len(result.cost_history) == residual.n_calls


def test_result_serialises(tiny_problem):
    cfg, groups, theta_nom, theta_true, ctrl, trajs, measured = tiny_problem
    cand = M.load_model(cfg.xml)
    cfg.optim.max_nfev = 4
    result, _ = identify(
        model=cand, groups=groups, trajectories=trajs, measurements=measured,
        controller=ctrl, log_hz=50.0, optim_cfg=cfg.optim, theta_true=theta_true,
    )
    d = result.to_dict()
    assert set(d) >= {"theta_hat", "theta_true", "cost", "cost_initial", "n_fev", "message"}
    assert len(d["theta_hat"]) == 14


def test_residual_length_checks(tiny_problem):
    from sysid.identify import ResidualFunction

    cfg, groups, theta_nom, theta_true, ctrl, trajs, measured = tiny_problem
    with pytest.raises(ValueError, match="one measurement log per trajectory"):
        ResidualFunction(
            model=M.load_model(cfg.xml), groups=groups, trajectories=trajs,
            measurements=measured[:1], controller=ctrl, log_hz=50.0,
            scale=np.ones(14),
        )


@pytest.mark.parametrize("loss", ["linear", "soft_l1", "huber", "cauchy", "arctan"])
def test_robust_cost_matches_scipy(loss):
    """_robust_cost must reproduce what least_squares reports, or the
    'cost before' number in the report would be meaningless."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(40, 3))
    b = rng.normal(size=40)
    x0 = np.zeros(3)
    sol = least_squares(lambda x: A @ x - b, x0, loss=loss, f_scale=0.5, max_nfev=1)
    assert _robust_cost(A @ x0 - b, loss, 0.5) == pytest.approx(sol.cost, rel=1e-9)


def test_robust_cost_rejects_unknown_loss():
    with pytest.raises(ValueError, match="unsupported loss"):
        _robust_cost(np.ones(3), "quadratic", 1.0)
