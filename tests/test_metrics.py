import numpy as np
import pytest

from sysid.metrics import (
    Comparison,
    parameter_recovery,
    position_error,
    summarise_recovery,
    tracking_error,
)
from sysid.rollout import RolloutLog


def _log(q_act, q_cmd=None, name=("multisine", 0)):
    q_act = np.asarray(q_act, dtype=float)
    q_cmd = q_act if q_cmd is None else np.asarray(q_cmd, dtype=float)
    zeros = np.zeros_like(q_act)
    return RolloutLog(
        kind=name[0], seed=name[1], dt=0.02,
        t=np.arange(q_act.shape[0]) * 0.02,
        q_cmd=q_cmd, q_act=q_act, dq_cmd=zeros, dq_act=zeros, tau=zeros,
        joints=[f"j{i + 1}" for i in range(q_act.shape[1])],
    )


def test_position_error_math():
    meas = _log(np.zeros((4, 2)))
    sim = _log(np.array([[0.1, -0.2]] * 4))
    rep = position_error([sim], [meas], "x")
    assert rep.per_joint[0].rmse == pytest.approx(0.1)
    assert rep.per_joint[1].mae == pytest.approx(0.2)
    assert rep.per_joint[1].max_abs == pytest.approx(0.2)
    assert rep.overall_rmse == pytest.approx(np.sqrt((0.01 + 0.04) / 2))
    assert rep.worst_joints(1)[0].joint == "j2"


def test_tracking_error_uses_command():
    log = _log(q_act=np.zeros((3, 2)), q_cmd=np.full((3, 2), 0.05))
    rep = tracking_error([log], "t")
    assert rep.overall_rmse == pytest.approx(0.05)


def test_mismatched_inputs_rejected():
    a = _log(np.zeros((4, 2)))
    b = _log(np.zeros((4, 2)), name=("chirp", 1))
    with pytest.raises(ValueError, match="rollout mismatch"):
        position_error([a], [b], "x")
    with pytest.raises(ValueError, match="counts differ"):
        position_error([a, a], [a], "x")
    with pytest.raises(ValueError, match="no rollouts"):
        position_error([], [], "x")


def test_comparison_improvement():
    meas = _log(np.zeros((4, 2)))
    worse = _log(np.full((4, 2), 0.2))
    better = _log(np.full((4, 2), 0.02))
    cmp_ = Comparison(
        before=position_error([worse], [meas], "before"),
        after=position_error([better], [meas], "after"),
    )
    assert cmp_.overall_improvement_pct() == pytest.approx(90.0)
    assert np.allclose(cmp_.improvement_pct(), 90.0)
    assert len(cmp_.table()) == 2
    assert set(cmp_.to_dict()) >= {"before", "after", "per_joint_table"}


def test_parameter_recovery_table():
    rows = parameter_recovery(
        theta_hat=np.array([1.1, 0.5]),
        theta_true=np.array([1.0, 1.0]),
        theta_nominal=np.array([2.0, 2.0]),
        labels=["a", "b"],
    )
    assert rows[0]["identified_rel_err_pct"] == pytest.approx(10.0)
    assert rows[1]["identified_rel_err_pct"] == pytest.approx(-50.0)
    s = summarise_recovery(rows)
    assert s["mean_abs_rel_err_identified_pct"] == pytest.approx(30.0)
    assert s["mean_abs_rel_err_nominal_pct"] == pytest.approx(100.0)
