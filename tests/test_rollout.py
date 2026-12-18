import numpy as np
import pytest

from sysid import model as M
from sysid.rollout import RolloutLog, simulate


def _run(arm, traj, ctrl, **kw):
    return simulate(arm, traj, ctrl, log_hz=50.0, **kw)


def test_shapes_and_decimation(arm, short_trajectory, controller):
    log = _run(arm, short_trajectory, controller)
    # 0.5 s at 100 Hz control, logged at 50 Hz -> 25 samples
    assert log.q_act.shape == (25, 7)
    assert log.q_cmd.shape == log.q_act.shape == log.tau.shape
    assert np.isclose(log.dt, 0.02)
    assert log.joints == M.joint_names(arm)


def test_deterministic(arm, short_trajectory, controller):
    a = _run(arm, short_trajectory, controller)
    b = _run(arm, short_trajectory, controller)
    assert np.array_equal(a.q_act, b.q_act)


def test_noise_is_applied(arm, short_trajectory, controller):
    clean = _run(arm, short_trajectory, controller)
    noisy = _run(arm, short_trajectory, controller,
                 noise_rng=np.random.default_rng(0), position_noise=1e-3)
    assert not np.array_equal(clean.q_act, noisy.q_act)
    assert np.std(noisy.q_act - clean.q_act) == pytest.approx(1e-3, rel=0.4)


def test_npz_round_trip(arm, short_trajectory, controller, tmp_path):
    log = _run(arm, short_trajectory, controller)
    path = tmp_path / "r.npz"
    log.to_npz(path)
    back = RolloutLog.from_npz(path)
    assert back.name == log.name and back.joints == log.joints
    assert np.allclose(back.q_act, log.q_act)
    assert back.dt == log.dt


def test_csv_has_a_row_per_sample(arm, short_trajectory, controller, tmp_path):
    log = _run(arm, short_trajectory, controller)
    path = tmp_path / "r.csv"
    log.to_csv(path)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == log.t.size + 1
    assert lines[0].startswith("t,q_cmd:joint1")


def test_restart_requires_reference(arm, short_trajectory, controller):
    with pytest.raises(ValueError, match="requires a reference"):
        simulate(arm, short_trajectory, controller, restart_every=5)


def test_shooting_tracks_a_different_plant_better(cfg, arm, short_trajectory, controller):
    """Short shooting arcs must stay closer to the measurement than free running."""
    other = M.load_model(cfg.xml)
    theta = M.get_parameters(other, ("damping", "armature"))
    M.set_parameters(other, theta * 2.5, ("damping", "armature"))
    measured = _run(other, short_trajectory, controller)

    free = _run(arm, short_trajectory, controller)
    shot = simulate(arm, short_trajectory, controller, reference=measured, restart_every=5)

    free_err = np.sqrt(np.mean((free.q_act - measured.q_act) ** 2))
    shot_err = np.sqrt(np.mean((shot.q_act - measured.q_act) ** 2))
    assert shot_err < free_err
    assert shot.q_act.shape == measured.q_act.shape


def test_tracking_error_is_command_minus_achieved(arm, short_trajectory, controller):
    log = _run(arm, short_trajectory, controller)
    assert np.allclose(log.tracking_error(), log.q_cmd - log.q_act)
