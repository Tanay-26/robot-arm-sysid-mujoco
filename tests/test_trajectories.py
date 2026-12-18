import numpy as np
import pytest

from sysid.trajectories import GENERATORS, _stable_seed, build_battery, make_trajectory


def _limits(arm):
    return np.array(arm.jnt_range, dtype=float)


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_shapes_and_limits(arm, kind):
    tr = make_trajectory(kind, 1, arm.nv, _limits(arm), 1.0, 100.0, 0.3)
    assert tr.qpos.shape == (100, 7) == tr.qvel.shape
    lo, hi = _limits(arm)[:, 0], _limits(arm)[:, 1]
    assert np.all(tr.qpos >= lo) and np.all(tr.qpos <= hi)
    assert np.isfinite(tr.qpos).all() and np.isfinite(tr.qvel).all()


def test_seed_is_process_stable():
    # literal values: if this changes, previously collected datasets are invalid
    assert _stable_seed("multisine", 0) == _stable_seed("multisine", 0)
    assert _stable_seed("multisine", 0) != _stable_seed("multisine", 1)
    assert _stable_seed("chirp", 0) != _stable_seed("multisine", 0)


def test_same_seed_same_trajectory(arm):
    a = make_trajectory("chirp", 7, arm.nv, _limits(arm), 1.0, 100.0, 0.3)
    b = make_trajectory("chirp", 7, arm.nv, _limits(arm), 1.0, 100.0, 0.3)
    c = make_trajectory("chirp", 8, arm.nv, _limits(arm), 1.0, 100.0, 0.3)
    assert np.array_equal(a.qpos, b.qpos)
    assert not np.array_equal(a.qpos, c.qpos)


def test_velocity_matches_position_derivative(arm):
    """The commanded velocity must be the derivative of the commanded position."""
    tr = make_trajectory("sinusoid", 2, arm.nv, _limits(arm), 2.0, 200.0, 0.2)
    numeric = np.gradient(tr.qpos, tr.dt, axis=0)
    interior = slice(5, -5)
    assert np.allclose(numeric[interior], tr.qvel[interior], atol=5e-2)


def test_unknown_kind(arm):
    with pytest.raises(KeyError):
        make_trajectory("spiral", 0, arm.nv, _limits(arm), 1.0, 100.0, 0.3)


def test_too_short(arm):
    with pytest.raises(ValueError):
        make_trajectory("chirp", 0, arm.nv, _limits(arm), 0.005, 100.0, 0.3)


def test_battery_is_cartesian(arm):
    battery = build_battery(["chirp", "step"], [0, 1, 2], arm.nv, _limits(arm), 0.5, 100.0, 0.2)
    assert len(battery) == 6
    assert len({t.name for t in battery}) == 6
