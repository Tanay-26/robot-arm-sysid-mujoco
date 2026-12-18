import numpy as np
import pytest

from sysid import model as M


def test_model_shape(arm):
    assert arm.nq == arm.nv == arm.nu == 7
    assert len(M.joint_names(arm)) == 7


def test_parameter_round_trip(fresh_arm):
    groups = ("damping", "frictionloss", "armature", "mass")
    theta = M.get_parameters(fresh_arm, groups)
    assert theta.size == 28
    target = theta * 1.7
    M.set_parameters(fresh_arm, target, groups)
    assert np.allclose(M.get_parameters(fresh_arm, groups), target)


def test_mass_change_rescales_inertia(fresh_arm):
    bodies = [fresh_arm.jnt_bodyid[j] for j in range(fresh_arm.njnt)]
    before = np.array(fresh_arm.body_inertia[bodies])
    theta = M.get_parameters(fresh_arm, ("mass",))
    M.set_parameters(fresh_arm, theta * 2.0, ("mass",))
    after = np.array(fresh_arm.body_inertia[bodies])
    assert np.allclose(after, before * 2.0)


def test_unknown_group_rejected(arm):
    with pytest.raises(M.UnknownParameterGroup):
        M.get_parameters(arm, ("stiffness",))
    with pytest.raises(M.UnknownParameterGroup):
        M.validate_groups(("damping", "damping"))
    with pytest.raises(M.UnknownParameterGroup):
        M.validate_groups(())


def test_wrong_length_theta_rejected(fresh_arm):
    with pytest.raises(ValueError, match="theta has"):
        M.set_parameters(fresh_arm, np.ones(5), ("damping",))


def test_set_parameters_clamps_negatives(fresh_arm):
    M.set_parameters(fresh_arm, -np.ones(7), ("damping",))
    assert np.all(M.get_parameters(fresh_arm, ("damping",)) > 0)


def test_perturbation_is_positive_and_bounded():
    rng = np.random.default_rng(0)
    nominal = np.array([1.0, 0.2, 0.05] * 7)
    out = M.perturb_parameters(nominal, rng, scale=0.6)
    ratio = out / nominal
    assert np.all(out > 0)
    assert np.all(ratio >= np.exp(-0.6) - 1e-12)
    assert np.all(ratio <= np.exp(0.6) + 1e-12)


def test_bounds_bracket_nominal():
    nominal = np.array([1.0, 0.2, 0.05])
    lo, hi = M.parameter_bounds(nominal, 0.15, 6.0)
    assert np.all(lo < nominal) and np.all(nominal < hi)


def test_missing_xml():
    with pytest.raises(FileNotFoundError):
        M.load_model("does/not/exist.xml")
