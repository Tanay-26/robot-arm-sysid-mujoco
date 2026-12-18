import pytest

from sysid.config import Config


def test_defaults_are_coherent():
    cfg = Config()
    assert len(cfg.controller.kp) == len(cfg.controller.kd) == 7
    assert cfg.trajectory.log_hz <= cfg.trajectory.control_hz
    assert cfg.model.bound_lo < 1.0 < cfg.model.bound_hi


def test_from_dict_rejects_unknown_section():
    with pytest.raises(ValueError, match="unknown config section"):
        Config.from_dict({"nope": {}})


def test_from_dict_rejects_unknown_key():
    with pytest.raises(ValueError, match="unknown key"):
        Config.from_dict({"optim": {"learning_rate": 0.1}})


def test_yaml_round_trip(tmp_path):
    cfg = Config()
    cfg.trajectory.duration = 1.25
    path = tmp_path / "c.yaml"
    cfg.dump(path)
    assert Config.from_yaml(path).trajectory.duration == 1.25


def test_from_yaml_none_gives_defaults():
    assert Config.from_yaml(None).to_dict() == Config().to_dict()
