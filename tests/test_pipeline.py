"""End-to-end: the `sysid run` stages on the fast smoke-test config."""
import json

import numpy as np
import pytest

from sysid.cli import main
from sysid.config import Config
from sysid.pipeline import collect, load_dataset, run_experiment


@pytest.fixture(scope="module")
def fast_cfg_path():
    return str(Config().resolve("configs/fast.yaml"))


def _cfg(tmp_path, fast_cfg_path):
    cfg = Config.from_yaml(fast_cfg_path)
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.results_dir = str(tmp_path / "results")
    return cfg


def test_collect_writes_a_reloadable_dataset(tmp_path, fast_cfg_path):
    cfg = _cfg(tmp_path, fast_cfg_path)
    ds = collect(cfg, verbose=False)
    # 2 trajectory kinds x 2 train seeds, x 1 held-out seed
    assert ds.n_train == 4 and ds.n_test == 2
    assert (cfg.data / "ground_truth.json").exists()
    assert (cfg.data / "manifest.json").exists()
    assert (cfg.data / "sample_rollout.csv").exists()

    again = load_dataset(cfg)
    assert np.allclose(again.train_logs[0].q_act, ds.train_logs[0].q_act)
    assert np.allclose(again.theta_true, ds.theta_true)


def test_load_rejects_a_changed_config(tmp_path, fast_cfg_path):
    cfg = _cfg(tmp_path, fast_cfg_path)
    collect(cfg, verbose=False)
    cfg.trajectory.amplitude *= 2.0          # commands no longer match the logs
    with pytest.raises(ValueError, match="re-run `sysid collect`"):
        load_dataset(cfg)


def test_load_without_data_is_explicit(tmp_path, fast_cfg_path):
    cfg = _cfg(tmp_path, fast_cfg_path)
    with pytest.raises(FileNotFoundError, match="sysid collect"):
        load_dataset(cfg)


def test_identification_beats_the_nominal_model(tmp_path, fast_cfg_path):
    cfg = _cfg(tmp_path, fast_cfg_path)
    ds = collect(cfg, verbose=False)
    result = run_experiment(cfg, ds, verbose=False)
    cmp_ = result.comparison_test
    assert cmp_.after.overall_rmse < cmp_.before.overall_rmse
    assert cmp_.overall_improvement_pct() > 50.0
    assert result.worst_joint in [j.joint for j in cmp_.after.per_joint]
    assert len(result.recovery_rows) == len(result.labels)
    s = result.recovery_summary
    assert (
        s["median_abs_rel_err_identified_pct"] < s["median_abs_rel_err_nominal_pct"]
    )


def test_cli_run_produces_every_artefact(tmp_path, fast_cfg_path):
    data_dir, results_dir = tmp_path / "d", tmp_path / "r"
    code = main(["run", "-c", fast_cfg_path, "--data-dir", str(data_dir),
                 "--results-dir", str(results_dir), "-q"])
    assert code == 0
    for name in ("metrics.json", "summary.md", "report.html", "config_used.yaml"):
        assert (results_dir / name).exists(), name
    figures = list((results_dir / "figures").glob("*.png"))
    assert len(figures) >= 5
    metrics = json.loads((results_dir / "metrics.json").read_text())
    assert metrics["test"]["overall_improvement_pct"] > 50.0
    html = (results_dir / "report.html").read_text()
    assert "data:image/png;base64," in html
    assert "Per-joint position error" in html


def test_cli_info(capsys, fast_cfg_path):
    assert main(["info", "-c", fast_cfg_path]) == 0
    out = capsys.readouterr().out
    assert "joints" in out and "parameters" in out


def test_cli_reports_a_missing_dataset(tmp_path, fast_cfg_path):
    with pytest.raises(SystemExit) as exc:
        main(["identify", "-c", fast_cfg_path, "--data-dir", str(tmp_path / "nope")])
    assert exc.value.code == 2
