"""End-to-end stages: collect -> identify -> evaluate -> report.

The experiment is a *simulation study*: a second copy of the same MJCF with a
hidden, perturbed parameter vector plays the role of the real robot.  That is
what makes the headline claim checkable - with a physical arm you can measure
tracking error but you can never score parameter recovery, because nobody knows
the true link inertias.

Everything the real-hardware path would need is isolated in :func:`collect`:
swap it for a logger that replays commands on a physical arm and writes the
same ``RolloutLog`` npz files, and the rest of the pipeline is unchanged.
"""
from __future__ import annotations

import json
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np

from . import __version__
from . import model as M
from .config import Config
from .controller import PDController
from .identify import IdentificationResult, identify
from .metrics import (
    Comparison,
    ErrorReport,
    parameter_recovery,
    position_error,
    summarise_recovery,
    tracking_error,
)
from .rollout import RolloutLog, simulate
from .trajectories import Trajectory, build_battery

GROUND_TRUTH_FILE = "ground_truth.json"
MANIFEST_FILE = "manifest.json"


# --------------------------------------------------------------------- types
@dataclass
class Dataset:
    """Measured rollouts plus the trajectories that produced them."""

    train_trajectories: list[Trajectory]
    test_trajectories: list[Trajectory]
    train_logs: list[RolloutLog]
    test_logs: list[RolloutLog]
    theta_true: np.ndarray | None
    groups: tuple[str, ...]

    @property
    def n_train(self) -> int:
        return len(self.train_logs)

    @property
    def n_test(self) -> int:
        return len(self.test_logs)


# ------------------------------------------------------------------ helpers
def build_controller(cfg: Config, n_joints: int) -> PDController:
    """PD law whose feed-forward uses the nominal (CAD) model."""
    return PDController.from_config(
        cfg.controller, n_joints, nominal_model=M.load_model(cfg.xml)
    )


def make_trajectories(cfg: Config, model: mujoco.MjModel) -> tuple[list[Trajectory], list[Trajectory]]:
    """Train and test batteries; test seeds never overlap train seeds."""
    limits = np.array(model.jnt_range, dtype=float)
    base = cfg.trajectory.seed
    train_seeds = [base + i for i in range(cfg.trajectory.n_train_seeds)]
    test_seeds = [base + 1000 + i for i in range(cfg.trajectory.n_test_seeds)]
    kw = dict(
        n_joints=model.nv,
        limits=limits,
        duration=cfg.trajectory.duration,
        control_hz=cfg.trajectory.control_hz,
        amplitude=cfg.trajectory.amplitude,
    )
    return (
        build_battery(cfg.trajectory.kinds, train_seeds, **kw),
        build_battery(cfg.trajectory.kinds, test_seeds, **kw),
    )


def _simulate_set(
    model: mujoco.MjModel,
    trajs: Sequence[Trajectory],
    controller: PDController,
    cfg: Config,
    noise_rng: np.random.Generator | None = None,
) -> list[RolloutLog]:
    data = mujoco.MjData(model)
    return [
        simulate(
            model,
            tr,
            controller,
            log_hz=cfg.trajectory.log_hz,
            data=data,
            noise_rng=noise_rng,
            position_noise=cfg.noise.position_std if noise_rng is not None else 0.0,
            velocity_noise=cfg.noise.velocity_std if noise_rng is not None else 0.0,
        )
        for tr in trajs
    ]


# ------------------------------------------------------------------- stage 1
def collect(cfg: Config, verbose: bool = True) -> Dataset:
    """Drive the hidden 'real' plant and log commanded vs achieved states."""
    nominal = M.load_model(cfg.xml)
    groups = M.validate_groups(cfg.model.parameters)
    theta_nominal = M.get_parameters(nominal, groups)

    rng = np.random.default_rng(cfg.trajectory.seed)
    theta_true = M.perturb_parameters(theta_nominal, rng, cfg.model.perturbation)

    real = M.load_model(cfg.xml)
    M.set_parameters(real, theta_true, groups)

    controller = build_controller(cfg, nominal.nv)
    train_trajs, test_trajs = make_trajectories(cfg, nominal)

    noise_rng = np.random.default_rng(cfg.trajectory.seed + 9_999)
    t0 = time.time()
    train_logs = _simulate_set(real, train_trajs, controller, cfg, noise_rng)
    test_logs = _simulate_set(real, test_trajs, controller, cfg, noise_rng)
    elapsed = time.time() - t0

    data_dir = cfg.data
    (data_dir / "train").mkdir(parents=True, exist_ok=True)
    (data_dir / "test").mkdir(parents=True, exist_ok=True)
    for split, logs in (("train", train_logs), ("test", test_logs)):
        for log in logs:
            log.to_npz(data_dir / split / f"{log.name}.npz")
    # one human-readable sample so the data format is inspectable
    train_logs[0].to_csv(data_dir / "sample_rollout.csv")

    labels = [f"{g}/{j}" for g in groups for j in M.joint_names(nominal)]
    (data_dir / GROUND_TRUTH_FILE).write_text(
        json.dumps(
            {
                "groups": list(groups),
                "labels": labels,
                "theta_nominal": theta_nominal.tolist(),
                "theta_true": theta_true.tolist(),
                "note": "simulation study: this is the hidden plant, never read by the identifier",
            },
            indent=2,
        )
    )
    (data_dir / MANIFEST_FILE).write_text(
        json.dumps(
            {
                "sysid_version": __version__,
                "mujoco_version": mujoco.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "n_train": len(train_logs),
                "n_test": len(test_logs),
                "samples_per_rollout": int(train_logs[0].q_act.shape[0]),
                "collect_seconds": elapsed,
                "config": cfg.to_dict(),
            },
            indent=2,
        )
    )
    cfg.dump(data_dir / "config_used.yaml")

    if verbose:
        track = tracking_error(train_logs, "real plant")
        print(
            f"[collect] {len(train_logs)} train + {len(test_logs)} test rollouts, "
            f"{train_logs[0].q_act.shape[0]} samples each, {elapsed:.2f}s"
        )
        print(f"[collect] mean commanded-vs-achieved RMSE: {track.overall_rmse:.4f} rad")
        print(f"[collect] wrote {data_dir}")

    return Dataset(
        train_trajectories=train_trajs,
        test_trajectories=test_trajs,
        train_logs=train_logs,
        test_logs=test_logs,
        theta_true=theta_true,
        groups=groups,
    )


def load_dataset(cfg: Config) -> Dataset:
    """Re-open a previously collected dataset (trajectories are regenerated)."""
    data_dir = cfg.data
    if not (data_dir / GROUND_TRUTH_FILE).exists():
        raise FileNotFoundError(
            f"no dataset in {data_dir} - run `sysid collect` (or `sysid run`) first"
        )
    gt = json.loads((data_dir / GROUND_TRUTH_FILE).read_text())
    groups = M.validate_groups(gt["groups"])
    nominal = M.load_model(cfg.xml)
    train_trajs, test_trajs = make_trajectories(cfg, nominal)

    def _load(split: str, trajs: Sequence[Trajectory]) -> list[RolloutLog]:
        logs = []
        for tr in trajs:
            path = data_dir / split / f"{tr.name}.npz"
            if not path.exists():
                raise FileNotFoundError(
                    f"missing rollout {path}; config and dataset disagree - re-collect"
                )
            log = RolloutLog.from_npz(path)
            # guard against a config that no longer matches the stored data:
            # the commands in the log must be the ones we just regenerated
            n = min(log.q_cmd.shape[0], tr.qpos.shape[0])
            decim = max(int(round(log.dt / tr.dt)), 1)
            if not np.allclose(log.q_cmd[:n], tr.qpos[: n * decim : decim][:n], atol=1e-9):
                raise ValueError(
                    f"stored rollout {path.name} does not match the regenerated "
                    "trajectory - the config changed since collection; re-run `sysid collect`"
                )
            logs.append(log)
        return logs

    return Dataset(
        train_trajectories=list(train_trajs),
        test_trajectories=list(test_trajs),
        train_logs=_load("train", train_trajs),
        test_logs=_load("test", test_trajs),
        theta_true=np.asarray(gt["theta_true"], dtype=float),
        groups=groups,
    )


# ------------------------------------------------------------- stages 2 + 3
@dataclass
class ExperimentResult:
    """Everything the report stage needs."""

    config: Config
    identification: IdentificationResult
    comparison_test: Comparison
    comparison_train: Comparison
    tracking: ErrorReport
    recovery_rows: list[dict[str, object]]
    recovery_summary: dict[str, float]
    labels: list[str]
    measured_test: list[RolloutLog]
    sim_before: list[RolloutLog]
    sim_after: list[RolloutLog]
    worst_joint: str
    worst_joint_index: int

    def to_dict(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "identification": self.identification.to_dict(),
            "labels": self.labels,
            "test": self.comparison_test.to_dict(),
            "train": self.comparison_train.to_dict(),
            "tracking_error_real_plant": self.tracking.to_dict(),
            "parameter_recovery": self.recovery_rows,
            "parameter_recovery_summary": self.recovery_summary,
            "worst_joint_after": self.worst_joint,
        }


def run_experiment(cfg: Config, dataset: Dataset, verbose: bool = True) -> ExperimentResult:
    """Identify on the training rollouts, then score on held-out ones."""
    nominal = M.load_model(cfg.xml)
    groups = dataset.groups
    controller = build_controller(cfg, nominal.nv)
    joints = M.joint_names(nominal)
    labels = [f"{g}/{j}" for g in groups for j in joints]

    # --- before: the nominal (CAD) model, free-running on every rollout
    before_model = M.load_model(cfg.xml)
    sim_before_test = _simulate_set(before_model, dataset.test_trajectories, controller, cfg)
    sim_before_train = _simulate_set(before_model, dataset.train_trajectories, controller, cfg)
    before_test = position_error(sim_before_test, dataset.test_logs, "nominal (test)")
    before_train = position_error(sim_before_train, dataset.train_logs, "nominal (train)")

    # --- identify on the training split only
    cand = M.load_model(cfg.xml)
    rng = np.random.default_rng(cfg.trajectory.seed + 4242)
    result, _ = identify(
        model=cand,
        groups=groups,
        trajectories=dataset.train_trajectories,
        measurements=dataset.train_logs,
        controller=controller,
        log_hz=cfg.trajectory.log_hz,
        optim_cfg=cfg.optim,
        theta_true=dataset.theta_true,
        bound_lo=cfg.model.bound_lo,
        bound_hi=cfg.model.bound_hi,
        rng=rng,
    )

    # --- after: identified model, free-running (no shooting) on both splits
    sim_after_test = _simulate_set(cand, dataset.test_trajectories, controller, cfg)
    sim_after_train = _simulate_set(cand, dataset.train_trajectories, controller, cfg)
    after_test = position_error(sim_after_test, dataset.test_logs, "identified (test)")
    after_train = position_error(sim_after_train, dataset.train_logs, "identified (train)")

    cmp_test = Comparison(before=before_test, after=after_test)
    cmp_train = Comparison(before=before_train, after=after_train)

    rows: list[dict[str, object]] = []
    summary: dict[str, float] = {}
    if dataset.theta_true is not None:
        rows = parameter_recovery(
            result.theta_hat, dataset.theta_true, result.theta_nominal, labels
        )
        summary = summarise_recovery(rows)

    worst = cmp_test.after.worst_joints(1)[0].joint
    worst_idx = joints.index(worst)

    if verbose:
        print(
            f"[identify] {result.n_fev} residual evaluations in {result.elapsed_s:.1f}s "
            f"({result.message})"
        )
        print(
            f"[identify] cost {result.cost_initial:.4g} -> {result.cost:.4g} "
            f"({100 * (1 - result.cost / max(result.cost_initial, 1e-30)):.1f}% reduction)"
        )
        print(
            f"[evaluate] held-out position RMSE {cmp_test.before.overall_rmse:.5f} -> "
            f"{cmp_test.after.overall_rmse:.5f} rad "
            f"({cmp_test.overall_improvement_pct():.1f}% better)"
        )
        if summary:
            print(
                f"[evaluate] median |parameter error| "
                f"{summary['median_abs_rel_err_nominal_pct']:.1f}% -> "
                f"{summary['median_abs_rel_err_identified_pct']:.1f}%"
            )
        print(f"[evaluate] worst-fitting joints after identification: {cmp_test.worst_after()}")

    return ExperimentResult(
        config=cfg,
        identification=result,
        comparison_test=cmp_test,
        comparison_train=cmp_train,
        tracking=tracking_error(dataset.test_logs, "real plant (test)"),
        recovery_rows=rows,
        recovery_summary=summary,
        labels=labels,
        measured_test=dataset.test_logs,
        sim_before=sim_before_test,
        sim_after=sim_after_test,
        worst_joint=worst,
        worst_joint_index=worst_idx,
    )
