"""Figures for the identification report.

Design rules applied throughout (kept deliberately strict so every figure in
the report reads as one system):

* at most three categorical hues per figure, always assigned in the same order
  (blue = measured / reference, orange = nominal, aqua = identified);
* one y-axis per figure, never a second scale;
* recessive grid and axes, text in neutral ink rather than the series colour;
* a legend whenever two or more series share a panel.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk, never shown
import matplotlib.pyplot as plt
import numpy as np

from .metrics import Comparison
from .rollout import RolloutLog

# --- palette ---------------------------------------------------------------
SERIES = ("#257de0", "#f47230", "#00b894")   # blue / orange / aqua
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
SURFACE = "#ffffff"

_STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": TEXT_PRIMARY,
    "lines.linewidth": 2.0,
    "font.size": 10,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
}


def apply_style() -> None:
    plt.rcParams.update(_STYLE)


def _despine(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def per_joint_error(comparison: Comparison, path: Path, unit: str = "rad") -> Path:
    """Grouped bars: per-joint simulation RMSE before vs after identification."""
    apply_style()
    rows = comparison.table()
    joints = [r["joint"] for r in rows]
    before = np.array([r["rmse_before"] for r in rows])
    after = np.array([r["rmse_after"] for r in rows])
    x = np.arange(len(joints))
    w = 0.38

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - w / 2, before, w, label="Nominal model", color=SERIES[1],
           edgecolor=SURFACE, linewidth=2)
    ax.bar(x + w / 2, after, w, label="Identified model", color=SERIES[2],
           edgecolor=SURFACE, linewidth=2)
    ax.set_yscale("log")
    ax.set_xticks(x, joints)
    ax.set_ylabel(f"position RMSE [{unit}], log scale")
    ax.set_title("Per-joint simulation error on held-out trajectories")
    for xi, (b, a, r) in enumerate(zip(before, after, rows, strict=True)):
        ax.annotate(
            f"-{r['improvement_pct']:.0f}%",
            (xi, max(b, a)),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    ax.legend(loc="upper right", ncols=2)
    ax.grid(axis="x", visible=False)
    _despine(ax)
    return _save(fig, path)


def trajectory_overlay(
    measured: RolloutLog,
    sim_before: RolloutLog,
    sim_after: RolloutLog,
    joint_index: int,
    path: Path,
) -> Path:
    """Measured vs nominal-sim vs identified-sim for one joint, plus residuals."""
    apply_style()
    name = (measured.joints or [f"j{joint_index+1}"])[joint_index]
    t = measured.t
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9, 5.4), sharex=True, height_ratios=[2.1, 1]
    )
    # the identified curve sits on top of the measurement, so the measurement is
    # drawn as a wide translucent band - otherwise it is invisible under it
    ax.plot(t, measured.q_act[:, joint_index], color=SERIES[0], linewidth=5.0,
            alpha=0.32, solid_capstyle="round", label="Measured (real plant)")
    ax.plot(t, sim_before.q_act[:, joint_index], color=SERIES[1], label="Nominal model",
            linestyle="--", linewidth=1.8)
    ax.plot(t, sim_after.q_act[:, joint_index], color=SERIES[2], label="Identified model",
            linewidth=1.6)
    ax.set_ylabel("joint position [rad]")
    ax.set_title(f"{name} on '{measured.kind}' (seed {measured.seed})", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, borderaxespad=0.0)
    _despine(ax)

    ax2.plot(t, sim_before.q_act[:, joint_index] - measured.q_act[:, joint_index],
             color=SERIES[1], linestyle="--", label="nominal residual")
    ax2.plot(t, sim_after.q_act[:, joint_index] - measured.q_act[:, joint_index],
             color=SERIES[2], label="identified residual")
    ax2.axhline(0.0, color=GRID, linewidth=1)
    ax2.set_ylabel("sim - measured [rad]")
    ax2.set_xlabel("time [s]")
    lo, hi = ax2.get_ylim()
    ax2.set_ylim(lo, hi + 0.42 * (hi - lo))   # headroom so the legend clears the traces
    ax2.legend(loc="upper center", ncols=2)
    _despine(ax2)
    fig.align_ylabels()
    return _save(fig, path)


def commanded_vs_achieved(log: RolloutLog, path: Path, max_joints: int = 7) -> Path:
    """The raw data product: commanded versus achieved joint states."""
    apply_style()
    n = min(max_joints, log.n_joints)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 2.0 * nrows), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    names = log.joints or [f"j{i+1}" for i in range(n)]
    for j in range(n):
        ax = axes[j]
        ax.plot(log.t, log.q_cmd[:, j], color=SERIES[0], label="commanded", linewidth=1.6)
        ax.plot(log.t, log.q_act[:, j], color=SERIES[1], label="achieved", linewidth=1.6)
        ax.set_title(names[j], fontsize=10, loc="left")
        _despine(ax)
    for extra in axes[n:]:
        extra.set_visible(False)
    axes[0].legend(loc="upper right", ncols=2)
    for ax in axes[max(n - ncols, 0) : n]:
        ax.set_xlabel("time [s]")
    fig.suptitle(
        f"Commanded vs achieved joint states - {log.kind} (seed {log.seed})",
        fontsize=12,
        color=TEXT_PRIMARY,
        fontweight="bold",
    )
    fig.supylabel("joint position [rad]", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def parameter_recovery(rows: Sequence[dict[str, object]], path: Path) -> Path:
    """Identified and nominal values against ground truth (log-log)."""
    apply_style()
    true = np.array([float(r["true"]) for r in rows])
    nominal = np.array([float(r["nominal"]) for r in rows])
    ident = np.array([float(r["identified"]) for r in rows])

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    lims = [min(true.min(), nominal.min(), ident.min()) * 0.6,
            max(true.max(), nominal.max(), ident.max()) * 1.6]
    ax.plot(lims, lims, color=TEXT_SECONDARY, linewidth=1, linestyle=":", label="perfect recovery")
    ax.scatter(true, nominal, s=46, color=SERIES[1], edgecolor=SURFACE, linewidth=1.4,
               label="nominal (CAD) value", marker="s")
    ax.scatter(true, ident, s=52, color=SERIES[2], edgecolor=SURFACE, linewidth=1.4,
               label="identified value")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("true parameter value")
    ax.set_ylabel("model parameter value")
    ax.set_title("Parameter recovery against ground truth")
    ax.legend(loc="upper left")
    _despine(ax)
    return _save(fig, path)


def recovery_by_parameter(rows: Sequence[dict[str, object]], path: Path) -> Path:
    """Absolute relative error per parameter, nominal vs identified."""
    apply_style()
    labels = [str(r["parameter"]) for r in rows]
    nom = np.abs([float(r["nominal_rel_err_pct"]) for r in rows])
    idn = np.abs([float(r["identified_rel_err_pct"]) for r in rows])
    y = np.arange(len(labels))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(labels) + 1.6))
    ax.barh(y + h / 2, nom, h, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5,
            label="nominal")
    ax.barh(y - h / 2, idn, h, color=SERIES[2], edgecolor=SURFACE, linewidth=1.5,
            label="identified")
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("absolute relative error [%]")
    ax.set_title("Parameter error before and after identification")
    ax.legend(loc="lower right", ncols=2)
    ax.grid(axis="y", visible=False)
    _despine(ax)
    return _save(fig, path)


def convergence(cost_history: Sequence[float], path: Path) -> Path:
    """Residual cost against function evaluation (single series - no legend)."""
    apply_style()
    c = np.asarray(list(cost_history), dtype=float)
    best = np.minimum.accumulate(c)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot(np.arange(c.size), c, color=SERIES[0], linewidth=1.2, alpha=0.45)
    ax.plot(np.arange(best.size), best, color=SERIES[0], linewidth=2.2)
    ax.set_yscale("log")
    ax.set_xlabel("residual evaluation")
    ax.set_ylabel(r"$\frac{1}{2}\,\|r\|^2$  (log scale)")
    ax.set_title("Least-squares convergence")
    ax.annotate(
        f"best {best[-1]:.3g}",
        (best.size - 1, best[-1]),
        textcoords="offset points",
        xytext=(-6, 10),
        ha="right",
        fontsize=9,
        color=TEXT_SECONDARY,
    )
    _despine(ax)
    return _save(fig, path)


def error_by_trajectory(comparison: Comparison, path: Path) -> Path:
    """Where the model still misfits, broken down by excitation type."""
    apply_style()
    names = list(comparison.before.per_trajectory)
    before = np.array([comparison.before.per_trajectory[n] for n in names])
    after = np.array([comparison.after.per_trajectory[n] for n in names])
    order = np.argsort(-after)
    names = [names[i] for i in order]
    before, after = before[order], after[order]
    y = np.arange(len(names))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(names) + 1.6))
    ax.barh(y + h / 2, before, h, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5,
            label="nominal")
    ax.barh(y - h / 2, after, h, color=SERIES[2], edgecolor=SURFACE, linewidth=1.5,
            label="identified")
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("position RMSE [rad], log scale")
    ax.set_title("Simulation error per held-out trajectory")
    ax.legend(loc="lower right", ncols=2)
    ax.grid(axis="y", visible=False)
    _despine(ax)
    return _save(fig, path)


def make_all(
    comparison: Comparison,
    recovery_rows: Sequence[dict[str, object]] | None,
    cost_history: Sequence[float],
    measured: Sequence[RolloutLog],
    sim_before: Sequence[RolloutLog],
    sim_after: Sequence[RolloutLog],
    out_dir: Path,
    worst_joint_index: int,
) -> list[Path]:
    """Render the full figure set and return the paths, in report order."""
    out_dir = Path(out_dir)
    paths = [
        per_joint_error(comparison, out_dir / "per_joint_error.png"),
        error_by_trajectory(comparison, out_dir / "error_by_trajectory.png"),
        trajectory_overlay(
            measured[0], sim_before[0], sim_after[0], worst_joint_index,
            out_dir / "trajectory_overlay.png",
        ),
        commanded_vs_achieved(measured[0], out_dir / "commanded_vs_achieved.png"),
        convergence(cost_history, out_dir / "convergence.png"),
    ]
    if recovery_rows:
        paths.append(parameter_recovery(recovery_rows, out_dir / "parameter_recovery.png"))
        paths.append(recovery_by_parameter(recovery_rows, out_dir / "recovery_by_parameter.png"))
    return paths
