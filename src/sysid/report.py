"""Result artefacts: metrics.json, summary.md and a self-contained report.html.

The HTML report embeds every figure as base64 so a single file can be opened
from disk, attached to an email or committed as a build artefact without any
companion directory.
"""
from __future__ import annotations

import base64
import html
import json
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from . import __version__
from .pipeline import ExperimentResult
from .plots import make_all

_CSS = """
:root{
  --surface-0:#f6f7f9; --surface-1:#ffffff; --border:#e5e7eb;
  --text-primary:#191919; --text-secondary:#666666;
  --series-1:#257de0; --series-2:#f47230; --series-3:#00b894;
}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-0);color:var(--text-primary);
  font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:40px 24px 72px}
header{border-bottom:1px solid var(--border);padding-bottom:20px;margin-bottom:28px}
h1{font-size:28px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:19px;margin:38px 0 12px;letter-spacing:-.01em}
h3{font-size:15px;margin:22px 0 8px;color:var(--text-secondary);font-weight:600;
  text-transform:uppercase;letter-spacing:.06em}
p{margin:0 0 12px;max-width:72ch}
.sub{color:var(--text-secondary);font-size:13px;margin:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:22px 0 8px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.tile .label{font-size:12px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.06em}
.tile .value{font-size:26px;font-weight:650;margin-top:6px;letter-spacing:-.02em}
.tile .note{font-size:12px;color:var(--text-secondary);margin-top:4px}
.good{color:var(--series-3)}
figure{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;
  padding:16px;margin:18px 0}
figure img{width:100%;height:auto;display:block}
figcaption{font-size:12.5px;color:var(--text-secondary);margin-top:10px}
table{width:100%;border-collapse:collapse;background:var(--surface-1);
  border:1px solid var(--border);border-radius:12px;overflow:hidden;font-size:13.5px}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left}
thead th{background:#fafbfc;font-weight:600;color:var(--text-secondary);
  text-transform:uppercase;font-size:11.5px;letter-spacing:.05em}
tbody tr:last-child td{border-bottom:none}
tbody tr:nth-child(even){background:#fcfcfd}
code{background:#f1f3f5;padding:1px 5px;border-radius:4px;font-size:12.5px}
.callout{background:var(--surface-1);border:1px solid var(--border);border-left:3px solid var(--series-1);
  border-radius:8px;padding:14px 16px;margin:16px 0;font-size:14px}
footer{margin-top:48px;padding-top:18px;border-top:1px solid var(--border);
  color:var(--text-secondary);font-size:12.5px}
"""


def _img(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _fmt(x: float, places: int = 5) -> str:
    return f"{x:.{places}f}"


def write_metrics(result: ExperimentResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(result.to_dict(), indent=2))
    return path


def write_markdown(result: ExperimentResult, out_dir: Path) -> Path:
    cmp_ = result.comparison_test
    ident = result.identification
    lines: list[str] = []
    lines.append("# System identification report\n")
    lines.append(
        f"- parameters identified: **{len(result.labels)}** "
        f"({', '.join(ident.groups)} x 7 joints)\n"
        f"- held-out position RMSE: **{cmp_.before.overall_rmse:.5f} rad -> "
        f"{cmp_.after.overall_rmse:.5f} rad** "
        f"({cmp_.overall_improvement_pct():.1f}% reduction)\n"
        f"- residual cost: {ident.cost_initial:.4g} -> {ident.cost:.4g} "
        f"in {ident.n_fev} evaluations ({ident.elapsed_s:.1f} s)\n"
        f"- worst-fitting joints after identification: "
        f"{', '.join(cmp_.worst_after())}\n"
    )
    if result.recovery_summary:
        s = result.recovery_summary
        lines.append(
            f"- median absolute parameter error: "
            f"**{s['median_abs_rel_err_nominal_pct']:.1f}% -> "
            f"{s['median_abs_rel_err_identified_pct']:.1f}%**\n"
        )
    lines.append("\n## Per-joint position error (held-out trajectories)\n")
    lines.append("| joint | RMSE before [rad] | RMSE after [rad] | max before | max after | improvement |")
    lines.append("|---|---|---|---|---|---|")
    for r in cmp_.table():
        lines.append(
            f"| {r['joint']} | {r['rmse_before']:.5f} | {r['rmse_after']:.5f} | "
            f"{r['max_before']:.5f} | {r['max_after']:.5f} | {r['improvement_pct']:.1f}% |"
        )
    if result.recovery_rows:
        lines.append("\n## Parameter recovery\n")
        lines.append("| parameter | nominal | true | identified | nominal err | identified err |")
        lines.append("|---|---|---|---|---|---|")
        for r in result.recovery_rows:
            lines.append(
                f"| {r['parameter']} | {r['nominal']:.4f} | {r['true']:.4f} | "
                f"{r['identified']:.4f} | {r['nominal_rel_err_pct']:.1f}% | "
                f"{r['identified_rel_err_pct']:.1f}% |"
            )
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_html(result: ExperimentResult, figures: Sequence[Path], out_dir: Path) -> Path:
    cmp_ = result.comparison_test
    ident = result.identification
    cfg = result.config
    figs: dict[str, Path] = {p.stem: p for p in figures}

    tiles = [
        ("Held-out position RMSE",
         f"{cmp_.after.overall_rmse:.5f} rad",
         f"was {cmp_.before.overall_rmse:.5f} rad "
         f"({cmp_.overall_improvement_pct():.1f}% lower)"),
        ("Parameters identified", f"{len(result.labels)}",
         " x 7 joints: " + ", ".join(ident.groups)),
        ("Residual evaluations", f"{ident.n_fev}",
         f"{ident.elapsed_s:.1f} s wall clock"),
        ("Worst joint after fit", cmp_.worst_after(1)[0],
         f"RMSE {cmp_.after.worst_joints(1)[0].rmse:.5f} rad"),
    ]
    if result.recovery_summary:
        s = result.recovery_summary
        tiles.insert(
            1,
            ("Median parameter error",
             f"{s['median_abs_rel_err_identified_pct']:.1f}%",
             f"was {s['median_abs_rel_err_nominal_pct']:.1f}% at nominal values"),
        )

    tile_html = "".join(
        f'<div class="tile"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(v)}</div>'
        f'<div class="note">{html.escape(n)}</div></div>'
        for label, v, n in tiles
    )

    err_table = _table(
        ["joint", "RMSE before [rad]", "RMSE after [rad]", "MAE after [rad]",
         "max after [rad]", "improvement"],
        [
            [r["joint"], _fmt(r["rmse_before"]), _fmt(r["rmse_after"]),
             _fmt(r["mae_after"]), _fmt(r["max_after"]),
             f"{r['improvement_pct']:.1f}%"]
            for r in cmp_.table()
        ],
    )

    recovery_table = ""
    if result.recovery_rows:
        recovery_table = _table(
            ["parameter", "nominal", "true", "identified", "nominal error", "identified error"],
            [
                [r["parameter"], _fmt(r["nominal"], 4), _fmt(r["true"], 4),
                 _fmt(r["identified"], 4),
                 f"{r['nominal_rel_err_pct']:+.1f}%",
                 f"{r['identified_rel_err_pct']:+.1f}%"]
                for r in result.recovery_rows
            ],
        )

    def fig(name: str, caption: str) -> str:
        if name not in figs:
            return ""
        return (
            f'<figure><img alt="{html.escape(caption)}" src="{_img(figs[name])}">'
            f"<figcaption>{caption}</figcaption></figure>"
        )

    generated = time.strftime("%Y-%m-%d %H:%M")
    worst = ", ".join(cmp_.worst_after())

    # Honest reading of the ranking: once the residual reaches the encoder noise
    # floor, "which joint fits worst" is no longer a statement about the model.
    noise = float(cfg.noise.position_std)
    at_floor = cmp_.after.overall_rmse <= 1.5 * noise
    floor_note = (
        f"The identified model's residual ({cmp_.after.overall_rmse:.2e} rad) has reached the "
        f"simulated encoder noise floor ({noise:.2e} rad), so what remains is measurement "
        f"noise rather than model error, and the ranking between joints is not significant. "
        f"Raise <code>noise.position_std</code> to 0, or shorten the shooting window, to see "
        f"structural error again."
        if at_floor else
        f"The residual ({cmp_.after.overall_rmse:.2e} rad) is still above the encoder noise "
        f"floor ({noise:.2e} rad), so the ranking reflects real model error: these joints are "
        f"where the model structure, not the parameter values, is the limiting factor."
    )
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Robot arm system identification - report</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
<header>
  <h1>Robot arm system identification</h1>
  <p class="sub">7-DoF manipulator in MuJoCo &middot; {len(result.labels)} parameters &middot;
  generated {generated} &middot; sysid v{__version__}</p>
</header>

<p>A fixed PD controller drove the arm along {len(cfg.trajectory.kinds)} families of scripted
trajectories. Commanded and achieved joint states were logged at {cfg.trajectory.log_hz:g} Hz,
and joint {", ".join(ident.groups)} parameters were estimated by minimising closed-loop
trajectory-tracking residuals with SciPy <code>least_squares</code>. All numbers below are on
<strong>held-out trajectory seeds</strong> that the optimiser never saw.</p>

<div class="tiles">{tile_html}</div>

<h2>Per-joint position error, before and after</h2>
{fig("per_joint_error", "Simulation error per joint on held-out trajectories, nominal model versus identified model (log scale).")}
{err_table}
<div class="callout"><strong>Which joints fit worst:</strong> {html.escape(worst)}.
{floor_note}</div>

<h2>Trajectory-level fit</h2>
{fig("trajectory_overlay", "Measured plant versus nominal and identified simulations for the worst-fitting joint, with residuals below.")}
{fig("error_by_trajectory", "Residual per held-out trajectory, ordered by remaining error.")}

<h2>The data the fit consumes</h2>
{fig("commanded_vs_achieved", "Commanded versus achieved joint states on one logged rollout - the raw product of the data-collection stage.")}

<h2>Parameter recovery</h2>
{fig("parameter_recovery", "Identified and nominal parameter values against ground truth (log-log). Points on the dotted line are perfectly recovered.")}
{fig("recovery_by_parameter", "Absolute relative error per parameter, before and after identification.")}
{recovery_table}

<h2>Optimiser behaviour</h2>
{fig("convergence", "Least-squares cost per residual evaluation; the solid line is the running best.")}
<p>Termination: <code>{html.escape(ident.message)}</code>
({ident.n_fev} residual evaluations, {ident.n_jev} Jacobian evaluations,
{ident.elapsed_s:.1f} s).</p>

<footer>Generated by <code>sysid report</code>. Ground-truth parameters are available only
because the plant is itself a MuJoCo model; on hardware the per-joint error table is the
headline result.</footer>
</div></body></html>
"""
    path = out_dir / "report.html"
    path.write_text(doc)
    return path


def build_report(result: ExperimentResult, out_dir: Path, verbose: bool = True) -> dict[str, Path]:
    """Render figures and write every artefact; returns the paths."""
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    figures = make_all(
        comparison=result.comparison_test,
        recovery_rows=result.recovery_rows,
        cost_history=result.identification.cost_history,
        measured=result.measured_test,
        sim_before=result.sim_before,
        sim_after=result.sim_after,
        out_dir=fig_dir,
        worst_joint_index=result.worst_joint_index,
    )
    paths = {
        "metrics": write_metrics(result, out_dir),
        "summary": write_markdown(result, out_dir),
        "html": write_html(result, figures, out_dir),
        "figures": fig_dir,
    }
    if verbose:
        print(f"[report] {len(figures)} figures -> {fig_dir}")
        print(f"[report] {paths['metrics'].name}, {paths['summary'].name}, {paths['html'].name} -> {out_dir}")
    return paths
