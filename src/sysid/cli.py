"""Command line entry point: ``sysid <stage>``.

    sysid info                 inspect the model and its nominal parameters
    sysid collect              drive the plant and log commanded vs achieved
    sysid identify             fit parameters on the collected training split
    sysid report               render figures + report.html from the last fit
    sysid run                  collect -> identify -> evaluate -> report

``identify`` and ``report`` are separate stages in the public interface but
share one in-process experiment when invoked through ``run``, so a full
experiment never simulates the same rollout twice.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import numpy as np

from . import __version__
from . import model as M
from .config import Config
from .pipeline import collect, load_dataset, run_experiment
from .report import build_report

_RESULT_CACHE = "experiment_state.json"


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default=None, help="path to a YAML config file")
    p.add_argument("--data-dir", default=None, help="override paths.data_dir")
    p.add_argument("--results-dir", default=None, help="override paths.results_dir")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")


def _load_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_yaml(args.config)
    if getattr(args, "data_dir", None):
        cfg.paths.data_dir = args.data_dir
    if getattr(args, "results_dir", None):
        cfg.paths.results_dir = args.results_dir
    if getattr(args, "quiet", False):
        cfg.optim.verbose = 0
    return cfg


def cmd_info(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    model = M.load_model(cfg.xml)
    info = M.describe(model)
    groups = M.validate_groups(cfg.model.parameters)
    pv = M.parameter_vector(model, groups)
    print(f"model          : {cfg.xml}")
    print(f"joints         : {info['n_joints']} ({', '.join(info['joints'])})")
    print(f"actuators      : {info['n_actuators']}")
    print(f"timestep       : {info['timestep']} s")
    print(f"total mass     : {info['total_mass']:.3f} kg")
    print(f"parameters     : {len(pv.values)} ({', '.join(groups)})")
    for g, block in pv.by_group().items():
        print(f"  {g:<14}: {np.array2string(block, precision=4)}")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    collect(cfg, verbose=not args.quiet)
    return 0


def _run_fit(cfg: Config, quiet: bool):
    dataset = load_dataset(cfg)
    return run_experiment(cfg, dataset, verbose=not quiet)


def cmd_identify(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    result = _run_fit(cfg, args.quiet)
    out = cfg.results
    out.mkdir(parents=True, exist_ok=True)
    (out / _RESULT_CACHE).write_text(json.dumps(result.to_dict(), indent=2))
    if not args.quiet:
        print(f"[identify] state -> {out / _RESULT_CACHE}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    result = _run_fit(cfg, args.quiet)
    build_report(result, cfg.results, verbose=not args.quiet)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _load_config(args)
    dataset = collect(cfg, verbose=not args.quiet)
    result = run_experiment(cfg, dataset, verbose=not args.quiet)
    paths = build_report(result, cfg.results, verbose=not args.quiet)
    cfg.dump(cfg.results / "config_used.yaml")
    if not args.quiet:
        cmp_ = result.comparison_test
        print()
        print("=" * 68)
        print(f"  held-out position RMSE : {cmp_.before.overall_rmse:.5f} -> "
              f"{cmp_.after.overall_rmse:.5f} rad "
              f"({cmp_.overall_improvement_pct():.1f}% better)")
        if result.recovery_summary:
            s = result.recovery_summary
            print(f"  median parameter error : "
                  f"{s['median_abs_rel_err_nominal_pct']:.1f}% -> "
                  f"{s['median_abs_rel_err_identified_pct']:.1f}%")
        print(f"  worst joints after fit : {', '.join(cmp_.worst_after())}")
        print(f"  report                 : {paths['html']}")
        print("=" * 68)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sysid",
        description="Robot-arm system identification in MuJoCo.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--version", action="version", version=f"sysid {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn, help_ in (
        ("info", cmd_info, "print the model and its nominal parameters"),
        ("collect", cmd_collect, "log commanded vs achieved joint states"),
        ("identify", cmd_identify, "fit parameters on the collected data"),
        ("report", cmd_report, "render figures and report.html"),
        ("run", cmd_run, "collect, identify, evaluate and report"),
    ):
        p = sub.add_parser(name, help=help_, description=help_)
        _add_common(p)
        p.set_defaults(func=fn)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
