"""Command-line entry points for running and plotting experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .pipeline import estimate_configured, noise_configured, run_configured, summary_directory
from .results.aggregate import aggregate_runs
from .results.plots import generate_comparison_plots, generate_run_plots
from .results.tables import write_summary_csv


def _run_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    results = run_configured(
        config,
        model_names=args.model,
        dataset_names=args.dataset,
        seeds=args.seed,
        validation_fractions=args.validation_fraction,
        plot=not args.no_plots,
        extend_epochs=args.extend_epochs,
    )
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


def _plot_command(args: argparse.Namespace) -> int:
    root = Path(args.runs_dir)
    run_dirs = sorted(path.parent for path in root.rglob("manifest.json"))
    paths: list[Path] = []
    for run_dir in run_dirs:
        paths.extend(generate_run_plots(run_dir))
    paths.extend(generate_comparison_plots(run_dirs, summary_directory(root) / "comparison_plots"))
    if run_dirs:
        paths.append(write_summary_csv(run_dirs, summary_directory(root) / "summary.csv"))
    print(json.dumps([str(path) for path in paths], indent=2))
    return 0


def _aggregate_command(args: argparse.Namespace) -> int:
    paths = aggregate_runs(args.runs_dir)
    print(json.dumps([str(path) for path in paths], indent=2))
    return 0


def _noise_command(args: argparse.Namespace) -> int:
    result = noise_configured(
        load_config(args.config), dataset=args.dataset, model=args.model, seed=args.seed,
        repeats=args.repeats, placebo=args.placebo, placebo_skills=args.placebo_skills,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _estimate_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    estimate = estimate_configured(
        config,
        model_names=args.model,
        dataset_names=args.dataset,
        seeds=args.seed,
        validation_fractions=args.validation_fraction,
    )
    print(json.dumps(estimate, indent=2, sort_keys=True))
    return 0


def _add_filters(command: argparse.ArgumentParser) -> None:
    command.add_argument("--model", action="append", help="Select this configured model; repeatable")
    command.add_argument("--dataset", action="append", help="Select this dataset; repeatable")
    command.add_argument("--seed", action="append", type=int, help="Select this seed; repeatable")
    command.add_argument(
        "--validation-fraction", action="append", type=float,
        help="Select this configured fraction; repeatable",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run or resume configured experiments")
    run.add_argument("--config", required=True, help="Path to experiment YAML")
    _add_filters(run)
    run.add_argument("--no-plots", action="store_true", help="Skip plotting until the plot command")
    run.add_argument(
        "--extend-epochs", type=int, default=0, metavar="N",
        help="Let the selected runs continue N epochs past the configured epochs (N is the total; repeating it adds nothing)",
    )
    run.set_defaults(func=_run_command)
    plot = commands.add_parser("plot", help="Generate figures from completed run artifacts")
    plot.add_argument("--runs-dir", required=True, help="Experiment output root")
    plot.set_defaults(func=_plot_command)
    aggregate = commands.add_parser(
        "aggregate", help="Write aggregate.json (mean and std over seeds per fraction) and summary.csv per model"
    )
    aggregate.add_argument("--runs-dir", required=True, help="Experiment output root, e.g. results_v2")
    aggregate.set_defaults(func=_aggregate_command)
    noise = commands.add_parser(
        "noise", help="Measure evaluation noise of the empty skill (and, with --placebo, the placebo control)"
    )
    noise.add_argument("--config", required=True, help="Path to experiment YAML")
    noise.add_argument("--dataset", required=True)
    noise.add_argument("--model", required=True)
    noise.add_argument("--seed", type=int, required=True)
    noise.add_argument("--repeats", type=int, default=4, help="Validation repeats, the shared baseline included")
    noise.add_argument("--placebo", action="store_true", help="Also run the placebo selection control")
    noise.add_argument("--placebo-skills", default="configs/placebo_skills.yaml", help="Placebo skills YAML")
    noise.set_defaults(func=_noise_command)
    estimate = commands.add_parser("estimate", help="Estimate model calls from dataset sizes")
    estimate.add_argument("--config", required=True, help="Path to experiment YAML")
    _add_filters(estimate)
    estimate.set_defaults(func=_estimate_command)
    from .skillopt.cli import add_skillopt_parser

    add_skillopt_parser(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
