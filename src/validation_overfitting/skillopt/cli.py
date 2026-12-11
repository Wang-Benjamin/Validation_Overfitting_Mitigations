"""Lazy command-line integration, usable without the optional SkillOpt package."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .config import load_config


_OVERRIDES = (
    "train_examples", "train_sampling", "batch_size", "accumulation", "minibatch_size",
    "merge_batch_size", "workers", "analyst_workers", "solver_temperature",
    "optimizer_temperature", "solver_max_tokens", "optimizer_max_tokens", "learning_rate",
    "min_learning_rate", "lr_scheduler", "slow_update_samples", "use_slow_update",
    "use_meta_skill", "output_dir",
    "validation_partitions", "validation_partition_schedule",
)


def _positive(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _filters(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "models": args.model, "datasets": args.dataset,
        "seeds": args.seed, "validation_fractions": args.validation_fraction,
    }


def _configured_command(args: argparse.Namespace) -> int:
    from . import runner

    config = load_config(args.config, overrides={name: getattr(args, name, None) for name in _OVERRIDES})
    if args.skillopt_command == "estimate":
        result = runner.estimate(config, _filters(args))
    elif args.skillopt_command == "status":
        result = runner.status(config, _filters(args))
    else:
        result = runner.execute(
            config, action=args.skillopt_command, filters=_filters(args),
            epochs=getattr(args, "epochs", None),
            additional_epochs=getattr(args, "additional_epochs", None),
            plot=not args.no_plots, preflight=not args.skip_preflight,
            **({"reuse_validation_partitions": True} if getattr(args, "reuse_validation_partitions", False) else {}),
        )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


def _report_command(args: argparse.Namespace) -> int:
    from . import reports

    operation = reports.plot_directory if args.skillopt_command == "plot" else reports.aggregate_directory
    print(json.dumps(operation(args.runs_dir), indent=2, sort_keys=True, default=str))
    return 0


def _audit_command(args: argparse.Namespace) -> int:
    from .audit import audit_path
    result = audit_path(args.path)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=True))
    return result["exit_code"]


def _add_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", action="append", help="Configured model name; repeatable")
    parser.add_argument("--dataset", action="append", help="Configured dataset name; repeatable")
    parser.add_argument("--seed", action="append", type=int, help="Configured seed; repeatable")
    parser.add_argument("--validation-fraction", action="append", type=float, help="Configured fraction; repeatable")


def _add_overrides(parser: argparse.ArgumentParser) -> None:
    for flag in (
        "train-examples", "batch-size", "accumulation", "minibatch-size", "merge-batch-size",
        "workers", "analyst-workers", "solver-max-tokens", "optimizer-max-tokens",
        "learning-rate", "min-learning-rate", "slow-update-samples",
    ):
        parser.add_argument(f"--{flag}", type=_positive, default=None)
    parser.add_argument("--train-sampling", choices=("per_epoch", "fixed"), default=None)
    parser.add_argument("--validation-partitions", type=_positive, default=None,
                        help="Split the selected HARP or MATH validation pool into this many disjoint partitions")
    parser.add_argument("--validation-partition-schedule", choices=("fixed", "per_epoch"), default=None,
                        help="Reuse the first partition or use a fresh partition each epoch")
    parser.add_argument("--solver-temperature", type=float, default=None)
    parser.add_argument("--optimizer-temperature", type=float, default=None)
    parser.add_argument("--lr-scheduler", choices=("cosine", "constant"), default=None)
    parser.add_argument("--output-dir", default=None, help="Override the result root")
    parser.add_argument("--slow-updates", dest="use_slow_update", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--meta-skill", dest="use_meta_skill", action=argparse.BooleanOptionalAction, default=None)


def add_skillopt_parser(commands: Any) -> None:
    parser = commands.add_parser("skillopt", help="Train, resume, extend, and report SkillOpt math experiments")
    subcommands = parser.add_subparsers(dest="skillopt_command", required=True)
    audit = subcommands.add_parser("audit", help="Inspect a skill or run for corrupted generated text, without model calls")
    audit.add_argument("--path", required=True, help="Markdown skill file or SkillOpt run directory")
    audit.set_defaults(func=_audit_command)
    for name, help_text in (
        ("run", "Start or resume matching experiments; --epochs sets new runs only"),
        ("resume", "Resume existing runs to their saved epoch targets"),
        ("extend", "Add epochs to completed existing runs"),
        ("estimate", "Estimate rollout and evaluation calls without contacting models"),
        ("status", "Inspect saved experiment progress"),
    ):
        command = subcommands.add_parser(name, help=help_text)
        command.add_argument("--config", required=True, help="Path to SkillOpt YAML")
        _add_filters(command)
        _add_overrides(command)
        if name == "run":
            command.add_argument("--epochs", type=_positive, default=None, help="Initial epoch count; overrides YAML for new runs")
        if name == "extend":
            command.add_argument("--additional-epochs", type=_positive, required=True, help="Epochs to add to each completed run's saved target")
            command.add_argument("--reuse-validation-partitions", action="store_true",
                                 help="Cycle through the same validation partitions after their first use")
        if name in ("run", "resume", "extend"):
            command.add_argument("--no-plots", action="store_true", help="Skip live plots; regenerate later")
            command.add_argument("--skip-preflight", action="store_true", help="Explicitly skip endpoint checks for offline smoke/testing")
        command.set_defaults(func=_configured_command)
    for name, help_text in (("plot", "Regenerate metrics plots"), ("aggregate", "Aggregate saved metrics across seeds")):
        command = subcommands.add_parser(name, help=help_text)
        command.add_argument("--runs-dir", default="results_v7", help="SkillOpt output root (default: results_v7)")
        command.set_defaults(func=_report_command)
