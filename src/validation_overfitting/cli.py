"""Command-line entry points for running and plotting experiments."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from typing import Any, Iterable

from .agents import SkillProposer, Solver, make_dspy_lm
from .config import DatasetConfig, ExperimentConfig, ModelConfig, load_config
from .data import load_dataset_bundle
from .graders import DockerBigCodeBenchGrader
from .reporting import (
    RunStore,
    generate_comparison_plots,
    generate_run_plots,
    write_summary_csv,
)
from .runner import RunSpec, run_experiment, validation_subset


def _slug(value: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")[:40] or "item"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def run_directory(
    root: str | Path, model: str, dataset: str, seed: int, validation_fraction: float
) -> Path:
    percentage = round(validation_fraction * 10_000)
    return Path(root) / _slug(dataset) / _slug(model) / f"seed_{seed}_val_{percentage:05d}"


def _selected_items(
    config: ExperimentConfig,
    *,
    model_names: Iterable[str] | None,
    dataset_names: Iterable[str] | None,
    seeds: Iterable[int] | None,
    validation_fractions: Iterable[float] | None,
) -> tuple[list[ModelConfig], list[DatasetConfig], list[int], list[float]]:
    model_filter = set(model_names or ())
    dataset_filter = set(dataset_names or ())
    seed_filter = set(seeds or ())
    fraction_filter = set(validation_fractions or ())
    models = [model for model in config.models if not model_filter or model.name in model_filter]
    datasets = [dataset for dataset in config.datasets if not dataset_filter or dataset.name in dataset_filter]
    chosen_seeds = [seed for seed in config.seeds if not seed_filter or seed in seed_filter]
    chosen_fractions = [
        fraction
        for fraction in config.validation_fractions
        if not fraction_filter or fraction in fraction_filter
    ]
    if not all((models, datasets, chosen_seeds, chosen_fractions)):
        raise ValueError("Filters selected no runs; check the configured names, seeds, and fractions")
    if model_filter - {model.name for model in models}:
        raise ValueError(f"Unknown models: {sorted(model_filter - {model.name for model in models})}")
    if dataset_filter - {dataset.name for dataset in datasets}:
        raise ValueError(
            f"Unknown datasets: {sorted(dataset_filter - {dataset.name for dataset in datasets})}"
        )
    if seed_filter - set(chosen_seeds) or fraction_filter - set(chosen_fractions):
        raise ValueError("A requested seed or validation fraction is absent from the config")
    return models, datasets, chosen_seeds, chosen_fractions


def run_configured(
    config: ExperimentConfig,
    *,
    model_names: Iterable[str] | None = None,
    dataset_names: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    validation_fractions: Iterable[float] | None = None,
    plot: bool = True,
) -> list[dict[str, Any]]:
    models, datasets, chosen_seeds, fractions = _selected_items(
        config,
        model_names=model_names,
        dataset_names=dataset_names,
        seeds=seeds,
        validation_fractions=validation_fractions,
    )
    for model in models:
        if "REPLACE_WITH_" in model.model:
            raise ValueError(f"Configure a real model ID for {model.name!r}")
        model.resolved_api_base()
    for dataset in datasets:
        if dataset.name == "bigcodebench" and not dataset.code_grader_image:
            raise ValueError("BigCodeBench requires code_grader_image in the config")

    output_root = Path(config.output_dir)
    results: list[dict[str, Any]] = []
    for dataset_config in datasets:
        if dataset_config.name == "math" and importlib.util.find_spec("math_verify") is None:
            raise RuntimeError("MATH requires math-verify; install project dependencies before model calls")
        code_grader = (
            DockerBigCodeBenchGrader(
                dataset_config.code_grader_image,
                timeout_seconds=dataset_config.code_grader_timeout_seconds,
                parallel=dataset_config.code_grader_parallel,
                memory=dataset_config.code_grader_memory,
                cpus=dataset_config.code_grader_cpus,
            )
            if dataset_config.name == "bigcodebench"
            else None
        )
        if code_grader is not None:
            code_grader.preflight()
        for seed in chosen_seeds:
            bundle = load_dataset_bundle(
                dataset_config.name,
                seed,
                validation_fraction=dataset_config.math_validation_fraction,
                revision=dataset_config.revision,
                bigcode_version=dataset_config.bigcode_version,
            )
            for model in models:
                solver_lm = make_dspy_lm(
                    model.model,
                    model.resolved_api_base(),
                    model.resolved_api_key(),
                    temperature=model.solver_temperature,
                    max_tokens=model.max_tokens,
                    num_retries=model.api_retries,
                )
                proposer_lm = make_dspy_lm(
                    model.model,
                    model.resolved_api_base(),
                    model.resolved_api_key(),
                    temperature=model.proposer_temperature,
                    max_tokens=model.max_tokens,
                    num_retries=model.api_retries,
                )
                solver = Solver(lm=solver_lm)
                proposer = SkillProposer(lm=proposer_lm, max_feedback_chars=config.max_feedback_chars)
                for fraction in fractions:
                    run_dir = run_directory(output_root, model.name, dataset_config.name, seed, fraction)
                    store = RunStore(run_dir)
                    run_config = {
                        "model": model.public_dict(),
                        "resolved_api_base": model.resolved_api_base(),
                        "dataset": dataset_config.name,
                        "dataset_config": dataset_config.__dict__,
                        "seed": seed,
                        "validation_fraction": fraction,
                        "epochs": config.epochs,
                        "candidate_count": config.candidate_count,
                        "max_feedback_chars": config.max_feedback_chars,
                    }
                    if config.train_examples is not None:
                        # Only added when set, so existing full-split runs keep resuming.
                        run_config["train_examples"] = config.train_examples
                        run_config["train_sampling"] = config.train_sampling
                    store.save_config(run_config)
                    result = run_experiment(
                        bundle,
                        solver=solver,
                        proposer=proposer,
                        store=store,
                        spec=RunSpec(
                            model=model.name,
                            dataset=dataset_config.name,
                            seed=seed,
                            validation_fraction=fraction,
                            epochs=config.epochs,
                            candidate_count=config.candidate_count,
                            train_examples=config.train_examples,
                            train_sampling=config.train_sampling,
                        ),
                        code_grader=code_grader,
                    )
                    result["run_dir"] = str(run_dir)
                    results.append(result)
                    if plot:
                        generate_run_plots(run_dir)
    if plot:
        all_completed_dirs = [
            path.parent
            for path in sorted(output_root.rglob("manifest.json"))
            if RunStore(path.parent).last_completed_epoch() is not None
        ]
        generate_comparison_plots(all_completed_dirs, output_root / "comparison_plots")
        write_summary_csv(all_completed_dirs, output_root / "summary.csv")
    return results


def estimate_configured(
    config: ExperimentConfig,
    *,
    model_names: Iterable[str] | None = None,
    dataset_names: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    validation_fractions: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Count required solver calls without starting any model or code grader.

    The upper bound assumes every epoch accepts a skill and hence regrades the
    test set. Proposer summary calls depend on actual feedback lengths, so only
    their candidate-generation lower bound is included.
    """

    models, datasets, chosen_seeds, fractions = _selected_items(
        config,
        model_names=model_names,
        dataset_names=dataset_names,
        seeds=seeds,
        validation_fractions=validation_fractions,
    )
    runs: list[dict[str, Any]] = []
    for dataset_config in datasets:
        for seed in chosen_seeds:
            bundle = load_dataset_bundle(
                dataset_config.name,
                seed,
                validation_fraction=dataset_config.math_validation_fraction,
                revision=dataset_config.revision,
                bigcode_version=dataset_config.bigcode_version,
            )
            for fraction in fractions:
                val_size = len(validation_subset(bundle.validation, fraction, seed))
                baseline_calls = val_size + len(bundle.test)
                train_size = (
                    len(bundle.train)
                    if config.train_examples is None
                    else min(config.train_examples, len(bundle.train))
                )
                epoch_minimum = train_size + config.candidate_count * val_size
                for model in models:
                    runs.append(
                        {
                            "model": model.name,
                            "dataset": dataset_config.name,
                            "seed": seed,
                            "validation_fraction": fraction,
                            "train_size": train_size,
                            "train_pool_size": len(bundle.train),
                            "validation_size": val_size,
                            "test_size": len(bundle.test),
                            "solver_calls_minimum": baseline_calls + config.epochs * epoch_minimum,
                            "solver_calls_if_every_update_accepted": (
                                baseline_calls + config.epochs * (epoch_minimum + len(bundle.test))
                            ),
                            "proposal_calls_minimum": config.epochs * config.candidate_count,
                        }
                    )
    return {
        "runs": runs,
        "total_runs": len(runs),
        "total_solver_calls_minimum": sum(row["solver_calls_minimum"] for row in runs),
        "total_solver_calls_if_every_update_accepted": sum(
            row["solver_calls_if_every_update_accepted"] for row in runs
        ),
        "notes": "Additional proposer feedback-summary calls depend on feedback size; code grading also runs once per evaluated split or candidate.",
    }


def _run_command(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    results = run_configured(
        config,
        model_names=args.model,
        dataset_names=args.dataset,
        seeds=args.seed,
        validation_fractions=args.validation_fraction,
        plot=not args.no_plots,
    )
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


def _plot_command(args: argparse.Namespace) -> int:
    root = Path(args.runs_dir)
    run_dirs = sorted(path.parent for path in root.rglob("manifest.json"))
    paths: list[Path] = []
    for run_dir in run_dirs:
        paths.extend(generate_run_plots(run_dir))
    paths.extend(generate_comparison_plots(run_dirs, root / "comparison_plots"))
    if run_dirs:
        paths.append(write_summary_csv(run_dirs, root / "summary.csv"))
    print(json.dumps([str(path) for path in paths], indent=2))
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
    run.set_defaults(func=_run_command)
    plot = commands.add_parser("plot", help="Generate figures from completed run artifacts")
    plot.add_argument("--runs-dir", required=True, help="Experiment output root")
    plot.set_defaults(func=_plot_command)
    estimate = commands.add_parser("estimate", help="Estimate model calls from dataset sizes")
    estimate.add_argument("--config", required=True, help="Path to experiment YAML")
    _add_filters(estimate)
    estimate.set_defaults(func=_estimate_command)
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
