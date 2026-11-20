"""Configured experiments: run directories, run selection, running, and call estimates."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Iterable

from .config import DatasetConfig, ExperimentConfig, ModelConfig
from .datasets import load_dataset_bundle
from .datasets.splits import candidate_test_subset, validation_subset
from .llm.client import make_dspy_lm
from .llm.solver import SOLVER_PROGRAM, Solver
from .measurement.noise import measure_noise
from .measurement.placebo import load_placebo_skills, measure_placebo
from .optimization.baseline import ensure_shared_baseline
from .optimization.loop import RunSpec, run_experiment
from .optimization.error_tagging import load_error_types
from .optimization.proposer import SkillProposer
from .optimization.targeted import PROTOCOL as TARGETED_PROTOCOL, TargetedProposer
from .results.plots import generate_comparison_plots, generate_run_plots
from .results.store import RunStore, save_dataset_info
from .results.tables import write_summary_csv
from .utils.hashing import _safe_token
from .utils.progress import progress


# The default selection method: accept the best candidate only if it is
# strictly better on the fixed validation subset. Runs with another acceptance
# rule go to that rule's method folder (see optimization/acceptance.py).
METHOD = "greedy"

# Qwen3-4B candidate documents can run past the solver's 4,096-token output
# budget. Leave other configured model endpoints at their requested limit.
PROPOSER_TOKEN_FLOORS = {"qwen": 8192}


def run_directory(
    root: str | Path,
    model: str,
    dataset: str,
    seed: int,
    validation_fraction: float,
    method: str = METHOD,
) -> Path:
    """``<root>/<dataset>/<method>/<model>/val_<fraction in basis points>/seed_<seed>``."""

    percentage = round(validation_fraction * 10_000)
    return (
        Path(root) / _safe_token(dataset) / _safe_token(method) / _safe_token(model)
        / f"val_{percentage:05d}" / f"seed_{seed}"
    )


def baseline_directory(root: str | Path, model: str, dataset: str, seed: int, method: str = METHOD) -> Path:
    """Full-split baseline for noise measurements; training baselines live in each run."""

    return Path(root) / _safe_token(dataset) / _safe_token(method) / _safe_token(model) / "baseline" / f"seed_{seed}"


def summary_directory(root: str | Path) -> Path:
    """Cross-run plots and tables; the only part of ``results/`` tracked by git."""

    return Path(root) / "summary"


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
    extend_epochs: int = 0,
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

    output_root = Path(config.output_dir)
    # Loaded before any model call, so a bad error-type file fails fast.
    error_types = load_error_types(config.error_types) if config.proposer_protocol == TARGETED_PROTOCOL else None
    rule = config.acceptance.to_rule()
    method = rule.method
    if config.validation_sampling == "per_epoch":
        method += "_subset_rotation"
    results: list[dict[str, Any]] = []
    for dataset_config in datasets:
        if dataset_config.name == "harp" and importlib.util.find_spec("math_verify") is None:
            raise RuntimeError("HARP requires math-verify; install project dependencies before model calls")
        for seed in chosen_seeds:
            bundle = load_dataset_bundle(
                dataset_config.name,
                seed,
                **dataset_config.loader_options(),
            )
            save_dataset_info(output_root, bundle)
            for model in models:
                proposer_max_tokens = max(
                    model.max_tokens, PROPOSER_TOKEN_FLOORS.get(model.name, model.max_tokens)
                )
                progress(
                    f"{model.name}: LM output limits: solver={model.max_tokens}, "
                    f"proposer={proposer_max_tokens} tokens"
                )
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
                    max_tokens=proposer_max_tokens,
                    num_retries=model.api_retries,
                )
                solver = Solver(lm=solver_lm)
                if config.proposer_protocol == TARGETED_PROTOCOL:
                    proposer = TargetedProposer(
                        lm=proposer_lm,
                        error_types=error_types,
                        min_candidate_chars=config.proposer.min_candidate_chars,
                    )
                else:
                    proposer = SkillProposer(
                        lm=proposer_lm,
                        max_feedback_chars=config.max_feedback_chars,
                        summary_mode=config.summary_mode,
                        min_candidate_chars=config.proposer.min_candidate_chars,
                    )
                for fraction in fractions:
                    run_dir = run_directory(output_root, model.name, dataset_config.name, seed, fraction, method)
                    store = RunStore(run_dir)
                    run_config = {
                        "proposer_protocol": config.proposer_protocol,
                        "baseline_scope": "selected_validation",
                        # Reasoning field before the final answer; only the answer is graded.
                        "solver_program": SOLVER_PROGRAM,
                        "model": model.public_dict(),
                        "resolved_api_base": model.resolved_api_base(),
                        "dataset": dataset_config.name,
                        "dataset_config": dataset_config.__dict__,
                        "seed": seed,
                        "validation_fraction": fraction,
                        "epochs": config.epochs,
                        "candidate_count": config.candidate_count,
                        "max_feedback_chars": config.max_feedback_chars,
                        "summary_mode": config.summary_mode,
                        "proposer": config.proposer.__dict__,
                        "acceptance": config.acceptance.__dict__,
                        "candidate_test_examples": config.candidate_test_examples,
                    }
                    if error_types is not None:
                        # The fixed list is part of the v3 protocol.
                        run_config["error_types"] = error_types.public_list()
                    if config.train_examples is not None:
                        # Only added when set, so existing full-split runs keep resuming.
                        run_config["train_examples"] = config.train_examples
                        run_config["train_sampling"] = config.train_sampling
                    if config.validation_sampling == "per_epoch":
                        run_config["validation_sampling"] = config.validation_sampling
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
                            validation_sampling=config.validation_sampling,
                        ),
                        extend_epochs=extend_epochs,
                        after_epoch=(lambda store: generate_run_plots(store.run_dir)) if plot else None,
                        acceptance=rule,
                        candidate_test_examples=config.candidate_test_examples,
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
        generate_comparison_plots(all_completed_dirs, summary_directory(output_root) / "comparison_plots")
        write_summary_csv(all_completed_dirs, summary_directory(output_root) / "summary.csv")
    return results


def estimate_configured(
    config: ExperimentConfig,
    *,
    model_names: Iterable[str] | None = None,
    dataset_names: Iterable[str] | None = None,
    seeds: Iterable[int] | None = None,
    validation_fractions: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Count required solver calls without starting any model.

    The empty-skill baseline is scored for each run on its selected validation
    subset and the full test split. Baseline calls are listed separately from
    each run's epoch calls. The upper bound assumes every epoch accepts
    a skill and hence regrades the test set. Proposer summary calls depend on
    actual feedback lengths, so only their candidate-generation lower bound is
    included.
    """

    models, datasets, chosen_seeds, fractions = _selected_items(
        config,
        model_names=model_names,
        dataset_names=dataset_names,
        seeds=seeds,
        validation_fractions=validation_fractions,
    )
    runs: list[dict[str, Any]] = []
    baselines: list[dict[str, Any]] = []
    for dataset_config in datasets:
        for seed in chosen_seeds:
            bundle = load_dataset_bundle(
                dataset_config.name,
                seed,
                **dataset_config.loader_options(),
            )
            for fraction in fractions:
                val_size = len(validation_subset(bundle.validation, fraction, seed))
                train_size = (
                    len(bundle.train)
                    if config.train_examples is None
                    else min(config.train_examples, len(bundle.train))
                )
                # Every candidate is also scored on the test subset (analysis only); an
                # accepted candidate then answers only the rest of the test split.
                subset_size = len(candidate_test_subset(
                    bundle.test, config.candidate_test_examples, dataset_config.split_seed
                ))
                epoch_minimum = train_size + config.candidate_count * (val_size + subset_size)
                if config.validation_sampling == "per_epoch":
                    epoch_minimum += val_size
                for model in models:
                    baselines.append({
                        "model": model.name, "dataset": dataset_config.name, "seed": seed,
                        "validation_fraction": fraction,
                        "solver_calls": val_size + len(bundle.test),
                    })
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
                            "candidate_test_subset_size": subset_size,
                            "solver_calls_minimum": config.epochs * epoch_minimum,
                            "solver_calls_if_every_update_accepted": (
                                config.epochs * (epoch_minimum + len(bundle.test) - subset_size)
                            ),
                            "proposal_calls_minimum": config.epochs * config.candidate_count,
                        }
                    )
    baseline_calls = sum(row["solver_calls"] for row in baselines)
    return {
        "runs": runs,
        "run_baselines": baselines,
        "total_runs": len(runs),
        "total_solver_calls_minimum": baseline_calls + sum(row["solver_calls_minimum"] for row in runs),
        "total_solver_calls_if_every_update_accepted": baseline_calls + sum(
            row["solver_calls_if_every_update_accepted"] for row in runs
        ),
        "notes": "Additional proposer feedback-summary calls depend on feedback size; code grading also runs once per evaluated split or candidate.",
    }


def noise_directory(root: str | Path, model: str, dataset: str, seed: int) -> Path:
    """``<root>/<dataset>/noise/<model>/seed_<seed>``."""

    return Path(root) / _safe_token(dataset) / "noise" / _safe_token(model) / f"seed_{seed}"


def noise_configured(
    config: ExperimentConfig,
    *,
    dataset: str,
    model: str,
    seed: int,
    repeats: int = 4,
    placebo: bool = False,
    placebo_skills: str | Path = "configs/placebo_skills.yaml",
) -> dict[str, Any]:
    """Measure evaluation noise (and with ``placebo``, the placebo selection control) for one seed.

    Reuses the shared baseline of the configured acceptance method as repeat 0,
    scoring it first if it does not exist yet.
    """

    models, datasets, _, _ = _selected_items(
        config, model_names=[model], dataset_names=[dataset], seeds=[seed], validation_fractions=None
    )
    model_config, dataset_config = models[0], datasets[0]
    output_root = Path(config.output_dir)
    bundle = load_dataset_bundle(dataset_config.name, seed, **dataset_config.loader_options())
    save_dataset_info(output_root, bundle)
    solver = Solver(
        lm=make_dspy_lm(
            model_config.model,
            model_config.resolved_api_base(),
            model_config.resolved_api_key(),
            temperature=model_config.solver_temperature,
            max_tokens=model_config.max_tokens,
            num_retries=model_config.api_retries,
        )
    )
    method = config.acceptance.to_rule().method
    baseline = ensure_shared_baseline(
        baseline_directory(output_root, model, dataset, seed, method), bundle, solver=solver, model=model, seed=seed
    )
    directory = noise_directory(output_root, model, dataset, seed)
    result = {
        "noise": measure_noise(
            directory, bundle, baseline, solver=solver, repeats=repeats,
            temperature=model_config.solver_temperature,
        ),
        "directory": str(directory),
    }
    if placebo:
        result["placebo"] = measure_placebo(
            directory, bundle, baseline, solver=solver, skills=load_placebo_skills(placebo_skills),
            fractions=config.validation_fractions, seed=seed, rule=config.acceptance.to_rule(),
        )
    return result
