"""Explicit skill-selection loop with a reusable, fixed validation subset."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from random import Random
from typing import Any, Protocol, Sequence

from .data import DatasetBundle, Example
from .dspy_evaluation import evaluate_with_dspy
from .graders import GradeResult, grade_many
from .metrics import accuracy
from .progress import progress
from .reporting import RunStore


class SolverProtocol(Protocol):
    def solve(self, task: str, skill: str, domain: str) -> str: ...


class ProposerProtocol(Protocol):
    def propose(
        self, skill: str, records: list[dict[str, Any]], count: int, domain: str
    ) -> list[str]: ...


@dataclass(frozen=True)
class RunSpec:
    model: str
    dataset: str
    seed: int
    validation_fraction: float
    epochs: int = 10
    candidate_count: int = 4
    train_examples: int | None = None
    train_sampling: str = "fixed"

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.candidate_count < 1:
            raise ValueError("epochs and candidate_count must be positive")
        if not 0 < self.validation_fraction <= 1:
            raise ValueError("validation_fraction must be in (0, 1]")
        if self.train_examples is not None and self.train_examples < 1:
            raise ValueError("train_examples must be positive")
        if self.train_sampling not in {"fixed", "per_epoch"}:
            raise ValueError("train_sampling must be 'fixed' or 'per_epoch'")


def validation_subset(examples: Sequence[Example], fraction: float, seed: int) -> tuple[Example, ...]:
    """Return a prefix of one seeded order, making subset sizes nested."""

    if not examples:
        raise ValueError("Validation pool is empty")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    ordered = sorted(examples, key=lambda example: example.id)
    Random(seed).shuffle(ordered)
    return tuple(ordered[: max(1, math.ceil(len(ordered) * fraction))])


def training_subset(
    examples: Sequence[Example],
    size: int | None,
    *,
    seed: int,
    epoch: int,
    mode: str = "fixed",
) -> tuple[Example, ...]:
    """Return the training examples used in one epoch.

    ``size=None`` (or a size covering the whole split) keeps every example in
    its original order. Otherwise a seeded sample is drawn from the split
    sorted by ID: ``fixed`` reuses one sample for every epoch, ``per_epoch``
    draws a new one each epoch. Retries of an epoch get the same sample.
    """

    if size is None or size >= len(examples):
        return tuple(examples)
    if size < 1:
        raise ValueError("training subset size must be positive")
    if mode not in {"fixed", "per_epoch"}:
        raise ValueError("mode must be 'fixed' or 'per_epoch'")
    ordered = sorted(examples, key=lambda example: example.id)
    key = f"train-sample:{seed}" if mode == "fixed" else f"train-sample:{seed}:epoch:{epoch}"
    return tuple(Random(key).sample(ordered, size))


def _ids_hash(examples: Sequence[Example]) -> str:
    payload = json.dumps(sorted(example.id for example in examples), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _evaluate(
    examples: Sequence[Example],
    *,
    solver: SolverProtocol,
    skill: str,
    code_grader: Any = None,
) -> tuple[float, list[dict[str, Any]]]:
    if not examples:
        raise ValueError("Cannot evaluate an empty split")
    domains = {example.domain for example in examples}
    if (
        len(domains) == 1
        and next(iter(domains)) in {"math", "mmlu_pro"}
        and getattr(solver, "supports_dspy_evaluation", False)
    ):
        return evaluate_with_dspy(examples, solver=solver, skill=skill)
    predictions = [solver.solve(example.task, skill, example.domain) for example in examples]
    grades: list[GradeResult] = grade_many(examples, predictions, code_grader=code_grader)
    if len(grades) != len(examples):
        raise RuntimeError("Grader returned the wrong number of results")
    records = [
        {
            "id": example.id,
            "task": example.task,
            "answer": prediction,
            "correct": bool(result.correct),
            "details": result.details,
        }
        for example, prediction, result in zip(examples, predictions, grades, strict=True)
    ]
    score = accuracy(record["correct"] for record in records)
    assert score is not None
    return score, records


def _candidate_texts(texts: list[str], expected_count: int) -> list[str]:
    if len(texts) != expected_count:
        raise RuntimeError(f"Proposer returned {len(texts)} candidates; expected {expected_count}")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise RuntimeError("Proposer returned an empty or invalid skill candidate")
    if len(set(texts)) != len(texts):
        raise RuntimeError("Proposer returned duplicate skill candidates")
    return texts


def _training_feedback_records(
    examples: Sequence[Example], records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Reveal coding tests only after the training answer has been graded."""

    if len(examples) != len(records):
        raise ValueError("Training examples and graded records have different lengths")
    feedback: list[dict[str, Any]] = []
    for example, record in zip(examples, records, strict=True):
        enriched = dict(record)
        if example.domain == "bigcodebench":
            test_cases = example.grading_payload.get("test")
            if not isinstance(test_cases, str) or not test_cases:
                raise ValueError(f"BigCodeBench training example {example.id} lacks test cases")
            enriched["details"] = {**record["details"], "test_cases": test_cases}
        feedback.append(enriched)
    return feedback


def _completed_epochs(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (event for event in history if event.get("record_type") == "epoch"),
        key=lambda event: int(event["epoch"]),
    )


def run_experiment(
    bundle: DatasetBundle,
    *,
    solver: SolverProtocol,
    proposer: ProposerProtocol,
    store: RunStore,
    spec: RunSpec,
    code_grader: Any = None,
) -> dict[str, Any]:
    """Run or resume one model–dataset–seed–validation-size experiment.

    This function does not use validation or test records as proposer input.
    A failure stops the run instead of silently converting infrastructure
    problems into incorrect answers.
    """

    if spec.dataset != bundle.name:
        raise ValueError(f"Run expects {spec.dataset!r}, got {bundle.name!r}")
    if not bundle.train or not bundle.validation or not bundle.test:
        raise ValueError("Dataset must have nonempty train, validation, and test splits")
    selected_val = validation_subset(bundle.validation, spec.validation_fraction, spec.seed)
    manifest = {
        "model": spec.model,
        "dataset": spec.dataset,
        "dataset_revision": bundle.revision,
        "seed": spec.seed,
        "validation_fraction": spec.validation_fraction,
        "validation_size": len(selected_val),
        "selected_validation_ids_sha256": _ids_hash(selected_val),
        "selected_validation_ids": [example.id for example in selected_val],
        "split_ids": {name: list(ids) for name, ids in bundle.split_ids.items()},
        "split_hashes": bundle.split_hashes,
        "dataset_metadata": dict(bundle.metadata),
        "epochs": spec.epochs,
        "candidate_count": spec.candidate_count,
        "starting_skill": "empty",
    }
    if spec.train_examples is not None:
        # Recorded only when sampling is on, so existing full-split runs resume unchanged.
        manifest["train_sampling"] = {
            "examples_per_epoch": min(spec.train_examples, len(bundle.train)),
            "mode": spec.train_sampling,
            "pool_size": len(bundle.train),
        }
    store.save_manifest(manifest)
    history = store.load_history()
    if not history:
        recovered_baseline = store.load_baseline()
        if recovered_baseline is not None:
            # The process may have stopped after the atomic baseline artifact
            # was written but before its history event was appended.
            store.append_event(recovered_baseline)
            history = [recovered_baseline]
    # A candidate's JSON artifact is written before its history event. Recover
    # that event if the process stopped in between, so validation access is
    # still counted when the interrupted epoch is retried.
    store.reconcile_candidate_events()
    history = store.load_history()
    baselines = [event for event in history if event.get("record_type") == "baseline"]
    if len(baselines) > 1:
        raise RuntimeError("Run history has more than one baseline")

    if baselines:
        baseline = baselines[0]
        baseline_val_accuracy = float(baseline["validation_accuracy"])
        baseline_test_accuracy = float(baseline["test_accuracy"])
        completed = _completed_epochs(history)
        last_complete_epoch = int(completed[-1]["epoch"]) if completed else 0
        orphaned_validation_evaluations = sum(
            int(event.get("validation_example_count", 0))
            for event in history
            if event.get("record_type") == "candidate"
            and int(event.get("epoch", 0)) > last_complete_epoch
        )
        if completed:
            latest = completed[-1]
            expected_epochs = list(range(1, int(latest["epoch"]) + 1))
            if [int(event["epoch"]) for event in completed] != expected_epochs:
                raise RuntimeError("Run history has missing or duplicate completed epochs")
            skill_version = int(latest["skill_version"])
            current_skill_attempt = int(latest.get("skill_attempt", 0))
            current_skill = store.load_skill(skill_version, attempt=current_skill_attempt)
            val_accuracy = float(latest["validation_accuracy"])
            test_accuracy = float(latest["test_accuracy"])
            cumulative_val_evals = (
                int(latest["cumulative_validation_evaluations"])
                + orphaned_validation_evaluations
            )
            far_numerator = int(latest["far_numerator"])
            far_denominator = int(latest["far_denominator"])
            first_epoch = int(latest["epoch"]) + 1
        else:
            skill_version = 0
            current_skill_attempt = 0
            current_skill = store.load_skill(0)
            val_accuracy = float(baseline["validation_accuracy"])
            test_accuracy = float(baseline["test_accuracy"])
            cumulative_val_evals = (
                int(baseline["cumulative_validation_evaluations"])
                + orphaned_validation_evaluations
            )
            far_numerator = far_denominator = 0
            first_epoch = 1
    else:
        if history:
            raise RuntimeError("Run history contains events but no baseline")
        current_skill = ""
        skill_version = 0
        current_skill_attempt = 0
        store.save_skill(skill_version, current_skill)
        progress(
            f"baseline: scoring {len(selected_val)} validation and {len(bundle.test)} test problems "
            "with an empty skill"
        )
        val_accuracy, val_records = _evaluate(
            selected_val, solver=solver, skill=current_skill, code_grader=code_grader
        )
        test_accuracy, test_records = _evaluate(
            bundle.test, solver=solver, skill=current_skill, code_grader=code_grader
        )
        store.save_predictions("validation", 0, val_records)
        store.save_predictions("test", 0, test_records)
        cumulative_val_evals = len(selected_val)
        baseline_event = {
            "record_type": "baseline",
            "epoch": 0,
            "model": spec.model,
            "dataset": spec.dataset,
            "seed": spec.seed,
            "validation_fraction": spec.validation_fraction,
            "validation_size": len(selected_val),
            "skill_version": 0,
            "train_accuracy": None,
            "validation_accuracy": val_accuracy,
            "test_accuracy": test_accuracy,
            "cumulative_validation_evaluations": cumulative_val_evals,
            "far_numerator": 0,
            "far_denominator": 0,
            "far_rate": None,
        }
        store.save_baseline(baseline_event)
        store.append_event(baseline_event)
        progress(f"baseline done: validation {val_accuracy:.2%}, test {test_accuracy:.2%}")
        far_numerator = far_denominator = 0
        first_epoch = 1
        baseline_val_accuracy = val_accuracy
        baseline_test_accuracy = test_accuracy

    for epoch in range(first_epoch, spec.epochs + 1):
        previous_attempts = [
            int(event.get("attempt", 0))
            for event in store.load_history()
            if int(event.get("epoch", -1)) == epoch
            and event.get("record_type") in {"epoch_attempt_start", "candidate"}
        ]
        attempt = max(previous_attempts, default=-1) + 1
        store.append_event(
            {"record_type": "epoch_attempt_start", "epoch": epoch, "attempt": attempt}
        )
        pre_skill_version = skill_version
        pre_skill_attempt = current_skill_attempt
        pre_val_accuracy = val_accuracy
        pre_test_accuracy = test_accuracy
        epoch_train = training_subset(
            bundle.train, spec.train_examples, seed=spec.seed, epoch=epoch, mode=spec.train_sampling
        )
        progress(
            f"epoch {epoch}/{spec.epochs} (attempt {attempt}): solving {len(epoch_train)} training problems; "
            f"current validation {val_accuracy:.2%}, test {test_accuracy:.2%}"
        )
        train_accuracy, train_records = _evaluate(
            epoch_train, solver=solver, skill=current_skill, code_grader=code_grader
        )
        progress(
            f"epoch {epoch}: training accuracy {train_accuracy:.2%}; summarizing feedback, "
            f"then writing {spec.candidate_count} candidate skills"
        )
        train_records = _training_feedback_records(epoch_train, train_records)
        store.save_predictions("train", epoch, train_records, attempt=attempt)
        candidates = _candidate_texts(
            proposer.propose(current_skill, train_records, spec.candidate_count, bundle.name),
            spec.candidate_count,
        )

        candidate_scores: list[float] = []
        for index, candidate_skill in enumerate(candidates):
            progress(
                f"epoch {epoch}: scoring candidate {index + 1}/{len(candidates)} "
                f"on {len(selected_val)} validation problems"
            )
            candidate_score, candidate_records = _evaluate(
                selected_val, solver=solver, skill=candidate_skill, code_grader=code_grader
            )
            progress(
                f"epoch {epoch}: candidate {index + 1} validation {candidate_score:.2%} "
                f"(to beat: {val_accuracy:.2%})"
            )
            cumulative_val_evals += len(selected_val)
            store.save_candidate(
                epoch,
                index,
                candidate_skill,
                candidate_score,
                predictions=candidate_records,
                metadata={"incumbent_skill_version": pre_skill_version},
                attempt=attempt,
            )
            candidate_scores.append(candidate_score)

        best_index = max(range(len(candidate_scores)), key=candidate_scores.__getitem__)
        accepted = candidate_scores[best_index] > val_accuracy
        if accepted:
            candidate_skill = candidates[best_index]
            progress(
                f"epoch {epoch}: accepted candidate {best_index + 1}; "
                f"scoring {len(bundle.test)} test problems"
            )
            next_test_accuracy, test_records = _evaluate(
                bundle.test, solver=solver, skill=candidate_skill, code_grader=code_grader
            )
            skill_version += 1
            store.save_skill(skill_version, candidate_skill, attempt=attempt)
            store.save_predictions("test", epoch, test_records, attempt=attempt)
            current_skill = candidate_skill
            current_skill_attempt = attempt
            val_accuracy = candidate_scores[best_index]
            test_accuracy = next_test_accuracy
            far_denominator += 1
            if test_accuracy <= pre_test_accuracy:
                far_numerator += 1

        event = {
            "record_type": "epoch",
            "epoch": epoch,
            "attempt": attempt,
            "model": spec.model,
            "dataset": spec.dataset,
            "seed": spec.seed,
            "validation_fraction": spec.validation_fraction,
            "validation_size": len(selected_val),
            "pre_skill_version": pre_skill_version,
            "pre_skill_attempt": pre_skill_attempt,
            "skill_version": skill_version,
            "skill_attempt": current_skill_attempt,
            "train_accuracy": train_accuracy,
            "validation_accuracy": val_accuracy,
            "test_accuracy": test_accuracy,
            "candidate_validation_accuracies": candidate_scores,
            "accepted": accepted,
            "accepted_candidate": best_index if accepted else None,
            "test_evaluated": accepted,
            "validation_delta": val_accuracy - pre_val_accuracy,
            "test_delta": test_accuracy - pre_test_accuracy if accepted else None,
            "validation_gain": val_accuracy - baseline_val_accuracy,
            "test_gain": test_accuracy - baseline_test_accuracy,
            "cumulative_validation_evaluations": cumulative_val_evals,
            "far_numerator": far_numerator,
            "far_denominator": far_denominator,
            "far_rate": far_numerator / far_denominator if far_denominator else None,
        }
        if spec.train_examples is not None:
            event["train_size"] = len(epoch_train)
            event["train_ids_sha256"] = _ids_hash(epoch_train)
        store.append_event(event)
        progress(
            f"epoch {epoch} done: validation {val_accuracy:.2%}, test {test_accuracy:.2%} "
            f"({'accepted a new skill' if accepted else 'kept the previous skill'})"
        )

    return {
        "model": spec.model,
        "dataset": spec.dataset,
        "seed": spec.seed,
        "validation_fraction": spec.validation_fraction,
        "completed_epochs": spec.epochs,
        "skill_version": skill_version,
        "validation_accuracy": val_accuracy,
        "test_accuracy": test_accuracy,
        "far_numerator": far_numerator,
        "far_denominator": far_denominator,
        "far_rate": far_numerator / far_denominator if far_denominator else None,
    }
