"""Evaluate a skill on a split: DSPy evaluation for live solvers, solve-then-grade otherwise.

For live solvers the skill and domain are bound in the solver program. Only
``task`` is marked as a DSPy input; reference answers and grader data remain
private to the metric. Solvers without DSPy programs (injected predictors and
test fakes) answer the tasks one by one.

With an answer log, every answered question is appended as soon as it is
answered, and a resumed pass answers only the questions still missing.
Answers already logged are never asked again, so a resumed pass keeps them
even when the solver samples (temperature above 0).

A stored answer holds the solver's reasoning and its final answer (see
``solution.py``); only the final answer is graded.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, Sequence

from ..datasets.base import Example
from ..utils.io import _AnswerLog, _load_answer_log
from .grading import grade_many
from .metrics import accuracy
from .solution import final_answer
from .types import GradeResult

if TYPE_CHECKING:
    from ..optimization.loop import SolverProtocol


class SkillBoundSolver(Protocol):
    def program_for(self, skill: str, domain: str) -> Any: ...


def _answer_with_dspy(
    examples: Sequence[Example],
    *,
    solver: SkillBoundSolver,
    skill: str,
    on_answer: Callable[[str, str], None],
) -> list[str]:
    """Answer every example through one DSPy evaluation, in input order.

    Model calls may run on ``VO_NUM_THREADS`` worker threads (default 1). The
    DSPy metric only records each answer; grading happens afterwards on the
    calling thread, because math-verify's timeout uses ``signal.alarm`` and
    only works on the main thread. A missing answer is an error, including
    when DSPy substitutes a failure score.
    """

    domains = {example.domain for example in examples}
    if len(domains) != 1 or next(iter(domains)) not in {"harp"}:
        raise ValueError("DSPy evaluation requires one HARP domain")
    domain = next(iter(domains))

    try:
        import dspy
    except ImportError as exc:
        raise ImportError("DSPy is required for live evaluation") from exc

    program = solver.program_for(skill, domain)
    devset = [
        dspy.Example(task=example.task, private_example=example).with_inputs("task")
        for example in examples
    ]
    answers_by_object_id: dict[int, str] = {}

    def metric(gold: Any, prediction: Any) -> bool:
        answer = getattr(prediction, "answer", None)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("DSPy solver returned no nonempty answer")
        answers_by_object_id[id(gold)] = answer.strip()
        on_answer(gold.private_example.id, answer.strip())
        return True

    # Disable DSPy straggler resubmission for checkpointed evaluations.
    import importlib

    evaluation_backend = importlib.import_module(dspy.Evaluate.__module__)
    executor_class = getattr(evaluation_backend, "ParallelExecutor", None)
    if executor_class is not None and not getattr(executor_class, "_vo_no_resubmission", False):
        class CheckpointExecutor(executor_class):
            _vo_no_resubmission = True

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.timeout = 0

        evaluation_backend.ParallelExecutor = CheckpointExecutor

    evaluator = dspy.Evaluate(
        devset=devset,
        metric=metric,
        num_threads=_num_threads(),
        max_errors=0,
        provide_traceback=True,
        display_progress=False,
        display_table=False,
    )
    evaluation = evaluator(program)
    results = evaluation.results
    if len(results) != len(devset):
        raise RuntimeError("DSPy evaluation returned the wrong number of results")

    answers: list[str] = []
    for index, (gold, prediction, score) in enumerate(results):
        if gold is not devset[index]:
            raise RuntimeError("DSPy evaluation changed example order or identity")
        answer = answers_by_object_id.get(id(gold))
        if answer is None or score is not True:
            raise RuntimeError("DSPy evaluation did not complete grading for every example")
        answers.append(answer)
    return answers


def _graded_records(
    examples: Sequence[Example], answers: Sequence[str]
) -> tuple[float, list[dict[str, Any]]]:
    # Each stored answer keeps the reasoning; only the final answer is graded.
    grades: list[GradeResult] = grade_many(examples, [final_answer(answer) for answer in answers])
    if len(grades) != len(examples):
        raise RuntimeError("Grader returned the wrong number of results")
    records = [
        {
            "id": example.id,
            "task": example.task,
            "answer": answer,
            "correct": bool(result.correct),
            "details": result.details,
        }
        for example, answer, result in zip(examples, answers, grades, strict=True)
    ]
    score = accuracy(record["correct"] for record in records)
    assert score is not None
    return score, records


def evaluate_with_dspy(
    examples: Sequence[Example], *, solver: SkillBoundSolver, skill: str
) -> tuple[float, list[dict[str, Any]]]:
    """Return exact accuracy and graded records from one DSPy evaluation."""

    if not examples:
        raise ValueError("Cannot evaluate an empty split")
    answers = _answer_with_dspy(examples, solver=solver, skill=skill, on_answer=lambda *_: None)
    return _graded_records(examples, answers)


def _num_threads() -> int:
    raw = os.environ.get("VO_NUM_THREADS", "1").strip() or "1"
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"VO_NUM_THREADS must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"VO_NUM_THREADS must be a positive integer, got {raw!r}")
    return value


def _uses_dspy(examples: Sequence[Example], solver: Any) -> bool:
    domains = {example.domain for example in examples}
    return (
        len(domains) == 1
        and next(iter(domains)) in {"harp"}
        and bool(getattr(solver, "supports_dspy_evaluation", False))
    )


def evaluate_pass(
    examples: Sequence[Example],
    *,
    solver: SolverProtocol,
    skill: str,
    answer_log: Path | None = None,
    reuse: Mapping[str, str] | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    """Answer and grade ``examples``; with ``answer_log``, resume from earlier answers.

    Answers already in the log, then answers in ``reuse`` (from another pass
    with the same skill), are taken as given; only the remaining questions
    reach the solver, so a complete log means no model calls. Grading always
    runs over the whole pass, in input order.
    """

    if not examples:
        raise ValueError("Cannot evaluate an empty split")
    answers = _load_answer_log(answer_log) if answer_log is not None else {}
    wanted = {example.id for example in examples}
    for example_id, answer in (reuse or {}).items():
        if example_id in wanted:
            answers.setdefault(example_id, answer)
    unknown = set(answers) - {example.id for example in examples}
    if unknown:
        raise ValueError(f"{answer_log} has answers for questions outside this pass: {sorted(unknown)[:3]}")
    missing = [example for example in examples if example.id not in answers]
    if missing:
        log = _AnswerLog(answer_log) if answer_log is not None else None

        def record(example_id: str, answer: str) -> None:
            answers[example_id] = answer
            if log is not None:
                log.write(example_id, answer)

        if log is not None:
            log.__enter__()
        try:
            if _uses_dspy(missing, solver):
                _answer_with_dspy(missing, solver=solver, skill=skill, on_answer=record)
            else:
                for example in missing:
                    record(example.id, solver.solve(example.task, skill, example.domain))
        finally:
            if log is not None:
                log.__exit__(None, None, None)
    return _graded_records(examples, [answers[example.id] for example in examples])


def _evaluate(
    examples: Sequence[Example],
    *,
    solver: SolverProtocol,
    skill: str,
) -> tuple[float, list[dict[str, Any]]]:
    return evaluate_pass(examples, solver=solver, skill=skill)


__all__ = ["SkillBoundSolver", "evaluate_pass", "evaluate_with_dspy", "_evaluate", "_num_threads"]
