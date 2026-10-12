"""DSPy evaluation for tasks with deterministic, per-example graders.

The skill and domain are bound in the solver program. Only ``task`` is marked
as a DSPy input; reference answers and grader data remain private to the
metric. BigCodeBench uses the runner's batched Docker grader instead.
"""

from __future__ import annotations

import os
from typing import Any, Protocol, Sequence

from .data import Example
from .graders import GradeResult, grade


class SkillBoundSolver(Protocol):
    def program_for(self, skill: str, domain: str) -> Any: ...


def evaluate_with_dspy(
    examples: Sequence[Example], *, solver: SkillBoundSolver, skill: str
) -> tuple[float, list[dict[str, Any]]]:
    """Return exact accuracy and graded records from one DSPy evaluation.

    Model calls may run on ``VO_NUM_THREADS`` worker threads (default 1). The
    DSPy metric only records each answer; grading happens afterwards on the
    calling thread, because math-verify's timeout uses ``signal.alarm`` and
    only works on the main thread. A missing answer is an error, including
    when DSPy substitutes a failure score.
    """

    if not examples:
        raise ValueError("Cannot evaluate an empty split")
    domains = {example.domain for example in examples}
    if len(domains) != 1 or next(iter(domains)) not in {"harp", "mmlu_pro"}:
        raise ValueError("DSPy evaluation requires one HARP or MMLU-Pro domain")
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
        return True

    evaluator = dspy.Evaluate(
        devset=devset,
        metric=metric,
        num_threads=_num_threads(),
        max_errors=0,
        display_progress=False,
        display_table=False,
    )
    evaluation = evaluator(program)
    results = evaluation.results
    if len(results) != len(devset):
        raise RuntimeError("DSPy evaluation returned the wrong number of results")

    records: list[dict[str, Any]] = []
    correct_count = 0
    for index, (gold, prediction, score) in enumerate(results):
        if gold is not devset[index]:
            raise RuntimeError("DSPy evaluation changed example order or identity")
        answer = answers_by_object_id.get(id(gold))
        if answer is None or score is not True:
            raise RuntimeError("DSPy evaluation did not complete grading for every example")
        example = examples[index]
        graded: GradeResult = grade(example, answer)
        correct = bool(graded.correct)
        correct_count += int(correct)
        records.append(
            {
                "id": example.id,
                "task": example.task,
                "answer": answer,
                "correct": correct,
                "details": graded.details,
            }
        )
    return correct_count / len(devset), records


def _num_threads() -> int:
    raw = os.environ.get("VO_NUM_THREADS", "1").strip() or "1"
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"VO_NUM_THREADS must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"VO_NUM_THREADS must be a positive integer, got {raw!r}")
    return value


__all__ = ["evaluate_with_dspy"]
