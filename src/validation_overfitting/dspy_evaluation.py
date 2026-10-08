"""DSPy evaluation for tasks with deterministic, per-example graders.

The skill and domain are bound in the solver program. Only ``task`` is marked
as a DSPy input; reference answers and grader data remain private to the
metric. BigCodeBench uses the runner's batched Docker grader instead.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from .data import Example
from .graders import GradeResult, grade


class SkillBoundSolver(Protocol):
    def program_for(self, skill: str, domain: str) -> Any: ...


def evaluate_with_dspy(
    examples: Sequence[Example], *, solver: SkillBoundSolver, skill: str
) -> tuple[float, list[dict[str, Any]]]:
    """Return exact accuracy and graded records from one DSPy evaluation.

    DSPy's aggregate ``EvaluationResult.score`` is a rounded percentage, so
    selection uses the per-example scores in ``results`` instead. A missing
    metric result is an error, including when DSPy substitutes a failure score.
    """

    if not examples:
        raise ValueError("Cannot evaluate an empty split")
    domains = {example.domain for example in examples}
    if len(domains) != 1 or next(iter(domains)) not in {"math", "mmlu_pro"}:
        raise ValueError("DSPy evaluation requires one MATH or MMLU-Pro domain")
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
    grades_by_object_id: dict[int, GradeResult] = {}

    def metric(gold: Any, prediction: Any) -> bool:
        answer = getattr(prediction, "answer", None)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("DSPy solver returned no nonempty answer")
        result = grade(gold.private_example, answer.strip())
        grades_by_object_id[id(gold)] = result
        return bool(result.correct)

    evaluator = dspy.Evaluate(
        devset=devset,
        metric=metric,
        num_threads=1,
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
        graded = grades_by_object_id.get(id(gold))
        if graded is None:
            raise RuntimeError("DSPy evaluation did not complete grading for every example")
        if not isinstance(score, bool) or score is not graded.correct:
            raise RuntimeError("DSPy evaluation score disagrees with the deterministic grader")
        answer = getattr(prediction, "answer", None)
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("DSPy evaluation has an empty answer")
        correct_count += int(score)
        example = examples[index]
        records.append(
            {
                "id": example.id,
                "task": example.task,
                "answer": answer.strip(),
                "correct": score,
                "details": graded.details,
            }
        )
    return correct_count / len(devset), records


__all__ = ["evaluate_with_dspy"]
