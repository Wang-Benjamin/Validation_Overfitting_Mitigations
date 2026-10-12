"""Grade one homogeneous batch through the grader of its dataset."""

from __future__ import annotations

from typing import Sequence

from ..datasets import REGISTRY
from ..datasets.base import Example
from .types import CodeGrader, GradeResult, GraderExecutionError


def grade(example: Example, prediction: str, *, code_grader: CodeGrader | None = None) -> GradeResult:
    return grade_many((example,), (prediction,), code_grader=code_grader)[0]


def grade_many(
    examples: Sequence[Example],
    predictions: Sequence[str],
    *,
    code_grader: CodeGrader | None = None,
) -> list[GradeResult]:
    """Grade one homogeneous batch, preserving input order.

    For code tasks, pass a sandboxed ``CodeGrader``.  The default deliberately
    cannot execute generated Python on the host.
    """

    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have equal lengths")
    if not examples:
        return []
    domains = {example.domain for example in examples}
    if len(domains) != 1:
        raise ValueError("grade_many accepts one domain at a time")
    domain = domains.pop()
    dataset = REGISTRY.get(domain)
    if dataset is None:
        raise ValueError(f"unsupported domain: {domain!r}")
    return dataset.grade(examples, predictions, code_grader=code_grader)


__all__ = ["CodeGrader", "GradeResult", "GraderExecutionError", "grade", "grade_many"]
