"""Grade one homogeneous batch through the grader of its dataset."""

from __future__ import annotations

from typing import Sequence

from ..datasets import REGISTRY
from ..datasets.base import Example
from .types import GradeResult, GraderExecutionError


def grade(example: Example, prediction: str) -> GradeResult:
    return grade_many((example,), (prediction,))[0]


def grade_many(
    examples: Sequence[Example],
    predictions: Sequence[str],
) -> list[GradeResult]:
    """Grade one homogeneous batch, preserving input order."""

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
    return dataset.grade(examples, predictions)


__all__ = ["GradeResult", "GraderExecutionError", "grade", "grade_many"]
