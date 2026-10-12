"""Compatibility shim; grading now lives in :mod:`validation_overfitting.evaluation.grading`.

Result types are in :mod:`validation_overfitting.evaluation.types` and the
HARP grader in :mod:`validation_overfitting.datasets.harp`.
"""

from __future__ import annotations

from .datasets.harp import extract_last_boxed
from .evaluation.grading import grade, grade_many
from .evaluation.types import GradeResult, GraderExecutionError

__all__ = ["GradeResult", "GraderExecutionError", "extract_last_boxed", "grade", "grade_many"]
