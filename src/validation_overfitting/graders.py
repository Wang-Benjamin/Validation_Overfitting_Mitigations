"""Compatibility shim; graders now live with their datasets.

Batch grading is in :mod:`validation_overfitting.evaluation.grading`, result
types in :mod:`validation_overfitting.evaluation.types`, and each dataset's
grader in its module under :mod:`validation_overfitting.datasets`.
"""

from __future__ import annotations

from .datasets.bigcodebench import DockerBigCodeBenchGrader, strip_code_fence
from .datasets.math import _grade_math, extract_last_boxed
from .datasets.mmlu_pro import _extract_choice, _grade_mmlu
from .evaluation.grading import grade, grade_many
from .evaluation.types import CodeGrader, GradeResult, GraderExecutionError

__all__ = [
    "CodeGrader",
    "DockerBigCodeBenchGrader",
    "GradeResult",
    "GraderExecutionError",
    "extract_last_boxed",
    "grade",
    "grade_many",
    "strip_code_fence",
    "_extract_choice",
    "_grade_math",
    "_grade_mmlu",
]
