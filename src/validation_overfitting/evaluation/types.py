"""Grading result types shared by dataset graders and the evaluation loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


class GraderExecutionError(RuntimeError):
    """A grader failed, so the run must checkpoint rather than count a wrong answer."""


@dataclass(frozen=True)
class GradeResult:
    correct: bool
    details: Mapping[str, Any] = field(default_factory=dict)
