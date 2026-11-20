"""The solver: one model prediction per task, conditioned on the current skill document.

The solver receives only a task and the current skill. Live calls use a
composed ``dspy.Module`` with a ``dspy.Predict`` submodule; an injected
predictor callable allows tests without a model endpoint or DSPy.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable

from ..datasets.harp import INSTRUCTION as _HARP_INSTRUCTION
from ..datasets.livemath import INSTRUCTION as _LIVEMATH_INSTRUCTION
from ..optimization.prompts import _SOLVER_INSTRUCTIONS
from .client import _read_output, _require_dspy


_DOMAIN_INSTRUCTIONS = {
    "math": _HARP_INSTRUCTION,
    "livemath": _LIVEMATH_INSTRUCTION,
}


_DOMAIN_ALIASES = {
    "harp": "math",
    "math": "math",
    "livemath": "livemath",
    "livemathematicianbench": "livemath",
}


def _domain_instruction(domain: str) -> str:
    key = _DOMAIN_ALIASES.get(domain.strip().lower().replace("-", "_"))
    if key is None:
        return "Return the answer in the format requested by the task."
    return _DOMAIN_INSTRUCTIONS[key]


def _solver_program(lm: Any, skill: str, domain: str) -> Any:
    """Build a DSPy program with a skill fixed for one evaluation pass."""

    dspy = _require_dspy()
    domain_instructions = _domain_instruction(domain)

    class SkillConditionedSolver(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predictor = dspy.Predict(
                dspy.Signature(
                    "task, skill_document, domain_instructions -> answer",
                    _SOLVER_INSTRUCTIONS,
                )
            )

        def forward(self, task: str) -> Any:
            if not isinstance(task, str) or not task.strip():
                raise ValueError("task must be a nonempty string")
            context = dspy.context(lm=lm) if lm is not None else nullcontext()
            with context:
                result = self.predictor(
                    task=task,
                    skill_document=skill,
                    domain_instructions=domain_instructions,
                )
            return dspy.Prediction(answer=_read_output(result, "answer"))

    return SkillConditionedSolver()


class Solver:
    """One model prediction per task; never supplies grader tests or retries."""

    def __init__(self, lm: Any = None, predictor: Callable[..., Any] | None = None):
        self.lm = lm
        self.supports_dspy_evaluation = predictor is None
        self.predictor = predictor
        self._programs: dict[tuple[str, str], Any] = {}

    def program_for(self, skill: str, domain: str) -> Any:
        """Return a skill-bound DSPy Module for ``dspy.Evaluate``.

        The skill is held by the module so evaluation examples need only expose
        ``task`` as an input; reference answers and tests remain labels.
        """

        if not self.supports_dspy_evaluation:
            raise RuntimeError("an injected predictor is not a DSPy program")
        if not isinstance(skill, str):
            raise TypeError("skill must be a string")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be a nonempty string")
        key = (skill, domain)
        if key not in self._programs:
            self._programs[key] = _solver_program(self.lm, skill, domain)
        return self._programs[key]

    def solve(self, task: str, skill: str, domain: str) -> str:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a nonempty string")
        if not isinstance(skill, str):
            raise TypeError("skill must be a string")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be a nonempty string")
        if self.supports_dspy_evaluation:
            result = self.program_for(skill, domain)(task=task)
        else:
            assert self.predictor is not None
            result = self.predictor(
                task=task,
                skill_document=skill,
                domain_instructions=_domain_instruction(domain),
            )
        return _read_output(result, "answer")


__all__ = ["Solver"]
