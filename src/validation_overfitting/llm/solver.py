"""The solver: one model prediction per task, conditioned on the current skill document.

The solver receives only a task and the current skill. Live calls use a
composed ``dspy.Module`` with a ``dspy.ChainOfThought`` submodule, so the
model writes its step-by-step reasoning before a short final answer. The
returned text keeps both (see ``evaluation/solution.py``); only the final
answer is graded. An injected predictor callable allows tests without a
model endpoint or DSPy.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable, Mapping

from ..datasets.harp import INSTRUCTION as _HARP_INSTRUCTION
from ..evaluation.solution import join_solution
from ..optimization.prompts import _SOLVER_INSTRUCTIONS
from ..utils.progress import progress
from .client import _read_output, _require_dspy


# Recorded in each run's config.json.
SOLVER_PROGRAM = "chain_of_thought"


_DOMAIN_INSTRUCTIONS = {
    "math": _HARP_INSTRUCTION,
}


_DOMAIN_ALIASES = {
    "harp": "math",
    "math": "math",
}


def _domain_instruction(domain: str) -> str:
    key = _DOMAIN_ALIASES.get(domain.strip().lower().replace("-", "_"))
    if key is None:
        return "Return the answer in the format requested by the task."
    return _DOMAIN_INSTRUCTIONS[key]


def _solution_text(result: Any) -> str:
    """Reasoning (when the predictor returns one) and final answer as one stored text."""

    if isinstance(result, Mapping):
        reasoning = result.get("reasoning")
    else:
        reasoning = getattr(result, "reasoning", None)
    return join_solution(reasoning if isinstance(reasoning, str) else None, _read_output(result, "answer"))


def _solver_program(lm: Any, skill: str, domain: str) -> Any:
    """Build a DSPy program with a skill fixed for one evaluation pass."""

    dspy = _require_dspy()
    domain_instructions = _domain_instruction(domain)

    class SkillConditionedSolver(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predictor = dspy.ChainOfThought(
                dspy.Signature(
                    "task, skill_document, domain_instructions -> answer",
                    _SOLVER_INSTRUCTIONS,
                )
            )

        def forward(self, task: str) -> Any:
            if not isinstance(task, str) or not task.strip():
                raise ValueError("task must be a nonempty string")
            context = dspy.context(lm=lm) if lm is not None else nullcontext()
            from dspy.utils.exceptions import AdapterParseError

            try:
                with context:
                    result = self.predictor(
                        task=task,
                        skill_document=skill,
                        domain_instructions=domain_instructions,
                    )
            except AdapterParseError as exc:
                fields = exc.parsed_result
                if isinstance(fields, Mapping) and "answer" in fields:
                    raise
                reasoning = fields.get("reasoning") if isinstance(fields, Mapping) else None
                progress("solver response could not be parsed with a final answer; grading as incorrect")
                return dspy.Prediction(answer=join_solution(
                    reasoning if isinstance(reasoning, str) else None, "No final answer"
                ))
            answer = result.get("answer") if isinstance(result, Mapping) else getattr(result, "answer", None)
            if not isinstance(answer, str) or not answer.strip():
                reasoning = result.get("reasoning") if isinstance(result, Mapping) else getattr(result, "reasoning", None)
                progress("solver response has an empty final answer; grading as incorrect")
                return dspy.Prediction(answer=join_solution(
                    reasoning if isinstance(reasoning, str) else None, "No final answer"
                ))
            return dspy.Prediction(answer=_solution_text(result))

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
            return _read_output(self.program_for(skill, domain)(task=task), "answer")
        assert self.predictor is not None
        result = self.predictor(
            task=task,
            skill_document=skill,
            domain_instructions=_domain_instruction(domain),
        )
        return _solution_text(result)


__all__ = ["SOLVER_PROGRAM", "Solver"]
