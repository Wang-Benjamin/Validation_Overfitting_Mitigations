"""The solver sees only the task, the skill and the answer-format instruction."""

from __future__ import annotations

import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


from validation_overfitting.llm.solver import Solver


class SolverTests(unittest.TestCase):
    def test_task_is_first_and_no_grader_feedback_reaches_solver(self) -> None:
        calls: list[dict] = []

        def fake_predictor(**kwargs: object) -> dict[str, str]:
            calls.append(kwargs)
            return {"answer": " C "}

        solver = Solver(predictor=fake_predictor)
        self.assertEqual(solver.solve("Question with its answer options", "", "harp"), "C")
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(calls[0]), ["task", "skill_document", "domain_instructions"])
        self.assertEqual(calls[0]["task"], "Question with its answer options")
        self.assertNotIn("tests", calls[0])
        self.assertNotIn("feedback", calls[0])

    def test_solver_does_not_retry_empty_output(self) -> None:
        calls = 0

        def fake_predictor(**kwargs: object) -> dict[str, str]:
            nonlocal calls
            calls += 1
            return {"answer": ""}

        with self.assertRaises(ValueError):
            Solver(predictor=fake_predictor).solve("task", "", "math")
        self.assertEqual(calls, 1)

    def test_live_solver_exposes_skill_bound_dspy_module(self) -> None:
        calls: list[dict] = []
        signatures: list[str] = []
        contexts: list[object] = []

        class FakeModule:
            def __call__(self, **kwargs: object) -> object:
                return self.forward(**kwargs)

        class FakePredict:
            def __init__(self, signature: tuple[str, str]) -> None:
                self.signature = signature

            def __call__(self, **kwargs: object) -> object:
                calls.append(kwargs)
                return SimpleNamespace(answer=" A ")

        def signature(fields: str, instructions: str) -> tuple[str, str]:
            signatures.append(fields)
            return fields, instructions

        @contextmanager
        def context(*, lm: object):
            contexts.append(lm)
            yield

        fake_dspy = SimpleNamespace(
            Module=FakeModule,
            Predict=FakePredict,
            Signature=signature,
            Prediction=lambda **kwargs: SimpleNamespace(**kwargs),
            context=context,
        )
        lm = object()
        with patch.dict(sys.modules, {"dspy": fake_dspy}):
            solver = Solver(lm=lm)
            self.assertTrue(solver.supports_dspy_evaluation)
            program = solver.program_for("skill text", "harp")
            self.assertIsInstance(program, FakeModule)
            self.assertIs(program, solver.program_for("skill text", "harp"))
            self.assertEqual(program(task="Question? Options A/B").answer, "A")
            self.assertEqual(solver.solve("Second question", "skill text", "harp"), "A")
        self.assertEqual(
            signatures, ["task, skill_document, domain_instructions -> answer"]
        )
        self.assertEqual([call["task"] for call in calls], ["Question? Options A/B", "Second question"])
        self.assertTrue(all(list(call) == ["task", "skill_document", "domain_instructions"] for call in calls))
        self.assertTrue(all(call["skill_document"] == "skill text" for call in calls))
        self.assertEqual(contexts, [lm, lm])

    def test_injected_solver_cannot_enter_dspy_evaluation(self) -> None:
        solver = Solver(predictor=lambda **kwargs: {"answer": "A"})
        self.assertFalse(solver.supports_dspy_evaluation)
        with self.assertRaisesRegex(RuntimeError, "not a DSPy program"):
            solver.program_for("", "harp")


if __name__ == "__main__":
    unittest.main()
