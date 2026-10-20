"""The solver sees only the task, the skill and the answer-format instruction."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


from validation_overfitting.evaluation.solution import FINAL_ANSWER_MARKER, final_answer, join_solution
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

        class FakeChainOfThought:
            def __init__(self, signature: tuple[str, str]) -> None:
                self.signature = signature

            def __call__(self, **kwargs: object) -> object:
                calls.append(kwargs)
                return SimpleNamespace(reasoning=" Work. ", answer=" A ")

        def signature(fields: str, instructions: str) -> tuple[str, str]:
            signatures.append(fields)
            return fields, instructions

        @contextmanager
        def context(*, lm: object):
            contexts.append(lm)
            yield

        fake_dspy = SimpleNamespace(
            Module=FakeModule,
            ChainOfThought=FakeChainOfThought,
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
            self.assertEqual(program(task="Question? Options A/B").answer, join_solution("Work.", "A"))
            self.assertEqual(solver.solve("Second question", "skill text", "harp"), join_solution("Work.", "A"))
        self.assertEqual(
            signatures, ["task, skill_document, domain_instructions -> answer"]
        )
        self.assertEqual([call["task"] for call in calls], ["Question? Options A/B", "Second question"])
        self.assertTrue(all(list(call) == ["task", "skill_document", "domain_instructions"] for call in calls))
        self.assertTrue(all(call["skill_document"] == "skill text" for call in calls))
        self.assertEqual(contexts, [lm, lm])

    def test_injected_predictor_reasoning_is_kept_before_the_answer(self) -> None:
        solver = Solver(predictor=lambda **kwargs: {"reasoning": "2 + 2 = 4.", "answer": "\\boxed{4}"})
        text = solver.solve("task", "", "harp")
        self.assertEqual(text, "2 + 2 = 4." + FINAL_ANSWER_MARKER + "\\boxed{4}")
        self.assertEqual(final_answer(text), "\\boxed{4}")

    @unittest.skipUnless(importlib.util.find_spec("dspy"), "needs DSPy")
    def test_live_solver_asks_for_reasoning_before_the_answer(self) -> None:
        from dspy.utils import DummyLM

        lm = DummyLM([{"reasoning": "Add the numbers.", "answer": "\\boxed{2}"}])
        text = Solver(lm=lm).solve("What is 1 + 1?", "", "harp")
        self.assertEqual(text, join_solution("Add the numbers.", "\\boxed{2}"))
        system = lm.history[0]["messages"][0]["content"]
        self.assertLess(system.index("`reasoning`"), system.index("`answer`"))

    def test_injected_solver_cannot_enter_dspy_evaluation(self) -> None:
        solver = Solver(predictor=lambda **kwargs: {"answer": "A"})
        self.assertFalse(solver.supports_dspy_evaluation)
        with self.assertRaisesRegex(RuntimeError, "not a DSPy program"):
            solver.program_for("", "harp")


if __name__ == "__main__":
    unittest.main()
