"""Evaluation contract tests without a live model or installed DSPy."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


from fakes import FakeDSPyEvaluate, FakeDSPyExample, FakeDSPySolver
from validation_overfitting.datasets.base import Example
from validation_overfitting.evaluation.evaluate import _evaluate
from validation_overfitting.evaluation.types import GradeResult


def _question(index: int, domain: str = "harp") -> Example:
    return Example(
        id=f"{domain}-{index}",
        domain=domain,
        task=f"question-{index}",
        grading_payload={"format": "expression", "answer": "$1$"},
    )


class DSPyEvaluationTests(unittest.TestCase):
    def setUp(self):
        FakeDSPyEvaluate.options = []
        FakeDSPyEvaluate.suppress_metric = False
        self.dspy_patch = patch.dict(
            sys.modules,
            {"dspy": SimpleNamespace(Example=FakeDSPyExample, Evaluate=FakeDSPyEvaluate)},
        )
        self.dspy_patch.start()
        self.addCleanup(self.dspy_patch.stop)

    def test_gold_is_private_and_accuracy_uses_exact_results(self):
        examples = [_question(index) for index in range(3)]
        solver = FakeDSPySolver({"question-0": " \\boxed{1} ", "question-1": "\\boxed{2}", "question-2": "\\boxed{1}"})

        score, records = _evaluate(examples, solver=solver, skill="current skill")

        self.assertEqual(score, 2 / 3)
        self.assertEqual(solver.bindings, [("current skill", "harp")])
        self.assertEqual(solver.program_inputs, [{"task": ex.task} for ex in examples])
        self.assertEqual([record["correct"] for record in records], [True, False, True])
        self.assertEqual(records[0]["answer"], "\\boxed{1}")
        self.assertEqual(records[0]["details"]["gold_answer"], "$1$")
        self.assertEqual(len(FakeDSPyEvaluate.options), 1)
        self.assertEqual(FakeDSPyEvaluate.options[0]["max_errors"], 0)
        self.assertEqual(FakeDSPyEvaluate.options[0]["num_threads"], 1)
        self.assertTrue(all(ex.input_names == ("task",) for ex in FakeDSPyEvaluate.options[0]["devset"]))

    def test_dspy_path_preserves_grader_details(self):
        examples = [_question(0, "harp")]
        solver = FakeDSPySolver({"question-0": "\\boxed{1}"})
        with patch(
            "validation_overfitting.evaluation.evaluate.grade_many",
            return_value=[GradeResult(True, {"grader": "fixture-harp"})],
        ) as mock_grade:
            score, records = _evaluate(examples, solver=solver, skill="harp skill")
        self.assertEqual(score, 1.0)
        self.assertEqual(solver.bindings, [("harp skill", "harp")])
        self.assertEqual(records[0]["details"], {"grader": "fixture-harp"})
        mock_grade.assert_called_once_with(examples, ["\\boxed{1}"])

    def test_metric_failure_and_missing_grade_are_not_counted_as_wrong_answers(self):
        examples = [_question(0)]
        solver = FakeDSPySolver({"question-0": ""})
        with self.assertRaisesRegex(ValueError, "nonempty answer"):
            _evaluate(examples, solver=solver, skill="")

        solver = FakeDSPySolver({"question-0": "A"})
        FakeDSPyEvaluate.suppress_metric = True
        with self.assertRaisesRegex(RuntimeError, "did not complete grading"):
            _evaluate(examples, solver=solver, skill="")


if __name__ == "__main__":
    unittest.main()
