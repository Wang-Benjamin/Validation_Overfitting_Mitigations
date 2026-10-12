"""Evaluation contract tests without a live model or installed DSPy."""

from __future__ import annotations

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from validation_overfitting.data import Example
from validation_overfitting.graders import GradeResult
from validation_overfitting.runner import _evaluate


def _question(index: int, domain: str = "mmlu_pro") -> Example:
    return Example(
        id=f"{domain}-{index}",
        domain=domain,
        task=f"question-{index}",
        grading_payload=(
            {"answer": "A", "options_count": 2}
            if domain == "mmlu_pro"
            else {"format": "expression", "answer": "$1$"}
        ),
    )


class FakeDSPyExample:
    def __init__(self, **fields):
        self.fields = fields
        for key, value in fields.items():
            setattr(self, key, value)
        self.input_names = ()

    def with_inputs(self, *names):
        self.input_names = names
        return self

    def inputs(self):
        return {name: self.fields[name] for name in self.input_names}


class FakeDSPyEvaluate:
    options: list[dict] = []
    suppress_metric = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.options.append(kwargs)

    def __call__(self, program):
        results = []
        for example in self.kwargs["devset"]:
            prediction = program(**example.inputs())
            score = False if self.suppress_metric else self.kwargs["metric"](example, prediction)
            results.append((example, prediction, score))
        # Deliberately inaccurate: selection must use exact per-example scores.
        return SimpleNamespace(score=0.0, results=results)


class FakeDSPySolver:
    supports_dspy_evaluation = True

    def __init__(self, answers):
        self.answers = answers
        self.program_inputs = []
        self.bindings = []

    def program_for(self, skill, domain):
        self.bindings.append((skill, domain))

        def program(**kwargs):
            self.program_inputs.append(kwargs)
            return SimpleNamespace(answer=self.answers[kwargs["task"]])

        return program

    def solve(self, task, skill, domain):
        raise AssertionError("DSPy evaluation should call the bound program")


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
        solver = FakeDSPySolver({"question-0": " A ", "question-1": "B", "question-2": "A"})

        score, records = _evaluate(examples, solver=solver, skill="current skill")

        self.assertEqual(score, 2 / 3)
        self.assertEqual(solver.bindings, [("current skill", "mmlu_pro")])
        self.assertEqual(solver.program_inputs, [{"task": ex.task} for ex in examples])
        self.assertEqual([record["correct"] for record in records], [True, False, True])
        self.assertEqual(records[0]["answer"], "A")
        self.assertEqual(records[0]["details"]["gold_answer"], "A")
        self.assertEqual(len(FakeDSPyEvaluate.options), 1)
        self.assertEqual(FakeDSPyEvaluate.options[0]["max_errors"], 0)
        self.assertEqual(FakeDSPyEvaluate.options[0]["num_threads"], 1)
        self.assertTrue(all(ex.input_names == ("task",) for ex in FakeDSPyEvaluate.options[0]["devset"]))

    def test_harp_also_uses_dspy_path_and_preserves_grader_details(self):
        examples = [_question(0, "harp")]
        solver = FakeDSPySolver({"question-0": "\\boxed{1}"})
        with patch(
            "validation_overfitting.evaluation.evaluate.grade",
            return_value=GradeResult(True, {"grader": "fixture-harp"}),
        ) as mock_grade:
            score, records = _evaluate(examples, solver=solver, skill="harp skill")
        self.assertEqual(score, 1.0)
        self.assertEqual(solver.bindings, [("harp skill", "harp")])
        self.assertEqual(records[0]["details"], {"grader": "fixture-harp"})
        mock_grade.assert_called_once_with(examples[0], "\\boxed{1}")

    def test_metric_failure_and_missing_grade_are_not_counted_as_wrong_answers(self):
        examples = [_question(0)]
        solver = FakeDSPySolver({"question-0": ""})
        with self.assertRaisesRegex(ValueError, "nonempty answer"):
            _evaluate(examples, solver=solver, skill="")

        solver = FakeDSPySolver({"question-0": "A"})
        FakeDSPyEvaluate.suppress_metric = True
        with self.assertRaisesRegex(RuntimeError, "did not complete grading"):
            _evaluate(examples, solver=solver, skill="")

    def test_bigcodebench_keeps_one_batch_grading_call(self):
        examples = [
            Example(id=f"code-{index}", domain="bigcodebench", task=f"code task {index}", grading_payload={})
            for index in range(2)
        ]

        class CodeSolver:
            supports_dspy_evaluation = True

            def solve(self, task, skill, domain):
                return f"code for {task}"

            def program_for(self, skill, domain):
                raise AssertionError("coding must use the batched grader path")

        class CodeGrader:
            def __init__(self):
                self.calls = []

            def grade_many(self, cases, predictions):
                self.calls.append((cases, predictions))
                return [GradeResult(True, {"grader": "fixture-code"}) for _ in cases]

        grader = CodeGrader()
        score, records = _evaluate(examples, solver=CodeSolver(), skill="", code_grader=grader)
        self.assertEqual(score, 1.0)
        self.assertEqual(len(grader.calls), 1)
        self.assertEqual(grader.calls[0][1], ["code for code task 0", "code for code task 1"])
        self.assertEqual([record["details"]["grader"] for record in records], ["fixture-code"] * 2)


if __name__ == "__main__":
    unittest.main()
