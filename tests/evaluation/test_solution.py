"""Stored solutions keep the reasoning; grading reads only the final answer."""

from __future__ import annotations

import unittest

from validation_overfitting.datasets.base import Example
from validation_overfitting.evaluation.evaluate import evaluate_pass
from validation_overfitting.evaluation.solution import FINAL_ANSWER_MARKER, final_answer, join_solution


def _question(index: int) -> Example:
    return Example(
        id=f"harp-{index}", domain="harp", task=f"question-{index}",
        grading_payload={"format": "expression", "answer": "$1$"},
    )


class _Solver:
    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts

    def solve(self, task: str, skill: str, domain: str) -> str:
        return self.texts[task]


class SolutionTextTests(unittest.TestCase):
    def test_join_and_split(self) -> None:
        text = join_solution("  step one\nstep two  ", " \\boxed{1} ")
        self.assertEqual(text, "step one\nstep two" + FINAL_ANSWER_MARKER + "\\boxed{1}")
        self.assertEqual(final_answer(text), "\\boxed{1}")

    def test_without_reasoning_the_text_is_the_answer(self) -> None:
        self.assertEqual(join_solution(None, " \\boxed{1} "), "\\boxed{1}")
        self.assertEqual(join_solution("   ", "\\boxed{1}"), "\\boxed{1}")
        self.assertEqual(final_answer("\\boxed{1}"), "\\boxed{1}")

    def test_the_last_marker_separates_the_answer(self) -> None:
        text = join_solution("quoted" + FINAL_ANSWER_MARKER + "\\boxed{9}", "\\boxed{1}")
        self.assertEqual(final_answer(text), "\\boxed{1}")


class GradingReadsTheFinalAnswerTests(unittest.TestCase):
    def test_a_boxed_value_in_the_reasoning_is_not_graded(self) -> None:
        examples = [_question(0), _question(1)]
        solver = _Solver({
            # Right answer tried in the reasoning, wrong final answer.
            "question-0": join_solution("Maybe \\boxed{1}? No.", "\\boxed{2}"),
            # Wrong value in the reasoning, right final answer.
            "question-1": join_solution("First try \\boxed{3}, fixed below.", "\\boxed{1}"),
        })
        score, records = evaluate_pass(examples, solver=solver, skill="")
        self.assertEqual([record["correct"] for record in records], [False, True])
        self.assertEqual(score, 0.5)
        # The full solution, reasoning included, is what gets stored.
        self.assertIn("Maybe", records[0]["answer"])


if __name__ == "__main__":
    unittest.main()
