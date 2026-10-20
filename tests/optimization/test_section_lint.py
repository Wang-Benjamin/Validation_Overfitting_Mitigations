"""The v3 section checks reject the unusable rules seen in the error_grounded_v1 candidates."""

from __future__ import annotations

import unittest

from validation_overfitting.optimization.section_lint import COPY_CHARS, copies_text, lint_section, retry_note
from validation_overfitting.optimization.targeted import write_sections
from validation_overfitting.optimization.error_tagging import ErrorType, ErrorTypes

# Rules taken from (or modelled on) candidates of the error_grounded_v1 run.
BAD = {
    "reference_answer": [
        "CHECK that the final simplified form matches the reference answer provided.",
        "Verify the sum aligns with the gold answer.",
    ],
    "example_specific": [
        "CHECK that the final answer matches the letter, such as option (E) in the example.",
        "Use the method from this example.",
        "If the answer is choice (B), double-check it.",
    ],
    "record_id": ["As in train_record_12, list all cases.", "See harp/2019/AMC_10A/5."],
    "refusal": [
        "DO request clarification on the list of numbers to evaluate.",
        "Recognize that the question is incomplete and cannot be solved without additional information.",
        "State the inability to determine the answer due to missing data.",
    ],
}

GOOD = [
    "- WHEN a problem asks for all integer solutions, DO list the cases by sign, for example x < 0, x = 0 "
    "and x > 0. CHECK that the cases cover every integer exactly once.",
    "- Before boxing the answer, substitute it back into the original equation.",
    "- For multiple-choice problems, compute the value first, then box the letter of the matching choice.",
    "### Counting\n- Fix an order for the objects (a) before choosing, (b) before arranging.",
]


class LintTests(unittest.TestCase):
    def test_each_bad_rule_is_flagged_with_its_issue(self):
        for issue, texts in BAD.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertIn(issue, lint_section(text))

    def test_general_guidance_passes(self):
        for text in GOOD:
            with self.subTest(text=text):
                self.assertEqual(lint_section(text), [])

    def test_copied_training_text_is_flagged(self):
        problem = "Let ABC be a triangle with AB = 13, BC = 14 and CA = 15. Find the length of the altitude from A to BC."
        self.assertTrue(len(problem) >= COPY_CHARS)
        copied = "- When you see: let abc be a triangle with ab = 13, bc = 14 and ca = 15. find the length of the altitude."
        self.assertEqual(lint_section(copied, [problem]), ["copied_text"])
        self.assertFalse(copies_text("- Drop an altitude and use the Pythagorean theorem twice.", [problem]))

    def test_retry_note_names_the_issues(self):
        note = retry_note(["refusal", "copied_text"])
        self.assertIn("refuse", note)
        self.assertIn("copied text", note)


class WriterIntegrationTests(unittest.TestCase):
    def test_a_flagged_section_is_regenerated(self):
        types = ErrorTypes((ErrorType("missed_cases", "d", "Covering all cases"), ErrorType("other", "o", targetable=False)))
        table = {"error_types": [{"error_type": "missed_cases", "count": 1}], "training_examples": 1, "correct": 0,
                 "incorrect": 1, "training_accuracy": 0.0, "unboxed_rate": 0.0, "truncation_rate_estimate": 0.0,
                 "truncation_rule": "r", "untagged": 0, "accuracy_by_category": {}}
        table["error_types"][0].update(share_of_errors=1.0, targetable=True, by_category={}, examples=[])
        records = [{"id": "a", "task": "t", "answer": "x", "correct": False, "details": {}, "reference_solution": "s"}]
        tags = {"a": {"error_type": "missed_cases", "cause": "c", "valid": True}}
        replies = iter(["- If numbers are missing, request clarification.", "- List the cases by sign before solving."])
        notes = []

        def writer(**kwargs):
            notes.append(kwargs["retry_note"])
            return {"section": next(replies)}

        candidates, _ = write_sections("# Skill\n", table, records, tags, 1, "harp", types,
                                       writer=writer, call=lambda p, **kw: p(**kw))
        self.assertIn("List the cases by sign", candidates[0])
        self.assertIn("refuse", notes[1])


if __name__ == "__main__":
    unittest.main()
