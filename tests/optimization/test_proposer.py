"""The skill proposer: every training record is summarized, then distinct candidates are written."""

from __future__ import annotations

import re
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch


from validation_overfitting.optimization.proposer import SkillProposer


class ProposerTests(unittest.TestCase):
    def test_every_training_record_is_processed_in_order_and_candidates_are_complete(self) -> None:
        summary_calls: list[dict] = []
        proposal_calls: list[dict] = []

        def summarize(**kwargs: object) -> dict[str, str]:
            summary_calls.append(kwargs)
            return {"updated_summary": f"seen-through-{kwargs['chunk_number']}"}

        def propose(**kwargs: object) -> dict[str, str]:
            proposal_calls.append(kwargs)
            return {"skill_document": f"complete-skill-{kwargs['candidate_number']}"}

        proposer = SkillProposer(
            summary_mode="rolling",
            summary_predictor=summarize,
            proposal_predictor=propose,
            max_feedback_chars=256,
        )
        records = [
            {
                "id": "first",
                "task": "alpha",
                "answer": "A",
                "correct": False,
                "details": {"feedback": "x" * 700},
                "split": "train",
                "validation_answer": "MUST_NOT_LEAK",
            },
            {
                "id": "second",
                "task": "beta",
                "answer": "B",
                "correct": True,
                "details": {"feedback": "ok"},
                "split": "train",
            },
        ]
        candidates = proposer.propose("old skill", records, 4, "math")

        self.assertEqual(candidates, [f"complete-skill-{i}" for i in range(1, 5)])
        self.assertGreater(len(summary_calls), 2)
        self.assertEqual(
            [call["chunk_number"] for call in summary_calls],
            list(range(1, len(summary_calls) + 1)),
        )
        self.assertTrue(all(call["total_chunks"] == len(summary_calls) for call in summary_calls))
        self.assertTrue(all("current_skill" not in call for call in summary_calls))
        self.assertEqual(summary_calls[0]["previous_summary"], "")
        self.assertEqual(summary_calls[1]["previous_summary"], "seen-through-1")
        all_chunks = "".join(str(call["feedback_chunk"]) for call in summary_calls)
        reconstructed = re.sub(r"\[record \d+ fragment \d+/\d+\]\n", "", all_chunks)
        self.assertIn('"example_id": "first"', reconstructed)
        self.assertIn('"example_id": "second"', reconstructed)
        self.assertLess(reconstructed.index('"example_id": "first"'), reconstructed.index('"example_id": "second"'))
        self.assertIn('"feedback": "' + "x" * 700 + '"', reconstructed)
        self.assertNotIn("MUST_NOT_LEAK", reconstructed)
        self.assertTrue(all(call["training_summary"] == f"seen-through-{len(summary_calls)}" for call in proposal_calls))
        self.assertEqual([call["candidate_number"] for call in proposal_calls], [1, 2, 3, 4])
        # Candidates are written concurrently, so a first attempt sees no earlier candidate.
        self.assertTrue(all(call["previous_candidates"] == "" for call in proposal_calls))

    def test_overlong_summary_is_compressed_before_continuing(self) -> None:
        summary_calls: list[dict] = []

        def summarize(**kwargs: object) -> dict[str, str]:
            summary_calls.append(kwargs)
            if str(kwargs["feedback_chunk"]).startswith("[No new feedback."):
                return {"updated_summary": "short lessons"}
            return {"updated_summary": "x" * 50}

        proposer = SkillProposer(
            summary_mode="rolling",
            summary_predictor=summarize,
            proposal_predictor=lambda **kw: {"skill_document": "skill"},
            max_summary_chars=20,
        )
        proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 1, "math")
        self.assertEqual(len(summary_calls), 2)
        self.assertEqual(summary_calls[0]["max_summary_chars"], 20)
        self.assertIn("50 characters, over the limit of 20", summary_calls[1]["feedback_chunk"])
        self.assertEqual(summary_calls[1]["previous_summary"], "x" * 50)

    def test_default_budget_accepts_full_length_model_summary(self) -> None:
        calls: list[dict] = []
        summary = ("Error mode with supporting training examples. " * 360).strip()

        def summarize(**kwargs: object) -> dict[str, str]:
            calls.append(kwargs)
            return {"updated_summary": summary}

        proposer = SkillProposer(
            summary_predictor=summarize,
            proposal_predictor=lambda **kw: {"skill_document": "skill"},
            threads=1,
        )
        result = proposer.summarize(
            "", [{"task": "t", "answer": "a", "correct": False, "details": {}}], "harp"
        )
        self.assertGreater(len(summary), 12_000)
        self.assertLess(len(summary), 24_000)
        self.assertEqual(result, summary)
        self.assertEqual(len(calls), 1)

    def test_summary_that_stays_too_long_is_an_error(self) -> None:
        calls: list[dict] = []

        def summarize(**kwargs: object) -> dict[str, str]:
            calls.append(kwargs)
            return {"updated_summary": "x" * 50}

        proposer = SkillProposer(
            summary_mode="rolling",
            summary_predictor=summarize,
            proposal_predictor=lambda **kw: {"skill_document": "skill"},
            max_summary_chars=20,
        )
        with self.assertRaisesRegex(ValueError, "exceeded max_summary_chars after 2 compression attempts") as error:
            proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 1, "math")
        self.assertIn("length=50, limit=20", str(error.exception))
        self.assertEqual(len(calls), 3)

    def test_rejects_explicit_validation_record(self) -> None:
        proposer = SkillProposer(summary_mode="rolling", summary_predictor=lambda **kw: None, proposal_predictor=lambda **kw: None)
        with self.assertRaisesRegex(ValueError, "not from the training split"):
            proposer.propose(
                "",
                [{"task": "t", "answer": "a", "correct": True, "details": {}, "split": "validation"}],
                1,
                "math",
            )

    def test_incomplete_candidates_exhaust_retries_and_return_an_empty_batch(self) -> None:
        proposer = SkillProposer(
            summary_mode="rolling",
            summary_predictor=lambda **kw: {"updated_summary": "patterns"},
            proposal_predictor=lambda **kw: {"skill_document": ""},
        )
        candidates = proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 4, "math")
        self.assertEqual(candidates, [])

    def test_duplicate_candidate_is_regenerated(self) -> None:
        attempts: list[tuple[int, int]] = []

        def propose(**kwargs: object) -> dict[str, str]:
            number = int(kwargs["candidate_number"])
            attempt = int(kwargs["candidate_attempt"])
            attempts.append((number, attempt))
            if number == 2 and attempt == 1:
                return {"skill_document": "skill-1"}
            return {"skill_document": f"skill-{number}"}

        proposer = SkillProposer(
            summary_mode="rolling",
            summary_predictor=lambda **kw: {"updated_summary": "patterns"},
            proposal_predictor=propose,
        )
        result = proposer.propose(
            "",
            [{"task": "t", "answer": "a", "correct": False, "details": {}}],
            2,
            "math",
        )
        self.assertEqual(result, ["skill-1", "skill-2"])
        self.assertEqual(attempts, [(1, 1), (2, 1), (2, 2)])

    def test_duplicate_retry_hides_earlier_candidates(self) -> None:
        calls: list[dict] = []

        def propose(**kwargs: object) -> dict[str, str]:
            calls.append(kwargs)
            number = int(kwargs["candidate_number"])
            # A collapsing model writes the same skill for every first attempt.
            if kwargs["candidate_attempt"] == 1:
                return {"skill_document": "same skill"}
            return {"skill_document": f"skill-{number}-attempt-{kwargs['candidate_attempt']}"}

        proposer = SkillProposer(
            summary_mode="rolling",
            summary_predictor=lambda **kw: {"updated_summary": "patterns"},
            proposal_predictor=propose,
        )
        result = proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 2, "math")
        self.assertEqual(result, ["same skill", "skill-2-attempt-2"])
        self.assertEqual([call["previous_candidates"] for call in calls[:2]], ["", ""])
        self.assertEqual((calls[2]["candidate_number"], calls[2]["candidate_attempt"]), (2, 2))
        self.assertIn("earlier candidates are hidden", calls[2]["previous_candidates"])
        self.assertNotIn("same skill", calls[2]["previous_candidates"])

    def test_live_proposer_is_composed_dspy_module(self) -> None:
        summary_calls: list[dict] = []
        candidate_calls: list[dict] = []

        class FakeModule:
            def __call__(self, **kwargs: object) -> object:
                return self.forward(**kwargs)

        class FakePredict:
            def __init__(self, signature: tuple[str, str]) -> None:
                self.output_field = signature[0].split("->", 1)[1].strip()

            def __call__(self, **kwargs: object) -> object:
                if self.output_field == "updated_summary":
                    summary_calls.append(kwargs)
                    return SimpleNamespace(updated_summary=f"summary-{len(summary_calls)}")
                candidate_calls.append(kwargs)
                rule = (
                    "When a denominator might vanish, list its zero cases first and verify each in the original equation."
                    if kwargs["candidate_number"] == 1 else
                    "When a geometry diagram suggests equal angles, derive each angle from a named theorem and check that all triangle sums agree."
                )
                return SimpleNamespace(skill_document=(
                    f"candidate-{kwargs['candidate_number']}\n## Error-driven correction\n{rule}"
                ))

        fake_dspy = SimpleNamespace(
            Module=FakeModule,
            Adapter=type("FakeAdapter", (), {}),
            Predict=FakePredict,
            Signature=lambda fields, instructions: (fields, instructions),
            Prediction=lambda **kwargs: SimpleNamespace(**kwargs),
            context=lambda **kwargs: nullcontext(),
        )
        with patch.dict(sys.modules, {"dspy": fake_dspy}):
            proposer = SkillProposer(lm=object(), max_feedback_chars=200)
            self.assertIsInstance(proposer.program, FakeModule)
            self.assertIsInstance(proposer.program.summarizer, FakePredict)
            self.assertIsInstance(proposer.program.candidate_generator, FakePredict)
            result = proposer.propose(
                "prior skill",
                [{"task": "t", "answer": "a", "correct": False, "details": {"feedback": "wrong"}}],
                2,
                "math",
            )
        self.assertEqual(len(result), 2)
        self.assertTrue(all("## Error-driven correction" in text for text in result))
        self.assertEqual(len(summary_calls), 1)
        self.assertEqual([call["candidate_number"] for call in candidate_calls], [1, 2])
        self.assertEqual(candidate_calls[0]["training_summary"], "summary-1")


if __name__ == "__main__":
    unittest.main()
