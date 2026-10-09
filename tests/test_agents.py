"""Focused tests for the DSPy program boundary; no live model is required."""

from __future__ import annotations

import re
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from validation_overfitting.agents import SkillProposer, Solver, make_dspy_lm


class SolverTests(unittest.TestCase):
    def test_task_is_first_and_no_grader_feedback_reaches_solver(self) -> None:
        calls: list[dict] = []

        def fake_predictor(**kwargs: object) -> dict[str, str]:
            calls.append(kwargs)
            return {"answer": " C "}

        solver = Solver(predictor=fake_predictor)
        self.assertEqual(solver.solve("Question with its answer options", "", "mmlu_pro"), "C")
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
            program = solver.program_for("skill text", "mmlu_pro")
            self.assertIsInstance(program, FakeModule)
            self.assertIs(program, solver.program_for("skill text", "mmlu_pro"))
            self.assertEqual(program(task="Question? Options A/B").answer, "A")
            self.assertEqual(solver.solve("Second question", "skill text", "mmlu_pro"), "A")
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
            solver.program_for("", "mmlu_pro")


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
        self.assertEqual(proposal_calls[1]["previous_candidates"], "complete-skill-1")

    def test_overlong_summary_is_compressed_before_continuing(self) -> None:
        summary_calls: list[dict] = []

        def summarize(**kwargs: object) -> dict[str, str]:
            summary_calls.append(kwargs)
            if str(kwargs["feedback_chunk"]).startswith("[No new feedback."):
                return {"updated_summary": "short lessons"}
            return {"updated_summary": "x" * 50}

        proposer = SkillProposer(
            summary_predictor=summarize,
            proposal_predictor=lambda **kw: {"skill_document": "skill"},
            max_summary_chars=20,
        )
        proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 1, "math")
        self.assertEqual(len(summary_calls), 2)
        self.assertEqual(summary_calls[0]["max_summary_chars"], 20)
        self.assertIn("50 characters, over the limit of 20", summary_calls[1]["feedback_chunk"])
        self.assertEqual(summary_calls[1]["previous_summary"], "x" * 50)

    def test_summary_that_stays_too_long_is_an_error(self) -> None:
        calls: list[dict] = []

        def summarize(**kwargs: object) -> dict[str, str]:
            calls.append(kwargs)
            return {"updated_summary": "x" * 50}

        proposer = SkillProposer(
            summary_predictor=summarize,
            proposal_predictor=lambda **kw: {"skill_document": "skill"},
            max_summary_chars=20,
        )
        with self.assertRaisesRegex(ValueError, "exceeded max_summary_chars after 2 compression attempts"):
            proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 1, "math")
        self.assertEqual(len(calls), 3)

    def test_rejects_explicit_validation_record(self) -> None:
        proposer = SkillProposer(summary_predictor=lambda **kw: None, proposal_predictor=lambda **kw: None)
        with self.assertRaisesRegex(ValueError, "not from the training split"):
            proposer.propose(
                "",
                [{"task": "t", "answer": "a", "correct": True, "details": {}, "split": "validation"}],
                1,
                "math",
            )

    def test_incomplete_candidate_is_an_error(self) -> None:
        proposer = SkillProposer(
            summary_predictor=lambda **kw: {"updated_summary": "patterns"},
            proposal_predictor=lambda **kw: {"skill_document": ""},
        )
        with self.assertRaisesRegex(ValueError, "nonempty 'skill_document'"):
            proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 4, "math")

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
            # A copying model repeats whatever earlier candidate it is shown.
            shown = str(kwargs["previous_candidates"])
            if shown.startswith("skill-"):
                return {"skill_document": shown.split("\n\n---\n\n")[0]}
            return {"skill_document": f"skill-{number}-attempt-{kwargs['candidate_attempt']}"}

        proposer = SkillProposer(
            summary_predictor=lambda **kw: {"updated_summary": "patterns"},
            proposal_predictor=propose,
        )
        result = proposer.propose("", [{"task": "t", "answer": "a", "correct": False, "details": {}}], 2, "math")
        self.assertEqual(result, ["skill-1-attempt-1", "skill-2-attempt-2"])
        self.assertEqual(calls[1]["previous_candidates"], "skill-1-attempt-1")
        self.assertIn("earlier candidates are hidden", calls[2]["previous_candidates"])
        self.assertNotIn("skill-1-attempt-1", calls[2]["previous_candidates"])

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
                return SimpleNamespace(skill_document=f"candidate-{kwargs['candidate_number']}")

        fake_dspy = SimpleNamespace(
            Module=FakeModule,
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
        self.assertEqual(result, ["candidate-1", "candidate-2"])
        self.assertEqual(len(summary_calls), 1)
        self.assertEqual([call["candidate_number"] for call in candidate_calls], [1, 2])
        self.assertEqual(candidate_calls[0]["training_summary"], "summary-1")


class LMFactoryTests(unittest.TestCase):
    def test_openai_compatible_model_routing(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_lm(model: str, **kwargs: object) -> object:
            calls.append((model, kwargs))
            return object()

        with patch.dict(sys.modules, {"dspy": SimpleNamespace(LM=fake_lm)}):
            make_dspy_lm("some-qwen-model", "http://localhost:8000/v1", "", max_tokens=100)
        self.assertEqual(calls[0][0], "openai/some-qwen-model")
        self.assertEqual(calls[0][1]["api_base"], "http://localhost:8000/v1")
        self.assertEqual(calls[0][1]["api_key"], "")
        self.assertEqual(calls[0][1]["num_retries"], 0)


if __name__ == "__main__":
    unittest.main()
