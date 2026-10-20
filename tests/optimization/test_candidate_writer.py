"""Exercise candidate formatting and parsing with real DSPy and scripted output."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

try:
    import dspy
except ImportError:
    dspy = None

from validation_overfitting.optimization.candidate_writer import _candidate_message, _parse_skill_document
from validation_overfitting.optimization.proposer import SkillProposer


_SKILL = (
    "# Reusable skill\n\n"
    "## Error-driven correction\n"
    "When dividing an equation by an expression that may be zero, separate "
    "the zero case before dividing. Solve the nonzero case under its stated "
    "restriction, then verify every candidate by substitution into the original equation."
)
_ECHO = (
    "[[ ## skill_document ## ]]\nharp\n\n"
    "[[ ## current_skill ## ]]\n\n"
    "[[ ## training_summary ## ]]\nA copied training error ledger\n\n"
    "[[ ## completed ## ]]"
)


class CandidateFormatTests(unittest.TestCase):
    def test_context_strings_are_data_and_only_signature_inputs_are_sent(self):
        inputs = {"domain": "harp", "training_summary": "## A heading\nA training ledger", "hidden": "secret"}
        message = _candidate_message(SimpleNamespace(input_fields={"domain": None, "training_summary": None}), inputs)
        self.assertNotIn("[[ ##", message)
        self.assertNotIn("secret", message)
        self.assertIn('"training_summary": "## A heading\\nA training ledger"', message)
        self.assertTrue(message.endswith("End after the last reusable rule."))

    def test_transcript_echo_is_rejected_instead_of_parsing_harp_as_the_skill(self):
        self.assertEqual(_parse_skill_document(_ECHO), {"skill_document": ""})

    def test_markdown_and_one_outer_markdown_fence_preserve_the_skill(self):
        self.assertEqual(_parse_skill_document(_SKILL), {"skill_document": _SKILL})
        self.assertEqual(_parse_skill_document("```markdown\n" + _SKILL + "\n```"), {"skill_document": _SKILL})


@unittest.skipIf(dspy is None, "DSPy is not installed")
class CandidateDSPyTests(unittest.TestCase):
    def test_real_predict_retries_echo_once_and_uses_markdown_adapter_only_for_candidates(self):
        from dspy.lm15 import Message, Response, Usage

        class ScriptedEngine:
            def __init__(self):
                self.requests = []
                self.outputs = iter([
                    "[[ ## updated_summary ## ]]\nOne training error: lost zero case during division.\n[[ ## completed ## ]]",
                    _ECHO,
                    _SKILL,
                ])

            def complete(self, request):
                self.requests.append(request)
                return Response(
                    id=None, model=request.model, message=Message.assistant(next(self.outputs)),
                    finish_reason="stop", usage=Usage(input_tokens=20, output_tokens=30),
                )

        engine = ScriptedEngine()
        lm = dspy.LM("custom/candidate-fixture", engine=engine, cache=False)
        proposer = SkillProposer(
            lm=lm, threads=1, summary_mode="rolling", max_duplicate_retries=1, min_candidate_chars=200,
        )
        adapter_before = dspy.settings.adapter
        skills = proposer.propose("", [{
            "task": "Solve a training equation", "answer": "incorrect solution",
            "correct": False, "details": {"gold_answer": "0"}, "split": "train",
        }], 1, "harp")

        self.assertEqual(skills, [_SKILL])
        self.assertIsInstance(proposer.program, dspy.Module)
        self.assertIsInstance(proposer.proposal_predictor, dspy.Predict)
        self.assertIs(dspy.settings.adapter, adapter_before)
        self.assertEqual(len(engine.requests), 3)  # summary, rejected echo, successful retry; no hidden fallback
        self.assertIn("[[ ##", engine.requests[0].messages[-1].text)
        for request in engine.requests[1:]:
            self.assertNotIn("[[ ##", str(request.system))
            self.assertNotIn("[[ ##", request.messages[-1].text)
            self.assertIn('"focus_error_id": "train_record_0"', request.messages[-1].text)
            self.assertIn("incorrect solution", request.messages[-1].text)
        self.assertIn("previous response did not contain a usable skill", engine.requests[2].messages[-1].text)


if __name__ == "__main__":
    unittest.main()
