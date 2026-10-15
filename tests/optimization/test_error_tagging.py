"""Proposer protocol v3 error tagging: one tag per wrong training answer, counts made by code."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest

from validation_overfitting.datasets.base import Example
from validation_overfitting.optimization.error_tagging import (
    ANSWER_TAIL_CHARS, SOLUTION_HEAD_CHARS, TRUNCATION_CHARS, UNTAGGED_CAUSE,
    ErrorType, ErrorTypes, build_error_table, load_error_types, parse_tag_reply, render_error_table,
    tag_errors, tag_inputs, training_feedback_records,
)
from validation_overfitting.results.store import RunStore

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "error_types.yaml"


def _types() -> ErrorTypes:
    return ErrorTypes((
        ErrorType("missed_cases", "Cases are missing.", "Covering all cases"),
        ErrorType("arithmetic_slip", "A calculation is wrong.", "Arithmetic"),
        ErrorType("other", "None fits.", targetable=False),
    ))


def _example(index: int, category: str = "level_1/algebra", solution: str = "") -> Example:
    return Example(
        id=f"train-{index}", domain="harp", task=f"Problem {index}", grading_payload={"answer": "1"},
        category=category, private_metadata={"reference_solutions": (solution,) if solution else ()},
    )


def _records(correct: list[bool], answers: list[str] | None = None) -> list[dict]:
    return [
        {
            "id": f"train-{index}", "task": f"Problem {index}",
            "answer": (answers[index] if answers else ("\\boxed{1}" if ok else "\\boxed{2}")),
            "correct": ok, "details": {"gold_answer": "1"},
            "category": "level_1/algebra" if index % 2 == 0 else "level_2/geometry",
            "reference_solution": f"solution {index}",
        }
        for index, ok in enumerate(correct)
    ]


def _call(predictor, **kwargs):
    return predictor(**kwargs)


class ScriptedTagger:
    """Returns scripted replies per problem; the last reply repeats."""

    def __init__(self, replies: dict[str, list[dict]] | None = None, default: dict | None = None):
        self.replies = replies or {}
        self.default = default or {"error_type": "missed_cases", "cause": "A case was missed."}
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
            script = self.replies.get(kwargs["problem"], [])
            attempt = sum(1 for call in self.calls if call["problem"] == kwargs["problem"])
        if script:
            return script[min(attempt, len(script)) - 1]
        return self.default


class ErrorTypesTests(unittest.TestCase):
    def test_config_file_lists_the_fixed_types(self):
        types = load_error_types(CONFIG)
        self.assertEqual(types.names, (
            "arithmetic_slip", "misread_question", "wrong_method", "missed_cases", "counting_over_or_under",
            "geometry_setup", "answer_form_or_unboxed", "truncated", "other", "problem_defect",
        ))
        self.assertEqual([t.name for t in types.types if not t.targetable], ["other", "problem_defect"])

    def test_names_are_normalized_and_validated(self):
        types = _types()
        self.assertEqual(types.normalize(" Missed Cases "), "missed_cases")
        self.assertEqual(types.normalize("arithmetic-slip"), "arithmetic_slip")
        self.assertIsNone(types.normalize("made_up"))
        with self.assertRaisesRegex(ValueError, "other"):
            ErrorTypes((ErrorType("a", "x", "A"),))
        with self.assertRaisesRegex(ValueError, "title"):
            ErrorTypes((ErrorType("a", "x"), ErrorType("other", "y", targetable=False)))


class FeedbackRecordTests(unittest.TestCase):
    def test_join_adds_category_and_solution_and_refuses_other_records(self):
        examples = [_example(0, solution="the solution"), _example(1, "level_3/geometry")]
        records = [
            {"id": "train-0", "task": "Problem 0", "answer": "a", "correct": False, "details": {"gold_answer": "1"}},
            {"id": "train-1", "task": "Problem 1", "answer": "b", "correct": True, "details": {}},
        ]
        joined = training_feedback_records(examples, records)
        self.assertEqual(joined[0]["reference_solution"], "the solution")
        self.assertEqual(joined[1]["category"], "level_3/geometry")
        self.assertEqual(joined[1]["reference_solution"], "")
        with self.assertRaisesRegex(ValueError, "training examples"):
            training_feedback_records(examples, [{**records[0], "id": "validation-0"}])

    def test_prompt_shows_answer_tail_solution_head_and_gold(self):
        record = _records([False])[0]
        record["answer"] = "x" * 100 + "END" + "y" * ANSWER_TAIL_CHARS
        record["reference_solution"] = "START" + "z" * (SOLUTION_HEAD_CHARS + 50)
        inputs = tag_inputs(record, _types())
        self.assertTrue(inputs["model_answer_end"].endswith("y" * 10))
        self.assertNotIn("END", inputs["model_answer_end"])
        self.assertTrue(inputs["reference_solution_start"].startswith("START"))
        self.assertLessEqual(len(inputs["reference_solution_start"]), SOLUTION_HEAD_CHARS + 10)
        self.assertEqual(inputs["correct_final_answer"], "1")
        self.assertEqual([t["name"] for t in inputs["error_types"]], ["missed_cases", "arithmetic_slip", "other"])


class ParseReplyTests(unittest.TestCase):
    def test_reads_plain_fenced_and_thinking_replies(self):
        self.assertEqual(parse_tag_reply('{"error_type": "other", "cause": "c"}'), {"error_type": "other", "cause": "c"})
        self.assertEqual(
            parse_tag_reply('Here:\n```json\n{"error_type": "truncated", "cause": "Ran out."}\n```')["error_type"],
            "truncated",
        )
        self.assertEqual(parse_tag_reply('<think>{"error_type": "x"}</think>{"error_type": "other", "cause": "c"}')["error_type"], "other")
        self.assertEqual(parse_tag_reply("no json here"), {"error_type": "", "cause": ""})


class TagErrorsTests(unittest.TestCase):
    def test_tags_only_wrong_answers_and_retries_invalid_replies(self):
        records = _records([False, True, False, False])
        tagger = ScriptedTagger({
            "Problem 2": [{"error_type": "bogus", "cause": "x"}, {"error_type": "Arithmetic Slip", "cause": "Sign  error."}],
            "Problem 3": [{"error_type": "missed_cases", "cause": ""}],
        })
        tags = tag_errors(records, _types(), tagger=tagger, call=_call, max_retries=2)
        self.assertEqual(list(tags), ["train-0", "train-2", "train-3"])
        self.assertEqual(tags["train-0"], {"id": "train-0", "error_type": "missed_cases", "cause": "A case was missed.", "attempts": 1, "valid": True})
        self.assertEqual((tags["train-2"]["error_type"], tags["train-2"]["cause"], tags["train-2"]["attempts"]), ("arithmetic_slip", "Sign error.", 2))
        self.assertEqual((tags["train-3"]["error_type"], tags["train-3"]["cause"], tags["train-3"]["valid"]), ("other", UNTAGGED_CAUSE, False))
        self.assertEqual(sum(1 for call in tagger.calls if call["problem"] == "Problem 3"), 3)
        self.assertTrue(all(call["problem"] != "Problem 1" for call in tagger.calls))
        retry = [call for call in tagger.calls if call["problem"] == "Problem 2"][1]
        self.assertIn("not a JSON object", retry["retry_note"])

    def test_a_restart_skips_tagged_answers(self):
        records = _records([False, False, False])
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / "error_tags.jsonl"
            first = ScriptedTagger()
            tag_errors(records[:2], _types(), tagger=first, call=_call, state_path=state)
            with state.open("a", encoding="utf-8") as stream:
                stream.write('{"id": "train-2", "error_')  # a line cut off by a crash
            second = ScriptedTagger(default={"error_type": "arithmetic_slip", "cause": "New."})
            tags = tag_errors(records, _types(), tagger=second, call=_call, state_path=state, threads=4)
            self.assertEqual([call["problem"] for call in second.calls], ["Problem 2"])
            self.assertEqual(tags["train-0"]["error_type"], "missed_cases")
            self.assertEqual(tags["train-2"]["error_type"], "arithmetic_slip")
            with self.assertRaisesRegex(ValueError, "outside this epoch"):
                tag_errors(records[:1], _types(), tagger=second, call=_call, state_path=state)

    def test_concurrent_tagging_keeps_record_order(self):
        records = _records([False] * 20)
        tags = tag_errors(records, _types(), tagger=ScriptedTagger(), call=_call, threads=8)
        self.assertEqual(list(tags), [record["id"] for record in records])


class ErrorTableTests(unittest.TestCase):
    def test_counts_rates_and_examples_come_from_code(self):
        answers = ["\\boxed{1}", "no box", "\\boxed{2}", "z" * TRUNCATION_CHARS, "\\boxed{3}", "\\boxed{4}"]
        records = _records([True, False, False, False, False, False], answers)
        tags = {
            "train-1": {"id": "train-1", "error_type": "missed_cases", "cause": "c1", "valid": True},
            "train-2": {"id": "train-2", "error_type": "missed_cases", "cause": "c2", "valid": True},
            "train-3": {"id": "train-3", "error_type": "arithmetic_slip", "cause": "c3", "valid": True},
            "train-4": {"id": "train-4", "error_type": "missed_cases", "cause": "c4", "valid": True},
            "train-5": {"id": "train-5", "error_type": "other", "cause": UNTAGGED_CAUSE, "valid": False},
        }
        table = build_error_table(records, tags, _types(), examples_per_type=2)
        self.assertEqual((table["training_examples"], table["correct"], table["incorrect"]), (6, 1, 5))
        self.assertAlmostEqual(table["training_accuracy"], 1 / 6)
        self.assertAlmostEqual(table["unboxed_rate"], 2 / 6)
        self.assertAlmostEqual(table["truncation_rate_estimate"], 1 / 6)
        self.assertEqual(table["untagged"], 1)
        self.assertEqual(table["error_counts"], {"missed_cases": 3, "arithmetic_slip": 1, "other": 1})
        self.assertEqual([row["error_type"] for row in table["error_types"]], ["missed_cases", "arithmetic_slip", "other"])
        top = table["error_types"][0]
        self.assertEqual(top["examples"], [{"id": "train-1", "cause": "c1"}, {"id": "train-2", "cause": "c2"}])
        self.assertEqual(top["by_category"], {"level_1/algebra": 2, "level_2/geometry": 1})
        self.assertEqual(table["error_types"][2]["examples"], [])  # untagged answers give no example
        self.assertEqual(table["accuracy_by_category"]["level_1/algebra"], {"examples": 3, "correct": 1, "accuracy": 1 / 3})
        markdown = render_error_table(table)
        self.assertIn("| missed_cases | 3 | 60.0% | yes |", markdown)
        self.assertIn("- arithmetic_slip (train-3): c3", markdown)

    def test_store_saves_table_and_tags(self):
        records = _records([False])
        tags = {"train-0": {"id": "train-0", "error_type": "missed_cases", "cause": "c", "valid": True}}
        table = build_error_table(records, tags, _types())
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            path = store.save_error_table(2, table, tags)
            self.assertEqual(path.name, "epoch_002_error_table.json")
            self.assertEqual(json.loads(path.read_text())["error_counts"]["missed_cases"], 1)
            saved = (Path(temp) / "train" / "epoch_002_error_tags.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(saved[0])["cause"], "c")


@unittest.skipUnless(importlib.util.find_spec("dspy"), "needs DSPy")
class PlainChatTaggerTests(unittest.TestCase):
    def test_tagger_sends_json_context_and_parses_the_reply(self):
        import dspy
        from types import SimpleNamespace
        from validation_overfitting.optimization.error_tagging import tagging_predictor

        class FixedLM(dspy.BaseLM):
            def __init__(self):
                super().__init__(model="fixed")
                self.seen = []

            def forward(self, prompt=None, messages=None, **kwargs):
                self.seen.append(messages)
                message = SimpleNamespace(content='{"error_type": "missed_cases", "cause": "Missed x = 0."}', tool_calls=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message, finish_reason="stop", index=0)],
                    usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, model="fixed",
                )

        lm = FixedLM()
        with dspy.context(lm=lm):
            result = tagging_predictor()(**tag_inputs(_records([False])[0], _types()))
        self.assertEqual((result.error_type, result.cause), ("missed_cases", "Missed x = 0."))
        user = lm.seen[0][-1]["content"]
        self.assertIn('"reference_solution_start": "solution 0"', user)
        self.assertNotIn("[[ ##", user)


if __name__ == "__main__":
    unittest.main()
