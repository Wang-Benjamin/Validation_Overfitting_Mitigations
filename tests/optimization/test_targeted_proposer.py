"""Proposer protocol v3: one targeted section per candidate, spliced into the current skill by code."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fakes import _fixture_rows
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.optimization.error_tagging import ErrorType, ErrorTypes, load_error_types
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.optimization.targeted import (
    APPROACHES, MIN_LENGTH_LIMIT, SKILL_TITLE, TargetedProposer, clean_section_body, length_limit,
    rank_targets, splice_section, target_examples, write_sections,
)
from validation_overfitting.pipeline import run_configured
from validation_overfitting.results.store import RunStore

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "error_types.yaml"


def _types() -> ErrorTypes:
    return ErrorTypes((
        ErrorType("missed_cases", "Cases are missing.", "Covering all cases"),
        ErrorType("arithmetic_slip", "A calculation is wrong.", "Arithmetic slips"),
        ErrorType("other", "None fits.", targetable=False),
    ))


def _table(counts: dict[str, int]) -> dict:
    ranked = sorted(counts, key=lambda name: (-counts[name], name))
    return {
        "training_examples": 10, "correct": 10 - sum(counts.values()), "incorrect": sum(counts.values()),
        "training_accuracy": 0.5, "unboxed_rate": 0.0, "truncation_rate_estimate": 0.0,
        "truncation_rule": "rule", "untagged": 0, "accuracy_by_category": {},
        "error_counts": counts,
        "error_types": [
            {"error_type": name, "count": counts[name], "share_of_errors": 0.5,
             "targetable": name != "other", "by_category": {}, "examples": []}
            for name in ranked
        ],
    }


def _call(predictor, **kwargs):
    return predictor(**kwargs)


class Writer:
    """Section writer stub: replies per target error type from a script; the last reply repeats."""

    def __init__(self, script: dict[str, list[str]] | None = None):
        self.script = script or {}
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
            name = kwargs["target_error_type"]
            attempt = sum(1 for call in self.calls if call["target_error_type"] == name)
        replies = self.script.get(name) or [f"- When {name} is likely, do X and check Y ({kwargs['approach'][:12]})."]
        return {"section": replies[min(attempt, len(replies)) - 1]}


class TargetRankingTests(unittest.TestCase):
    def test_slots_follow_frequency_and_reuse_types_with_another_approach(self):
        table = _table({"missed_cases": 3, "arithmetic_slip": 1, "other": 5})
        self.assertEqual(
            rank_targets(table, _types(), 4),
            [("missed_cases", 0), ("arithmetic_slip", 0), ("missed_cases", 1), ("arithmetic_slip", 1)],
        )
        self.assertEqual(rank_targets(_table({"other": 4}), _types(), 4), [])
        self.assertEqual(rank_targets(_table({"missed_cases": 0}), _types(), 2), [])

    def test_length_limit(self):
        self.assertEqual(length_limit(""), MIN_LENGTH_LIMIT)
        self.assertEqual(length_limit("x" * 10_000), 13_000)


class SpliceTests(unittest.TestCase):
    def test_new_skill_gets_a_title(self):
        self.assertEqual(splice_section("", "## A", "- do a"), f"{SKILL_TITLE}\n\n## A\n\n- do a\n")

    def test_appends_a_new_section_and_keeps_everything_else(self):
        skill = "# Skill\n\nGeneral advice.\n\n## A\n\n- do a\n"
        result = splice_section(skill, "## B", "- do b")
        self.assertTrue(result.startswith(skill.rstrip()))
        self.assertTrue(result.endswith("## B\n\n- do b\n"))

    def test_replaces_only_the_section_with_the_same_heading(self):
        skill = "# Skill\n\nIntro.\n\n## A\n\n- old a\n\n### detail\n\n- old detail\n\n## B\n\n- keep b\n"
        result = splice_section(skill, "## A", "- new a")
        self.assertEqual(result, "# Skill\n\nIntro.\n\n## A\n\n- new a\n\n## B\n\n- keep b\n")
        self.assertEqual(splice_section(result, "## B", "- new b"), "# Skill\n\nIntro.\n\n## A\n\n- new a\n\n## B\n\n- new b\n")

    def test_body_cleaning(self):
        self.assertEqual(clean_section_body("## A\n- x", "## A"), ("- x", ""))
        self.assertEqual(clean_section_body("```markdown\n- x\n```", "## A"), ("- x", ""))
        self.assertEqual(clean_section_body("<think>hmm</think>\n- x", "## A"), ("- x", ""))
        self.assertEqual(clean_section_body("- x\n## Other\n- y", "## A")[1], "structure")
        self.assertEqual(clean_section_body("  ", "## A"), ("", "empty"))
        self.assertEqual(clean_section_body("- x\n### Sub\n- y", "## A")[1], "")


class WriteSectionsTests(unittest.TestCase):
    def _write(self, writer, skill="# Skill\n\nKeep this intro.\n", counts=None, **kwargs):
        records = [
            {"id": f"train-{i}", "task": f"Problem {i}", "answer": "\\boxed{2}", "correct": False,
             "details": {"gold_answer": "1"}, "category": "c", "reference_solution": f"solution {i}"}
            for i in range(4)
        ]
        tags = {
            "train-0": {"id": "train-0", "error_type": "missed_cases", "cause": "missed x=0", "valid": True},
            "train-1": {"id": "train-1", "error_type": "arithmetic_slip", "cause": "sign", "valid": True},
            "train-2": {"id": "train-2", "error_type": "missed_cases", "cause": "missed n=1", "valid": True},
            "train-3": {"id": "train-3", "error_type": "missed_cases", "cause": "untagged", "valid": False},
        }
        table = _table(counts or {"missed_cases": 3, "arithmetic_slip": 1})
        return write_sections(
            skill, table, records, tags, kwargs.pop("count", 4), "harp", _types(),
            writer=writer, call=_call, **kwargs,
        )

    def test_each_candidate_keeps_the_current_skill_and_edits_its_target_section(self):
        writer = Writer()
        candidates, metadata = self._write(writer)
        self.assertEqual(len(candidates), 4)
        self.assertEqual([m["target_error_type"] for m in metadata],
                         ["missed_cases", "arithmetic_slip", "missed_cases", "arithmetic_slip"])
        self.assertEqual(metadata[2]["target_approach"], APPROACHES[1])
        for candidate, meta in zip(candidates, metadata):
            self.assertTrue(candidate.startswith("# Skill\n\nKeep this intro.\n"))
            heading = "## Covering all cases" if meta["target_error_type"] == "missed_cases" else "## Arithmetic slips"
            self.assertIn(heading, candidate)
        self.assertEqual(len(set(candidates)), 4)
        call = next(c for c in writer.calls if c["target_error_type"] == "missed_cases")
        examples = json.loads(call["target_examples"])
        self.assertEqual([e["cause"] for e in examples], ["missed x=0", "missed n=1"])
        self.assertEqual(examples[0]["reference_solution_start"], "solution 0")
        self.assertIn("# Training error table", call["error_table"])
        self.assertEqual(call["section_heading"], "## Covering all cases")

    def test_bad_replies_are_retried_then_the_slot_is_skipped(self):
        writer = Writer({
            "missed_cases": ["## Wrong\n- a\n## Two\n- b", "- fixed after a retry"],
            "arithmetic_slip": ["x" * 5000],
        })
        candidates, metadata = self._write(writer, count=2, max_retries=1)
        self.assertEqual([m["target_error_type"] for m in metadata], ["missed_cases"])
        self.assertIn("- fixed after a retry", candidates[0])
        retry = [c for c in writer.calls if c["target_error_type"] == "missed_cases"][1]
        self.assertIn("headings", retry["retry_note"])
        long_retry = [c for c in writer.calls if c["target_error_type"] == "arithmetic_slip"][1]
        self.assertIn("the limit is", long_retry["retry_note"])

    def test_a_candidate_equal_to_an_earlier_skill_is_regenerated(self):
        skill = "# Skill\n\nKeep this intro.\n"
        earlier = splice_section(skill, "## Covering all cases", "- same as before")
        writer = Writer({"missed_cases": ["- same as before", "- something new"]})
        candidates, _ = self._write(writer, skill=skill, count=1, avoid_skills=[earlier])
        self.assertIn("- something new", candidates[0])

    def test_no_targetable_errors_gives_no_candidates(self):
        self.assertEqual(self._write(Writer(), counts={"other": 2}), ([], []))

    def test_a_restart_reuses_finished_slots(self):
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / "proposal.json"
            first, _ = self._write(Writer(), count=2, state_path=state)
            second_writer = Writer({"missed_cases": ["- different"], "arithmetic_slip": ["- different"]})
            second, _ = self._write(second_writer, count=2, state_path=state)
            self.assertEqual(first, second)
            self.assertEqual(second_writer.calls, [])

    def test_examples_only_use_valid_tags_of_the_type(self):
        records = [{"id": "a", "task": "t", "answer": "x", "correct": False, "details": {}, "reference_solution": ""},
                   {"id": "b", "task": "t", "answer": "x", "correct": True, "details": {}, "reference_solution": ""}]
        tags = {"a": {"error_type": "missed_cases", "cause": "c", "valid": False}}
        self.assertEqual(target_examples(records, tags, "missed_cases"), [])


class Tagger:
    def __init__(self):
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, **kwargs):
        with self.lock:
            self.calls.append(kwargs)
        return {"error_type": "missed_cases", "cause": "A case was missed."}


class Solver:
    def __init__(self):
        self.inputs: list[tuple[str, str]] = []

    def solve(self, task, skill, domain):
        self.inputs.append((task, skill))
        return "\\boxed{0}"


def _bundle():
    rows = _fixture_rows()
    for index, row in enumerate(rows):
        row["solution_1"] = f"REFERENCE-{index}: the worked solution."
    return load_dataset_bundle("harp", 0, rows_by_split={"raw": rows}, split_seed=0)


class LoopIntegrationTests(unittest.TestCase):
    def test_an_epoch_saves_the_error_table_and_records_each_target(self):
        bundle, tagger, writer, solver = _bundle(), Tagger(), Writer(), Solver()
        proposer = TargetedProposer(error_types=load_error_types(CONFIG), tagger=tagger, section_writer=writer, threads=2)
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            run_experiment(
                bundle, solver=solver, proposer=proposer, store=store,
                spec=RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=1, candidate_count=2),
                candidate_test_examples="all",
            )
            table = json.loads((Path(temp) / "train" / "epoch_001_error_table.json").read_text())
            summary = (Path(temp) / "train" / "epoch_001_summary.md").read_text()
            history = store.load_history()
        self.assertEqual(table["incorrect"], len(bundle.train))
        self.assertEqual(table["error_counts"]["missed_cases"], len(bundle.train))
        self.assertIn("| missed_cases |", summary)
        events = [event for event in history if event.get("record_type") == "candidate"]
        self.assertEqual([event["target_error_type"] for event in events], ["missed_cases", "missed_cases"])
        epoch = next(event for event in history if event.get("record_type") == "epoch")
        self.assertIn("error_tagging", epoch["timing_s"])
        # Training reference solutions reach the proposer; nothing from validation or test does.
        proposer_text = json.dumps(tagger.calls) + json.dumps(writer.calls)
        self.assertIn("REFERENCE-", proposer_text)
        for example in bundle.validation + bundle.test:
            self.assertNotIn(example.task, proposer_text)
        self.assertNotIn("REFERENCE-", json.dumps(solver.inputs))


@unittest.skipUnless(importlib.util.find_spec("dspy"), "needs DSPy")
class LiveAdapterTests(unittest.TestCase):
    def test_dspy_tagger_and_section_writer_round_trip(self):
        import dspy
        from types import SimpleNamespace

        class RoutingLM(dspy.BaseLM):
            def __init__(self):
                super().__init__(model="fixed")
                self.seen = []

            def forward(self, prompt=None, messages=None, **kwargs):
                self.seen.append(messages)
                user = messages[-1]["content"]
                content = (
                    '{"error_type": "missed_cases", "cause": "Missed x = 0."}'
                    if user.startswith("Classify the error") else "## Covering all cases\n- List every case."
                )
                message = SimpleNamespace(content=content, tool_calls=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message, finish_reason="stop", index=0)],
                    usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, model="fixed",
                )

        lm = RoutingLM()
        proposer = TargetedProposer(lm=lm, error_types=load_error_types(CONFIG), threads=1)
        records = [{"id": "t", "task": "Problem", "answer": "\\boxed{2}", "correct": False,
                    "details": {"gold_answer": "1"}, "category": "c", "reference_solution": "sol"}]
        tags = proposer.tag_errors(records)
        self.assertEqual(tags["t"]["error_type"], "missed_cases")
        from validation_overfitting.optimization.error_tagging import build_error_table
        table = build_error_table(records, tags, proposer.error_types)
        candidates, metadata = proposer.write_candidates("# Skill\n\nIntro.\n", table, records, tags, 1, "harp")
        self.assertEqual(candidates, ["# Skill\n\nIntro.\n\n## Covering all cases\n\n- List every case.\n"])
        self.assertEqual(metadata[0]["target_error_type"], "missed_cases")
        self.assertNotIn("[[ ##", json.dumps(lm.seen))


class PipelineTests(unittest.TestCase):
    def test_v3_runs_build_the_targeted_proposer_and_record_the_protocol(self):
        bundle = _bundle()
        built = []

        def targeted(**kwargs):
            proposer = TargetedProposer(error_types=kwargs["error_types"], tagger=Tagger(), section_writer=Writer())
            built.append(kwargs)
            return proposer

        with tempfile.TemporaryDirectory() as temp:
            config = ExperimentConfig(
                models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="harp"),), epochs=1, seeds=(0,), validation_fractions=(1.0,),
                candidate_count=2, output_dir=temp, proposer_protocol="v3", summary_mode="error_tagging",
                error_types=str(CONFIG), candidate_test_examples=0,
            )
            with (
                patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=bundle),
                patch("validation_overfitting.pipeline.make_dspy_lm", return_value=None),
                patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: Solver()),
                patch("validation_overfitting.pipeline.TargetedProposer", side_effect=targeted),
                patch("validation_overfitting.pipeline.SkillProposer", side_effect=AssertionError("v1 proposer built")),
            ):
                results = run_configured(config, plot=False)
            saved = json.loads((Path(results[0]["run_dir"]) / "config.json").read_text())
        self.assertEqual(len(built), 1)
        self.assertEqual(saved["proposer_protocol"], "v3")
        self.assertEqual(saved["summary_mode"], "error_tagging")
        self.assertEqual([t["name"] for t in saved["error_types"]][:2], ["arithmetic_slip", "misread_question"])


if __name__ == "__main__":
    unittest.main()
