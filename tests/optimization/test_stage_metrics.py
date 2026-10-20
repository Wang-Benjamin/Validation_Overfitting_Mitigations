"""Per-stage wall time and LM tokens in each epoch event."""

from __future__ import annotations

import itertools
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fakes import RIGHT, WRONG, _example
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.llm.client import TokenCounter
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.optimization.proposer import SkillProposer
from validation_overfitting.results.store import RunStore


class CountingSolver:
    def __init__(self):
        self.lm = SimpleNamespace(token_counter=TokenCounter())

    def solve(self, task, skill, domain):
        self.lm.token_counter.add({"prompt_tokens": 10, "completion_tokens": 2})
        return RIGHT if task.startswith("validation") and "improved" in skill else WRONG


def _proposer():
    lm = SimpleNamespace(token_counter=TokenCounter())

    def summarize(**kwargs):
        lm.token_counter.add({"prompt_tokens": 100, "completion_tokens": 20})
        return {"updated_summary": "lessons"}

    def write(**kwargs):
        lm.token_counter.add({"prompt_tokens": 50, "completion_tokens": 30})
        return {"skill_document": "improved" if kwargs["candidate_number"] == 1 else f"other {kwargs['candidate_number']}"}

    proposer = SkillProposer(summary_predictor=summarize, proposal_predictor=write, summary_mode="rolling")
    proposer.lm = lm
    return proposer


class StageMetricTests(unittest.TestCase):
    def test_epoch_event_records_time_and_tokens_per_stage(self):
        bundle = DatasetBundle(
            name="harp", train=tuple(_example("train", index) for index in range(3)),
            validation=tuple(_example("validation", index) for index in range(2)),
            test=tuple(_example("test", index) for index in range(4)), revision="fixture", seed=0,
        )
        ticks = itertools.count()
        with tempfile.TemporaryDirectory() as temp, \
                patch("validation_overfitting.optimization.loop._clock", side_effect=lambda: float(next(ticks))):
            store = RunStore(temp)
            run_experiment(bundle, solver=CountingSolver(), proposer=_proposer(), store=store,
                           spec=RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=1, candidate_count=2))
            event = next(e for e in store.load_history() if e["record_type"] == "epoch")
        self.assertTrue(event["accepted"])
        self.assertEqual(set(event["timing_s"]), {"resumed_from_checkpoint", "train_solve", "summary", "candidate_writing", "candidates", "test"})
        self.assertFalse(event["timing_s"]["resumed_from_checkpoint"])
        self.assertEqual(event["timing_s"]["train_solve"], 1.0)
        self.assertEqual(len(event["timing_s"]["candidates"]), 2)
        tokens = event["lm_tokens"]
        self.assertEqual(tokens["train_solve"], {"calls": 3, "prompt_tokens": 30, "completion_tokens": 6})
        self.assertEqual(tokens["summary"], {"calls": 1, "prompt_tokens": 100, "completion_tokens": 20})
        self.assertEqual(tokens["candidate_writing"], {"calls": 2, "prompt_tokens": 100, "completion_tokens": 60})
        self.assertEqual(tokens["candidates"], [{"calls": 2, "prompt_tokens": 20, "completion_tokens": 4}] * 2)
        self.assertEqual(tokens["test"], {"calls": 4, "prompt_tokens": 40, "completion_tokens": 8})

    def test_models_without_counters_record_no_tokens(self):
        from fakes import FakeProposer, FakeSolver

        bundle = DatasetBundle(name="harp", train=(_example("train", 0),), validation=(_example("validation", 0),),
                               test=(_example("test", 0),), revision="fixture", seed=0)
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            run_experiment(bundle, solver=FakeSolver(), proposer=FakeProposer(), store=store,
                           spec=RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=1, candidate_count=2))
            event = next(e for e in store.load_history() if e["record_type"] == "epoch")
        self.assertIsNone(event["lm_tokens"]["train_solve"])
        self.assertIn("summary_and_candidate_writing", event["timing_s"])


if __name__ == "__main__":
    unittest.main()
