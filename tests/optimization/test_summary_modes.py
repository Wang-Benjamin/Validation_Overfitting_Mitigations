"""Map-reduce feedback summaries: concurrent chunk summaries, grouped merges, resumable state."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.optimization.feedback import _feedback_chunks, _merge_groups, _summarize_map_reduce


def _call(predictor, **kwargs):
    return predictor(**kwargs)


def _records(count: int) -> list[dict]:
    return [{"task": f"task {index}", "answer": f"answer {index}", "correct": False, "details": {}} for index in range(count)]


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.summary_calls: list[dict] = []
        self.merge_calls: list[dict] = []

    def summarize(self, **kwargs):
        with self.lock:
            self.summary_calls.append(kwargs)
        return {"updated_summary": f"S{kwargs['chunk_number']}"}

    def merge(self, **kwargs):
        with self.lock:
            self.merge_calls.append(kwargs)
        parts = [line for line in kwargs["partial_summaries"].splitlines() if line and not line.startswith("[")]
        return {"merged_summary": "(" + "+".join(parts) + ")"}


def _summarize(recorder: Recorder, records: list[dict], *, threads: int = 1, state_path=None, chunk=150, limit=1000):
    return _summarize_map_reduce(
        "skill", records, "harp", summarizer=recorder.summarize, merger=recorder.merge, call=_call,
        max_chunk_chars=chunk, max_summary_chars=limit, threads=threads, state_path=state_path,
    )


class MapReduceTests(unittest.TestCase):
    def test_every_chunk_is_summarized_alone_and_all_summaries_are_merged(self):
        recorder = Recorder()
        records = _records(12)
        chunk_count = len(_feedback_chunks(records, 150))
        self.assertGreater(chunk_count, 4)
        summary = _summarize(recorder, records, chunk=150)
        self.assertEqual(sorted(call["chunk_number"] for call in recorder.summary_calls), list(range(1, chunk_count + 1)))
        self.assertTrue(all(call["previous_summary"] == "" for call in recorder.summary_calls))
        self.assertTrue(all("current_skill" not in call for call in recorder.summary_calls))
        self.assertTrue(all("current_skill" not in call for call in recorder.merge_calls))
        self.assertTrue(all(call["total_chunks"] == chunk_count for call in recorder.summary_calls))
        for number in range(1, chunk_count + 1):
            self.assertIn(f"S{number}", summary)
        self.assertTrue(recorder.merge_calls)

    def test_concurrent_and_sequential_runs_give_the_same_summary(self):
        records = _records(20)
        sequential, concurrent = Recorder(), Recorder()
        self.assertEqual(_summarize(sequential, records, threads=1), _summarize(concurrent, records, threads=6))
        self.assertEqual(len(sequential.summary_calls), len(concurrent.summary_calls))

    def test_merge_groups_fit_the_budget_but_always_hold_two(self):
        self.assertEqual(_merge_groups(["a" * 40] * 5, 100), [[0, 1], [2, 3], [4]])
        self.assertEqual(_merge_groups(["a" * 300, "b" * 300, "c" * 10], 100), [[0, 1], [2]])
        self.assertEqual(_merge_groups(["a"] * 4, 1000), [[0, 1, 2, 3]])

    def test_single_chunk_needs_no_merge_and_no_records_need_no_calls(self):
        recorder = Recorder()
        self.assertEqual(_summarize(recorder, _records(1), chunk=10_000), "S1")
        self.assertEqual(recorder.merge_calls, [])
        self.assertEqual(_summarize(Recorder(), []), "No training feedback was provided.")

    def test_overlong_chunk_summary_is_compressed(self):
        calls = []

        def summarizer(**kwargs):
            calls.append(kwargs)
            return {"updated_summary": "x" * 50 if kwargs["previous_summary"] == "" else "short"}

        summary = _summarize_map_reduce(
            "skill", _records(1), "harp", summarizer=summarizer, merger=None, call=_call,
            max_chunk_chars=10_000, max_summary_chars=10, threads=1,
        )
        self.assertEqual(summary, "short")
        self.assertTrue(calls[1]["feedback_chunk"].startswith("[No new feedback."))

    def test_restart_reuses_saved_chunk_and_merge_summaries(self):
        records = _records(12)
        with tempfile.TemporaryDirectory() as temp:
            state_path = Path(temp) / "summary.json"
            first = Recorder()
            stop_after = 3

            def summarize_then_die(**kwargs):
                if len(first.summary_calls) >= stop_after:
                    raise RuntimeError("killed")
                return first.summarize(**kwargs)

            with self.assertRaises(RuntimeError):
                _summarize_map_reduce(
                    "skill", records, "harp", summarizer=summarize_then_die, merger=first.merge, call=_call,
                    max_chunk_chars=150, max_summary_chars=1000, threads=1, state_path=state_path,
                )
            saved = json.loads(state_path.read_text())
            self.assertEqual(sorted(saved["map"]), ["1", "2", "3"])

            second = Recorder()
            resumed = _summarize(second, records, state_path=state_path)
            self.assertNotIn(1, [call["chunk_number"] for call in second.summary_calls])
            self.assertEqual(len(first.summary_calls) + len(second.summary_calls), len(_feedback_chunks(records, 150)))
            self.assertEqual(resumed, _summarize(Recorder(), records))
            # A finished summary restarts with no model calls at all.
            third = Recorder()
            self.assertEqual(_summarize(third, records, state_path=state_path), resumed)
            self.assertEqual((third.summary_calls, third.merge_calls), ([], []))

    def test_each_phase_logs_its_wall_time(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            _summarize(Recorder(), _records(12))
        self.assertRegex(stderr.getvalue(), r"summary map: \d+ chunks in [0-9.]+ s")
        self.assertRegex(stderr.getvalue(), r"summary merge level 1: \d+ groups -> \d+ summaries in [0-9.]+ s")


class SummaryModeConfigTests(unittest.TestCase):
    def test_summary_mode_defaults_to_map_reduce_and_is_validated(self):
        models, datasets = (ModelConfig(name="m", model="openai/m", api_base="http://x"),), (DatasetConfig(name="harp"),)
        self.assertEqual(ExperimentConfig(models=models, datasets=datasets).summary_mode, "map_reduce")
        self.assertEqual(ExperimentConfig(models=models, datasets=datasets, summary_mode="rolling").summary_mode, "rolling")
        with self.assertRaisesRegex(ValueError, "summary_mode"):
            ExperimentConfig(models=models, datasets=datasets, summary_mode="tree")


if __name__ == "__main__":
    unittest.main()


class SavedSummaryTests(unittest.TestCase):
    def _run(self, mode: str, temp: str):
        from fakes import FakeSolver, _example
        from validation_overfitting.datasets.base import DatasetBundle
        from validation_overfitting.evaluation.evaluate import evaluate_pass
        from validation_overfitting.optimization.loop import RunSpec, run_experiment
        from validation_overfitting.optimization.proposer import SkillProposer
        from validation_overfitting.results.store import RunStore

        recorder = Recorder()
        proposer = SkillProposer(
            summary_predictor=recorder.summarize, merge_predictor=recorder.merge, summary_mode=mode,
            proposal_predictor=lambda **kwargs: {"skill_document": f"skill {kwargs['candidate_number']}"},
            max_feedback_chars=150, threads=1,
        )
        bundle = DatasetBundle(
            name="harp", train=tuple(_example("train", index) for index in range(5)),
            validation=(_example("validation", 0),), test=(_example("test", 0),), revision="fixture", seed=0,
        )
        store = RunStore(temp)
        run_experiment(bundle, solver=FakeSolver(), proposer=proposer, store=store,
                       spec=RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=1, candidate_count=2))
        summary = (Path(temp) / "train" / "epoch_001_summary.md").read_text()
        steps = [json.loads(line) for line in (Path(temp) / "train" / "epoch_001_summary_chunks.jsonl").read_text().splitlines()]
        # The proposer sees the full graded records (saved files are slimmed).
        records = evaluate_pass(bundle.train, solver=FakeSolver(), skill="")[1]
        chunks = len(_feedback_chunks(records, 150))
        return summary, steps, chunks

    def test_map_reduce_saves_every_chunk_and_merge_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            summary, steps, chunks = self._run("map_reduce", temp)
        self.assertGreater(chunks, 2)
        self.assertEqual([step["chunk"] for step in steps if step["phase"] == "map"], list(range(1, chunks + 1)))
        merges = [step for step in steps if step["phase"] == "merge"]
        self.assertTrue(merges)
        self.assertEqual(merges[-1]["summary"], summary)
        self.assertTrue(all(len(step["members"]) >= 2 for step in merges))

    def test_rolling_saves_one_summary_per_chunk(self):
        with tempfile.TemporaryDirectory() as temp:
            summary, steps, chunks = self._run("rolling", temp)
        self.assertEqual([(step["phase"], step["chunk"]) for step in steps], [("rolling", n) for n in range(1, chunks + 1)])
        self.assertEqual(steps[-1]["summary"], summary)
