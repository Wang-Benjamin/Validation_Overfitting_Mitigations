"""Stage checkpoints: a run killed at any point resumes to the uninterrupted result."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG, _example
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.datasets.splits import training_subset
from validation_overfitting.evaluation.evaluate import evaluate_pass
from validation_overfitting.optimization.feedback import _feedback_chunks
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.optimization.proposer import SkillProposer
from validation_overfitting.results.store import RunStore
from validation_overfitting.utils.io import _AnswerLog, _load_answer_log


class Killed(Exception):
    """Stands in for the process dying at an arbitrary point."""


class Clock:
    """Counts model calls and file writes; raises Killed at the scheduled ticks."""

    def __init__(self, kill_at: set[int] = frozenset()):
        self.ticks = 0
        self.kill_at = set(kill_at)

    def tick(self) -> None:
        self.ticks += 1
        if self.ticks in self.kill_at:
            raise Killed(f"killed at tick {self.ticks}")


class Solver:
    def __init__(self, clock: Clock):
        self.clock = clock

    def solve(self, task: str, skill: str, domain: str) -> str:
        self.clock.tick()
        if task.startswith("validation"):
            return RIGHT if "improved" in skill else WRONG
        if task.startswith("test"):
            return RIGHT if task.startswith("test-0") or ("improved" in skill and task.startswith("test-2")) else WRONG
        return WRONG


def _proposer(clock: Clock, mode: str = "map_reduce") -> SkillProposer:
    def summarize(**kwargs):
        clock.tick()
        return {"updated_summary": f"{kwargs['previous_summary']}|chunk {kwargs['chunk_number']}"[-80:]}

    def merge(**kwargs):
        clock.tick()
        return {"merged_summary": f"merged {kwargs['partial_count']}: {kwargs['partial_summaries']}"[:120]}

    def write(**kwargs):
        clock.tick()
        number = kwargs["candidate_number"]
        if kwargs["current_skill"] == "" and number == 1:
            return {"skill_document": "improved skill"}
        return {"skill_document": f"{kwargs['current_skill'] or 'empty'} variant {number}"}

    return SkillProposer(
        summary_predictor=summarize, proposal_predictor=write, merge_predictor=merge,
        summary_mode=mode, threads=1, max_feedback_chars=200,
    )


BUNDLE = DatasetBundle(
    name="harp",
    train=tuple(_example("train", index) for index in range(6)),
    validation=tuple(_example("validation", index) for index in range(4)),
    test=tuple(_example("test", index) for index in range(4)),
    revision="fixture",
    seed=0,
)
SPEC = RunSpec(
    model="fixture", dataset="harp", seed=0, validation_fraction=1.0,
    epochs=3, candidate_count=3, train_examples=3, train_sampling="per_epoch",
)


def _run_until_done(run_dir: Path, clock: Clock, mode: str = "map_reduce") -> int:
    """Restart after every kill, as the server scripts do; return the number of kills."""

    store = RunStore(run_dir)
    original_append, original_save = store.append_event, store.save_predictions

    def append_event(record):
        clock.tick()
        return original_append(record)

    def save_predictions(*args, **kwargs):
        clock.tick()
        return original_save(*args, **kwargs)

    kills = 0
    while True:
        try:
            with patch.object(store, "append_event", append_event), \
                 patch.object(store, "save_predictions", save_predictions):
                run_experiment(BUNDLE, solver=Solver(clock), proposer=_proposer(clock, mode), store=store, spec=SPEC)
            return kills
        except Killed:
            kills += 1


def _files(run_dir: Path) -> dict[str, bytes]:
    """Every run file; the history without its per-stage timings and token counts."""

    files = {
        path.relative_to(run_dir).as_posix(): path.read_bytes()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name != "restarts.jsonl"
    }
    events = [json.loads(line) for line in files.pop("metrics/history.jsonl").splitlines()]
    for event in events:
        event.pop("timing_s", None)
        event.pop("lm_tokens", None)
    files["metrics/history.jsonl"] = json.dumps(events, sort_keys=True).encode()
    return files


class CheckpointTests(unittest.TestCase):
    def test_killed_runs_resume_to_the_uninterrupted_result(self):
        for mode in ("map_reduce", "rolling"):
            with tempfile.TemporaryDirectory() as temp:
                self._kill_trials(Path(temp), mode)

    def _kill_trials(self, temp: Path, mode: str) -> None:
            reference_clock = Clock()
            _run_until_done(temp / "reference", reference_clock, mode)
            reference = _files(temp / "reference")
            total = reference_clock.ticks
            self.assertIn("skills/accepted/skill_001.md", reference)

            rng = random.Random(7)
            for trial in range(20):
                kill_at = set(rng.sample(range(1, total + 1), rng.randint(1, 4)))
                run_dir = temp / f"trial_{trial}"
                kills = _run_until_done(run_dir, Clock(kill_at), mode)
                with self.subTest(mode=mode, trial=trial, kill_at=sorted(kill_at)):
                    self.assertGreaterEqual(kills, 1)
                    self.assertEqual(_files(run_dir), reference)
                    self.assertFalse(any((run_dir / "checkpoints").glob("*/*")))

    def test_resumed_stages_make_no_repeated_model_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            clean = Clock()
            _run_until_done(Path(temp) / "clean", clean)
            # Three kills: answered questions and summary steps before a kill are
            # reused, so at most the unsaved candidate writing and a few file
            # writes are repeated.
            killed = Clock({clean.ticks // 3, clean.ticks // 2, (2 * clean.ticks) // 3})
            _run_until_done(Path(temp) / "killed", killed)
            self.assertLess(killed.ticks - clean.ticks, 15)
            restarts = (Path(temp) / "killed" / "metrics" / "restarts.jsonl").read_text().splitlines()
            self.assertGreaterEqual(len(restarts), 1)

    def test_sampled_summary_and_candidates_are_reused_not_regenerated(self):
        calls = {"summary": 0, "write": 0}
        kills = {"summary": True, "scoring": True}

        def summarize(**kwargs):
            if calls["summary"] == 1 and kills["summary"]:
                kills["summary"] = False
                raise Killed("killed during the second summary step")
            calls["summary"] += 1
            # Every call returns new text, like a proposer at temperature 0.7.
            return {"updated_summary": f"summary draw {calls['summary']}"}

        def write(**kwargs):
            calls["write"] += 1
            return {"skill_document": f"improved draw {calls['write']}"}

        class KillingSolver(Solver):
            def solve(self, task, skill, domain):
                if skill == "improved draw 2" and kills["scoring"]:
                    kills["scoring"] = False
                    raise Killed("killed while scoring the second candidate")
                return super().solve(task, skill, domain)

        one_epoch = RunSpec(model="fixture", dataset="harp", seed=0, validation_fraction=1.0,
                            epochs=1, candidate_count=3, train_examples=3, train_sampling="per_epoch")
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            restarts = 0
            while store.last_completed_epoch() != 1:
                proposer = SkillProposer(summary_predictor=summarize, proposal_predictor=write,
                                         summary_mode="rolling", max_feedback_chars=200)
                try:
                    run_experiment(BUNDLE, solver=KillingSolver(Clock()), proposer=proposer, store=store, spec=one_epoch)
                except Killed:
                    restarts += 1
            self.assertEqual(restarts, 2)
            self.assertEqual(kills, {"summary": False, "scoring": False})
            # The proposer sees the full graded records (saved files are slimmed).
            sample = training_subset(BUNDLE.train, 3, seed=0, epoch=1, mode="per_epoch")
            chunk_count = len(_feedback_chunks(evaluate_pass(sample, solver=Solver(Clock()), skill="")[1], 200))
            self.assertGreater(chunk_count, 1)
            # Summary steps before the kill were not repeated, and the candidates
            # were written once and reused after the second kill.
            self.assertEqual(calls["summary"], chunk_count)
            self.assertEqual(calls["write"], 3)
            scored = [e["skill_path"] for e in store.load_history() if e["record_type"] == "candidate"]
            self.assertEqual([(Path(temp) / path).read_text() for path in scored],
                             ["improved draw 1", "improved draw 2", "improved draw 3"])
            self.assertEqual(len((Path(temp) / "metrics" / "restarts.jsonl").read_text().splitlines()), 2)

    def test_scored_candidates_are_reused_and_counted_once(self):
        state = {"crash": True}

        class CrashingSolver(Solver):
            def __init__(self, clock):
                super().__init__(clock)
                self.validation_calls: list[str] = []

            def solve(self, task, skill, domain):
                if task.startswith("validation"):
                    self.validation_calls.append(skill)
                    # Crash on the first question of the second candidate, after the first is scored.
                    if state["crash"] and skill == "empty variant 2":
                        state["crash"] = False
                        raise Killed("crash while scoring candidate 2")
                return super().solve(task, skill, domain)

        one_epoch = RunSpec(model="fixture", dataset="harp", seed=0, validation_fraction=1.0,
                            epochs=1, candidate_count=3, train_examples=3, train_sampling="per_epoch")
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            first = CrashingSolver(Clock())
            with self.assertRaises(Killed):
                run_experiment(BUNDLE, solver=first, proposer=_proposer(Clock()), store=store, spec=one_epoch)
            self.assertEqual(first.validation_calls.count("improved skill"), 4)
            second = CrashingSolver(Clock())
            run_experiment(BUNDLE, solver=second, proposer=_proposer(Clock()), store=store, spec=one_epoch)
            # Candidate 1 (scored before the crash) is not asked again; 2 and 3 are scored once each.
            self.assertNotIn("improved skill", second.validation_calls)
            self.assertEqual(second.validation_calls.count("empty variant 2"), 4)
            history = store.load_history()
            candidates = [e for e in history if e["record_type"] == "candidate"]
            self.assertEqual([e["candidate_index"] for e in candidates], [0, 1, 2])
            epoch = next(e for e in history if e["record_type"] == "epoch")
            baseline = next(e for e in history if e["record_type"] == "baseline")
            self.assertEqual(epoch["cumulative_validation_evaluations"],
                             baseline["cumulative_validation_evaluations"] + 3 * 4)

    def test_answer_log_ignores_and_repairs_a_torn_last_line(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pass.answers.jsonl"
            path.write_text('{"answer": "1", "id": "a"}\n{"answer": "2", "id": "b"}\n{"answer": "3", "i')
            self.assertEqual(_load_answer_log(path), {"a": "1", "b": "2"})
            with _AnswerLog(path) as log:
                log.write("c", "3")
            self.assertEqual(_load_answer_log(path), {"a": "1", "b": "2", "c": "3"})
            path.write_text('{"answer": "1", "id": "a"}\nnot json\n{"answer": "2", "id": "b"}\n')
            with self.assertRaisesRegex(ValueError, "Invalid JSON"):
                _load_answer_log(path)


if __name__ == "__main__":
    unittest.main()
