"""Per-epoch metric files, the McNemar test, and the aggregate command."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG, _example
from validation_overfitting.cli import build_parser
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.evaluation.metrics import mcnemar_exact, mean_std
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.pipeline import run_configured
from validation_overfitting.results.aggregate import aggregate_runs
from validation_overfitting.results.store import RunStore

BUNDLE = DatasetBundle(
    name="harp",
    train=tuple(_example("train", index) for index in range(2)),
    validation=tuple(_example("validation", index) for index in range(4)),
    test=tuple(_example("test", index) for index in range(6)),
    revision="fixture",
    seed=0,
)


class Solver:
    """Each skill version answers more test questions: 'v1' adds test-1..3, 'v2' adds test-4."""

    def solve(self, task, skill, domain):
        name = task.split(":")[0]
        if name.startswith("validation"):
            return RIGHT if ("v1" in skill and name <= "validation-1") or "v2" in skill else WRONG
        if name.startswith("test"):
            solved = {"test-0"} | ({"test-1", "test-2", "test-3"} if "v1" in skill or "v2" in skill else set())
            solved |= {"test-4"} if "v2" in skill else set()
            return RIGHT if name in solved else WRONG
        return WRONG


class Proposer:
    def propose(self, skill, records, count, domain):
        return [f"{'v2' if 'v1' in skill else 'v1'} skill", "worse"][:count]


SPEC = RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=2, candidate_count=2)


class RunMetricTests(unittest.TestCase):
    def test_metric_files_are_written_after_every_epoch(self):
        refreshed = []
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            run_experiment(BUNDLE, solver=Solver(), proposer=Proposer(), store=store, spec=SPEC,
                           after_epoch=lambda store: refreshed.append(store.last_completed_epoch()))
            epochs = list(csv.DictReader((Path(temp) / "metrics" / "epochs.csv").open()))
            candidates = list(csv.DictReader((Path(temp) / "metrics" / "candidates.csv").open()))
            summary = json.loads((Path(temp) / "metrics" / "run_summary.json").read_text())
        self.assertEqual(refreshed, [1, 2])
        self.assertEqual([row["epoch"] for row in epochs], ["0", "1", "2"])
        self.assertEqual([row["accepted"] for row in epochs], ["", "True", "True"])
        self.assertEqual([(row["epoch"], row["candidate_index"], row["accepted"]) for row in candidates],
                         [("1", "0", "True"), ("1", "1", "False"), ("2", "0", "True"), ("2", "1", "False")])
        self.assertEqual(candidates[0]["skill_chars"], str(len("v1 skill")))
        self.assertEqual((summary["completed_epochs"], summary["skill_version"], summary["accepted_epochs"]), (2, 2, 2))
        self.assertEqual(summary["final_test_accuracy"], 5 / 6)
        self.assertAlmostEqual(summary["test_gain"], 4 / 6)


class StatisticsTests(unittest.TestCase):
    def test_mcnemar_exact_and_mean_std(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(5, 0), 2 / 32)
        self.assertAlmostEqual(mcnemar_exact(10, 2), 2 * (1 + 12 + 66) / 4096)
        self.assertEqual(mcnemar_exact(3, 3), 1.0)
        self.assertEqual(mean_std([1, 2, None, 3]), {"mean": 2.0, "std": 1.0, "n": 3})
        self.assertEqual(mean_std([None]), {"mean": None, "std": None, "n": 0})


class AggregateTests(unittest.TestCase):
    def test_aggregate_over_seeds_with_levels_subjects_and_mcnemar(self):
        categories = {f"test-{i}": f"level_{1 + i % 2}/{'algebra' if i < 3 else 'geometry'}" for i in range(6)}
        with tempfile.TemporaryDirectory() as temp:
            config = ExperimentConfig(
                models=(ModelConfig(name="m", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="harp"),), epochs=2, seeds=(0, 1), validation_fractions=(0.5, 1.0),
                candidate_count=2, output_dir=temp,
            )
            with (
                patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=BUNDLE),
                patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
                patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: Solver()),
                patch("validation_overfitting.pipeline.SkillProposer", side_effect=lambda **kwargs: Proposer()),
            ):
                run_configured(config, plot=False)
            paths = aggregate_runs(temp, categories=lambda store: categories)
            self.assertEqual([path.relative_to(temp).as_posix() for path in paths],
                             ["summary/harp/greedy/m/aggregate.json", "summary/harp/greedy/m/summary.csv"])
            report = json.loads(paths[0].read_text())
        self.assertEqual(sorted(report["fractions"]), ["0.5", "1"])
        full = report["fractions"]["1"]
        self.assertEqual(full["seeds"], [0, 1])
        self.assertEqual(full["metrics"]["final_test_accuracy"], {"mean": 5 / 6, "std": 0.0, "n": 2})
        self.assertEqual(full["far_pooled"], {"numerator": 0, "denominator": 4, "rate": 0.0})
        self.assertEqual(full["test_accuracy_by_subject"]["algebra"]["mean"], 1.0)
        self.assertEqual(full["test_accuracy_by_subject"]["geometry"]["mean"], 2 / 3)
        self.assertEqual(sorted(full["test_accuracy_by_level"]), ["level_1", "level_2"])
        first = [test for test in full["mcnemar"] if test["seed"] == 0]
        self.assertEqual([(t["epoch"], t["gained"], t["lost"]) for t in first], [(1, 3, 0), (2, 1, 0)])
        self.assertEqual(first[0]["p_value"], 2 / 8)

    def test_cli_has_an_aggregate_command(self):
        args = build_parser().parse_args(["aggregate", "--runs-dir", "results_v2"])
        self.assertEqual((args.runs_dir, args.func.__name__), ("results_v2", "_aggregate_command"))


if __name__ == "__main__":
    unittest.main()
