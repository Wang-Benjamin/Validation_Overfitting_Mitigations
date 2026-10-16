"""Each training run scores its own validation subset at the empty-skill baseline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG, FakeProposer, _example
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.datasets.splits import validation_subset
from validation_overfitting.optimization.baseline import ensure_shared_baseline, load_run_baseline
from validation_overfitting.pipeline import baseline_directory, run_configured
from validation_overfitting.results.store import RunStore

BUNDLE = DatasetBundle(
    name="harp",
    train=tuple(_example("train", index) for index in range(2)),
    validation=tuple(_example("validation", index) for index in range(8)),
    test=tuple(_example("test", index) for index in range(4)),
    revision="fixture",
    seed=0,
)


class EmptySkillSolver:
    """With the empty skill, validation questions 0-2 and test question 0 are right."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def solve(self, task, skill, domain):
        self.calls.append((task, skill))
        if skill == "":
            right = task.split(":")[0] in {"validation-0", "validation-1", "validation-2", "test-0"}
            return RIGHT if right else WRONG
        return WRONG


class SharedBaselineTests(unittest.TestCase):
    def test_every_fraction_scores_only_its_validation_questions(self):
        solvers: list[EmptySkillSolver] = []
        with tempfile.TemporaryDirectory() as temp:
            config = ExperimentConfig(
                models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="harp"),),
                epochs=1, seeds=(0,), validation_fractions=(0.25, 0.5, 1.0), candidate_count=2, output_dir=temp,
            )
            with (
                patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=BUNDLE),
                patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
                patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: solvers.append(EmptySkillSolver()) or solvers[-1]),
                patch("validation_overfitting.pipeline.SkillProposer", side_effect=lambda **kwargs: FakeProposer()),
            ):
                results = run_configured(config, plot=False)
            empty_skill_calls = [task for task, skill in solvers[0].calls if skill == ""]
            # The 2, 4, and 8 selected validation questions are scored in their
            # respective runs; each baseline also scores all 4 test questions.
            self.assertEqual(sum(task.startswith("validation") for task in empty_skill_calls), 2 + 4 + 8)
            self.assertEqual(sum(task.startswith("test") for task in empty_skill_calls), 3 * 4)
            self.assertFalse((baseline_directory(temp, "fixture", "harp", 0) / "baseline.json").exists())

            for result in results:
                store = RunStore(result["run_dir"])
                baseline_dir = store.run_dir / "baseline"
                self.assertTrue((baseline_dir / "baseline.json").exists())
                self.assertFalse((baseline_dir / "checkpoints").exists())
                event = next(e for e in store.load_history() if e["record_type"] == "baseline")
                selected = validation_subset(BUNDLE.validation, result["validation_fraction"], 0)
                expected = sum(example.id in {"validation-0", "validation-1", "validation-2"} for example in selected) / len(selected)
                self.assertEqual(event["validation_accuracy"], expected)
                self.assertEqual(event["validation_size"], len(selected))
                self.assertEqual(event["test_accuracy"], 0.25)
                self.assertEqual(event["shared_baseline"]["path"], "baseline")
                self.assertEqual(set(load_run_baseline(store).validation), {example.id for example in selected})
                self.assertFalse((Path(result["run_dir"]) / "validation" / "epoch_000.jsonl").exists())
                self.assertEqual(load_run_baseline(store).directory, baseline_dir.resolve())

            # A changed baseline no longer matches the hash recorded in the history.
            baseline_dir = Path(results[0]["run_dir"]) / "baseline"
            (baseline_dir / "baseline.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed since the run recorded it"):
                load_run_baseline(RunStore(results[0]["run_dir"]))

    def test_reuse_makes_no_model_calls_and_other_splits_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            solver = EmptySkillSolver()
            first = ensure_shared_baseline(temp, BUNDLE, solver=solver, model="m", seed=0)
            calls = len(solver.calls)
            again = ensure_shared_baseline(temp, BUNDLE, solver=solver, model="m", seed=0)
            self.assertEqual(len(solver.calls), calls)
            self.assertEqual(again.sha256, first.sha256)
            self.assertEqual(first.validation_accuracy(BUNDLE.validation), 3 / 8)
            other = DatasetBundle(name="harp", train=BUNDLE.train, validation=BUNDLE.validation[:4],
                                  test=BUNDLE.test, revision="fixture", seed=0)
            with self.assertRaisesRegex(ValueError, "different splits"):
                ensure_shared_baseline(temp, other, solver=solver, model="m", seed=0)
            with self.assertRaisesRegex(ValueError, "no answer"):
                first.validation_accuracy([_example("validation", 99)])


if __name__ == "__main__":
    unittest.main()
