"""Extending a finished run past its configured epochs."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fakes import FakeProposer, FakeSolver, _example
from validation_overfitting.cli import build_parser
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.optimization.loop import RunSpec, run_experiment
from validation_overfitting.pipeline import run_configured
from validation_overfitting.results.store import RunStore

BUNDLE = DatasetBundle(
    name="harp",
    train=tuple(_example("train", index) for index in range(4)),
    validation=tuple(_example("validation", index) for index in range(2)),
    test=tuple(_example("test", index) for index in range(2)),
    revision="fixture",
    seed=0,
)
SPEC = RunSpec(model="fixture", dataset="harp", seed=0, validation_fraction=1.0, epochs=2, candidate_count=2)


def _epochs(store: RunStore) -> list[int]:
    return [event["epoch"] for event in store.load_history() if event["record_type"] == "epoch"]


def _extensions(store: RunStore) -> list[dict]:
    return [event for event in store.load_history() if event["record_type"] == "epochs_extended"]


class ExtendEpochsTests(unittest.TestCase):
    def test_extension_is_recorded_once_and_sets_the_stopping_point(self):
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            solver = FakeSolver()
            run_experiment(BUNDLE, solver=solver, proposer=FakeProposer(), store=store, spec=SPEC)
            self.assertEqual(_epochs(store), [1, 2])

            result = run_experiment(BUNDLE, solver=solver, proposer=FakeProposer(), store=store, spec=SPEC, extend_epochs=2)
            self.assertEqual(_epochs(store), [1, 2, 3, 4])
            self.assertEqual(result["completed_epochs"], 4)
            self.assertEqual(
                _extensions(store),
                [{"record_type": "epochs_extended", "added_epochs": 2, "configured_epochs": 2, "last_epoch": 4}],
            )

            calls = len(solver.calls)
            for repeat in (2, 0, 1):  # the same request, no request, a smaller one
                run_experiment(BUNDLE, solver=solver, proposer=FakeProposer(), store=store, spec=SPEC, extend_epochs=repeat)
            self.assertEqual(len(solver.calls), calls)
            self.assertEqual(len(_extensions(store)), 1)

            run_experiment(BUNDLE, solver=solver, proposer=FakeProposer(), store=store, spec=SPEC, extend_epochs=3)
            self.assertEqual(_epochs(store), [1, 2, 3, 4, 5])
            self.assertEqual([event["added_epochs"] for event in _extensions(store)], [2, 1])
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                run_experiment(BUNDLE, solver=solver, proposer=FakeProposer(), store=store, spec=SPEC, extend_epochs=-1)

    def test_cli_flag_reaches_every_run_and_keeps_config_json(self):
        args = build_parser().parse_args(["run", "--config", "c.yaml", "--extend-epochs", "3"])
        self.assertEqual(args.extend_epochs, 3)
        self.assertEqual(build_parser().parse_args(["run", "--config", "c.yaml"]).extend_epochs, 0)
        with tempfile.TemporaryDirectory() as temp:
            config = ExperimentConfig(
                models=(ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="harp"),),
                epochs=1, seeds=(0,), validation_fractions=(1.0,), candidate_count=2, output_dir=temp,
            )
            with (
                patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=BUNDLE),
                patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
                patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: FakeSolver()),
                patch("validation_overfitting.pipeline.SkillProposer", side_effect=lambda **kwargs: FakeProposer()),
            ):
                first = run_configured(config, plot=False)
                config_json = (Path(first[0]["run_dir"]) / "config.json").read_bytes()
                extended = run_configured(config, plot=False, extend_epochs=2)
            self.assertEqual(extended[0]["completed_epochs"], 3)
            self.assertEqual((Path(first[0]["run_dir"]) / "config.json").read_bytes(), config_json)


if __name__ == "__main__":
    unittest.main()
