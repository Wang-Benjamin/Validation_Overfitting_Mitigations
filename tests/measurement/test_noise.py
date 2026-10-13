"""Evaluation noise of the empty skill: repeats, flip rate, resumability."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG, _example
from validation_overfitting.cli import build_parser
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.measurement.noise import flip_rate
from validation_overfitting.pipeline import noise_configured, noise_directory

BUNDLE = DatasetBundle(
    name="harp",
    train=(_example("train", 0),),
    validation=tuple(_example("validation", index) for index in range(4)),
    test=tuple(_example("test", index) for index in range(2)),
    revision="fixture",
    seed=0,
)


class FlakySolver:
    """validation-0 is always right; validation-1 alternates between calls; the rest are wrong."""

    calls: Counter = Counter()

    def solve(self, task, skill, domain):
        name = task.split(":")[0]
        FlakySolver.calls[name] += 1
        if name in {"validation-0", "test-0"}:
            return RIGHT
        if name == "validation-1":
            return RIGHT if FlakySolver.calls[name] % 2 else WRONG
        return WRONG


def _config(temp: str, temperature: float = 0.0) -> ExperimentConfig:
    return ExperimentConfig(
        models=(ModelConfig(name="m", model="openai/fake", api_base="http://fake", solver_temperature=temperature),),
        datasets=(DatasetConfig(name="harp"),), seeds=(0,), validation_fractions=(1.0,), output_dir=temp,
    )


def _patched():
    return (
        patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=BUNDLE),
        patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
        patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: FlakySolver()),
    )


class NoiseTests(unittest.TestCase):
    def setUp(self):
        FlakySolver.calls = Counter()

    def test_repeats_reuse_the_shared_baseline_and_report_flips(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second, third = _patched()
            with first, second, third:
                result = noise_configured(_config(temp), dataset="harp", model="m", seed=0, repeats=4)
            directory = noise_directory(temp, "m", "harp", 0)
            self.assertEqual(sorted(p.name for p in directory.iterdir()), [
                "noise_report.json", "test_repeat_01.jsonl",
                "validation_repeat_01.jsonl", "validation_repeat_02.jsonl", "validation_repeat_03.jsonl",
            ])
            self.assertTrue((Path(temp) / "harp" / "greedy" / "m" / "baseline" / "seed_0" / "baseline.json").exists())
            # Repeat 0 is the shared baseline: 4 validation questions, then 3 more repeats, once each.
            self.assertEqual(FlakySolver.calls["validation-1"], 4)
            self.assertEqual(FlakySolver.calls["test-1"], 2)
            report = json.loads((directory / "noise_report.json").read_text())
            self.assertEqual(report, result["noise"])
            self.assertEqual(report["validation"]["accuracies"], [0.5, 0.25, 0.5, 0.25])
            self.assertEqual(report["validation"]["flip_rate"], 0.25)
            self.assertEqual(report["test"]["accuracies"], [0.5, 0.5])
            self.assertEqual(report["test"]["flip_rate"], 0.0)
            self.assertIn("temperature is 0", report["note"])
            self.assertIsNone(report["sampling_seed_sent"])

            calls = sum(FlakySolver.calls.values())
            first, second, third = _patched()
            with first, second, third:
                noise_configured(_config(temp), dataset="harp", model="m", seed=0, repeats=4)
            self.assertEqual(sum(FlakySolver.calls.values()), calls)

    def test_nonzero_temperature_has_no_serving_note_and_cli_parses(self):
        with tempfile.TemporaryDirectory() as temp:
            first, second, third = _patched()
            with first, second, third:
                report = noise_configured(_config(temp, 0.7), dataset="harp", model="m", seed=0, repeats=2)["noise"]
        self.assertNotIn("note", report)
        self.assertEqual(report["solver_temperature"], 0.7)
        args = build_parser().parse_args(["noise", "--config", "c.yaml", "--dataset", "harp", "--model", "qwen",
                                          "--seed", "1", "--repeats", "4", "--placebo"])
        self.assertEqual((args.dataset, args.model, args.seed, args.repeats, args.placebo), ("harp", "qwen", 1, 4, True))

    def test_flip_rate(self):
        self.assertEqual(flip_rate([{"a": True, "b": False}, {"a": True, "b": True}]), 0.5)
        self.assertIsNone(flip_rate([{"a": True}]))
        with self.assertRaisesRegex(ValueError, "at least 2"):
            from validation_overfitting.measurement.noise import measure_noise
            measure_noise("x", BUNDLE, None, solver=None, repeats=1, temperature=0)


if __name__ == "__main__":
    unittest.main()
