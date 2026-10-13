"""Acceptance rules and their method folders."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG, _example
from validation_overfitting.config import AcceptanceConfig, DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.optimization.acceptance import AcceptanceRule, Decision
from validation_overfitting.pipeline import run_configured


class RuleTests(unittest.TestCase):
    def test_greedy_accepts_only_strict_improvements(self):
        greedy = AcceptanceRule()
        self.assertEqual(greedy.method, "greedy")
        self.assertEqual(greedy.decide([0.4, 0.6, 0.6], 0.5), Decision(1, True))
        self.assertEqual(greedy.decide([0.5, 0.3], 0.5), Decision(0, False))

    def test_threshold_needs_the_minimum_gain(self):
        rule = AcceptanceRule("threshold", 0.01)
        self.assertEqual(rule.method, "threshold_0p01")
        self.assertEqual(rule.decide([0.53], 0.52), Decision(0, True))
        self.assertEqual(rule.decide([0.525], 0.52), Decision(0, False))
        self.assertEqual(rule.decide([0.52], 0.52), Decision(0, False))

    def test_invalid_and_unconfirmed_rules_are_refused(self):
        for rule in ("fresh_validation", "thresholdout"):
            with self.assertRaisesRegex(NotImplementedError, "documented TODO"):
                AcceptanceRule(rule)
        with self.assertRaisesRegex(ValueError, "min_gain > 0"):
            AcceptanceRule("threshold")
        with self.assertRaisesRegex(ValueError, "no min_gain"):
            AcceptanceRule("greedy", 0.01)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            AcceptanceConfig(rule="best_of_all")


class ThresholdRunTests(unittest.TestCase):
    def test_threshold_runs_use_their_own_method_folder(self):
        bundle = DatasetBundle(
            name="harp", train=(_example("train", 0),),
            validation=tuple(_example("validation", index) for index in range(10)),
            test=(_example("test", 0),), revision="fixture", seed=0,
        )

        class Solver:
            # The candidate gains one validation question (+0.1) over the empty skill.
            def solve(self, task, skill, domain):
                return RIGHT if task.startswith("validation-0") and skill else WRONG

        class Proposer:
            def propose(self, skill, records, count, domain):
                return ["candidate a", "candidate b"]

        with tempfile.TemporaryDirectory() as temp:
            results = {}
            for min_gain in (0.05, 0.2):
                config = ExperimentConfig(
                    models=(ModelConfig(name="m", model="openai/fake", api_base="http://fake"),),
                    datasets=(DatasetConfig(name="harp"),), epochs=1, seeds=(0,), validation_fractions=(1.0,),
                    candidate_count=2, output_dir=temp, acceptance={"rule": "threshold", "min_gain": min_gain},
                )
                with (
                    patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=bundle),
                    patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
                    patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: Solver()),
                    patch("validation_overfitting.pipeline.SkillProposer", side_effect=lambda **kwargs: Proposer()),
                ):
                    results[min_gain] = run_configured(config, plot=False)[0]
            small, large = results[0.05], results[0.2]
            self.assertEqual(Path(small["run_dir"]).relative_to(temp).parts[:3], ("harp", "threshold_0p05", "m"))
            self.assertEqual(Path(large["run_dir"]).relative_to(temp).parts[:3], ("harp", "threshold_0p2", "m"))
            self.assertTrue((Path(temp) / "harp" / "threshold_0p05" / "m" / "baseline" / "seed_0" / "baseline.json").exists())
            self.assertEqual((small["skill_version"], large["skill_version"]), (1, 0))
            saved = json.loads((Path(small["run_dir"]) / "config.json").read_text())
            self.assertEqual(saved["acceptance"], {"rule": "threshold", "min_gain": 0.05})


if __name__ == "__main__":
    unittest.main()
