"""Placebo selection control: best-of-k neutral skills per validation fraction, without extra calls."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fakes import RIGHT, WRONG, _example
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.datasets.splits import validation_subset
from validation_overfitting.measurement.placebo import load_placebo_skills
from validation_overfitting.pipeline import noise_configured, noise_directory

BUNDLE = DatasetBundle(
    name="harp",
    train=(_example("train", 0),),
    validation=tuple(_example("validation", index) for index in range(8)),
    test=tuple(_example("test", index) for index in range(4)),
    revision="fixture",
    seed=0,
)
# Validation questions each placebo gets right (the empty skill gets validation-0).
VALIDATION_RIGHT = {"": {0}, "lucky": {0, 1, 2, 3}, "plain": {0, 4}, "other": {5}}


class PlaceboSolver:
    calls: Counter = Counter()

    def solve(self, task, skill, domain):
        name = task.split(":")[0]
        key = skill.split()[0] if skill else ""
        PlaceboSolver.calls[key] += 1
        split, index = name.split("-")
        if split == "test":
            return RIGHT if index == "0" else WRONG  # no placebo helps on test
        return RIGHT if int(index) in VALIDATION_RIGHT.get(key, set()) else WRONG


class PlaceboTests(unittest.TestCase):
    def test_best_placebo_per_fraction_from_the_full_split_answers(self):
        PlaceboSolver.calls = Counter()
        with tempfile.TemporaryDirectory() as temp:
            skills = Path(temp) / "placebo.yaml"
            skills.write_text(
                "skills:\n"
                "  - {name: lucky, text: lucky advice}\n"
                "  - {name: plain, text: plain advice}\n"
                "  - {name: other, text: other advice}\n"
            )
            config = ExperimentConfig(
                models=(ModelConfig(name="m", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="harp"),), seeds=(0,), validation_fractions=(0.25, 1.0), output_dir=temp,
            )
            with (
                patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=BUNDLE),
                patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
                patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: PlaceboSolver()),
            ):
                result = noise_configured(config, dataset="harp", model="m", seed=0, repeats=2,
                                          placebo=True, placebo_skills=skills)
            report = json.loads((noise_directory(temp, "m", "harp", 0) / "placebo_report.json").read_text())
        self.assertEqual(report, result["placebo"])
        # Each placebo answers the full validation and test splits once, whatever the fractions.
        self.assertEqual({key: PlaceboSolver.calls[key] for key in ("lucky", "plain", "other")},
                         {"lucky": 12, "plain": 12, "other": 12})
        full = report["fractions"]["1"]
        self.assertEqual(full["selected_placebo"], "lucky")
        self.assertEqual(full["validation_gain"], 4 / 8 - 1 / 8)
        self.assertEqual(full["test_gain"], 0.0)
        self.assertEqual(full["winners_curse"], 3 / 8)
        self.assertTrue(full["accepted"])
        self.assertTrue(full["test_did_not_rise"])
        quarter = report["fractions"]["0.25"]
        selected = validation_subset(BUNDLE.validation, 0.25, 0)
        accuracies = {
            name: sum(int(e.id.split("-")[1]) in VALIDATION_RIGHT[name] for e in selected) / len(selected)
            for name in ("lucky", "plain", "other")
        }
        self.assertEqual(quarter["placebo_validation_accuracies"], accuracies)
        self.assertEqual(quarter["validation_size"], 2)
        self.assertEqual(report["test_accuracies"], {"lucky": 0.25, "plain": 0.25, "other": 0.25})

    def test_placebo_skills_file(self):
        skills = load_placebo_skills("configs/placebo_skills.yaml")
        self.assertEqual(len(skills), 4)
        self.assertTrue(all("final answer" in skill["text"] for skill in skills))
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "bad.yaml"
            bad.write_text("skills:\n  - {name: a, text: x}\n  - {name: a, text: y}\n")
            with self.assertRaisesRegex(ValueError, "unique name"):
                load_placebo_skills(bad)


if __name__ == "__main__":
    unittest.main()
