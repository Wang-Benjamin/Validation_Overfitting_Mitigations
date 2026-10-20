"""The proposer can finish long output without changing solver answers."""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

from fakes import _example
from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.datasets.base import DatasetBundle
from validation_overfitting.pipeline import run_configured


class PipelineTokenBudgetTests(unittest.TestCase):
    def test_proposer_has_more_output_tokens_than_solver(self):
        bundle = DatasetBundle(
            name="harp",
            train=(_example("train", 0),),
            validation=(_example("validation", 0),),
            test=(_example("test", 0),),
            revision="fixture",
            seed=0,
        )
        lm_calls = []

        def make_lm(*args, **kwargs):
            lm_calls.append(kwargs)
            return object()

        with tempfile.TemporaryDirectory() as temp:
            config = ExperimentConfig(
                models=(
                    ModelConfig(name="fixture", model="openai/fake", api_base="http://fake"),
                    ModelConfig(name="qwen", model="openai/Qwen/Qwen3-4B", api_base="http://fake"),
                ),
                datasets=(DatasetConfig(name="harp"),),
                epochs=1, seeds=(0,), validation_fractions=(1.0,), output_dir=temp,
            )
            with (
                patch("validation_overfitting.pipeline.importlib.util.find_spec", return_value=object()),
                patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=bundle),
                patch("validation_overfitting.pipeline.save_dataset_info"),
                patch("validation_overfitting.pipeline.make_dspy_lm", side_effect=make_lm),
                patch("validation_overfitting.pipeline.Solver"),
                patch("validation_overfitting.pipeline.SkillProposer"),
                patch("validation_overfitting.pipeline.ensure_shared_baseline"),
                patch("validation_overfitting.pipeline.run_experiment", return_value={"completed_epochs": 0}),
            ):
                run_configured(config, plot=False)

        self.assertEqual([call["max_tokens"] for call in lm_calls], [4096, 4096, 4096, 8192])


if __name__ == "__main__":
    unittest.main()
