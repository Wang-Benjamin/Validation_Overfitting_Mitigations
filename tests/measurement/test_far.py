"""FAR reference values: far_if_real, far_if_placebo and the observed FAR with intervals."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from validation_overfitting.config import DatasetConfig, ExperimentConfig, ModelConfig
from validation_overfitting.measurement.far import far_if_real, far_references, mean_with_ci
from validation_overfitting.pipeline import noise_directory, run_configured
from validation_overfitting.results.aggregate import aggregate_runs

PREVIOUS = {f"q{i}": i < 50 for i in range(100)}                    # 50% right
IMPROVED = {f"q{i}": i < 50 or i % 10 == 0 for i in range(100)}     # +5 questions, none lost


class FarIfRealTests(unittest.TestCase):
    def test_large_real_gains_rarely_fail_on_test_and_zero_gains_often_do(self):
        self.assertLess(far_if_real(PREVIOUS, IMPROVED, 0.10), 0.01)
        self.assertGreater(far_if_real(PREVIOUS, IMPROVED, 0.0), 0.3)
        self.assertEqual(far_if_real(PREVIOUS, IMPROVED, 0.02), far_if_real(PREVIOUS, IMPROVED, 0.02))
        self.assertIsNone(far_if_real({"a": True}, {"b": True}, 0.1))

    def test_mean_with_interval_and_references(self):
        summary = mean_with_ci([1.0, 0.0, 1.0, 1.0])
        self.assertEqual((summary["value"], summary["n"]), (0.75, 4))
        self.assertLessEqual(summary["ci95"][0], 0.75)
        self.assertGreaterEqual(summary["ci95"][1], 0.75)
        self.assertEqual(mean_with_ci([]), {"value": None, "ci95": None, "n": 0})
        references = far_references(
            [{"test_did_not_rise": True, "far_if_real": 0.2}, {"test_did_not_rise": False, "far_if_real": 0.4}],
            [{"accepted": True, "test_did_not_rise": True}, {"accepted": False, "test_did_not_rise": False}],
        )
        self.assertEqual(references["observed_far"]["value"], 0.5)
        self.assertAlmostEqual(references["far_if_real"]["value"], 0.3)
        self.assertEqual((references["far_if_placebo"]["value"], references["far_if_placebo"]["n"]), (1.0, 1))
        self.assertEqual(references["placebo_runs"], 2)


class AggregateFarTests(unittest.TestCase):
    def test_aggregate_reports_far_references_with_placebo_reports(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "results"))
        from test_run_metrics import BUNDLE, Proposer, Solver

        with tempfile.TemporaryDirectory() as temp:
            config = ExperimentConfig(
                models=(ModelConfig(name="m", model="openai/fake", api_base="http://fake"),),
                datasets=(DatasetConfig(name="harp"),), epochs=2, seeds=(0,), validation_fractions=(1.0,),
                candidate_count=2, output_dir=temp,
            )
            with (
                patch("validation_overfitting.pipeline.load_dataset_bundle", return_value=BUNDLE),
                patch("validation_overfitting.pipeline.make_dspy_lm", return_value=object()),
                patch("validation_overfitting.pipeline.Solver", side_effect=lambda **kwargs: Solver()),
                patch("validation_overfitting.pipeline.SkillProposer", side_effect=lambda **kwargs: Proposer()),
            ):
                run_configured(config, plot=False)
            placebo_dir = noise_directory(temp, "m", "harp", 0)
            placebo_dir.mkdir(parents=True)
            fraction = {"accepted": True, "test_did_not_rise": True, "validation_gain": 0.25, "test_gain": 0.0}
            (placebo_dir / "placebo_report.json").write_text(json.dumps(
                {"acceptance": "greedy", "seed": 0, "fractions": {"1": fraction}}
            ))
            other_method = noise_directory(temp, "m", "harp", 1)
            other_method.mkdir(parents=True)
            (other_method / "placebo_report.json").write_text(json.dumps(
                {"acceptance": "threshold_0p01", "seed": 1, "fractions": {"1": fraction}}
            ))
            report = json.loads(aggregate_runs(temp, categories=lambda store: None)[0].read_text())
        references = report["fractions"]["1"]["far_reference"]
        self.assertEqual(references["observed_far"]["n"], 2)
        self.assertEqual(references["observed_far"]["value"], 0.0)
        self.assertEqual(references["far_if_real"]["n"], 2)
        self.assertTrue(0 <= references["far_if_real"]["value"] <= 1)
        self.assertEqual((references["far_if_placebo"]["value"], references["placebo_runs"]), (1.0, 1))


if __name__ == "__main__":
    unittest.main()
