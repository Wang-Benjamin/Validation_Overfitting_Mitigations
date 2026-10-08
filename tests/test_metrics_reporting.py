"""Metrics and artifact tests that run without third-party test tooling."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from validation_overfitting.metrics import (  # noqa: E402
    accuracy,
    false_acceptance_rate,
    validation_test_gain_gap,
)
from validation_overfitting.reporting import (  # noqa: E402
    RunStore,
    generate_comparison_plots,
    generate_run_plots,
    write_summary_csv,
)


def _fixture_run(tmp_path: Path, *, fraction: float, seed: int = 0, dataset: str = "math") -> RunStore:
    store = RunStore(tmp_path / f"{dataset}_{seed}_{fraction}")
    store.save_config(
        {"model": "provider/model", "dataset": dataset, "seed": seed, "validation_fraction": fraction}
    )
    baseline = {"validation_accuracy": 0.4, "test_accuracy": 0.4}
    store.save_manifest({"baseline": baseline})
    store.append_event(
        {
            "record_type": "epoch",
            "epoch": 1,
            "model": "provider/model",
            "dataset": dataset,
            "seed": seed,
            "validation_fraction": fraction,
            "train_accuracy": 0.5,
            "validation_accuracy": 0.6,
            "test_accuracy": 0.4,
            "accepted": True,
            "validation_gain": 0.2,
            "test_gain": 0.0,
            "far_numerator": 1,
            "far_denominator": 1,
            "far_rate": 1.0,
        }
    )
    return store


class MetricsReportingTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_accuracy_and_far_have_explicit_empty_values(self) -> None:
        self.assertIsNone(accuracy([]))
        self.assertEqual(accuracy([True, False, 1, 0]), 0.5)
        with self.assertRaises(ValueError):
            accuracy([True, None])

        empty = false_acceptance_rate([])
        self.assertEqual(empty.to_dict(), {"numerator": 0, "denominator": 0, "rate": None})
        result = false_acceptance_rate(
            [
                {"accepted": False, "test_delta": -0.1},
                {"accepted": True, "test_delta": 0.0},
                {"accepted": True, "test_delta": -0.1},
                {"accepted": True, "test_delta": 0.1},
            ]
        )
        self.assertEqual(result.to_dict(), {"numerator": 2, "denominator": 3, "rate": 2 / 3})
        with self.assertRaises(ValueError):
            false_acceptance_rate([{"accepted": True}])

    def test_gap_is_relative_to_each_runs_own_baseline(self) -> None:
        self.assertAlmostEqual(validation_test_gain_gap(0.7, 0.5, 0.4, 0.4), 0.2)

    def test_store_round_trip_and_resume_checkpoint(self) -> None:
        store = RunStore(self.tmp_path / "run")
        config = {"model": "test-model", "dataset": "math", "seed": 0}
        manifest = {"split_ids": {"train": ["a"]}, "baseline": {"test_accuracy": 0.5}}
        store.save_config(config)
        store.save_config(config)
        store.save_manifest(manifest)
        store.save_baseline({"validation_accuracy": 0.4, "test_accuracy": 0.5})
        self.assertEqual(store.load_config(), config)
        self.assertEqual(store.load_manifest(), manifest)
        self.assertEqual(store.load_baseline(), {"validation_accuracy": 0.4, "test_accuracy": 0.5})
        with self.assertRaises(ValueError):
            store.save_config({"model": "different"})
        with self.assertRaises(ValueError):
            store.save_manifest({"split_ids": {}})

        store.save_skill(0, "")
        self.assertEqual(store.load_skill(0), "")
        self.assertIsNone(store.last_completed_epoch())
        event = store.save_candidate(
            epoch=1,
            index=0,
            skill="Check units.",
            score=0.6,
            predictions=[{"example_id": "v1", "correct": True}],
            metadata={"original_skill_version": 0},
        )
        self.assertEqual(event["validation_accuracy"], 0.6)
        self.assertEqual(event["validation_example_count"], 1)
        self.assertEqual(
            store.load_predictions("validation", 1, candidate_index=0),
            [{"example_id": "v1", "correct": True}],
        )
        self.assertIsNone(store.last_completed_epoch())
        store.append_event({"record_type": "epoch", "epoch": 1, "accepted": True})
        self.assertEqual(store.last_completed_epoch(), 1)
        self.assertEqual(
            [row["record_type"] for row in store.load_history()], ["candidate", "epoch"]
        )
        for line in store.history_path.read_text(encoding="utf-8").splitlines():
            json.loads(line)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is unavailable")
    def test_run_plots_and_seed_domain_separated_heatmaps(self) -> None:
        stores = [
            _fixture_run(self.tmp_path, fraction=0.25),
            _fixture_run(self.tmp_path, fraction=1.0),
            _fixture_run(self.tmp_path, fraction=0.25, seed=1),
            _fixture_run(self.tmp_path, fraction=0.25, dataset="reasoning"),
        ]
        run_paths = generate_run_plots(stores[0].run_dir)
        self.assertEqual(len(run_paths), 3)
        self.assertTrue(all(path.stat().st_size > 0 for path in run_paths))
        heatmaps = generate_comparison_plots(
            [store.run_dir for store in stores], self.tmp_path / "comparison"
        )
        self.assertEqual(len(heatmaps), 3)
        self.assertTrue(all(path.stat().st_size > 0 for path in heatmaps))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is unavailable")
    def test_duplicate_validation_fraction_rejected(self) -> None:
        first = _fixture_run(self.tmp_path / "first", fraction=0.5)
        second = _fixture_run(self.tmp_path / "second", fraction=0.5)
        with self.assertRaisesRegex(ValueError, "Duplicate validation fractions"):
            generate_comparison_plots([first.run_dir, second.run_dir], self.tmp_path / "out")

    def test_summary_keeps_datasets_separate_and_pools_far_counts(self) -> None:
        first = _fixture_run(self.tmp_path, fraction=0.5, seed=0)
        second = _fixture_run(self.tmp_path, fraction=0.5, seed=1)
        third = _fixture_run(self.tmp_path, fraction=0.5, seed=0, dataset="reasoning")
        output = write_summary_csv(
            [first.run_dir, second.run_dir, third.run_dir], self.tmp_path / "summary.csv"
        )
        with output.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        math = next(row for row in rows if row["dataset"] == "math")
        self.assertEqual(math["seed_count"], "2")
        self.assertEqual(math["far_numerator"], "2")
        self.assertEqual(math["far_denominator"], "2")
        self.assertEqual(math["far_rate"], "1.0")


if __name__ == "__main__":
    unittest.main()
