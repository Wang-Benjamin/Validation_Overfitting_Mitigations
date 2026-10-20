"""The run-folder layout: run paths, the layout version, and dataset_info.json."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from fakes import _fixture_rows
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.pipeline import run_directory, summary_directory
from validation_overfitting.results.store import RunStore, save_dataset_info
from validation_overfitting.utils.io import _load_jsonl


class RunLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_old_run_folders_are_refused_and_new_ones_resume(self):
        old = self.root / "old_run"
        old.mkdir()
        (old / "config.json").write_text('{"dataset": "harp", "seed": 0}\n')
        with self.assertRaisesRegex(ValueError, "older version of this code.*results_v2"):
            RunStore(old).save_config({"dataset": "harp", "seed": 0})

        store = RunStore(self.root / "new_run")
        store.save_config({"dataset": "harp", "seed": 0})
        self.assertEqual(store.load_config(), {"dataset": "harp", "layout_version": 2, "seed": 0})
        store.save_config({"dataset": "harp", "seed": 0})
        with self.assertRaisesRegex(ValueError, "Existing artifact differs"):
            store.save_config({"dataset": "harp", "seed": 1})

    def test_run_directory_and_summary_paths(self):
        self.assertEqual(
            run_directory("results", "qwen", "harp", 2, 0.25),
            Path("results/harp/greedy/qwen/val_02500/seed_2"),
        )
        self.assertEqual(run_directory("results", "qwen", "harp", 0, 1.0, method="other").parts[2], "other")
        self.assertEqual(summary_directory("results"), Path("results/summary"))
        with self.assertRaisesRegex(ValueError, "Unsafe artifact identifier"):
            run_directory("results", "openai/Qwen", "harp", 0, 1.0)

    def test_dataset_info_is_shared_by_every_run_seed(self):
        bundles = [load_dataset_bundle("harp", seed, rows_by_split={"raw": _fixture_rows()}) for seed in (0, 1)]
        path = save_dataset_info(self.root, bundles[0])
        self.assertEqual(path, self.root / "harp" / "dataset_info.json")
        self.assertEqual(save_dataset_info(self.root, bundles[1]), path)
        info = json.loads(path.read_text())
        self.assertEqual(info["split_sizes"], {"train": 22, "validation": 4, "test": 4})
        self.assertEqual(sum(sizes["test"] for sizes in info["split_sizes_by_stratum"].values()), 4)
        self.assertEqual(info["dedup_log"]["dropped_repeated"], ["harp/2000/AMC_12A/6"])
        self.assertNotIn("Synthetic", path.read_text())
        other_test = load_dataset_bundle("harp", 0, rows_by_split={"raw": _fixture_rows()}, split_seed=1)
        with self.assertRaisesRegex(ValueError, "Existing artifact differs"):
            save_dataset_info(self.root, other_test)


if __name__ == "__main__":
    unittest.main()


class SlimRecordTests(unittest.TestCase):
    def test_saved_predictions_are_slim_and_tasks_can_be_rejoined(self):
        from fakes import FakeProposer, FakeSolver, _example
        from validation_overfitting.datasets.base import DatasetBundle
        from validation_overfitting.optimization.loop import RunSpec, run_experiment
        from validation_overfitting.results.store import with_tasks

        bundle = DatasetBundle(
            name="harp", train=tuple(_example("train", index) for index in range(2)),
            validation=tuple(_example("validation", index) for index in range(2)),
            test=tuple(_example("test", index) for index in range(2)), revision="fixture", seed=0,
        )
        with tempfile.TemporaryDirectory() as temp:
            store = RunStore(temp)
            run_experiment(bundle, solver=FakeSolver(), proposer=FakeProposer(), store=store,
                           spec=RunSpec(model="m", dataset="harp", seed=0, validation_fraction=1.0, epochs=1, candidate_count=2))
            train = store.load_predictions("train", 1)
            self.assertEqual({tuple(sorted(record)) for record in train}, {("answer", "correct", "gold_answer", "id")})
            self.assertEqual(train[0]["gold_answer"], "$1$")
            baseline_test = _load_jsonl(Path(temp) / "baseline" / "test.jsonl")
            candidate = store.load_predictions("validation", 1, candidate_index=0)
            accepted_test = store.load_predictions("test", 1)
            for records in (baseline_test, candidate, accepted_test):
                self.assertTrue(all("task" not in record for record in records))
            self.assertIn("parsed_gold", baseline_test[0]["details"])
            self.assertNotIn("parsed_gold", candidate[0]["details"])
            self.assertNotIn("parsed_gold", accepted_test[0]["details"])
            self.assertEqual(candidate[0]["details"]["gold_answer"], "$1$")

            rejoined = with_tasks(candidate, bundle)
            self.assertEqual([record["task"] for record in rejoined], [example.task for example in bundle.validation])
            with self.assertRaisesRegex(ValueError, "not in the dataset"):
                with_tasks([{"id": "unknown"}], bundle)
