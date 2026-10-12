"""The run-folder layout: run paths, abandoned attempts under _incomplete/, and dataset_info.json."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from fakes import _fixture_rows
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.pipeline import run_directory, summary_directory
from validation_overfitting.results.store import RunStore, save_dataset_info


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

    def test_quarantine_moves_only_the_abandoned_epoch(self):
        store = RunStore(self.root / "run")
        store.save_skill(0, "")
        store.save_predictions("test", 0, [{"id": "t"}])
        store.save_predictions("train", 1, [{"id": "a"}])
        event = store.save_candidate(1, 0, "candidate", 0.5, predictions=[{"id": "v"}])
        store.save_skill(1, "candidate")
        store.save_predictions("test", 1, [{"id": "t"}])

        moved = store.quarantine_attempt(1, 0, keep_skill_version=0)
        abandoned = store.incomplete_dir(1, 0)
        self.assertEqual(
            sorted(path.relative_to(abandoned).as_posix() for path in moved),
            [
                "skills/accepted/skill_001.md",
                "skills/candidates/epoch_001/candidate_00.json",
                "skills/candidates/epoch_001/candidate_00.md",
                "test/epoch_001.jsonl",
                "train/epoch_001.jsonl",
                "validation/epoch_001_candidate_00.jsonl",
            ],
        )
        self.assertEqual(store.load_skill(0), "")
        self.assertEqual(store.load_predictions("test", 0), [{"id": "t"}])
        self.assertEqual(store.load_predictions("train", 1), [])
        self.assertEqual(store.candidate_artifact(event).read_text(), "candidate")
        self.assertEqual(store.candidate_artifact(event, "predictions_path").parent.name, "validation")
        self.assertEqual(store.quarantine_attempt(1, 0, keep_skill_version=0), [])

        store.save_predictions("train", 1, [{"id": "retry"}])
        with self.assertRaisesRegex(ValueError, "already exists"):
            store.quarantine_attempt(1, 0, keep_skill_version=0)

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
