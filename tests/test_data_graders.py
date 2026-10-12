from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from validation_overfitting.data import Example, load_dataset_bundle
from validation_overfitting.graders import (
    DockerBigCodeBenchGrader,
    GradeResult,
    GraderExecutionError,
    extract_last_boxed,
    grade,
    grade_many,
)


class DatasetAdapterTests(unittest.TestCase):
    def test_math_keeps_published_test_and_carves_validation_from_train(self):
        source_train = [
            {"problem": f"Math task {i}", "solution": rf"Answer is \boxed{{{i}}}.", "type": "Algebra"}
            for i in range(20)
        ]
        source_test = [
            {"problem": f"Held-out math task {i}", "solution": rf"\boxed{{{i}}}"}
            for i in range(5)
        ]
        bundle = load_dataset_bundle(
            "math", seed=13, validation_fraction=0.2,
            rows_by_split={"train": source_train, "test": source_test},
        )
        self.assertEqual((len(bundle.train), len(bundle.validation), len(bundle.test)), (16, 4, 5))
        self.assertEqual({ex.task for ex in bundle.test}, {row["problem"] for row in source_test})
        self.assertTrue(all("solution" not in ex.task for ex in bundle.train))
        self.assertEqual(bundle.split_hashes, load_dataset_bundle(
            "math", seed=13, validation_fraction=0.2,
            rows_by_split={"train": source_train, "test": source_test},
        ).split_hashes)
        self.assertNotEqual(bundle.split_ids["validation"], load_dataset_bundle(
            "math", seed=14, validation_fraction=0.2,
            rows_by_split={"train": source_train, "test": source_test},
        ).split_ids["validation"])

    def test_bigcode_uses_instruct_prompt_and_seeded_70_15_15(self):
        rows = [
            {
                "task_id": f"BigCodeBench/{i}",
                "instruct_prompt": f"Implement task {i}",
                "complete_prompt": f"completion should not be used {i}",
                "entry_point": "task_func",
                "test": f"assert task_func() == {i}",
                "canonical_solution": f"def task_func(): return {i}",
                "code_prompt": "def task_func():\n    pass",
            }
            for i in range(20)
        ]
        bundle = load_dataset_bundle("bigcodebench", seed=3, rows_by_split={"v0.1.4": rows})
        self.assertEqual((len(bundle.train), len(bundle.validation), len(bundle.test)), (14, 3, 3))
        self.assertTrue(all(ex.task.startswith("Implement task") for ex in bundle.train + bundle.validation + bundle.test))
        self.assertEqual(bundle.metadata["dataset_version"], "v0.1.4")

    def test_mmlu_repartitions_with_category_stratification(self):
        rows = [
            {
                "question_id": i,
                "question": f"Question {i}?",
                "options": ["first", "second", "N/A"],
                "answer": "A" if i % 2 == 0 else "B",
                "category": "math" if i < 20 else "history",
            }
            for i in range(40)
        ]
        bundle = load_dataset_bundle(
            "mmlu_pro", seed=7,
            rows_by_split={"validation": rows[:4], "test": rows[4:]},
        )
        self.assertEqual((len(bundle.train), len(bundle.validation), len(bundle.test)), (28, 6, 6))
        for split in (bundle.train, bundle.validation, bundle.test):
            counts = Counter(ex.category for ex in split)
            self.assertEqual(counts["math"], counts["history"])
        self.assertTrue(bundle.metadata["repartitioned"])
        self.assertFalse(bundle.metadata["leaderboard_comparable"])
        self.assertTrue(all("N/A" not in ex.task for ex in bundle.train + bundle.validation + bundle.test))

    def test_mmlu_keeps_original_letters_when_na_precedes_an_answer(self):
        rows = [
            {
                "question_id": i,
                "question": f"Question {i}?",
                "options": ["first", "N/A", "third"],
                "answer": "C",
                "answer_index": 2,
                "category": "math",
            }
            for i in range(20)
        ]
        bundle = load_dataset_bundle(
            "mmlu_pro", seed=1,
            rows_by_split={"validation": rows[:2], "test": rows[2:]},
        )
        example = bundle.train[0]
        self.assertIn("C. third", example.task)
        self.assertNotIn("B.", example.task)
        self.assertTrue(grade(example, "C").correct)
        self.assertFalse(grade(example, "B").correct)

    def test_mmlu_deduplicates_published_overlap_and_rejects_label_conflicts(self):
        rows = [
            {
                "question_id": i,
                "question": f"Question {i}?",
                "options": ["first", "second"],
                "answer": "A",
                "category": "math",
            }
            for i in range(20)
        ]
        duplicate = {**rows[0], "question_id": 100}
        bundle = load_dataset_bundle(
            "mmlu_pro", seed=1,
            rows_by_split={"validation": rows[:2], "test": rows[2:] + [duplicate]},
        )
        self.assertEqual(bundle.metadata["deduplicated_count"], 1)
        self.assertIn("mmlu_pro/test/100", bundle.metadata["dropped_duplicate_ids"])
        self.assertEqual(sum(len(getattr(bundle, split)) for split in ("train", "validation", "test")), 20)
        conflicting = {**duplicate, "answer": "B"}
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            load_dataset_bundle(
                "mmlu_pro", seed=1,
                rows_by_split={"validation": rows[:2], "test": rows[2:] + [conflicting]},
            )

    def test_math_training_copy_of_a_test_problem_is_dropped(self):
        bundle = load_dataset_bundle(
            "math", seed=0, validation_fraction=0.5,
            rows_by_split={
                "train": [
                    {"problem": "Same task", "solution": r"\boxed{1}"},
                    {"problem": "Different task", "solution": r"\boxed{2}"},
                    {"problem": "Third task", "solution": r"\boxed{3}"},
                ],
                "test": [{"problem": "Same  task", "solution": r"\boxed{1}"}],
            },
        )
        training_tasks = {ex.task for ex in bundle.train + bundle.validation}
        self.assertEqual(training_tasks, {"Different task", "Third task"})
        self.assertEqual(bundle.metadata["dropped_train_ids"]["overlaps_test"], ["math/fixture/train/0"])

    def test_math_repeated_training_problems_are_deduplicated(self):
        train = [
            {"problem": "Repeated task", "solution": r"First write-up \boxed{4}"},
            {"problem": "Ambiguous task", "solution": r"\boxed{1}"},
            {"problem": "Repeated  task", "solution": r"Second write-up \boxed{ 4 }"},
            {"problem": "Ambiguous task", "solution": r"\boxed{2}"},
        ] + [{"problem": f"Unique task {i}", "solution": rf"\boxed{{{i}}}"} for i in range(6)]
        bundle = load_dataset_bundle(
            "math", seed=0, validation_fraction=0.25,
            rows_by_split={"train": train, "test": [{"problem": "Held out", "solution": r"\boxed{0}"}]},
        )
        examples = bundle.train + bundle.validation
        self.assertEqual(len(examples), 7)
        self.assertEqual([ex.id for ex in examples if ex.task.startswith("Repeated")], ["math/fixture/train/0"])
        self.assertFalse(any(ex.task == "Ambiguous task" for ex in examples))
        dropped = bundle.metadata["dropped_train_ids"]
        self.assertEqual(dropped["repeated_in_train"], ["math/fixture/train/2"])
        self.assertEqual(dropped["conflicting_answers"], ["math/fixture/train/1", "math/fixture/train/3"])
        self.assertEqual(bundle.metadata["deduplicated_count"], 3)


class GraderTests(unittest.TestCase):
    def test_docker_preflight_requires_local_image_before_model_calls(self):
        grader = DockerBigCodeBenchGrader("grader@sha256:" + "a" * 64)
        with patch("validation_overfitting.datasets.bigcodebench.shutil.which", return_value=None):
            with self.assertRaisesRegex(GraderExecutionError, "Docker executable"):
                grader.preflight()

        class MissingImage:
            returncode = 1
            stderr = "No such image"
            stdout = ""

        with (
            patch("validation_overfitting.datasets.bigcodebench.shutil.which", return_value="/usr/bin/docker"),
            patch("validation_overfitting.datasets.bigcodebench.subprocess.run", return_value=MissingImage()) as run,
        ):
            with self.assertRaisesRegex(GraderExecutionError, "image is unavailable"):
                grader.preflight()
            run.assert_called_once()

    def test_nested_math_box_extraction(self):
        self.assertEqual(extract_last_boxed(r"First \boxed{0}, then \boxed{\frac{1}{2}}"), r"\frac{1}{2}")

    def test_unbraced_math_box_extraction(self):
        # Two MATH training solutions (algebra/train/888 and 1011) write \boxed 2 without braces.
        self.assertEqual(extract_last_boxed(r"our answer is $\boxed 2$."), "2")
        self.assertEqual(extract_last_boxed(r"so $x^2 + y^2 = \boxed 9$."), "9")
        self.assertEqual(extract_last_boxed(r"$\boxed 3$ and later $\boxed{\frac{1}{4}}$"), r"\frac{1}{4}")
        self.assertEqual(extract_last_boxed(r"$\boxed{1}$ then $\boxed 7$"), "7")
        self.assertEqual(extract_last_boxed(r"\fbox {5}"), "5")
        self.assertIsNone(extract_last_boxed(r"\boxedx 5"))
        self.assertIsNone(extract_last_boxed("no answer here"))
        example = Example("math/algebra/train/1011", "math", "Find x^2+y^2.", {"solution": r"$x^2 + y^2 = \boxed 9$."})
        self.assertTrue(grade(example, r"The answer is \boxed{9}.").correct)
        self.assertFalse(grade(example, r"The answer is \boxed{8}.").correct)

    def test_mmlu_choice_grading_rejects_ambiguous_letters(self):
        example = Example("mmlu_pro/test/1", "mmlu_pro", "Question", {"answer": "B", "options_count": 4})
        self.assertTrue(grade(example, "Final answer: (B)").correct)
        self.assertFalse(grade(example, "A or B").correct)
        self.assertFalse(grade(example, "C").correct)

    def test_code_requires_sandbox_and_delegates_batch(self):
        examples = [Example(f"BigCodeBench/{i}", "bigcodebench", f"Task {i}", {"dataset_version": "v0.1.4"}) for i in range(2)]
        with self.assertRaises(GraderExecutionError):
            grade_many(examples, ["pass", "pass"])

        class FakeCodeGrader:
            def grade_many(self, examples, predictions):
                return [GradeResult(prediction == "good") for prediction in predictions]

        self.assertEqual([r.correct for r in grade_many(examples, ["good", "bad"], code_grader=FakeCodeGrader())], [True, False])

    def test_docker_grader_reads_official_result_without_host_execution(self):
        grader = DockerBigCodeBenchGrader("bigcodebench/bigcodebench-evaluate@sha256:" + "a" * 64)
        source_problem = {
            "task_id": "BigCodeBench/0",
            "complete_prompt": "def task_func():",
            "instruct_prompt": "Task",
            "canonical_solution": "def task_func(): return 1",
            "code_prompt": "def task_func():\n    pass",
            "test": "assert task_func() == 1",
            "entry_point": "task_func",
        }
        examples = [Example("BigCodeBench/0", "bigcodebench", "Task", {
            "dataset_version": "v0.1.4", "problem": source_problem,
        })]

        def fake_run(command, **kwargs):
            self.assertIn("none", command)
            self.assertIn("--selective_evaluate", command)
            self.assertIn("BIGCODEBENCH_OVERRIDE_PATH=/app/problems.jsonl", command)
            self.assertIn("HOME=/tmp", command)
            self.assertIn("XDG_CACHE_HOME=/tmp/bigcodebench-cache", command)
            self.assertNotIn("/root/.cache:rw,nosuid,size=1g", command)
            if hasattr(os, "getuid") and hasattr(os, "getgid"):
                self.assertEqual(command[command.index("--user") + 1], f"{os.getuid()}:{os.getgid()}")
            mount = next(command[i + 1] for i, item in enumerate(command[:-1]) if item == "--mount" and "dst=/app" in command[i + 1])
            folder = Path(mount.split("src=", 1)[1].split(",dst=", 1)[0])
            sample = json.loads((folder / "samples.jsonl").read_text())
            self.assertEqual(sample["solution"], "def task_func():\n    return 1")
            problem = json.loads((folder / "problems.jsonl").read_text())
            self.assertEqual(problem["test"], "assert task_func() == 1")
            self.assertEqual(problem["canonical_solution"], "")
            (folder / "samples_eval_results.json").write_text(json.dumps({
                "eval": {"BigCodeBench/0": [{"status": "pass", "details": [True]}]}
            }))

            class Completed:
                returncode = 0
                stdout = ""
                stderr = ""

            return Completed()

        with patch("validation_overfitting.datasets.bigcodebench.subprocess.run", side_effect=fake_run):
            results = grade_many(examples, ["```python\ndef task_func():\n    return 1\n```"], code_grader=grader)
        self.assertTrue(results[0].correct)
        self.assertEqual(results[0].details["test_details"], [True])


if __name__ == "__main__":
    unittest.main()
