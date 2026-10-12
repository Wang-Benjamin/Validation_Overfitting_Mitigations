"""HARP loading, deduplication, fixed-test splitting, grading, and pinned downloads.

Every problem here is synthetic; no HARP problem text is used.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import tempfile
import unittest

import yaml

from validation_overfitting.config import DatasetConfig
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.datasets.base import Example
from validation_overfitting.datasets.harp import (
    HARP_RAW_SHA256,
    HARP_RAW_URL,
    extract_last_boxed,
    harp_reference_check,
)
from validation_overfitting.datasets.hub import download_pinned
from validation_overfitting.datasets.splits import _stratified_fixed_test_70_15_15
from validation_overfitting.evaluation.grading import grade


SUBJECTS = ("algebra", "geometry")


def _row(index: int, **extra) -> dict:
    row = {
        "year": "2000",
        "contest": "AMC_10A",
        "number": index + 1,
        "level": 1 + index % 3,
        "subject": SUBJECTS[(index // 3) % 2],
        "problem": f"Synthetic problem {index}: compute {index} + {index}.",
        "answer": f"${2 * index}$",
        "solution_1": f"Add to get $\\boxed{{{2 * index}}}$.",
        "multiple_choice_only": False,
        "choices": None,
        "answer_choice": None,
        "other_appearances": None,
    }
    row.update(extra)
    return row


def _fixture_rows() -> list[dict]:
    """30 answerable problems in 6 (level, subject) strata, plus rows to drop."""

    rows = [_row(index) for index in range(30)]
    # Two multiple-choice-only problems: the answer needs the choices.
    for index in (0, 1):
        rows[index].update(
            multiple_choice_only=True,
            problem=f"Synthetic problem {index}: which choice is largest?",
            answer="$\\text{Increases}$",
            choices={"A": "$1$", "B": "$\\text{Increases}$", "C": "$3$", "D": "$4$", "E": "$5$"},
            answer_choice="B",
        )
    rows[7]["other_appearances"] = [{"year": "2000", "contest": "AMC_12A", "number": 4}]
    # Proof-only problems have no answer.
    rows += [_row(100, contest="USAMO", answer="", level=7), _row(101, contest="USAMO", answer=None, level=8)]
    # A repeated copy (same text and answer) and a conflicting pair (same text, different answers).
    rows.append({**rows[5], "contest": "AMC_12A"})
    rows += [
        _row(40, problem="Synthetic duplicate text.", answer="$1$"),
        _row(41, problem="Synthetic duplicate text.", answer="$2$"),
    ]
    return rows


def _load(seed: int = 0, split_seed: int = 0):
    return load_dataset_bundle("harp", seed, rows_by_split={"raw": _fixture_rows()}, split_seed=split_seed)


def _expression(answer: str) -> Example:
    return Example("harp/2000/AMC_10A/1", "harp", "Synthetic.", {"format": "expression", "answer": answer})


class HarpLoadingTests(unittest.TestCase):
    def test_loads_answerable_problems_with_ids_categories_and_choices(self):
        bundle = _load()
        examples = bundle.train + bundle.validation + bundle.test
        self.assertEqual(len(examples), 30)
        self.assertEqual((len(bundle.train), len(bundle.validation), len(bundle.test)), (22, 4, 4))
        by_id = {example.id: example for example in examples}
        self.assertEqual(by_id["harp/2000/AMC_10A/4"].category, "level_1/geometry")
        self.assertEqual(by_id["harp/2000/AMC_10A/4"].grading_payload, {"format": "expression", "answer": "$6$"})
        choice = by_id["harp/2000/AMC_10A/1"]
        self.assertEqual(choice.grading_payload["format"], "choice")
        self.assertEqual(choice.grading_payload["answer_choice"], "B")
        self.assertIn("Answer choices:\n(A) $1$\n(B) $\\text{Increases}$", choice.task)
        self.assertTrue(all("boxed" not in example.task for example in examples))
        self.assertEqual(bundle.metadata["format_counts"], {"choice": 2, "expression": 28})
        self.assertEqual(bundle.metadata["source_row_count"], 35)
        self.assertEqual(bundle.metadata["dedup_log"]["upstream_merged_appearances"], 1)
        self.assertEqual(bundle.revision, "fixture")

    def test_drops_proof_only_repeated_and_conflicting_problems(self):
        log = _load().metadata["dedup_log"]
        self.assertEqual(log["dropped_without_answer"], ["harp/2000/USAMO/101", "harp/2000/USAMO/102"])
        self.assertEqual(log["dropped_repeated"], ["harp/2000/AMC_12A/6"])
        self.assertEqual(log["dropped_conflicting_answers"], ["harp/2000/AMC_10A/41", "harp/2000/AMC_10A/42"])
        self.assertEqual(_load().metadata["deduplicated_count"], 3)

    def test_test_split_depends_only_on_split_seed(self):
        bundles = [_load(seed=seed) for seed in (0, 1, 2)]
        test_ids = {bundle.split_ids["test"] for bundle in bundles}
        self.assertEqual(len(test_ids), 1)
        self.assertGreater(len({bundle.split_ids["validation"] for bundle in bundles}), 1)
        for bundle in bundles:
            self.assertEqual(
                set(bundle.split_ids["train"] + bundle.split_ids["validation"] + bundle.split_ids["test"]),
                set(bundles[0].split_ids["train"] + bundles[0].split_ids["validation"] + bundles[0].split_ids["test"]),
            )
        self.assertNotEqual(_load(split_seed=1).split_ids["test"], bundles[0].split_ids["test"])
        self.assertEqual(_load(seed=2).split_hashes, bundles[2].split_hashes)

    def test_stratified_split_sizes_follow_each_stratum(self):
        examples = [
            Example(f"harp/{stratum}/{index}", "harp", f"task {stratum} {index}", {}, category=stratum)
            for stratum, size in (("level_1/algebra", 200), ("level_2/geometry", 100), ("level_3/algebra", 40))
            for index in range(size)
        ]
        train, validation, test = _stratified_fixed_test_70_15_15(examples, split_seed=0, seed=5)
        self.assertEqual((len(train), len(validation), len(test)), (238, 51, 51))
        self.assertEqual(Counter(e.category for e in test), {"level_1/algebra": 30, "level_2/geometry": 15, "level_3/algebra": 6})
        self.assertEqual(Counter(e.category for e in validation), {"level_1/algebra": 30, "level_2/geometry": 15, "level_3/algebra": 6})
        same_test = _stratified_fixed_test_70_15_15(list(reversed(examples)), split_seed=0, seed=9)[2]
        self.assertEqual(test, same_test)


class HarpGradingTests(unittest.TestCase):
    def test_nested_box_extraction(self):
        self.assertEqual(extract_last_boxed(r"First \boxed{0}, then \boxed{\frac{1}{2}}"), r"\frac{1}{2}")

    def test_unbraced_box_extraction(self):
        # Two MATH training solutions (algebra/train/888 and 1011) write \boxed 2 without braces.
        self.assertEqual(extract_last_boxed(r"our answer is $\boxed 2$."), "2")
        self.assertEqual(extract_last_boxed(r"so $x^2 + y^2 = \boxed 9$."), "9")
        self.assertEqual(extract_last_boxed(r"$\boxed 3$ and later $\boxed{\frac{1}{4}}$"), r"\frac{1}{4}")
        self.assertEqual(extract_last_boxed(r"$\boxed{1}$ then $\boxed 7$"), "7")
        self.assertEqual(extract_last_boxed(r"\fbox {5}"), "5")
        self.assertIsNone(extract_last_boxed(r"\boxedx 5"))
        self.assertIsNone(extract_last_boxed("no answer here"))
        self.assertTrue(grade(_expression("$9$"), r"so $x^2 + y^2 = \boxed 9$.").correct)
        self.assertFalse(grade(_expression("$9$"), r"The answer is \boxed{8}.").correct)

    def test_integers(self):
        self.assertTrue(grade(_expression("$12$"), "So the answer is $\\boxed{12}$.").correct)
        self.assertFalse(grade(_expression("$12$"), "$\\boxed{13}$").correct)
        self.assertTrue(grade(_expression("12"), "\\boxed{12}").correct)

    def test_fractions(self):
        self.assertTrue(grade(_expression("$\\frac{3}{4}$"), "\\boxed{\\frac{6}{8}}").correct)
        self.assertTrue(grade(_expression("$\\dfrac{3}{4}$"), "\\boxed{0.75}").correct)
        self.assertFalse(grade(_expression("$\\frac{3}{4}$"), "\\boxed{\\frac{4}{3}}").correct)

    def test_tuples(self):
        self.assertTrue(grade(_expression("$(1, 2)$"), "\\boxed{(1,2)}").correct)
        self.assertFalse(grade(_expression("$(1, 2)$"), "\\boxed{(2,1)}").correct)

    def test_intervals(self):
        self.assertTrue(grade(_expression("$[2, 5)$"), "\\boxed{[2,5)}").correct)
        self.assertFalse(grade(_expression("$[2, 5)$"), "\\boxed{(2,5)}").correct)

    def test_choices_are_graded_by_the_boxed_letter(self):
        example = Example(
            "harp/2000/AMC_10A/1", "harp", "Synthetic.",
            {"format": "choice", "answer": "$\\text{Increases}$", "answer_choice": "B"},
        )
        self.assertTrue(grade(example, "\\boxed{B}").correct)
        self.assertTrue(grade(example, "\\boxed{\\text{(B)}}").correct)
        self.assertFalse(grade(example, "\\boxed{C}").correct)
        self.assertFalse(grade(example, "The answer is B.").correct)
        self.assertEqual(grade(example, "\\boxed{(B)}").details["selected_answer"], "B")

    def test_reference_checker_agrees_on_plain_cases(self):
        self.assertTrue(harp_reference_check("So the answer is $\\boxed{12}$.", "$12$")["is_correct"])
        self.assertFalse(harp_reference_check("$\\boxed{13}$", "$12$")["is_correct"])
        self.assertTrue(harp_reference_check("\\boxed{(1, 2)}", "$(1,2)$")["is_correct"])


class PinnedDownloadTests(unittest.TestCase):
    def test_download_verifies_caches_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source" / "data.jsonl.zip"
            source.parent.mkdir()
            source.write_bytes(b"pinned bytes")
            digest = hashlib.sha256(b"pinned bytes").hexdigest()
            cache = Path(temp) / "cache"

            path = download_pinned(source.as_uri(), digest, cache)
            self.assertEqual(path.read_bytes(), b"pinned bytes")
            source.unlink()
            self.assertEqual(download_pinned(source.as_uri(), digest, cache), path)

            other = Path(temp) / "source" / "other.zip"
            other.write_bytes(b"changed upstream")
            with self.assertRaisesRegex(ValueError, "expected"):
                download_pinned(other.as_uri(), "0" * 64, cache)
            self.assertEqual(sorted(p.name for p in cache.iterdir()), [path.name])

            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "delete it"):
                download_pinned(source.as_uri(), digest, cache)
            with self.assertRaisesRegex(ValueError, "64 lowercase hex"):
                download_pinned(source.as_uri(), "ABC", cache)


class HarpConfigTests(unittest.TestCase):
    def test_harp_options_and_validation(self):
        config = DatasetConfig(
            name="harp", source_url="https://example.org/x.zip", sha256="a" * 64,
            split="stratified_70_15_15", stratify_by=["level", "subject"], split_seed=3,
        )
        self.assertEqual(config.stratify_by, ("level", "subject"))
        self.assertEqual(
            config.loader_options(),
            {"split_seed": 3, "source_url": "https://example.org/x.zip", "sha256": "a" * 64},
        )
        for bad in (
            {"name": "harp", "source_url": "https://example.org/x.zip"},
            {"name": "harp", "stratify_by": ["subject"]},
            {"name": "harp", "split": "random"},
            {"name": "harp", "split_seed": True},
            {"name": "mmlu_pro"},
            {"name": "math"},
        ):
            with self.assertRaises(ValueError):
                DatasetConfig(**bad)

    def test_experiment_config_uses_the_built_in_pin(self):
        raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml").read_text())
        harp = next(item for item in raw["datasets"] if item["name"] == "harp")
        self.assertEqual((harp["source_url"], harp["sha256"]), (HARP_RAW_URL, HARP_RAW_SHA256))


if __name__ == "__main__":
    unittest.main()
