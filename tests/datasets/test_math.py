"""MATH source normalization and the reused experiment/answer contracts."""

from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path

import pytest

from validation_overfitting.config import DatasetConfig
from validation_overfitting.datasets import REGISTRY, load_dataset_bundle
from validation_overfitting.datasets.base import Example, reference_solution
from validation_overfitting.datasets.hub import download_pinned
from validation_overfitting.datasets.math import MATH_RAW_SHA256, MATH_RAW_URL
import validation_overfitting.datasets.math as math_dataset
from validation_overfitting.evaluation.grading import grade_many
from validation_overfitting.skillopt.config import load_config


def fixture_rows(n=100):
    return [
        {"problem": f"Synthetic problem {index}: compute the requested value.",
         "level": f"Level {1 + index % 5}",
         "type": "Algebra" if index % 2 else "Counting & Probability",
         "solution": rf"Training reference {index}. Earlier \boxed{{0}}, finally \boxed{{\frac{{1}}{{2}}}}."}
        for index in range(n)
    ]


def load(seed=0, split_seed=0, rows=None):
    return load_dataset_bundle("MATH", seed, rows_by_split={"raw": fixture_rows() if rows is None else rows},
                               split_seed=split_seed)


def test_normalizes_schema_and_uses_last_balanced_box():
    rows = fixture_rows()
    rows[0].update(level="Level ?", solution=r"Therefore $\boxed 9$.")
    rows[1]["solution"] = r"Thus \fbox{\sqrt{2}}."
    bundle = load(rows=rows)
    examples = {ex.id: ex for ex in bundle.train + bundle.validation + bundle.test}
    assert set(examples) == {f"math/{index:05d}" for index in range(100)}
    assert examples["math/00000"].grading_payload == {"format": "expression", "answer": "$9$"}
    assert examples["math/00000"].category == "level_unknown/counting_probability"
    assert examples["math/00001"].grading_payload["answer"] == r"$\sqrt{2}$"
    assert examples["math/00002"].grading_payload["answer"] == r"$\frac{1}{2}$"
    assert all(ex.domain == "math" and ex.task == rows[int(ex.id.split('/')[1])]["problem"]
               for ex in examples.values())
    assert bundle.revision == "fixture"
    assert bundle.metadata["source_layout"] == "pooled_original_train_test"


def test_excludes_missing_empty_boxes_and_duplicate_conflicts():
    rows = fixture_rows()
    rows += [{**rows[0]}, {**rows[1], "solution": r"Conflicting \boxed{3}."},
             {**rows[2], "problem": "Empty final answer", "solution": r"\boxed{}"},
             {**rows[3], "problem": "No final answer", "solution": "No box."}]
    bundle = load(rows=rows)
    log = bundle.metadata["dedup_log"]
    assert log["dropped_repeated"] == ["math/00100"]
    assert log["dropped_conflicting_answers"] == ["math/00001", "math/00101"]
    assert log["dropped_without_answer"] == ["math/00102", "math/00103"]
    assert bundle.metadata["source_row_count"] == 104
    assert bundle.metadata["pool_size"] == 99
    assert bundle.metadata["deduplicated_count"] == 3


def test_fixed_test_stratification_determinism_and_reference_privacy():
    first, other = load(seed=0), load(seed=1)
    assert (len(first.train), len(first.validation), len(first.test)) == (70, 15, 15)
    assert first.split_ids["test"] == other.split_ids["test"]
    assert first.split_ids["validation"] != other.split_ids["validation"]
    assert first.split_ids["test"] != load(split_seed=1).split_ids["test"]
    assert first.manifest() == load().manifest()
    for split in first.split_ids.values():
        assert len(split) == len(set(split))
    assert len(set(sum(first.split_ids.values(), ()))) == 100
    # Quotas are joint (level, subject); largest-remainder rounding can give
    # two subjects of the same level different totals when the pool is small.
    assert set(Counter(ex.category for ex in first.test).values()) <= {1, 2}
    assert {ex.category.split('/')[0] for ex in first.test} == {f"level_{level}" for level in range(1, 6)}
    assert all(reference_solution(ex).startswith("Training reference") for ex in first.train)
    assert all(not ex.private_metadata for ex in first.validation + first.test)
    stripped = replace(first, train=tuple(replace(ex, private_metadata={}) for ex in first.train))
    assert first.split_hashes == stripped.split_hashes


@pytest.mark.parametrize("field,value", [("problem", ""), ("solution", None), ("type", ""), ("level", "Level 9")])
def test_malformed_source_fails_explicitly(field, value):
    rows = fixture_rows()
    rows[0][field] = value
    with pytest.raises(ValueError):
        load(rows=rows)


def test_fixture_requires_raw_rows():
    with pytest.raises(ValueError, match="'raw'"):
        load_dataset_bundle("math", 0, rows_by_split={"train": fixture_rows()})


def test_reads_verified_parquet_and_rejects_corrupt_cache(tmp_path, monkeypatch):
    parquet = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    source = tmp_path / "math.parquet"
    parquet.write_table(pa.Table.from_pylist(fixture_rows()), source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    monkeypatch.setattr(math_dataset, "download_pinned", lambda url, sha: download_pinned(url, sha, cache))
    bundle = load_dataset_bundle("math", 0, source_url=source.as_uri(), sha256=digest)
    assert bundle.revision == digest
    assert bundle.split_hashes == load().split_hashes
    source.unlink()
    assert load_dataset_bundle("math", 0, source_url=source.as_uri(), sha256=digest).manifest() == bundle.manifest()
    next(cache.iterdir()).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="delete it"):
        load_dataset_bundle("math", 0, source_url=source.as_uri(), sha256=digest)


def test_grading_reuses_harp_expression_semantics():
    examples = [Example(f"math/{i}", "math", "Synthetic", {"format": "expression", "answer": answer})
                for i, answer in enumerate([r"\frac{1}{2}", r"\sqrt{2}", "(3,-1)", "9", "1"])]
    predictions = [r"\boxed{0.5}", r"\boxed{2^{1/2}}", r"\boxed{(3,-1)}", r"\boxed{8}", "No answer."]
    math_grades = grade_many(examples, predictions)
    harp_grades = grade_many([replace(ex, domain="harp") for ex in examples], predictions)
    assert [result.correct for result in math_grades] == [True, True, True, False, False]
    assert math_grades == harp_grades


def test_last_box_convention_matches_reference_extraction():
    example = Example("math/one", "math", "Synthetic", {"format": "expression", "answer": "$1$"})
    predictions = [r"First \boxed{0}; finally \boxed{1}.",
                   r"First \boxed{1}; finally \boxed{0}.",
                   r"First \boxed{1}; finally \boxed{}.",
                   r"First \boxed{0}; finally $\boxed 1$.",
                   r"First \boxed{0}; finally \fbox{1}."]
    assert [result.correct for result in grade_many([example] * len(predictions), predictions)] == [
        True, False, False, True, True,
    ]


@pytest.mark.parametrize("answer,prediction", [
    (r"\$1,\!657", r"\boxed{1657}"),
    (r"-\$0.50", r"\boxed{-0.5}"),
    (r"\$1012.50", r"\boxed{\$1012.50}"),
])
def test_currency_labels_are_delimited_without_changing_the_grader(answer, prediction):
    rows = fixture_rows()
    rows[0]["solution"] = r"Final answer: \boxed{" + answer + "}."
    bundle = load(rows=rows)
    example = next(ex for ex in bundle.train + bundle.validation + bundle.test if ex.id == "math/00000")
    assert example.grading_payload["answer"] == f"${answer}$"
    results = grade_many([example, example], [prediction, r"\boxed{987654321}"])
    assert [result.correct for result in results] == [True, False]


def test_math_configs_pin_qwen_and_preserve_harp_defaults():
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs/skillopt_math.yaml")
    assert [model.model for model in config.models] == ["openai/Qwen/Qwen3-4B"]
    assert not config.models[0].enable_thinking
    assert config.models[0].tokenizer_model == "Qwen/Qwen3-4B"
    assert config.datasets == (DatasetConfig("math", source_url=MATH_RAW_URL, sha256=MATH_RAW_SHA256,
                                           split="stratified_70_15_15", stratify_by=("level", "subject")),)
    assert REGISTRY["math"].instruction == REGISTRY["harp"].instruction
    smoke = load_config(root / "configs/skillopt_math_smoke.yaml")
    assert smoke.epochs == 1 and smoke.train_examples == smoke.batch_size == 8
    assert smoke.datasets[0].name == "math"
    harp = load_config(root / "configs/skillopt.yaml")
    assert harp.datasets[0].name == "harp"
    assert config.public_dict() | {"models": [], "datasets": []} == harp.public_dict() | {"models": [], "datasets": []}
