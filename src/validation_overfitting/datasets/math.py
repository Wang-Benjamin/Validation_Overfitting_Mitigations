"""MATH adapted to the same fixed-test experiment protocol as HARP.

The authors' repository links to ``qwedsacf/competition_math`` on Hugging
Face. That mirror pools all 12,500 original train/test problems in one
Parquet file. We deliberately re-split this pool 70/15/15, stratified by
level and subject, to match the HARP validation-reuse experiment.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Mapping, Sequence

from ..evaluation.types import GradeResult
from .base import DatasetBundle, Example
from .harp import (
    INSTRUCTION,
    _deduplicate_harp,
    _grade_harp,
    _without_private_metadata,
    extract_last_boxed,
)
from .hub import _required_text, download_pinned
from .splits import _stratified_fixed_test_70_15_15


MATH_COMMIT = "e839825f9ec5c6cfa585c654a59610969ec13993"
MATH_RAW_URL = (
    "https://huggingface.co/datasets/qwedsacf/competition_math/resolve/"
    f"{MATH_COMMIT}/data/train-00000-of-00001-7320a6f3aba8ebd2.parquet"
)
MATH_RAW_SHA256 = "2325458edc03d786939ee9e1e5795efb9e2480247b6e1ed2c51f41bea7369c6a"


def _load_math_rows(
    rows: Mapping[str, Any] | None, source_url: str, sha256: str,
) -> list[Mapping[str, Any]]:
    if rows is not None:
        if "raw" not in rows:
            raise ValueError("MATH fixture needs 'raw' rows")
        return list(rows["raw"])
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("Install pip install -e '.[skillopt]' for MATH Parquet loading") from exc
    return parquet.read_table(download_pinned(source_url, sha256)).to_pylist()


def _math_example(row: Mapping[str, Any], index: int) -> Example | None:
    problem = _required_text(row, "problem")
    solution = _required_text(row, "solution")
    level = _required_text(row, "level").strip()
    if not re.fullmatch(r"Level [1-5?]", level):
        raise ValueError(f"Unexpected MATH level: {level!r}")
    subject = re.sub(r"[^a-z0-9]+", "_", _required_text(row, "type").lower()).strip("_")
    answer = extract_last_boxed(solution)
    if not answer:
        return None
    # The pinned source has no IDs; its row offsets identify source records.
    return Example(
        id=f"math/{index:05d}",
        domain="math",
        task=problem,
        # Keep the extracted LaTeX inside math delimiters. In particular,
        # escaped currency symbols (\$) are not delimiters themselves.
        grading_payload={"format": "expression", "answer": f"${answer}$"},
        category=f"level_{'unknown' if level == 'Level ?' else level[-1]}/{subject}",
        private_metadata={"reference_solutions": (solution,)},
    )


class MathDataset:
    """Pinned MATH problems, using HARP's sampler, deduplication, and grader."""

    name = "math"
    instruction = INSTRUCTION

    def load(
        self,
        seed: int,
        *,
        rows_by_split: Mapping[str, Any] | None = None,
        source_url: str = MATH_RAW_URL,
        sha256: str = MATH_RAW_SHA256,
        split_seed: int = 0,
        **options: Any,
    ) -> DatasetBundle:
        rows = _load_math_rows(rows_by_split, source_url, sha256)
        examples: list[Example] = []
        without_answer: list[str] = []
        for index, row in enumerate(rows):
            example = _math_example(row, index)
            if example is None:
                without_answer.append(f"math/{index:05d}")
            else:
                examples.append(example)
        examples, dropped = _deduplicate_harp(examples)
        train, validation, test = _stratified_fixed_test_70_15_15(
            examples, split_seed=split_seed, seed=seed,
        )
        return DatasetBundle(
            name=self.name,
            train=train,
            validation=_without_private_metadata(validation),
            test=_without_private_metadata(test),
            revision="fixture" if rows_by_split is not None else sha256,
            seed=seed,
            metadata={
                "source_url": source_url,
                "source_sha256": sha256,
                "source_row_count": len(rows),
                "source_layout": "pooled_original_train_test",
                "pool_size": len(examples),
                "format_counts": {"expression": len(examples)},
                "level_counts": dict(sorted(Counter(
                    example.category.split("/")[0] for example in examples
                ).items())),
                "split": "stratified_70_15_15",
                "stratify_by": ["level", "subject"],
                "split_seed": split_seed,
                "deduplicated_count": len(dropped["repeated"]) + len(dropped["conflicting_answers"]),
                "dedup_log": {
                    "dropped_without_answer": without_answer,
                    "dropped_repeated": dropped["repeated"],
                    "dropped_conflicting_answers": dropped["conflicting_answers"],
                },
            },
        )

    def grade(self, examples: Sequence[Example], predictions: Sequence[str]) -> list[GradeResult]:
        # Use the same last-box convention for references and predictions.
        # Otherwise math-verify can merge several boxes into a set while the
        # reference is only the final box. Raw predictions remain in rollouts.
        grades = []
        for example, prediction in zip(examples, predictions):
            boxed = extract_last_boxed(prediction)
            final = r"\boxed{" + boxed + "}" if boxed is not None else prediction
            grades.append(_grade_harp(example, final))
        return grades


__all__ = ["MATH_COMMIT", "MATH_RAW_URL", "MATH_RAW_SHA256", "MathDataset"]
