"""Hendrycks MATH: published train/test splits, deduplication, and math-verify grading."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from ..evaluation.types import CodeGrader, GradeResult, GraderExecutionError
from .base import DatasetBundle, Example
from .hub import _hf_loader, _required_text
from .splits import _normalize_task, _shuffle


MATH_REPO = "baber/hendrycks_math"
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


INSTRUCTION = "Solve the problem and put the final answer in \\boxed{...}."


def _load_math_rows(rows: Mapping[str, Any] | None, revision: str) -> Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]:
    if rows is not None:
        if "train" in rows and "test" in rows:
            return {"fixture": {"train": rows["train"], "test": rows["test"]}}
        for subject, splits in rows.items():
            if not isinstance(splits, Mapping) or "train" not in splits or "test" not in splits:
                raise ValueError(f"MATH fixture subject {subject!r} needs train and test rows")
        return rows
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError("install huggingface_hub to download pinned MATH Parquet files") from exc
    available = HfApi().list_repo_files(MATH_REPO, repo_type="dataset", revision=revision)
    load_dataset = _hf_loader()
    result = {}
    for subject in MATH_SUBJECTS:
        result[subject] = {}
        for split in ("train", "test"):
            prefix = f"{subject}/{split}/"
            filenames = sorted(path for path in available if path.startswith(prefix) and path.endswith(".parquet"))
            if not filenames:
                raise ValueError(
                    f"MATH revision {revision} has no {prefix}*.parquet files; "
                    "use a commit from refs/convert/parquet"
                )
            paths = [
                hf_hub_download(MATH_REPO, filename=filename, repo_type="dataset", revision=revision)
                for filename in filenames
            ]
            result[subject][split] = load_dataset("parquet", data_files={split: paths}, split=split)
    return result


def _deduplicate_math_train(
    train: Sequence[Example], test: Sequence[Example]
) -> tuple[list[Example], dict[str, list[str]]]:
    """Drop repeated MATH training problems before the train/validation split.

    A training problem whose text is also in the published test split is dropped.
    Repeated training problems keep their first copy when every copy has the same
    boxed answer; when the boxed answers differ, the label is ambiguous and every
    copy is dropped.
    """

    test_tasks = {_normalize_task(example.task) for example in test}
    groups: dict[str, list[Example]] = {}
    for example in train:
        groups.setdefault(_normalize_task(example.task), []).append(example)

    kept: list[Example] = []
    dropped: dict[str, list[str]] = {
        "overlaps_test": [],
        "repeated_in_train": [],
        "conflicting_answers": [],
    }

    for task, group in groups.items():
        if task in test_tasks:
            dropped["overlaps_test"].extend(example.id for example in group)
            continue

        answers = {
            re.sub(r"\s+", "", extract_last_boxed(str(example.grading_payload["solution"])) or "")
            for example in group
        }
        if len(answers) > 1:
            dropped["conflicting_answers"].extend(example.id for example in group)
            continue

        kept.append(group[0])
        dropped["repeated_in_train"].extend(example.id for example in group[1:])

    return kept, dropped


def extract_last_boxed(text: str) -> str | None:
    """Extract the final ``\\boxed{...}`` / ``\\fbox{...}`` expression.

    Braced forms are matched with balanced braces. A few MATH reference
    solutions write ``\\boxed 9`` without braces; as in the original MATH
    evaluation code, that answer runs to the next ``$``.
    """

    matches = list(re.finditer(r"\\(?:boxed|fbox)(?![A-Za-z])", text))
    for match in reversed(matches):
        rest = text[match.end():]
        stripped = rest.lstrip()
        if stripped.startswith("{"):
            start = match.end() + (len(rest) - len(stripped)) + 1
            depth = 1
            for index in range(start, len(text)):
                if text[index] == "{" and (index == 0 or text[index - 1] != "\\"):
                    depth += 1
                elif text[index] == "}" and (index == 0 or text[index - 1] != "\\"):
                    depth -= 1
                    if depth == 0:
                        return text[start:index].strip()
        elif rest[:1].isspace():
            answer = stripped.split("$", 1)[0].strip()
            if answer:
                return answer
    return None


def _grade_math(example: Example, prediction: str) -> GradeResult:
    solution = example.grading_payload.get("solution")
    if not isinstance(solution, str):
        raise GraderExecutionError(f"MATH example {example.id} lacks a reference solution")
    gold = extract_last_boxed(solution)
    if gold is None:
        raise GraderExecutionError(f"MATH example {example.id} has no boxed reference answer")
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    except ImportError as exc:
        raise GraderExecutionError("install math-verify[antlr4_13_2] for MATH grading") from exc
    try:
        gold_parsed = parse(f"${gold}$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()])
        answer_parsed = parse(
            prediction,
            extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()],
        )
        if not gold_parsed:
            raise GraderExecutionError(f"MATH reference answer could not be parsed: {example.id}")
        correct = bool(answer_parsed and verify(gold_parsed, answer_parsed))
    except GraderExecutionError:
        raise
    except Exception as exc:
        raise GraderExecutionError(f"MATH verifier failed on {example.id}: {exc}") from exc
    return GradeResult(
        correct=correct,
        details={
            "grader": "math-verify",
            "gold_answer": gold,
            "parsed_gold": [str(value) for value in gold_parsed],
            "parsed_prediction": [str(value) for value in answer_parsed],
        },
    )


class MathDataset:
    """MATH keeps its published test split; validation comes from published training data."""

    name = "math"
    instruction = INSTRUCTION
    repo = MATH_REPO
    # baber/hendrycks_math's main branch is a legacy dataset script. The
    # maintained auto-converted Parquet ref is loadable by datasets>=5.
    default_revision = "refs/convert/parquet"

    def load(
        self,
        seed: int,
        *,
        revision: str,
        rows_by_split: Mapping[str, Any] | None = None,
        validation_fraction: float = 0.15,
        **options: Any,
    ) -> DatasetBundle:
        dataset, repo, pinned_revision = self.name, self.repo, revision
        source = _load_math_rows(rows_by_split, pinned_revision)
        published_train = []
        published_test = []
        for subject, splits in source.items():
            for split, destination in (("train", published_train), ("test", published_test)):
                for index, row in enumerate(splits[split]):
                    destination.append(
                        Example(
                            id=f"math/{subject}/{split}/{index}",
                            domain="math",
                            task=_required_text(row, "problem"),
                            grading_payload={"solution": _required_text(row, "solution")},
                            category=str(row.get("type") or subject),
                        )
                    )
        # The published MATH training split repeats some problems, and a few
        # may also appear in the published test split. Remove them before the
        # seeded split so one problem never lands in two splits.
        published_train_count = len(published_train)
        usable_train, dropped_train_ids = _deduplicate_math_train(published_train, published_test)
        if rows_by_split is None and (published_train_count, len(published_test)) != (7500, 5000):
            raise ValueError("published MATH split counts changed; expected 7500 train / 5000 test")
        shuffled = _shuffle(usable_train, seed)
        n_val = round(len(shuffled) * validation_fraction)
        if n_val == 0 or n_val == len(shuffled):
            raise ValueError("MATH needs at least one training and one validation example")
        bundle = DatasetBundle(
            name=dataset,
            train=tuple(shuffled[n_val:]),
            validation=tuple(shuffled[:n_val]),
            test=tuple(published_test),
            revision=pinned_revision,
            seed=seed,
            metadata={
                "source_repo": repo,
                "published_train_count": published_train_count,
                "published_test_count": len(published_test),
                "validation_fraction_of_published_train": validation_fraction,
                "deduplicated_count": sum(len(ids) for ids in dropped_train_ids.values()),
                "dropped_train_ids": dropped_train_ids,
            },
        )
        return bundle

    def grade(
        self,
        examples: Sequence[Example],
        predictions: Sequence[str],
        *,
        code_grader: CodeGrader | None = None,
    ) -> list[GradeResult]:
        return [_grade_math(example, prediction) for example, prediction in zip(examples, predictions)]
