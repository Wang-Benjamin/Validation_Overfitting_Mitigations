"""HARP: competition math from AoPS (Yue et al., 2024), pinned by URL and SHA-256.

The source is ``HARP_raw.jsonl.zip`` at a fixed commit of
https://github.com/aadityasingh/HARP. It is downloaded once into the local
cache and read without unzipping; no problem text enters this repository.

Every problem with a final answer is used: the short-answer problems and the
multiple-choice-only ones, whose answers only make sense next to their
choices. Those get their choices appended to the task and are graded by the
boxed letter. Proof-only problems have no answer and are dropped. Upstream
HARP already merged duplicates across contests (``other_appearances``).

The 70/15/15 split is stratified by (level, subject). The test split depends
only on ``split_seed``, so every run seed shares one test set; train and
validation are re-split from the remainder per run seed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import re
from typing import Any, Mapping, Sequence
import zipfile

from ..evaluation.types import GradeResult, GraderExecutionError
from ..utils.hashing import _stable_hash
from .base import DatasetBundle, Example
from .harp_reference import harp_reference_check
from .hub import _required_text, download_pinned
from .splits import _normalize_task, _stratified_fixed_test_70_15_15, harp_plateau_split


HARP_COMMIT = "dac2734ff6443bcaf3bbdcb10f13cf21ae9729c2"
HARP_RAW_URL = f"https://raw.githubusercontent.com/aadityasingh/HARP/{HARP_COMMIT}/HARP_raw.jsonl.zip"
HARP_RAW_SHA256 = "f1baeebd14997a9b55f068a2a28ad28230d871d7b540c4ec45fc249886f49614"
CHOICE_LETTERS = ("A", "B", "C", "D", "E")


INSTRUCTION = "Solve the problem and put the final answer in \\boxed{...}."


def _load_harp_rows(
    rows: Mapping[str, Any] | None, source_url: str, sha256: str
) -> list[Mapping[str, Any]]:
    if rows is not None:
        if "raw" not in rows:
            raise ValueError("HARP fixture needs 'raw' rows")
        return list(rows["raw"])
    path = download_pinned(source_url, sha256)
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".jsonl")]
        if len(members) != 1:
            raise ValueError(f"expected one .jsonl file in {path}, found {members}")
        text = archive.read(members[0]).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _harp_uid(row: Mapping[str, Any]) -> str:
    return f"{row['year']}/{row['contest']}/{row['number']}"


def _reference_solutions(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Nonempty ``solution_<n>`` texts in numeric order."""

    numbered = []
    for key, value in row.items():
        match = re.fullmatch(r"solution_(\d+)", str(key))
        if match and isinstance(value, str) and value.strip():
            numbered.append((int(match.group(1)), value.strip()))
    return tuple(text for _, text in sorted(numbered))


def _without_private_metadata(examples: Sequence[Example]) -> tuple[Example, ...]:
    return tuple(replace(example, private_metadata={}) for example in examples)


def _harp_example(row: Mapping[str, Any]) -> Example | None:
    """Build one example, or return None for a proof-only problem without an answer."""

    answer = row.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None
    uid = _harp_uid(row)
    problem = _required_text(row, "problem")
    if row.get("multiple_choice_only"):
        choices = row.get("choices")
        answer_choice = row.get("answer_choice")
        if not isinstance(choices, Mapping) or answer_choice not in choices:
            raise ValueError(f"HARP multiple-choice problem {uid} lacks its choices")
        listed = "\n".join(f"({letter}) {choices[letter]}" for letter in CHOICE_LETTERS if letter in choices)
        task = (
            f"{problem}\n\nAnswer choices:\n{listed}\n\n"
            "The final answer is the letter of the correct choice."
        )
        payload: dict[str, Any] = {"format": "choice", "answer": answer, "answer_choice": answer_choice}
    else:
        task = problem
        payload = {"format": "expression", "answer": answer}
    return Example(
        id=f"harp/{uid}",
        domain="harp",
        task=task,
        grading_payload=payload,
        category=f"level_{row['level']}/{row['subject']}",
        # Proposer-only; removed from validation and test examples after the split.
        private_metadata={"reference_solutions": _reference_solutions(row)},
    )


def _deduplicate_harp(examples: Sequence[Example]) -> tuple[list[Example], dict[str, list[str]]]:
    """Keep one copy of each task text; drop every copy when their answers differ.

    Copies with identical grading data keep the lowest ID. Copies whose
    answers differ have an ambiguous label, so all of them are dropped.
    """

    groups: dict[str, list[Example]] = {}
    for example in examples:
        groups.setdefault(_normalize_task(example.task), []).append(example)
    drop: dict[str, list[str]] = {"repeated": [], "conflicting_answers": []}
    for group in groups.values():
        if len(group) == 1:
            continue
        ordered = sorted(group, key=lambda example: example.id)
        if len({_stable_hash(example.grading_payload) for example in group}) > 1:
            drop["conflicting_answers"].extend(example.id for example in ordered)
        else:
            drop["repeated"].extend(example.id for example in ordered[1:])
    dropped = set(drop["repeated"]) | set(drop["conflicting_answers"])
    return [example for example in examples if example.id not in dropped], drop


def extract_last_boxed(text: str) -> str | None:
    """Extract the final ``\\boxed{...}`` / ``\\fbox{...}`` expression.

    Braced forms are matched with balanced braces. Some answers write
    ``\\boxed 9`` without braces; as in the original MATH evaluation code,
    that answer runs to the next ``$``.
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


def _grade_harp(example: Example, prediction: str) -> GradeResult:
    if example.grading_payload.get("format") == "choice":
        return _grade_harp_choice(example, prediction)
    gold = example.grading_payload.get("answer")
    if not isinstance(gold, str) or not gold.strip():
        raise GraderExecutionError(f"HARP example {example.id} lacks a reference answer")
    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    except ImportError as exc:
        raise GraderExecutionError("install math-verify[antlr4_13_2] for HARP grading") from exc
    try:
        gold_parsed = parse(
            gold if "$" in gold else f"${gold}$",
            extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
        )
        answer_parsed = parse(
            prediction,
            extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()],
        )
        if not gold_parsed:
            raise GraderExecutionError(f"HARP reference answer could not be parsed: {example.id}")
        correct = bool(answer_parsed and verify(gold_parsed, answer_parsed))
    except GraderExecutionError:
        raise
    except Exception as exc:
        raise GraderExecutionError(f"HARP verifier failed on {example.id}: {exc}") from exc
    return GradeResult(
        correct=correct,
        details={
            "grader": "math-verify",
            "gold_answer": gold,
            "parsed_gold": [str(value) for value in gold_parsed],
            "parsed_prediction": [str(value) for value in answer_parsed],
        },
    )


def _boxed_choice(prediction: str) -> str | None:
    """Return the letter in the final box, e.g. ``\\boxed{\\text{(B)}}`` gives ``B``."""

    boxed = extract_last_boxed(prediction)
    if boxed is None:
        return None
    text = re.sub(r"\\(?:text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", boxed)
    text = text.strip().strip("$").strip().strip("()").strip()
    return text if text in CHOICE_LETTERS else None


def _grade_harp_choice(example: Example, prediction: str) -> GradeResult:
    answer_choice = example.grading_payload.get("answer_choice")
    if answer_choice not in CHOICE_LETTERS:
        raise GraderExecutionError(f"HARP example {example.id} has no valid answer choice")
    selected = _boxed_choice(prediction)
    return GradeResult(
        correct=selected == answer_choice,
        details={"grader": "boxed-choice", "gold_answer": answer_choice, "selected_answer": selected},
    )


class HarpDataset:
    """HARP problems with answers, split 70/15/15 by (level, subject) around a fixed test set."""

    name = "harp"
    instruction = INSTRUCTION

    def load(
        self,
        seed: int,
        *,
        rows_by_split: Mapping[str, Any] | None = None,
        source_url: str = HARP_RAW_URL,
        sha256: str = HARP_RAW_SHA256,
        split_seed: int = 0,
        plateau_split: bool = False,
        **options: Any,
    ) -> DatasetBundle:
        rows = _load_harp_rows(rows_by_split, source_url, sha256)
        examples: list[Example] = []
        without_answer: list[str] = []
        for row in rows:
            example = _harp_example(row)
            if example is None:
                without_answer.append(f"harp/{_harp_uid(row)}")
            else:
                examples.append(example)
        examples, dropped = _deduplicate_harp(examples)
        partition = {"split": "stratified_70_15_15"}
        if plateau_split:
            train, active, reserve, test = harp_plateau_split(examples, split_seed, seed)
            validation = active + reserve
            groups = dict(train=train, initial_active=active, reserve=reserve, test=test)
            partition = {
                "split": "stratified_75_10_5_10",
                "partition_ids": {k: [ex.id for ex in v] for k, v in groups.items()},
                "partition_sizes": {k: len(v) for k, v in groups.items()},
            }
        else:
            train, validation, test = _stratified_fixed_test_70_15_15(
                examples, split_seed=split_seed, seed=seed)

        # Reference solutions may reach the proposer only for training problems.
        validation, test = _without_private_metadata(validation), _without_private_metadata(test)
        return DatasetBundle(
            name=self.name,
            train=train,
            validation=validation,
            test=test,
            revision="fixture" if rows_by_split is not None else sha256,
            seed=seed,
            metadata={
                "source_url": source_url,
                "source_sha256": sha256,
                "source_row_count": len(rows),
                "pool_size": len(examples),
                "format_counts": dict(
                    sorted(Counter(example.grading_payload["format"] for example in examples).items())
                ),
                **partition,
                "stratify_by": ["level", "subject"],
                "split_seed": split_seed,
                "deduplicated_count": len(dropped["repeated"]) + len(dropped["conflicting_answers"]),
                "dedup_log": {
                    "dropped_without_answer": without_answer,
                    "dropped_repeated": dropped["repeated"],
                    "dropped_conflicting_answers": dropped["conflicting_answers"],
                    "upstream_merged_appearances": sum(
                        len(row.get("other_appearances") or ()) for row in rows
                    ),
                },
            },
        )

    def grade(
        self,
        examples: Sequence[Example],
        predictions: Sequence[str],
    ) -> list[GradeResult]:
        return [_grade_harp(example, prediction) for example, prediction in zip(examples, predictions)]


__all__ = ["HARP_RAW_SHA256", "HARP_RAW_URL", "HarpDataset", "extract_last_boxed", "harp_reference_check"]
