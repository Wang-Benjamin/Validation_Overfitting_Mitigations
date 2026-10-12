"""MMLU-Pro: category-stratified 70/15/15 repartition and exact-choice grading."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from ..evaluation.types import CodeGrader, GradeResult, GraderExecutionError
from .base import DatasetBundle, Example
from .hub import _hf_loader, _required_text
from .splits import _deduplicate_examples, _stratified_70_15_15


MMLU_REPO = "TIGER-Lab/MMLU-Pro"


INSTRUCTION = "Return exactly one uppercase answer-option letter."


def _load_mmlu_rows(rows: Mapping[str, Any] | None, revision: str) -> Mapping[str, Sequence[Mapping[str, Any]]]:
    if rows is not None:
        if "test" not in rows or "validation" not in rows:
            raise ValueError("MMLU-Pro fixture needs validation and test rows")
        return {"validation": rows["validation"], "test": rows["test"]}
    load_dataset = _hf_loader()
    return {
        split: load_dataset(MMLU_REPO, split=split, revision=revision)
        for split in ("validation", "test")
    }


def _grade_mmlu(example: Example, prediction: str) -> GradeResult:
    answer = example.grading_payload.get("answer")
    if not isinstance(answer, str) or len(answer) != 1:
        raise GraderExecutionError(f"MMLU-Pro example {example.id} has no valid answer key")
    n_options = example.grading_payload.get("options_count")
    if not isinstance(n_options, int) or n_options <= 0:
        raise GraderExecutionError(f"MMLU-Pro example {example.id} has invalid options_count")
    valid_choices = example.grading_payload.get("valid_choices")
    if valid_choices is None:
        valid_choices = [chr(ord("A") + index) for index in range(n_options)]
    if not isinstance(valid_choices, (list, tuple)) or not valid_choices or any(
        not isinstance(choice, str) or len(choice) != 1 for choice in valid_choices
    ):
        raise GraderExecutionError(f"MMLU-Pro example {example.id} has invalid valid_choices")
    selected = _extract_choice(prediction, "".join(valid_choices))
    return GradeResult(
        correct=selected == answer,
        details={"grader": "exact-choice", "gold_answer": answer, "selected_answer": selected},
    )


def _extract_choice(prediction: str, choices: str) -> str | None:
    text = prediction.strip().upper()
    if text in choices:
        return text
    # Prefer an explicit final answer; otherwise only accept a single isolated
    # letter in the entire response, avoiding a guess from ambiguous reasoning.
    finals = re.findall(rf"(?:FINAL\s+ANSWER|ANSWER)\s*(?:IS|:)\s*\(?([{choices}])\)?(?=\W|$)", text)
    if finals:
        return finals[-1]
    isolated = re.findall(rf"(?<![A-Z])([{choices}])(?![A-Z])", text)
    return isolated[0] if len(isolated) == 1 else None


class MmluProDataset:
    """MMLU-Pro validation and test rows, repartitioned with category stratification."""

    name = "mmlu_pro"
    instruction = INSTRUCTION
    repo = MMLU_REPO
    default_revision = None

    def load(
        self,
        seed: int,
        *,
        revision: str,
        rows_by_split: Mapping[str, Any] | None = None,
        **options: Any,
    ) -> DatasetBundle:
        dataset, repo, pinned_revision = self.name, self.repo, revision
        rows = _load_mmlu_rows(rows_by_split, pinned_revision)
        examples = []
        for source_split in ("validation", "test"):
            for index, row in enumerate(rows[source_split]):
                raw_options = row.get("options")
                if not isinstance(raw_options, (list, tuple)):
                    raise ValueError("MMLU-Pro options must be a list")
                options = [
                    (chr(ord("A") + option_index), str(option))
                    for option_index, option in enumerate(raw_options)
                    if str(option).strip() != "N/A"
                ]
                answer = _required_text(row, "answer").strip().upper()
                valid_choices = [letter for letter, _ in options]
                if answer not in valid_choices:
                    raise ValueError(f"MMLU-Pro answer {answer!r} is outside visible options")
                answer_index = row.get("answer_index")
                if answer_index is not None and answer_index != ord(answer) - ord("A"):
                    raise ValueError(f"MMLU-Pro answer and answer_index disagree for question {index}")
                question = _required_text(row, "question")
                task = "Question: " + question + "\nOptions:\n" + "\n".join(
                    f"{letter}. {option}" for letter, option in options
                )
                examples.append(
                    Example(
                        id=f"mmlu_pro/{source_split}/{row.get('question_id', index)}",
                        domain="mmlu_pro",
                        task=task,
                        grading_payload={
                            "answer": answer,
                            "options_count": len(raw_options),
                            "valid_choices": valid_choices,
                        },
                        category=_required_text(row, "category"),
                    )
                )
        examples, dropped_ids = _deduplicate_examples(examples)
        train, validation, test = _stratified_70_15_15(examples, seed)
        bundle = DatasetBundle(
            name=dataset,
            train=train,
            validation=validation,
            test=test,
            revision=pinned_revision,
            seed=seed,
            metadata={
                "source_repo": repo,
                "original_split_counts": {k: len(v) for k, v in rows.items()},
                "repartitioned": True,
                "stratification": "category",
                "leaderboard_comparable": False,
                "deduplicated_count": len(dropped_ids),
                "dropped_duplicate_ids": dropped_ids,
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
        return [_grade_mmlu(example, prediction) for example, prediction in zip(examples, predictions)]
