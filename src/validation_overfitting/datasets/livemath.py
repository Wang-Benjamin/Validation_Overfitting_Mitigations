"""LiveMathematicianBench with the exact ID splits released by SkillOpt.

The packaged manifest records the source revision, file checksums, and ordered
split IDs from the same SkillOpt commit as our trainer. No filtering,
deduplication, or re-splitting is applied to these 177 examples.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from random import Random
import re
from typing import Any, Mapping, Sequence

from ..evaluation.types import GradeResult
from ..utils.hashing import _stable_hash
from .base import DatasetBundle, Example
from .hub import _required_text, download_pinned


LIVEMATH_MANIFEST_PATH = Path(__file__).with_name("manifests") / "livemath_skillopt.json"
INSTRUCTION = (
    "You are an expert mathematical reasoning agent solving multiple-choice questions. "
    "Reason carefully about quantifiers, hypotheses, extremal wording, and exact equality conditions. "
    "Think step by step, then provide your final answer inside <answer>...</answer> tags. "
    "Inside the tags, output only the single choice label, such as <answer>B</answer>."
)
_LABELS = "ABCDEFG"


def _normalize_label(text: str) -> str:
    return str(text).strip().upper().rstrip(".):")


def _example(row: Mapping[str, Any], *, choice_seed: int, training: bool) -> Example:
    month = _required_text(row, "month").strip()
    number = row.get("no")
    if not re.fullmatch(r"\d{6}", month) or isinstance(number, bool) or not isinstance(number, int) or number < 1:
        raise ValueError("LiveMath needs a YYYYMM month and positive integer no")
    item_id = f"{month}:{number}"
    mcq = row.get("mcq")
    if not isinstance(mcq, Mapping):
        raise ValueError(f"LiveMath {item_id} needs an mcq object")
    question = _required_text(mcq, "question").strip()
    raw_choices, correct = mcq.get("choices"), mcq.get("correct_choice")
    if not isinstance(raw_choices, list) or not isinstance(correct, Mapping):
        raise ValueError(f"LiveMath {item_id} needs choices and correct_choice")
    choices = []
    for choice in raw_choices:
        if not isinstance(choice, Mapping):
            raise ValueError(f"LiveMath {item_id} choices must be objects with label and text")
        label = _normalize_label(_required_text(choice, "label"))
        if label not in _LABELS or len(label) != 1:
            raise ValueError(f"LiveMath {item_id} has invalid choice label {label!r}")
        choices.append({"label": label, "text": _required_text(choice, "text").strip()})
    labels = [choice["label"] for choice in choices]
    if len(labels) != len(set(labels)):
        raise ValueError(f"LiveMath {item_id} has duplicate choice labels")
    correct_label = _normalize_label(_required_text(correct, "label"))
    if correct_label not in _LABELS or len(correct_label) != 1:
        raise ValueError(f"LiveMath {item_id} has an invalid correct choice label")
    correct_text = str(correct.get("text") or "").strip()
    by_label = {choice["label"]: choice["text"] for choice in choices}
    if correct_label in by_label:
        if correct_text and correct_text != by_label[correct_label]:
            raise ValueError(f"LiveMath {item_id} has inconsistent correct choice text")
        correct_text = by_label[correct_label]
    elif correct_text:
        # The official payload stores the correct option separately from the
        # distractors. Reconstruct it before shuffling, as SkillOpt does.
        choices.append({"label": correct_label, "text": correct_text})
        choices.sort(key=lambda choice: _LABELS.index(choice["label"]))
    else:
        raise ValueError(f"LiveMath {item_id} is missing its correct option")
    if not 2 <= len(choices) <= len(_LABELS):
        raise ValueError(f"LiveMath {item_id} needs 2 to 7 choices")

    # Same per-item shuffle algorithm as SkillOpt, fixed across runs and
    # evaluations so the gate always compares identical tasks and labels.
    digest = hashlib.sha256(f"{choice_seed}:{item_id}".encode()).hexdigest()
    Random(int(digest[:16], 16)).shuffle(choices)
    answer_label = ""
    for index, choice in enumerate(choices):
        if choice["label"] == correct_label:
            answer_label = _LABELS[index]
        choice["label"] = _LABELS[index]

    types = row.get("theorem_type") or []
    if isinstance(types, str):
        types = [types]
    category = next((str(value).strip() for value in types if str(value).strip()), "math_mcq")
    references = "\n\n".join(
        f"{heading}:\n{row[key].strip()}"
        for key, heading in (("theorem", "Theorem"), ("sketch", "Proof sketch"))
        if isinstance(row.get(key), str) and row[key].strip()
    )
    task = f"## Question\n{question}\n\n## Choices\n" + "\n".join(
        f"{choice['label']}. {choice['text']}" for choice in choices
    )
    return Example(
        id=item_id, domain="livemath", task=task, category=category,
        grading_payload={"format": "choice", "answer_choice": answer_label,
                         "answer": correct_text, "choices": choices},
        private_metadata={"reference_solutions": (references,)} if training and references else {},
    )


def _parse_choice(prediction: str, choices: Sequence[Mapping[str, str]]) -> str:
    """SkillOpt's last answer-tag/last-line, text, then first-token parser."""
    matches = re.findall(r"<answer>(.*?)</answer>", prediction, re.DOTALL | re.IGNORECASE)
    lines = [line.strip() for line in prediction.strip().splitlines() if line.strip()]
    answer = matches[-1].strip() if matches else lines[-1] if lines else prediction.strip()
    label = _normalize_label(answer)
    valid = {choice["label"] for choice in choices}
    if label in valid:
        return label
    for choice in choices:
        if choice["text"].lower() == answer.lower():
            return choice["label"]
    first = _normalize_label(answer.split()[0]) if answer.split() else ""
    return first if first in valid else label


class LiveMathDataset:
    name = "livemath"
    instruction = INSTRUCTION

    def load(
        self, seed: int, *, rows_by_split: Mapping[str, Any] | None = None,
        source_url: str | None = None, sha256: str | None = None,
        split_seed: int = 42, **options: Any,
    ) -> DatasetBundle:
        manifest = json.loads(LIVEMATH_MANIFEST_PATH.read_text(encoding="utf-8"))
        if split_seed != manifest["split_seed"]:
            raise ValueError("LiveMath uses SkillOpt's fixed split_seed: 42")
        if (source_url is None) != (sha256 is None):
            raise ValueError("LiveMath needs both source_url and sha256, or neither")
        if rows_by_split is not None:
            if "raw" not in rows_by_split:
                raise ValueError("LiveMath fixture needs 'raw' rows matching the released manifest")
            rows = list(rows_by_split["raw"])
        elif source_url is not None:
            rows = json.loads(download_pinned(source_url, sha256).read_text(encoding="utf-8"))
        else:
            rows = []
            for source_file in manifest["source_files"]:
                url = f"{manifest['source_url']}/resolve/{manifest['source_revision']}/{source_file}"
                path = download_pinned(url, manifest["source_sha256"][source_file])
                rows.extend(json.loads(path.read_text(encoding="utf-8")))
        if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
            raise ValueError("LiveMath source must be a JSON array of objects")
        training_ids = set(manifest["split_ids"]["train"])
        examples = {}
        for row in rows:
            example = _example(row, choice_seed=split_seed,
                               training=f"{row.get('month')}:{row.get('no')}" in training_ids)
            if example.id in examples:
                raise ValueError(f"Duplicate LiveMath source ID: {example.id}")
            examples[example.id] = example
        expected = {item_id for ids in manifest["split_ids"].values() for item_id in ids}
        if set(examples) != expected:
            raise ValueError(f"LiveMath source IDs differ from SkillOpt manifest: "
                             f"missing={sorted(expected - examples.keys())}, "
                             f"extra={sorted(examples.keys() - expected)}")
        return DatasetBundle(
            name=self.name, seed=seed,
            **{split: tuple(examples[item_id] for item_id in ids)
               for split, ids in manifest["split_ids"].items()},
            revision="fixture" if rows_by_split is not None else sha256 or manifest["source_revision"],
            metadata={
                "source_url": source_url or manifest["source_url"],
                "source_revision": manifest["source_revision"],
                "source_sha256": sha256 or manifest["source_sha256"],
                "source_row_count": len(rows), "pool_size": len(examples),
                "skillopt_commit": manifest["skillopt_commit"],
                "skillopt_manifest_url": manifest["skillopt_manifest_url"],
                "skillopt_manifest_sha256": _stable_hash(manifest),
                "split": "skillopt_manifest", "split_ratio": manifest["split_ratio"],
                "split_seed": split_seed, "stratify_by": ["theorem_type"],
                "choice_shuffle_seed": split_seed, "choice_shuffle": "fixed_per_item",
                "format_counts": {"choice": len(examples)},
            },
        )

    def grade(self, examples: Sequence[Example], predictions: Sequence[str]) -> list[GradeResult]:
        results = []
        for example, prediction in zip(examples, predictions):
            label = _parse_choice(prediction, example.grading_payload["choices"])
            correct = example.grading_payload["answer_choice"]
            results.append(GradeResult(label == correct, {"predicted_label": label, "correct_label": correct}))
        return results
