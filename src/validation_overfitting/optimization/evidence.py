"""Small, deterministic dossier of errors from the current training pass only.

The summaries are useful for frequency, while these examples let the candidate
writer inspect an actual task, response, and reference answer. Grader symptoms
are labelled as symptoms; they do not establish the mathematical root cause.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence

from .feedback import _training_record_json


@dataclass(frozen=True)
class TrainingErrorDossier:
    text: str
    focus_ids: tuple[str, ...]


def _excerpt(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    marker = " [...] "
    head = (limit - len(marker)) // 2
    tail = limit - len(marker) - head
    return text[:head] + marker + text[-tail:]


def _symptom(details: Mapping[str, Any]) -> str:
    if details.get("grader") == "boxed-choice" and not details.get("selected_answer"):
        return "missing or invalid final choice"
    if details.get("grader") == "math-verify" and not details.get("parsed_prediction"):
        return "unparseable final answer"
    if details.get("grader") == "math-verify":
        return "incorrect verified result"
    return "incorrect answer"


def training_error_dossier(
    records: Sequence[Mapping[str, Any]], *, max_examples: int = 8
) -> TrainingErrorDossier:
    """Select failures evenly across the training pass and report exact counts.

    The records are validated before selection, including their optional split
    marker. Only whitelisted training fields reach the dossier.
    """

    if max_examples < 1:
        raise ValueError("max_examples must be positive")
    failures: list[tuple[int, Mapping[str, Any]]] = []
    symptoms: Counter[str] = Counter()
    for index, record in enumerate(records):
        _training_record_json(index, record)
        if not record["correct"]:
            failures.append((index, record))
            symptoms[_symptom(record["details"] or {})] += 1

    header = {
        "training_examples": len(records),
        "incorrect": len(failures),
        "correct": len(records) - len(failures),
        "grader_symptoms": dict(sorted(symptoms.items())),
    }
    if not failures:
        return TrainingErrorDossier(json.dumps(header, ensure_ascii=False), ())

    sample_size = min(max_examples, len(failures))
    # Show at least one example of each grader symptom when possible, then
    # distribute the remaining examples across the training pass.
    positions: set[int] = set()
    priority_positions: list[int] = []
    for symptom, _ in symptoms.most_common(max_examples):
        position = next(
            position for position, (_, record) in enumerate(failures)
            if _symptom(record["details"] or {}) == symptom
        )
        positions.add(position)
        priority_positions.append(position)
    for slot in range(sample_size):
        if len(positions) >= sample_size:
            break
        positions.add((2 * slot + 1) * len(failures) // (2 * sample_size))
    if len(positions) < sample_size:
        for position in range(len(failures)):
            if len(positions) >= sample_size:
                break
            positions.add(position)
    lines = [json.dumps(header, ensure_ascii=False, sort_keys=True)]
    focus_ids: list[str] = []
    ordered_positions = priority_positions + sorted(positions.difference(priority_positions))
    for position in ordered_positions:
        index, record = failures[position]
        evidence_id = f"train_record_{index}"
        details = record["details"] or {}
        focus_ids.append(evidence_id)
        lines.append(json.dumps({
            "evidence_id": evidence_id,
            "example_id": str(record.get("example_id", record.get("id", index))),
            "grader_symptom": _symptom(details),
            "task": _excerpt(record["task"], 600),
            "agent_response": _excerpt(record["answer"], 800),
            "reference_answer": _excerpt(details.get("gold_answer"), 120),
            "parsed_prediction": _excerpt(details.get("parsed_prediction", details.get("selected_answer")), 120),
        }, ensure_ascii=False, sort_keys=True, default=str))
    return TrainingErrorDossier("\n".join(lines), tuple(focus_ids))


__all__ = ["TrainingErrorDossier", "training_error_dossier"]
