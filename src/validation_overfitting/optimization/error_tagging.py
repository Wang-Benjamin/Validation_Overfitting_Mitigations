"""Proposer protocol v3, stage 1: tag every wrong training answer, then count in code.

One proposer call per wrong answer returns ``{error_type, cause}``, with the
type taken from a fixed list (``configs/error_types.yaml``). Counts, the
level x subject breakdown, example causes, training accuracy and the unboxed
and truncation rates are computed by code, so no number in the error table
comes from the model. Every tag is appended to a checkpoint file as soon as
it is known, so a restarted epoch tags only the remaining answers.

Inputs are training records only: ``training_feedback_records`` joins graded
records to the epoch's training examples and refuses any other record.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from ..datasets.base import Example, reference_solution
from ..llm.plain_chat import plain_chat_predictor
from ..utils.parallel import parallel_map
from ..utils.progress import progress

PROBLEM_CHARS = 3000
ANSWER_TAIL_CHARS = 1500
SOLUTION_HEAD_CHARS = 1500
# An answer with no \boxed{} at least this long most likely hit the solver's
# output-token limit (4,096 tokens). Saved answers carry no finish reason, so
# the error table reports this as an estimate.
TRUNCATION_CHARS = 10_000

TAG_SIGNATURE = (
    "error_types, problem, model_answer_end, correct_final_answer, reference_solution_start, "
    "retry_note -> error_type, cause"
)
TAG_INSTRUCTIONS = (
    "You analyse one WRONG answer to a TRAINING math problem. Compare the model's answer "
    "with the reference solution and the correct final answer, and find the main reason "
    "the answer is wrong. Choose exactly one error_type from error_types, using its "
    "description. Write cause as one sentence that names the specific step or idea that "
    "went wrong in this answer, not general advice. Use problem_defect only when the "
    "problem text itself lacks information the solution needs. Use truncated when the "
    "answer stops before reaching a final answer."
)
TAG_PREAMBLE = "Classify the error in this TRAINING answer:"
TAG_REQUEST = (
    'Return only a JSON object: {"error_type": "<one name from error_types>", '
    '"cause": "<one sentence>"}.'
)
TAG_RETRY_NOTE = (
    "Your previous reply was not a JSON object with an error_type from error_types "
    "and a nonempty one-sentence cause. Reply with that JSON object only."
)
UNTAGGED_CAUSE = "untagged: no valid tag after all attempts"


@dataclass(frozen=True)
class ErrorType:
    name: str
    description: str
    title: str | None = None
    targetable: bool = True


@dataclass(frozen=True)
class ErrorTypes:
    types: tuple[ErrorType, ...]

    def __post_init__(self) -> None:
        names = [error_type.name for error_type in self.types]
        if len(set(names)) != len(names):
            raise ValueError("error type names must be unique")
        if "other" not in names:
            raise ValueError("the error types must include 'other'")
        for error_type in self.types:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", error_type.name):
                raise ValueError(f"invalid error type name {error_type.name!r}")
            if error_type.targetable and not (error_type.title or "").strip():
                raise ValueError(f"targetable error type {error_type.name!r} needs a title")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(error_type.name for error_type in self.types)

    def get(self, name: str) -> ErrorType:
        for error_type in self.types:
            if error_type.name == name:
                return error_type
        raise KeyError(name)

    def normalize(self, value: Any) -> str | None:
        """Map a model's type string to a known name, or None."""

        if not isinstance(value, str):
            return None
        name = re.sub(r"[\s\-]+", "_", value.strip().strip("`'\"").casefold())
        return name if name in self.names else None

    def prompt_list(self) -> list[dict[str, str]]:
        return [{"name": error_type.name, "description": error_type.description} for error_type in self.types]

    def public_list(self) -> list[dict[str, Any]]:
        return [dict(error_type.__dict__) for error_type in self.types]


def load_error_types(path: str | Path) -> ErrorTypes:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("error_types"), list):
        raise ValueError(f"{path} must contain an error_types list")
    return ErrorTypes(tuple(ErrorType(**dict(item)) for item in raw["error_types"]))


def training_feedback_records(
    examples: Sequence[Example], records: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Join graded records with their training examples (category, reference solution).

    ``examples`` must be the epoch's training examples; a record of any other
    example is refused, so validation or test records cannot reach the proposer.
    """

    by_id = {example.id: example for example in examples}
    joined: list[dict[str, Any]] = []
    for record in records:
        example = by_id.get(str(record.get("id")))
        if example is None:
            raise ValueError(f"record {record.get('id')!r} is not one of this epoch's training examples")
        joined.append({
            "id": example.id,
            "task": record["task"],
            "answer": record["answer"],
            "correct": bool(record["correct"]),
            "details": dict(record.get("details") or {}),
            "category": example.category or "",
            "reference_solution": reference_solution(example),
        })
    return joined


def _head(text: Any, limit: int) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[:limit] + " [...]"


def _tail(text: Any, limit: int) -> str:
    text = str(text or "")
    return text if len(text) <= limit else "[...] " + text[-limit:]


def tag_inputs(record: Mapping[str, Any], error_types: ErrorTypes, retry_note: str = "") -> dict[str, Any]:
    details = record.get("details") or {}
    return {
        "error_types": error_types.prompt_list(),
        "problem": _head(record["task"], PROBLEM_CHARS),
        "model_answer_end": _tail(record["answer"], ANSWER_TAIL_CHARS),
        "correct_final_answer": str(details.get("gold_answer") or ""),
        "reference_solution_start": _head(record.get("reference_solution"), SOLUTION_HEAD_CHARS)
        or "(no reference solution available)",
        "retry_note": retry_note,
    }


def parse_tag_reply(completion: str) -> dict[str, str]:
    """Read ``{"error_type", "cause"}`` from a reply; return empty fields when it has none."""

    text = re.sub(r"<think>.*?</think>", "", completion or "", flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping):
            return {"error_type": str(value.get("error_type", "")), "cause": str(value.get("cause", ""))}
    return {"error_type": "", "cause": ""}


def tagging_predictor() -> Any:
    """The live DSPy tagger: JSON context in, ``{error_type, cause}`` out."""

    return plain_chat_predictor(
        TAG_SIGNATURE, TAG_INSTRUCTIONS, preamble=TAG_PREAMBLE, request=TAG_REQUEST, parse=parse_tag_reply
    )


def _read_field(result: Any, name: str) -> str:
    value = result.get(name) if isinstance(result, Mapping) else getattr(result, name, None)
    return value.strip() if isinstance(value, str) else ""


class _TagLog:
    """Append-only JSONL of finished tags, shared by worker threads."""

    def __init__(self, path: Path | None):
        self.path = path
        self.lock = threading.Lock()

    def load(self) -> dict[str, dict[str, Any]]:
        if self.path is None or not self.path.exists():
            return {}
        tags: dict[str, dict[str, Any]] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                tag = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by a crash; that answer is tagged again
            tags[str(tag["id"])] = tag
        return tags

    def append(self, tag: Mapping[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(dict(tag), ensure_ascii=False, sort_keys=True) + "\n"
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()


def tag_errors(
    records: Sequence[Mapping[str, Any]],
    error_types: ErrorTypes,
    *,
    tagger: Callable[..., Any],
    call: Callable[..., Any],
    threads: int = 1,
    max_retries: int = 2,
    state_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Tag every wrong record once; return ``{id: tag}`` in record order.

    A reply without a valid type or cause is retried up to ``max_retries``
    times, then recorded as ``other`` with ``valid: false``.
    """

    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")
    started = time.monotonic()
    wrong = [record for record in records if not record["correct"]]
    wrong_ids = [str(record["id"]) for record in wrong]
    if len(set(wrong_ids)) != len(wrong_ids):
        raise ValueError("training records have duplicate IDs")
    log = _TagLog(state_path)
    tags = log.load()
    unknown = set(tags) - set(wrong_ids)
    if unknown:
        raise ValueError(f"{state_path} has tags for answers outside this epoch: {sorted(unknown)[:3]}")
    pending = [record for record in wrong if str(record["id"]) not in tags]
    if tags:
        progress(f"error tagging: reusing {len(tags)} saved tags, {len(pending)} left")
    done = [len(tags)]
    done_lock = threading.Lock()

    def tag_one(record: Mapping[str, Any]) -> None:
        note = ""
        tag: dict[str, Any] | None = None
        for attempt in range(1, max_retries + 2):
            result = call(tagger, **tag_inputs(record, error_types, note))
            name = error_types.normalize(_read_field(result, "error_type"))
            cause = " ".join(_read_field(result, "cause").split())
            if name is not None and cause:
                tag = {"id": str(record["id"]), "error_type": name, "cause": cause, "attempts": attempt, "valid": True}
                break
            note = TAG_RETRY_NOTE
        if tag is None:
            tag = {
                "id": str(record["id"]), "error_type": "other", "cause": UNTAGGED_CAUSE,
                "attempts": max_retries + 1, "valid": False,
            }
        log.append(tag)
        with done_lock:
            tags[tag["id"]] = tag
            done[0] += 1
            if done[0] % 50 == 0 or done[0] == len(wrong):
                progress(f"error tagging: {done[0]}/{len(wrong)} wrong answers tagged")

    parallel_map(tag_one, pending, threads)
    progress(f"error tagging: {len(wrong)} wrong answers in {time.monotonic() - started:.1f} s")
    return {record_id: tags[record_id] for record_id in wrong_ids}


def _boxed(answer: str) -> bool:
    return bool(re.search(r"\\(?:boxed|fbox)(?![A-Za-z])", answer or ""))


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def build_error_table(
    records: Sequence[Mapping[str, Any]],
    tags: Mapping[str, Mapping[str, Any]],
    error_types: ErrorTypes,
    *,
    examples_per_type: int = 3,
) -> dict[str, Any]:
    """Counts and rates computed from training records and tags; nothing comes from the model."""

    total = len(records)
    correct = sum(1 for record in records if record["correct"])
    unboxed = [record for record in records if not _boxed(str(record["answer"]))]
    long_unboxed = [record for record in unboxed if len(str(record["answer"])) >= TRUNCATION_CHARS]
    by_category: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        by_category[record.get("category") or ""][0] += 1
        by_category[record.get("category") or ""][1] += int(record["correct"])
    counts: Counter[str] = Counter()
    type_categories: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        if record["correct"]:
            continue
        tag = tags[str(record["id"])]
        name = tag["error_type"]
        counts[name] += 1
        type_categories[name][record.get("category") or ""] += 1
        if tag.get("valid", True) and len(examples[name]) < examples_per_type:
            examples[name].append({"id": str(record["id"]), "cause": tag["cause"]})
    wrong = total - correct
    ranked = sorted(counts, key=lambda name: (-counts[name], name))
    return {
        "training_examples": total,
        "correct": correct,
        "incorrect": wrong,
        "training_accuracy": _rate(correct, total),
        "unboxed_rate": _rate(len(unboxed), total),
        "truncation_rate_estimate": _rate(len(long_unboxed), total),
        "truncation_rule": f"no \\boxed{{}} and at least {TRUNCATION_CHARS} characters",
        "untagged": sum(1 for tag in tags.values() if not tag.get("valid", True)),
        "accuracy_by_category": {
            category: {"examples": n, "correct": c, "accuracy": c / n}
            for category, (n, c) in sorted(by_category.items())
        },
        "error_counts": {name: counts.get(name, 0) for name in error_types.names},
        "error_types": [
            {
                "error_type": name,
                "count": counts[name],
                "share_of_errors": counts[name] / wrong,
                "targetable": error_types.get(name).targetable,
                "by_category": dict(sorted(type_categories[name].items())),
                "examples": examples[name],
            }
            for name in ranked
        ],
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_error_table(table: Mapping[str, Any]) -> str:
    """Markdown view of the error table; saved as the epoch's training summary."""

    lines = [
        "# Training error table",
        "",
        f"- Training answers: {table['training_examples']} ({table['correct']} correct, "
        f"{table['incorrect']} wrong; accuracy {_percent(table['training_accuracy'])})",
        f"- Answers without \\boxed{{}}: {_percent(table['unboxed_rate'])}",
        f"- Probably truncated ({table['truncation_rule']}): {_percent(table['truncation_rate_estimate'])}",
        f"- Wrong answers without a valid tag: {table['untagged']}",
        "",
        "## Errors by type",
        "",
        "| error type | count | share of errors | targeted |",
        "|---|---|---|---|",
    ]
    for row in table["error_types"]:
        lines.append(
            f"| {row['error_type']} | {row['count']} | {_percent(row['share_of_errors'])} | "
            f"{'yes' if row['targetable'] else 'no'} |"
        )
    lines += ["", "## Example causes", ""]
    for row in table["error_types"]:
        for example in row["examples"]:
            lines.append(f"- {row['error_type']} ({example['id']}): {example['cause']}")
    lines += ["", "## Accuracy and errors by level and subject", "", "| category | answers | accuracy | errors by type |", "|---|---|---|---|"]
    for category, row in table["accuracy_by_category"].items():
        errors = ", ".join(
            f"{entry['error_type']} {entry['by_category'][category]}"
            for entry in table["error_types"] if category in entry["by_category"]
        )
        lines.append(f"| {category or '(none)'} | {row['examples']} | {_percent(row['accuracy'])} | {errors} |")
    return "\n".join(lines) + "\n"


__all__ = [
    "ErrorType", "ErrorTypes", "build_error_table", "load_error_types", "parse_tag_reply",
    "render_error_table", "tag_errors", "tag_inputs", "tagging_predictor", "training_feedback_records",
]
