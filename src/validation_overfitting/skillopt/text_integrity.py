"""Shared, non-repairing checks for decoded optimizer and skill text."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Iterator

from .context import OptimizerResponseError

TEXT_VALIDATION_VERSION = "strict_json_text_v1"
PROPOSAL_GUIDANCE_VERSION = "harp_evidence_v2"
_MARKER = f"[SkillOpt {TEXT_VALIDATION_VERSION}; {PROPOSAL_GUIDANCE_VERSION}]"
_EXAMPLE = json.dumps({"content": r"End with \boxed{A}."}, ensure_ascii=False)

PROPOSAL_GUIDANCE = (
    "For HARP proposals, identify the observed training mistake or successful reasoning pattern, "
    "state when the rule applies, give a reusable mathematical procedure and checks, and explain "
    "what the existing skill lacks. Prefer concrete mathematics to generic solving checklists. "
    "State prerequisites for theorems and symmetry. Never copy problem-specific answers, numbers, "
    "or reference solutions. Consolidate existing guidance instead of appending equivalent rules. "
    "Boxed-answer formatting is already required: propose a formatting change only for a demonstrated "
    "training formatting failure. Return a valid empty edit list if no supported improvement exists. "
    "During merging and ranking, preserve these priorities. Slow guidance remains target-facing; "
    "meta memory describes optimizer editing decisions, not instructions for the solver."
)
OPTIMIZER_INSTRUCTIONS = (
    f"{_MARKER}\nReturn valid JSON. Escape every LaTeX backslash inside JSON strings. "
    f"Example JSON: {_EXAMPLE} decodes to the intended literal LaTeX command. "
    "Use spaces and LF or CRLF line breaks, never tabs or other control characters.\n"
    + PROPOSAL_GUIDANCE
)


def prepare_optimizer_messages(messages: list[dict], *, role: str = "optimizer") -> list[dict]:
    """Prepare exactly the same messages for budgeting, cache keys, and requests."""
    if role != "optimizer":
        return messages
    if any(message.get("role") == "system" and _MARKER in str(message.get("content", ""))
           for message in messages):
        return messages
    prepared = [dict(message) for message in messages]
    for message in prepared:
        if message.get("role") == "system" and isinstance(message.get("content"), str):
            message["content"] += "\n\n" + OPTIMIZER_INSTRUCTIONS
            break
    else:
        prepared.insert(0, {"role": "system", "content": OPTIMIZER_INSTRUCTIONS})
    return prepared


def text_issues(value: Any, *, field: str = "$") -> Iterator[dict]:
    """Locate controls in decoded strings, with safe excerpts and JSON paths.

    LF and paired CRLF are layout. We cannot infer whether an otherwise valid
    newline was intended as a LaTeX command such as an underescaped nabla.
    """
    if isinstance(value, str):
        for offset, char in enumerate(value):
            if unicodedata.category(char) != "Cc" or char == "\n":
                continue
            if char == "\r" and value[offset:offset + 2] == "\r\n":
                continue
            yield {
                "field": field, "offset": offset,
                "line": value.count("\n", 0, offset) + 1,
                "column": offset - value.rfind("\n", 0, offset),
                "code_point": f"U+{ord(char):04X}",
                "excerpt": json.dumps(value[max(0, offset - 24):offset + 25], ensure_ascii=True),
            }
    elif isinstance(value, dict):
        for key, item in value.items():
            token = json.dumps(str(key), ensure_ascii=True)
            yield from text_issues(str(key), field=f"{field}[{token}]<key>")
            yield from text_issues(item, field=f"{field}[{token}]")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from text_issues(item, field=f"{field}[{index}]")


def validate_generated_text(value: Any, *, field: str = "$") -> None:
    issue = next(text_issues(value, field=field), None)
    if issue:
        raise OptimizerResponseError("Corrupted generated text: " + json.dumps(issue, ensure_ascii=True))


def extract_optimizer_json(content: str) -> dict | None:
    """Extract strict JSON, including fences, without heuristic JSON repairs.

    The upstream tolerant fallback can discard an invalid LaTeX backslash.
    Only return text that upstream's ordinary json.loads path also preserves.
    """
    fences = re.findall(r"```json\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    if len(fences) > 1:
        return None
    if fences:
        candidate = fences[0]
    else:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        candidate = match.group(0) if match else content
    try:
        parsed = json.loads(candidate)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None
