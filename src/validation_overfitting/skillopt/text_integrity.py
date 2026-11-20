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


def prepare_optimizer_messages(messages: list[dict], *, role: str = "optimizer", dataset: str = "harp") -> list[dict]:
    """Prepare exactly the same messages for budgeting, cache keys, and requests."""
    if role != "optimizer":
        return messages
    if any(message.get("role") == "system" and _MARKER in str(message.get("content", ""))
           for message in messages):
        return messages
    prepared = [dict(message) for message in messages]
    instructions = OPTIMIZER_INSTRUCTIONS.replace("For HARP proposals,", f"For {dataset.upper()} proposals,")
    if dataset == "livemath":
        instructions = instructions.replace(_EXAMPLE, json.dumps({"content": "End with <answer>A</answer>."}))
        instructions = instructions.replace("Boxed-answer formatting is already required:",
                                            "Answer-tag formatting is already required:")
    for message in prepared:
        if message.get("role") == "system" and isinstance(message.get("content"), str):
            message["content"] += "\n\n" + instructions
            break
    else:
        prepared.insert(0, {"role": "system", "content": instructions})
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


class OptimizerJSONError(ValueError):
    """A strict extraction/parse failure with safely serializable diagnostics."""

    def __init__(self, issue: dict) -> None:
        self.issue = issue
        super().__init__(json.dumps(issue, ensure_ascii=True))


def parse_optimizer_json(content: str) -> dict:
    """Extract strict JSON and retain exact failure locations, without repairs.

    The upstream tolerant fallback can discard an invalid LaTeX backslash.
    Only return text that upstream's ordinary json.loads path also preserves.
    """
    fences = list(re.finditer(r"```json\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE))
    if len(fences) > 1:
        raise OptimizerJSONError({"kind": "ambiguous", "message": "Multiple JSON fences; return one complete object"})
    if fences:
        candidate, start = fences[0].group(1), fences[0].start(1)
    else:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        candidate, start = (match.group(0), match.start()) if match else (content, 0)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as error:
        position = start + error.pos
        issue = {"kind": "syntax", "message": error.msg,
                 "offset": error.pos, "line": error.lineno, "column": error.colno,
                 "response_offset": position, "response_line": content.count("\n", 0, position) + 1,
                 "response_column": position - content.rfind("\n", 0, position),
                 "excerpt": content[max(0, position - 96):position + 96]}
        if error.pos < len(candidate):
            issue["code_point"] = f"U+{ord(candidate[error.pos]):04X}"
        if error.msg.startswith("Invalid control character"):
            issue["hint"] = (
                "Check for a missing closing double quote before this position. "
                r"A line break INSIDE a JSON string must be escaped as \n; "
                "ordinary line breaks are allowed between JSON fields."
            )
        elif error.msg.startswith("Unterminated string"):
            issue["hint"] = "Close the JSON string and escape any embedded double quotes or LaTeX backslashes."
        elif error.msg.startswith("Invalid \\escape"):
            issue["hint"] = "Escape LaTeX backslashes inside JSON strings; do not remove the mathematical commands."
        raise OptimizerJSONError(issue) from error
    except ValueError as error:
        # Preserve the old extractor's handling of other decoder failures,
        # such as Python's excessive-integer-digit limit: retry the response.
        raise OptimizerJSONError({"kind": "syntax", "message": str(error)}) from error
    if not isinstance(parsed, dict):
        raise OptimizerJSONError({"kind": "schema", "message": "Expected a JSON object", "actual_type": type(parsed).__name__})
    return parsed


def extract_optimizer_json(content: str) -> dict | None:
    """Compatibility wrapper for callers that only need a valid object or None."""
    try:
        return parse_optimizer_json(content)
    except OptimizerJSONError:
        return None
