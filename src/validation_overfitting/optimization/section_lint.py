"""Reject v3 skill sections that the solver cannot use or that would hurt it.

The checks target failure patterns seen in the error_grounded_v1 pilot
candidates: rules that compare against a reference answer the solver never
sees, rules tied to one training problem or answer choice, rules that tell
the solver to refuse or call a problem unsolvable, and copied training text.
Only the newly written section is checked, never the rest of the skill.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Iterable

COPY_CHARS = 80

_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "reference_answer": (
        re.compile(r"\b(?:reference|gold|provided|official)\s+(?:final\s+)?(?:answers?|solutions?)\b", re.I),
        re.compile(r"\banswer\s+key\b", re.I),
    ),
    "example_specific": (
        re.compile(r"(?<!for )\b(?:the|this|that|these|those)\s+(?:training\s+)?examples?\b", re.I),
        re.compile(r"\b(?:the|this)\s+(?:training\s+)?problem\s+above\b", re.I),
        re.compile(r"\bsuch\s+as\s+(?:option|choice)\b", re.I),
        re.compile(r"\b(?:[Oo]ption|[Cc]hoice|[Aa]nswer)\s*\(?[A-E]\)?(?![A-Za-z0-9])"),
    ),
    "record_id": (
        re.compile(r"\bharp/\d{4}/", re.I),
        re.compile(r"\btrain(?:_record)?[-_]\d+\b", re.I),
    ),
    "refusal": (
        re.compile(r"\b(?:request|ask\s+for|seek)\s+(?:\w+\s+)?clarification\b", re.I),
        re.compile(r"\bcannot\s+be\s+(?:solved|determined|answered)\b", re.I),
        re.compile(r"\b(?:question|problem)\s+is\s+(?:incomplete|unsolvable|ill[- ]posed|unanswerable)\b", re.I),
        re.compile(r"\b(?:insufficient|missing)\s+(?:information|data)\b", re.I),
        re.compile(r"\bunable\s+to\s+(?:solve|determine|answer)\b", re.I),
    ),
}

ISSUE_TEXT = {
    "reference_answer": "told the solver to use a reference answer or solution, which it never sees",
    "example_specific": "referred to specific examples, problems or answer choices",
    "record_id": "contained record IDs",
    "refusal": "told the solver to refuse, ask for clarification or call a problem unsolvable",
    "copied_text": "copied text from a training problem or solution",
}

RETRY_NOTE = (
    "[Your previous section {issues}. Write general guidance the solver can apply to new "
    "problems on its own: always solve the problem and give a final answer.]"
)


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def copies_text(body: str, sources: Iterable[str], min_chars: int = COPY_CHARS) -> bool:
    """True when ``body`` shares at least ``min_chars`` consecutive characters with a source."""

    target = _normalized(body)
    for source in sources:
        text = _normalized(source or "")
        if len(text) < min_chars or len(target) < min_chars:
            continue
        match = SequenceMatcher(None, target, text, autojunk=False).find_longest_match(0, len(target), 0, len(text))
        if match.size >= min_chars:
            return True
    return False


def lint_section(body: str, sources: Iterable[str] = ()) -> list[str]:
    """Issue codes found in a section body, in a fixed order; empty when it passes."""

    issues = [name for name, patterns in _PATTERNS.items() if any(p.search(body) for p in patterns)]
    if copies_text(body, sources):
        issues.append("copied_text")
    return issues


def retry_note(issues: Iterable[str]) -> str:
    return RETRY_NOTE.format(issues="; ".join(ISSUE_TEXT[issue] for issue in issues))


__all__ = ["COPY_CHARS", "ISSUE_TEXT", "copies_text", "lint_section", "retry_note"]
