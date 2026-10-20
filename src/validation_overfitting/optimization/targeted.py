"""Proposer protocol v3: tag training errors, then edit one skill section per candidate.

Candidate k targets the k-th most frequent targetable error type in the
epoch's error table; when there are fewer types than candidates, the extra
candidates target the largest types again with a different approach. The
model writes only the body of that type's section. Code inserts it into the
current skill, or replaces the section with the same heading, so everything
else in the current skill is kept verbatim.

The proposer sees training data only: the current skill, the error table and
tagged training examples with their reference solutions. It never sees
validation or test problems, scores, or acceptance outcomes.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

from ..evaluation.evaluate import _num_threads
from ..llm.client import _require_dspy, clear_lm_response_diagnostic, lm_response_diagnostic
from ..llm.plain_chat import plain_chat_predictor
from ..utils.parallel import parallel_map
from ..utils.progress import progress
from .error_tagging import (
    ErrorTypes, _head, _tail, render_error_table, tag_errors, tagging_predictor,
)
from .proposal_state import ProposalState
from .section_lint import lint_section, retry_note as lint_retry_note

PROTOCOL = "v3"
SKILL_TITLE = "# Problem-solving skill"
EXAMPLE_PROBLEM_CHARS = 1200
EXAMPLE_ANSWER_CHARS = 800
EXAMPLE_SOLUTION_CHARS = 1200
TARGET_EXAMPLES = 3
MIN_LENGTH_LIMIT = 3000
LENGTH_GROWTH = 1.3
# Used when several candidates target the same error type.
APPROACHES = (
    "a step-by-step procedure the solver follows while solving",
    "a check the solver runs on a finished solution before writing the final answer",
    "warning signs that show this error is likely, each paired with what to do instead",
)

SECTION_SIGNATURE = (
    "domain, current_skill, error_table, target_error_type, target_description, section_heading, "
    "approach, target_examples, max_section_chars, retry_note -> section"
)
SECTION_INSTRUCTIONS = (
    "You improve a skill document that a math solver reads before every problem. Write ONE "
    "section of it: the section titled section_heading, which helps the solver avoid errors "
    "of type target_error_type. The rest of current_skill stays exactly as it is; your section "
    "is inserted into it, replacing any existing section with the same heading, so keep what "
    "is useful in that existing section. Base the section on the training error table and the "
    "target examples: understand what went wrong and how the reference solution avoids it. "
    "Then write general guidance for NEW problems, organised as the requested approach: "
    "recognisable triggers, concrete actions, and a check the solver can carry out by itself. "
    "Do not mention the examples, specific problems, answer choices or record IDs. The solver "
    "never sees a reference answer, so never tell it to compare with one. Never tell the "
    "solver to refuse, ask for clarification, or declare a problem unsolvable. Stay under "
    "max_section_chars characters."
)
SECTION_PREAMBLE = "Write the section from this TRAINING context:"
SECTION_REQUEST = (
    "Write only the body of the section in Markdown (bullets or short paragraphs). Do not "
    "repeat the heading, the context or the examples, and do not use # or ## headings."
)

EMPTY_NOTE = "[Your previous reply contained no section text. Write the section body directly.]"
TRUNCATED_NOTE = "[Your previous reply reached the output token limit. Write a shorter section.]"
STRUCTURE_NOTE = (
    "[Your previous reply contained # or ## headings. Write only the body of one section; "
    "use ### or bullets for structure.]"
)
TOO_LONG_NOTE = (
    "[Your previous section was {length} characters; the limit is {limit}. Write a shorter "
    "section with only the most useful guidance.]"
)
TOO_SHORT_NOTE = "[The resulting skill was {length} characters; it must be at least {minimum}. Write a fuller section.]"
DUPLICATE_NOTE = (
    "[Your previous section left the skill identical to the current skill or to a skill "
    "proposed earlier. Write new guidance for this error type.]"
)


def rank_targets(table: Mapping[str, Any], error_types: ErrorTypes, count: int) -> list[tuple[str, int]]:
    """``(error_type, approach_index)`` for each candidate slot, most frequent type first."""

    ranked = [
        row["error_type"] for row in table["error_types"]
        if row["count"] > 0 and error_types.get(row["error_type"]).targetable
    ]
    if not ranked:
        return []
    return [(ranked[slot % len(ranked)], (slot // len(ranked)) % len(APPROACHES)) for slot in range(count)]


def length_limit(skill: str) -> int:
    return max(int(LENGTH_GROWTH * len(skill)), MIN_LENGTH_LIMIT)


def _is_heading(line: str, max_level: int) -> bool:
    match = re.match(r"^(#{1,6})\s", line)
    return bool(match) and len(match.group(1)) <= max_level


def splice_section(skill: str, heading: str, body: str) -> str:
    """Insert ``heading`` + ``body`` into ``skill``, replacing a section with the same heading."""

    section = [heading, "", *body.strip().splitlines()]
    lines = skill.strip().splitlines()
    if not lines:
        return "\n".join([SKILL_TITLE, "", *section]) + "\n"
    for start, line in enumerate(lines):
        if line.strip() == heading:
            end = next((i for i in range(start + 1, len(lines)) if _is_heading(lines[i], 2)), len(lines))
            tail = ["", *lines[end:]] if end < len(lines) else []
            return "\n".join(lines[:start] + section + tail).rstrip() + "\n"
    return "\n".join([*lines, "", *section]) + "\n"


def clean_section_body(completion: str, heading: str) -> tuple[str, str]:
    """Return ``(body, problem)``; ``problem`` is '' when the body is usable."""

    text = re.sub(r"<think>.*?</think>", "", completion or "", flags=re.DOTALL).strip()
    fence = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*?)\n```", text, flags=re.DOTALL)
    if fence is not None:
        text = fence.group(1).strip()
    lines = text.splitlines()
    # A repeated heading on the first line is dropped rather than rejected.
    if lines and _is_heading(lines[0], 2):
        lines = lines[1:]
    body = "\n".join(lines).strip()
    if not body:
        return "", "empty"
    if any(_is_heading(line, 2) for line in body.splitlines()):
        return body, "structure"
    return body, ""


def section_predictor() -> Any:
    return plain_chat_predictor(
        SECTION_SIGNATURE, SECTION_INSTRUCTIONS, preamble=SECTION_PREAMBLE, request=SECTION_REQUEST,
        parse=lambda completion: {"section": completion},
    )


def target_examples(
    records: Sequence[Mapping[str, Any]], tags: Mapping[str, Mapping[str, Any]], error_type: str,
    limit: int = TARGET_EXAMPLES,
) -> list[dict[str, str]]:
    """Up to ``limit`` validly tagged training answers of one type, in record order."""

    examples: list[dict[str, str]] = []
    for record in records:
        tag = tags.get(str(record["id"]))
        if record["correct"] or tag is None or tag["error_type"] != error_type or not tag.get("valid", True):
            continue
        examples.append({
            "problem": _head(record["task"], EXAMPLE_PROBLEM_CHARS),
            "model_answer_end": _tail(record["answer"], EXAMPLE_ANSWER_CHARS),
            "correct_final_answer": str((record.get("details") or {}).get("gold_answer") or ""),
            "reference_solution_start": _head(record.get("reference_solution"), EXAMPLE_SOLUTION_CHARS),
            "cause": tag["cause"],
        })
        if len(examples) >= limit:
            break
    return examples


def _canonical(text: str) -> str:
    return " ".join(text.casefold().split())


def write_sections(
    skill: str,
    table: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    tags: Mapping[str, Mapping[str, Any]],
    count: int,
    domain: str,
    error_types: ErrorTypes,
    *,
    writer: Callable[..., Any],
    call: Callable[..., Any],
    threads: int = 1,
    max_retries: int = 2,
    min_candidate_chars: int = 0,
    avoid_skills: Sequence[str] = (),
    response_diagnostic: Callable[[], dict[str, Any] | None] | None = None,
    state_path: Path | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Write one targeted candidate per slot; return the valid ones and their metadata.

    A slot whose attempts all fail is skipped. Slots are checkpointed in
    ``state_path`` after every generated reply.
    """

    started = time.monotonic()
    targets = rank_targets(table, error_types, count)
    if not targets:
        progress("candidate writing: no targetable training errors; no candidates this epoch")
        return [], []
    limit = length_limit(skill)
    table_text = render_error_table(table)
    state = ProposalState(state_path, {
        "protocol": PROTOCOL, "skill": skill, "table": dict(table), "count": count, "domain": domain,
        "targets": targets, "avoid_skills": list(avoid_skills), "max_retries": max_retries,
        "min_candidate_chars": min_candidate_chars,
    }, len(targets))
    for slot, (error_type, approach) in zip(state.slots, targets):
        slot.setdefault("target_error_type", error_type)
        slot.setdefault("target_approach", APPROACHES[approach])
    headings = {name: f"## {error_types.get(name).title}" for name, _ in targets}
    examples = {name: target_examples(records, tags, name) for name, _ in targets}
    # Training text the writer saw; a section must not copy it.
    shown_text = {
        name: [text for example in rows for text in (example["problem"], example["reference_solution_start"])]
        for name, rows in examples.items()
    }

    def section_budget(heading: str) -> int:
        rest = splice_section(skill, heading, "")
        return max(limit - len(rest), 0)

    def write(index: int) -> None:
        slot = state.slots[index]
        name = slot["target_error_type"]
        progress(f"writing candidate {index + 1}/{len(targets)} for {name} (attempt {slot['attempt']})")
        result = call(
            writer,
            domain=domain,
            current_skill=skill,
            error_table=table_text,
            target_error_type=name,
            target_description=error_types.get(name).description,
            section_heading=headings[name],
            approach=slot["target_approach"],
            target_examples=json.dumps(examples[name], ensure_ascii=False, indent=2),
            max_section_chars=section_budget(headings[name]),
            retry_note=slot["retry_note"],
        )
        diagnostic = response_diagnostic() if response_diagnostic is not None else None
        value = result.get("section") if isinstance(result, Mapping) else getattr(result, "section", None)
        state.generated(index, value if isinstance(value, str) else "", diagnostic)

    while any(slot["status"] in {"pending", "generated"} for slot in state.slots):
        pending = [index for index, slot in enumerate(state.slots) if slot["status"] == "pending"]
        parallel_map(write, pending, threads)
        seen = {_canonical(text) for text in (skill, *avoid_skills) if text.strip()}
        seen.update(_canonical(slot["candidate"]) for slot in state.slots if slot["status"] == "ready")
        for index, slot in enumerate(state.slots):
            if slot["status"] != "generated":
                continue
            name, diagnostic = slot["target_error_type"], slot.get("diagnostic")
            body, problem = clean_section_body(slot["candidate"], headings[name])
            document = splice_section(skill, headings[name], body) if body else ""
            reason, note, issues = "", "", []
            if diagnostic is not None and diagnostic.get("finish_reason") == "length":
                reason, note = "truncated", TRUNCATED_NOTE
            elif problem == "empty":
                reason, note = "empty", EMPTY_NOTE
            elif problem == "structure":
                reason, note = "structure", STRUCTURE_NOTE
            elif issues := lint_section(body, shown_text[name]):
                reason, note = "lint", lint_retry_note(issues)
            elif len(document) > limit:
                reason = "too_long"
                note = TOO_LONG_NOTE.format(length=len(body), limit=section_budget(headings[name]))
            elif len(document) < min_candidate_chars:
                reason = "too_short"
                note = TOO_SHORT_NOTE.format(length=len(document), minimum=min_candidate_chars)
            elif _canonical(document) in seen:
                reason, note = "duplicate", DUPLICATE_NOTE
            if not reason:
                slot.update(status="ready", candidate=document, section=body, skill_chars=len(document))
                seen.add(_canonical(document))
                continue
            rejection = {"attempt": slot["attempt"], "reason": reason, "section_chars": len(body)}
            if issues:
                rejection["issues"] = issues
            slot["rejections"].append(rejection)
            retry = slot["attempt"] <= max_retries
            progress(
                f"candidate {index + 1} ({name}): rejected attempt {slot['attempt']} "
                f"({reason}{': ' + ', '.join(issues) if issues else ''}); "
                + ("retrying" if retry else "retry limit reached; skipping this slot")
            )
            if retry:
                slot.update(status="pending", attempt=slot["attempt"] + 1, retry_note=note, candidate="")
            else:
                slot.update(status="skipped", candidate="")
        state.save()
    candidates = state.finish()
    metadata = [
        {"target_error_type": slot["target_error_type"], "target_approach": slot["target_approach"]}
        for slot in state.slots if slot["status"] == "ready"
    ]
    progress(
        f"candidate writing: {len(candidates)}/{len(targets)} valid candidates "
        f"({', '.join(meta['target_error_type'] for meta in metadata) or 'none'}) "
        f"in {time.monotonic() - started:.1f} s"
    )
    return candidates, metadata


class TargetedProposer:
    """Proposer protocol v3 (see the module docstring). Injected callables allow tests without DSPy."""

    protocol = PROTOCOL

    def __init__(
        self,
        lm: Any = None,
        *,
        error_types: ErrorTypes,
        tagger: Callable[..., Any] | None = None,
        section_writer: Callable[..., Any] | None = None,
        threads: int | None = None,
        max_retries: int = 2,
        min_candidate_chars: int = 0,
    ):
        if threads is not None and threads < 1:
            raise ValueError("threads must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        self.lm = lm
        self.error_types = error_types
        self.tagger = tagger if tagger is not None else tagging_predictor()
        self.section_writer = section_writer if section_writer is not None else section_predictor()
        self.threads = threads
        self.max_retries = max_retries
        self.min_candidate_chars = min_candidate_chars

    def _call(self, predictor: Callable[..., Any], **kwargs: Any) -> Any:
        if self.lm is None:
            return predictor(**kwargs)
        clear_lm_response_diagnostic(self.lm)
        with _require_dspy().context(lm=self.lm):
            return predictor(**kwargs)

    def tag_errors(self, records: Sequence[Mapping[str, Any]], *, state_path: Path | None = None) -> dict[str, dict]:
        return tag_errors(
            records, self.error_types, tagger=self.tagger, call=self._call,
            threads=self.threads or _num_threads(), max_retries=self.max_retries, state_path=state_path,
        )

    def write_candidates(
        self, skill: str, table: Mapping[str, Any], records: Sequence[Mapping[str, Any]],
        tags: Mapping[str, Mapping[str, Any]], count: int, domain: str, *,
        avoid_skills: Sequence[str] = (), state_path: Path | None = None,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        return write_sections(
            skill, table, records, tags, count, domain, self.error_types,
            writer=self.section_writer, call=self._call, threads=self.threads or _num_threads(),
            max_retries=self.max_retries, min_candidate_chars=self.min_candidate_chars,
            avoid_skills=avoid_skills, state_path=state_path,
            response_diagnostic=(lambda: lm_response_diagnostic(self.lm)) if self.lm is not None else None,
        )


__all__ = [
    "APPROACHES", "PROTOCOL", "TargetedProposer", "clean_section_body", "length_limit",
    "rank_targets", "splice_section", "target_examples", "write_sections",
]
