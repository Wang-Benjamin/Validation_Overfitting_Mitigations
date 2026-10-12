"""DSPy programs for solving tasks and proposing reusable skill documents.

The solver receives only a task and the current skill. Grading details enter the
proposer after the training answer has been recorded. The experiment runner owns
split selection and must pass training records only to :class:`SkillProposer`.

Live calls use composed ``dspy.Module`` programs with ``dspy.Predict``
submodules. The public wrappers also accept predictor callables so the protocol
can be tested without a model endpoint or DSPy installation.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import Any, Callable, Mapping, Sequence

from .llm.client import _predictor, _read_output, _require_dspy, make_dspy_lm
from .llm.solver import _DOMAIN_ALIASES, _DOMAIN_INSTRUCTIONS, _domain_instruction, _solver_program, Solver
from .optimization.prompts import (
    _DUPLICATE_RETRY_NOTE,
    _MAX_SUMMARY_COMPRESSIONS,
    _PROPOSAL_INSTRUCTIONS,
    _SOLVER_INSTRUCTIONS,
    _SUMMARY_COMPRESSION_REQUEST,
    _SUMMARY_INSTRUCTIONS,
)
from .progress import progress


def _training_record_json(index: int, record: Mapping[str, Any]) -> str:
    required = ("task", "answer", "correct", "details")
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"training record {index} is missing {', '.join(missing)}")
    split = record.get("split")
    if split is not None and str(split).strip().lower() not in {"train", "training"}:
        raise ValueError(f"record {index} is not from the training split")
    # Whitelist fields so incidental validation/test metadata cannot enter prompts.
    safe_record = {key: record[key] for key in required}
    if "example_id" in record:
        safe_record["example_id"] = record["example_id"]
    elif "id" in record:
        safe_record["example_id"] = record["id"]
    return json.dumps(
        {"record_index": index, **safe_record},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _feedback_chunks(records: Sequence[Mapping[str, Any]], max_chunk_chars: int) -> list[str]:
    """Pack every serialized record once, splitting unusually large records."""
    if max_chunk_chars <= 0:
        raise ValueError("max_chunk_chars must be positive")
    chunks: list[str] = []
    current = ""
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"training record {index} must be a mapping")
        line = _training_record_json(index, record)
        if len(line) > max_chunk_chars:
            if current:
                chunks.append(current)
                current = ""
            parts = [line[i : i + max_chunk_chars] for i in range(0, len(line), max_chunk_chars)]
            for part_number, part in enumerate(parts, start=1):
                chunks.append(f"[record {index} fragment {part_number}/{len(parts)}]\n{part}")
            continue
        if current and len(current) + 1 + len(line) > max_chunk_chars:
            chunks.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


def _run_proposal(
    skill: str,
    records: list[dict],
    count: int,
    domain: str,
    *,
    summarizer: Callable[..., Any],
    candidate_generator: Callable[..., Any],
    call: Callable[..., Any],
    max_chunk_chars: int,
    max_summary_chars: int,
    max_duplicate_retries: int,
) -> tuple[str, list[str]]:
    """Shared skill algorithm for DSPy Modules and injected test predictors."""

    if not isinstance(skill, str):
        raise TypeError("skill must be a string")
    if not isinstance(records, list):
        raise TypeError("records must be a list")
    if count <= 0:
        raise ValueError("count must be positive")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("domain must be a nonempty string")

    chunks = _feedback_chunks(records, max_chunk_chars)
    memory = ""
    for chunk_number, chunk in enumerate(chunks, start=1):
        previous_memory = memory
        result = call(
            summarizer,
            domain=domain,
            current_skill=skill,
            previous_summary=memory,
            feedback_chunk=chunk,
            chunk_number=chunk_number,
            total_chunks=len(chunks),
            max_summary_chars=max_summary_chars,
        )
        memory = _read_output(result, "updated_summary")
        progress(
            f"summary chunk {chunk_number}/{len(chunks)}: memory {len(memory)} characters"
            + (" (unchanged)" if memory == previous_memory else "")
        )
        # An over-long memory is first sent back to the summarizer to be
        # shortened; only a memory that stays too long is an error.
        for _ in range(_MAX_SUMMARY_COMPRESSIONS):
            if len(memory) <= max_summary_chars:
                break
            progress(
                f"summary chunk {chunk_number}/{len(chunks)}: memory over {max_summary_chars} "
                "characters, asking for a shorter version"
            )
            result = call(
                summarizer,
                domain=domain,
                current_skill=skill,
                previous_summary=memory,
                feedback_chunk=_SUMMARY_COMPRESSION_REQUEST.format(
                    length=len(memory), limit=max_summary_chars
                ),
                chunk_number=chunk_number,
                total_chunks=len(chunks),
                max_summary_chars=max_summary_chars,
            )
            memory = _read_output(result, "updated_summary")
        if len(memory) > max_summary_chars:
            raise ValueError(
                "training feedback summary exceeded max_summary_chars after "
                f"{_MAX_SUMMARY_COMPRESSIONS} compression attempts; increase the "
                "limit or shorten the summarizer response"
            )
    if not chunks:
        memory = "No training feedback was provided."

    candidates: list[str] = []
    seen = {skill.strip()} if skill.strip() else set()
    for candidate_number in range(1, count + 1):
        progress(f"writing candidate skill {candidate_number}/{count}")
        for attempt in range(1, max_duplicate_retries + 2):
            result = call(
                candidate_generator,
                domain=domain,
                current_skill=skill,
                training_summary=memory,
                candidate_number=candidate_number,
                candidate_count=count,
                candidate_attempt=attempt,
                previous_candidates=(
                    "\n\n---\n\n".join(candidates) if attempt == 1 else _DUPLICATE_RETRY_NOTE
                ),
            )
            candidate = _read_output(result, "skill_document")
            if candidate not in seen:
                candidates.append(candidate)
                seen.add(candidate)
                break
            progress(
                f"candidate {candidate_number}: attempt {attempt} repeated an earlier "
                "candidate; retrying without showing the earlier candidates"
            )
        else:
            raise ValueError(
                f"model did not produce distinct skill candidate {candidate_number} "
                f"after {max_duplicate_retries + 1} attempts"
            )
    return memory, candidates


def _skill_proposer_program(
    lm: Any,
    *,
    max_chunk_chars: int,
    max_summary_chars: int,
    max_duplicate_retries: int,
) -> Any:
    """Compose feedback summarization and proposal as one DSPy program."""

    dspy = _require_dspy()

    class FeedbackSkillProgram(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.summarizer = dspy.Predict(
                dspy.Signature(
                    "domain, current_skill, previous_summary, feedback_chunk, chunk_number, total_chunks, max_summary_chars -> updated_summary",
                    _SUMMARY_INSTRUCTIONS,
                )
            )
            self.candidate_generator = dspy.Predict(
                dspy.Signature(
                    "domain, current_skill, training_summary, candidate_number, candidate_count, candidate_attempt, previous_candidates -> skill_document",
                    _PROPOSAL_INSTRUCTIONS,
                )
            )

        def forward(self, skill: str, records: list[dict], count: int, domain: str) -> Any:
            context = dspy.context(lm=lm) if lm is not None else nullcontext()
            with context:
                memory, candidates = _run_proposal(
                    skill,
                    records,
                    count,
                    domain,
                    summarizer=self.summarizer,
                    candidate_generator=self.candidate_generator,
                    call=lambda predictor, **kwargs: predictor(**kwargs),
                    max_chunk_chars=max_chunk_chars,
                    max_summary_chars=max_summary_chars,
                    max_duplicate_retries=max_duplicate_retries,
                )
            return dspy.Prediction(training_summary=memory, candidates=candidates)

    return FeedbackSkillProgram()


class SkillProposer:
    """Fold all training feedback into memory, then propose replacement skills."""

    def __init__(
        self,
        lm: Any = None,
        *,
        summary_predictor: Callable[..., Any] | None = None,
        proposal_predictor: Callable[..., Any] | None = None,
        max_feedback_chars: int = 24_000,
        max_chunk_chars: int | None = None,
        max_summary_chars: int = 12_000,
        max_duplicate_retries: int = 2,
    ):
        if max_chunk_chars is None:
            max_chunk_chars = max_feedback_chars
        if max_chunk_chars <= 0:
            raise ValueError("max_feedback_chars must be positive")
        if max_summary_chars <= 0:
            raise ValueError("max_summary_chars must be positive")
        if max_duplicate_retries < 0:
            raise ValueError("max_duplicate_retries cannot be negative")
        self.lm = lm
        self.max_chunk_chars = max_chunk_chars
        self.max_summary_chars = max_summary_chars
        self.max_duplicate_retries = max_duplicate_retries
        self._summary_uses_dspy = summary_predictor is None
        self._proposal_uses_dspy = proposal_predictor is None
        self.program = None
        if summary_predictor is None and proposal_predictor is None:
            self.program = _skill_proposer_program(
                lm,
                max_chunk_chars=max_chunk_chars,
                max_summary_chars=max_summary_chars,
                max_duplicate_retries=max_duplicate_retries,
            )
            self.summary_predictor = self.program.summarizer
            self.proposal_predictor = self.program.candidate_generator
        else:
            self.summary_predictor = (
                summary_predictor
                if summary_predictor is not None
                else _predictor(
                    "domain, current_skill, previous_summary, feedback_chunk, chunk_number, total_chunks, max_summary_chars -> updated_summary",
                    _SUMMARY_INSTRUCTIONS,
                )
            )
            self.proposal_predictor = (
                proposal_predictor
                if proposal_predictor is not None
                else _predictor(
                    "domain, current_skill, training_summary, candidate_number, candidate_count, candidate_attempt, previous_candidates -> skill_document",
                    _PROPOSAL_INSTRUCTIONS,
                )
            )

    def _call(self, predictor: Callable[..., Any], uses_dspy: bool, **kwargs: Any) -> Any:
        context = _require_dspy().context(lm=self.lm) if uses_dspy and self.lm is not None else nullcontext()
        with context:
            return predictor(**kwargs)

    def propose(self, skill: str, records: list[dict], count: int, domain: str) -> list[str]:
        if self.program is not None:
            return self.program(skill=skill, records=records, count=count, domain=domain).candidates

        def call_predictor(predictor: Callable[..., Any], **kwargs: Any) -> Any:
            uses_dspy = (
                self._summary_uses_dspy
                if predictor is self.summary_predictor
                else self._proposal_uses_dspy
            )
            return self._call(predictor, uses_dspy, **kwargs)

        _, candidates = _run_proposal(
            skill,
            records,
            count,
            domain,
            summarizer=self.summary_predictor,
            candidate_generator=self.proposal_predictor,
            call=call_predictor,
            max_chunk_chars=self.max_chunk_chars,
            max_summary_chars=self.max_summary_chars,
            max_duplicate_retries=self.max_duplicate_retries,
        )
        return candidates


# Moved names stay importable from this module.
__all__ = [
    "Solver",
    "SkillProposer",
    "make_dspy_lm",
    "_DOMAIN_ALIASES",
    "_DOMAIN_INSTRUCTIONS",
    "_SOLVER_INSTRUCTIONS",
    "_domain_instruction",
    "_solver_program",
]
