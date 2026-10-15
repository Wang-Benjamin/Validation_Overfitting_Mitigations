"""The skill proposer: summarize training feedback, then write replacement skill candidates.

Live calls use one composed ``dspy.Module`` with ``dspy.Predict`` submodules
for the summarizer and the candidate writer. Injected predictor callables
allow tests without a model endpoint or DSPy.
"""

from __future__ import annotations

from contextlib import nullcontext
from difflib import SequenceMatcher
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence

from ..llm.client import (
    _predictor, _read_output, _require_dspy,
    clear_lm_response_diagnostic, lm_response_diagnostic,
)
from ..utils.parallel import parallel_map
from ..utils.progress import progress
from ..config import SUMMARY_MODES
from ..evaluation.evaluate import _num_threads
from .candidate_writer import _candidate_predictor
from .evidence import TrainingErrorDossier, training_error_dossier
from .feedback import _summarize_feedback, _summarize_map_reduce
from .prompts import (
    _DUPLICATE_RETRY_NOTE,
    _EMPTY_RETRY_NOTE,
    _SHORT_RETRY_NOTE,
    _TRUNCATED_RETRY_NOTE,
    _UNFOCUSED_RETRY_NOTE,
    _MERGE_INSTRUCTIONS,
    _PROPOSAL_INSTRUCTIONS,
    _SUMMARY_INSTRUCTIONS,
)

_SUMMARY_SIGNATURE = (
    "domain, previous_summary, feedback_chunk, chunk_number, total_chunks, "
    "max_summary_chars -> updated_summary"
)
_MERGE_SIGNATURE = "domain, partial_summaries, partial_count, max_summary_chars -> merged_summary"
_CANDIDATE_SIGNATURE = (
    "domain, current_skill, training_summary, training_evidence, focus_error_id, "
    "candidate_number, candidate_count, candidate_attempt, previous_candidates -> skill_document"
)
PROPOSER_PROTOCOL = "error_grounded_v1"


def _canonical_skill(text: str) -> str:
    return " ".join(text.casefold().split())


def _minor_rewrite(candidate: str, previous: str) -> bool:
    """Reject a near copy that adds fewer than 12 words of new procedure.

    A small focused addition is allowed; deleting or lightly rewording the
    incumbent, as seen in the plateau run, is not a new proposal.
    """

    new_words = re.findall(r"\w+", candidate.casefold())
    old_words = re.findall(r"\w+", previous.casefold())
    matcher = SequenceMatcher(None, old_words, new_words, autojunk=False)
    if matcher.ratio() < 0.88:
        return False
    changed_words = sum(j2 - j1 for tag, _, _, j1, j2 in matcher.get_opcodes() if tag != "equal")
    return changed_words < 12


def _has_error_rule(candidate: str) -> bool:
    """Check the required structure; the model still decides the mathematics."""

    match = re.search(r"(?im)^\s{0,3}#{0,4}\s*error[- ]driven correction\b", candidate)
    if match is None:
        return False
    section = candidate[match.end():].casefold()
    return bool(re.search(r"\b(?:when|if)\b", section)) and bool(
        re.search(r"\b(?:check|verify|test)\b", section)
    )


def _write_candidates(
    skill: str,
    memory: str,
    count: int,
    domain: str,
    *,
    candidate_generator: Callable[..., Any],
    call: Callable[..., Any],
    max_duplicate_retries: int,
    threads: int = 1,
    min_candidate_chars: int = 0,
    dossier: TrainingErrorDossier | None = None,
    avoid_skills: Sequence[str] = (),
    require_error_rule: bool = False,
    response_diagnostic: Callable[[], dict[str, Any] | None] | None = None,
) -> list[str]:
    """Write ``count`` distinct replacement skills from the training summary, concurrently.

    Every candidate is written on its own thread, so a first attempt sees no
    earlier candidates. A candidate that repeats the current skill or a
    lower-numbered or previously evaluated candidate, or is shorter than
    ``min_candidate_chars``, is regenerated with a retry note in place of
    earlier candidates, up to ``max_duplicate_retries`` times. Live proposals
    also need an error-driven correction section when training errors exist.
    """

    started = time.monotonic()
    candidates: list[str] = [""] * count
    diagnostics: list[dict[str, Any] | None] = [None] * count
    attempts = [1] * count
    retry_notes = [""] * count

    def write(index: int) -> tuple[str, dict[str, Any] | None]:
        progress(f"writing candidate skill {index + 1}/{count} (attempt {attempts[index]})")
        result = call(
            candidate_generator,
            domain=domain,
            current_skill=skill,
            training_summary=memory,
            training_evidence=dossier.text if dossier is not None else "",
            focus_error_id=(
                dossier.focus_ids[index % len(dossier.focus_ids)]
                if dossier is not None and dossier.focus_ids else "none"
            ),
            candidate_number=index + 1,
            candidate_count=count,
            candidate_attempt=attempts[index],
            previous_candidates=retry_notes[index],
        )
        diagnostic = response_diagnostic() if response_diagnostic is not None else None
        if diagnostic is not None and diagnostic.get("finish_reason") == "length":
            progress(
                f"candidate {index + 1}: attempt {attempts[index]} was truncated; "
                f"{_format_response_diagnostic(diagnostic)}"
            )
            return "", diagnostic
        try:
            return _read_output(result, "skill_document"), diagnostic
        except ValueError:
            progress(
                f"candidate {index + 1}: attempt {attempts[index]} returned no "
                f"nonempty skill_document; {_format_response_diagnostic(diagnostic)}"
            )
            return "", diagnostic

    pending = list(range(count))
    while pending:
        for index, (text, diagnostic) in zip(pending, parallel_map(write, pending, threads)):
            candidates[index] = text
            diagnostics[index] = diagnostic
        previous_skills = [text for text in (skill, *avoid_skills) if text.strip()]
        seen = {_canonical_skill(text) for text in previous_skills}
        repeated = []
        for index, candidate in enumerate(candidates):
            if not candidate:
                repeated.append(index)
                retry_notes[index] = (
                    _TRUNCATED_RETRY_NOTE
                    if diagnostics[index] is not None and diagnostics[index].get("finish_reason") == "length"
                    else _EMPTY_RETRY_NOTE
                )
            elif len(candidate) < min_candidate_chars:
                repeated.append(index)
                retry_notes[index] = _SHORT_RETRY_NOTE.format(length=len(candidate), minimum=min_candidate_chars)
                progress(
                    f"candidate {index + 1}: rejected attempt {attempts[index]}, {len(candidate)} characters "
                    f"is under min_candidate_chars={min_candidate_chars}; "
                    f"parsed_skill={candidate[:80]!r}; {_format_response_diagnostic(diagnostics[index])}; retrying"
                )
            elif require_error_rule and dossier is not None and dossier.focus_ids and not _has_error_rule(candidate):
                repeated.append(index)
                retry_notes[index] = _UNFOCUSED_RETRY_NOTE
                progress(f"candidate {index + 1}: missing an error-driven correction rule; retrying")
            elif _canonical_skill(candidate) in seen or any(
                _minor_rewrite(candidate, previous) for previous in previous_skills
            ):
                repeated.append(index)
                retry_notes[index] = _DUPLICATE_RETRY_NOTE
                progress(
                    f"candidate {index + 1}: rejected attempt {attempts[index]}, it repeats or only lightly "
                    "rewrites an earlier skill; retrying without showing earlier candidates"
                )
            else:
                seen.add(_canonical_skill(candidate))
                previous_skills.append(candidate)
        for index in repeated:
            if attempts[index] > max_duplicate_retries:
                if not candidates[index]:
                    raise ValueError(
                        f"candidate {index + 1}: model response has no nonempty 'skill_document' field "
                        f"after {max_duplicate_retries + 1} attempts"
                    )
                raise ValueError(
                    f"model did not produce a distinct skill candidate {index + 1} of at least "
                    f"{min_candidate_chars} characters after {max_duplicate_retries + 1} attempts"
                )
            attempts[index] += 1
        pending = repeated
    progress(f"candidate writing: {count} candidates in {time.monotonic() - started:.1f} s")
    return candidates


def _format_response_diagnostic(diagnostic: dict[str, Any] | None) -> str:
    if diagnostic is None:
        return "raw_response=unavailable"
    return (
        f"finish_reason={diagnostic['finish_reason']!r}, "
        f"completion_tokens={diagnostic['completion_tokens']!r}, "
        f"raw_chars={diagnostic['content_chars']}, "
        f"raw_head={diagnostic['content_head']!r}, "
        f"raw_tail={diagnostic['content_tail']!r}"
    )


def _check_proposal_inputs(skill: str, records: list[dict], count: int, domain: str) -> None:
    if not isinstance(skill, str):
        raise TypeError("skill must be a string")
    if not isinstance(records, list):
        raise TypeError("records must be a list")
    if count <= 0:
        raise ValueError("count must be positive")
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError("domain must be a nonempty string")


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

    _check_proposal_inputs(skill, records, count, domain)

    memory = _summarize_feedback(
        skill,
        records,
        domain,
        summarizer=summarizer,
        call=call,
        max_chunk_chars=max_chunk_chars,
        max_summary_chars=max_summary_chars,
    )
    candidates = _write_candidates(
        skill,
        memory,
        count,
        domain,
        candidate_generator=candidate_generator,
        call=call,
        max_duplicate_retries=max_duplicate_retries,
        dossier=training_error_dossier(records),
        require_error_rule=True,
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
                dspy.Signature(_SUMMARY_SIGNATURE, _SUMMARY_INSTRUCTIONS)
            )
            self.candidate_generator = _candidate_predictor(_CANDIDATE_SIGNATURE, _PROPOSAL_INSTRUCTIONS)
            self.merger = dspy.Predict(dspy.Signature(_MERGE_SIGNATURE, _MERGE_INSTRUCTIONS))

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
    """Summarize all training feedback, then propose replacement skills.

    ``summary_mode`` ``map_reduce`` (default) summarizes the feedback chunks
    concurrently on ``threads`` threads (default ``VO_NUM_THREADS``) and
    merges the summaries; ``rolling`` folds the chunks into one memory in
    order, as the original experiment did.
    """

    def __init__(
        self,
        lm: Any = None,
        *,
        summary_predictor: Callable[..., Any] | None = None,
        proposal_predictor: Callable[..., Any] | None = None,
        merge_predictor: Callable[..., Any] | None = None,
        summary_mode: str = "map_reduce",
        threads: int | None = None,
        max_feedback_chars: int = 24_000,
        max_chunk_chars: int | None = None,
        max_summary_chars: int = 24_000,
        max_duplicate_retries: int = 2,
        min_candidate_chars: int = 0,
    ):
        if max_chunk_chars is None:
            max_chunk_chars = max_feedback_chars
        if max_chunk_chars <= 0:
            raise ValueError("max_feedback_chars must be positive")
        if max_summary_chars <= 0:
            raise ValueError("max_summary_chars must be positive")
        if max_duplicate_retries < 0:
            raise ValueError("max_duplicate_retries cannot be negative")
        if summary_mode not in SUMMARY_MODES:
            raise ValueError(f"summary_mode must be one of {SUMMARY_MODES}")
        if threads is not None and threads < 1:
            raise ValueError("threads must be positive")
        if min_candidate_chars < 0:
            raise ValueError("min_candidate_chars cannot be negative")
        self.min_candidate_chars = min_candidate_chars
        self.summary_mode = summary_mode
        self.threads = threads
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
            self._merge_predictor = self.program.merger
            self._merge_uses_dspy = True
        else:
            self.summary_predictor = (
                summary_predictor
                if summary_predictor is not None
                else _predictor(
                    _SUMMARY_SIGNATURE,
                    _SUMMARY_INSTRUCTIONS,
                )
            )
            self.proposal_predictor = (
                proposal_predictor
                if proposal_predictor is not None
                else _candidate_predictor(
                    _CANDIDATE_SIGNATURE,
                    _PROPOSAL_INSTRUCTIONS,
                )
            )
            # Built on first use, so injected test predictors never import DSPy.
            self._merge_predictor = merge_predictor
            self._merge_uses_dspy = merge_predictor is None

    @property
    def merge_predictor(self) -> Callable[..., Any]:
        if self._merge_predictor is None:
            self._merge_predictor = _predictor(_MERGE_SIGNATURE, _MERGE_INSTRUCTIONS)
        return self._merge_predictor

    def _call(self, predictor: Callable[..., Any], uses_dspy: bool, **kwargs: Any) -> Any:
        if uses_dspy:
            clear_lm_response_diagnostic(self.lm)
        context = _require_dspy().context(lm=self.lm) if uses_dspy and self.lm is not None else nullcontext()
        with context:
            return predictor(**kwargs)

    def _merge(self, **kwargs: Any) -> Any:
        return self._call(self.merge_predictor, self._merge_uses_dspy, **kwargs)

    def _call_predictor(self, predictor: Callable[..., Any], **kwargs: Any) -> Any:
        # Each call enters its own DSPy context, so calls may run on any thread.
        if predictor == self._merge:
            return predictor(**kwargs)
        if predictor is self.summary_predictor:
            uses_dspy = self._summary_uses_dspy
        else:
            uses_dspy = self._proposal_uses_dspy
        return self._call(predictor, uses_dspy, **kwargs)

    def summarize(
        self, skill: str, records: list[dict], domain: str, *, state_path: Path | None = None
    ) -> str:
        """Summarize the training feedback; ``state_path`` makes it resumable."""

        _check_proposal_inputs(skill, records, 1, domain)
        if self.summary_mode == "rolling":
            return _summarize_feedback(
                skill,
                records,
                domain,
                summarizer=self.summary_predictor,
                call=self._call_predictor,
                max_chunk_chars=self.max_chunk_chars,
                max_summary_chars=self.max_summary_chars,
                state_path=state_path,
            )
        return _summarize_map_reduce(
            skill,
            records,
            domain,
            summarizer=self.summary_predictor,
            merger=self._merge,
            call=self._call_predictor,
            max_chunk_chars=self.max_chunk_chars,
            max_summary_chars=self.max_summary_chars,
            threads=self.threads or _num_threads(),
            state_path=state_path,
        )

    def write_candidates(
        self, skill: str, summary: str, count: int, domain: str, *,
        records: list[dict] | None = None, dossier: TrainingErrorDossier | None = None,
        avoid_skills: Sequence[str] = (),
    ) -> list[str]:
        if self._proposal_uses_dspy:
            progress("candidate writer format: markdown_chat_v1 (DSPy Predict with plain Markdown output)")
        return _write_candidates(
            skill,
            summary,
            count,
            domain,
            candidate_generator=self.proposal_predictor,
            call=self._call_predictor,
            max_duplicate_retries=self.max_duplicate_retries,
            threads=self.threads or _num_threads(),
            min_candidate_chars=self.min_candidate_chars,
            dossier=dossier if dossier is not None else (
                training_error_dossier(records) if records is not None else None
            ),
            avoid_skills=avoid_skills,
            require_error_rule=self._proposal_uses_dspy,
            response_diagnostic=(
                (lambda: lm_response_diagnostic(self.lm)) if self._proposal_uses_dspy else None
            ),
        )

    def propose(self, skill: str, records: list[dict], count: int, domain: str) -> list[str]:
        _check_proposal_inputs(skill, records, count, domain)
        return self.write_candidates(skill, self.summarize(skill, records, domain), count, domain, records=records)


def _candidate_texts(texts: list[str], expected_count: int) -> list[str]:
    if len(texts) != expected_count:
        raise RuntimeError(f"Proposer returned {len(texts)} candidates; expected {expected_count}")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise RuntimeError("Proposer returned an empty or invalid skill candidate")
    if len(set(texts)) != len(texts):
        raise RuntimeError("Proposer returned duplicate skill candidates")
    return texts


__all__ = ["PROPOSER_PROTOCOL", "SkillProposer"]
