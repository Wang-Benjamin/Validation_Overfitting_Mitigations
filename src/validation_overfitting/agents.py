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

from .progress import progress


_SOLVER_INSTRUCTIONS = (
    "Solve the task using the current reusable skill document. The task is the "
    "first input. Do not request or assume access to grader tests, reference "
    "answers, or feedback before producing your answer. Follow the domain's "
    "output instructions."
)

_SUMMARY_INSTRUCTIONS = (
    "Update a compact memory of patterns in TRAINING feedback. Read every "
    "character of this feedback chunk, including any continuation of a split "
    "record. Preserve concrete, generalizable lessons and failure modes; do not "
    "memorize reference answers or copy examples into the skill. The next chunk "
    "will receive only your updated memory. Keep it concise: the updated memory "
    "must be at most max_summary_chars characters, so merge overlapping lessons "
    "and drop the least useful ones instead of only appending."
)

# Sent in place of a feedback chunk when an updated memory is over the limit.
_SUMMARY_COMPRESSION_REQUEST = (
    "[No new feedback. The memory above is {length} characters, over the limit "
    "of {limit}. Rewrite it in at most {limit} characters: merge overlapping "
    "lessons, keep the most general and most frequent ones, and drop the rest.]"
)
_MAX_SUMMARY_COMPRESSIONS = 2

# Small models tend to copy an earlier candidate shown in the prompt verbatim.
# After such a duplicate, the earlier candidates are hidden and replaced by this note.
_DUPLICATE_RETRY_NOTE = (
    "[Your previous attempt repeated an earlier candidate word for word. The "
    "earlier candidates are hidden from this attempt. Write a new skill document "
    "that takes a clearly different approach: different emphasis, structure, or methods.]"
)

_PROPOSAL_INSTRUCTIONS = (
    "Write one complete replacement skill document for future tasks in this "
    "domain. Use only the current skill and summarized TRAINING feedback. "
    "Include transferable methods and checks, not task-specific answers. "
    "Produce a distinct candidate for the requested candidate number. "
    "Return only the complete replacement skill document."
)

_DOMAIN_INSTRUCTIONS = {
    "math": "Solve the problem and put the final answer in \\boxed{...}.",
    "coding": (
        "Return a self-contained Python script defining task_func with the "
        "parameters required by the task and any needed imports. Output code "
        "only, without Markdown fences."
    ),
    "reasoning": "Return exactly one uppercase answer-option letter.",
}

_DOMAIN_ALIASES = {
    "hendrycks_math": "math",
    "math": "math",
    "bigcodebench": "coding",
    "bigcodebench_instruct": "coding",
    "coding": "coding",
    "mmlu_pro": "reasoning",
    "mmlu-pro": "reasoning",
    "reasoning": "reasoning",
}


def _require_dspy() -> Any:
    try:
        import dspy
    except ImportError as exc:
        raise ImportError(
            "DSPy is required for live model calls. Install the project's dspy "
            "dependency, or inject predictor callables for tests."
        ) from exc
    return dspy


def make_dspy_lm(
    model: str,
    api_base: str,
    api_key: str | None = None,
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    cache: bool = False,
    num_retries: int = 0,
) -> Any:
    """Create a DSPy LM for an OpenAI-compatible Llama, DeepSeek, or Qwen API.

    ``api_key=None`` lets LiteLLM read ``OPENAI_API_KEY`` from the environment;
    an explicit empty key is valid for local endpoints that require no secret.
    A model name without ``openai/`` receives that prefix for LiteLLM routing.
    """
    if not model or not model.strip():
        raise ValueError("model must be a nonempty model ID")
    if not api_base or not api_base.strip():
        raise ValueError("api_base must be a nonempty OpenAI-compatible URL")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if num_retries < 0:
        raise ValueError("num_retries cannot be negative")
    dspy = _require_dspy()
    routed_model = model if model.startswith("openai/") else f"openai/{model}"
    kwargs: dict[str, Any] = {
        "api_base": api_base,
        "model_type": "chat",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cache": cache,
        "num_retries": num_retries,
    }
    if api_key is not None:
        kwargs["api_key"] = api_key
    return dspy.LM(routed_model, **kwargs)


def _predictor(signature: str, instructions: str) -> Any:
    dspy = _require_dspy()
    return dspy.Predict(dspy.Signature(signature, instructions))


def _read_output(result: Any, field: str) -> str:
    if isinstance(result, str):
        value = result
    elif isinstance(result, Mapping):
        value = result.get(field)
    else:
        value = getattr(result, field, None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model response has no nonempty {field!r} field")
    return value.strip()


def _domain_instruction(domain: str) -> str:
    key = _DOMAIN_ALIASES.get(domain.strip().lower().replace("-", "_"))
    if key is None:
        return "Return the answer in the format requested by the task."
    return _DOMAIN_INSTRUCTIONS[key]


def _solver_program(lm: Any, skill: str, domain: str) -> Any:
    """Build a DSPy program with a skill fixed for one evaluation pass."""

    dspy = _require_dspy()
    domain_instructions = _domain_instruction(domain)

    class SkillConditionedSolver(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.predictor = dspy.Predict(
                dspy.Signature(
                    "task, skill_document, domain_instructions -> answer",
                    _SOLVER_INSTRUCTIONS,
                )
            )

        def forward(self, task: str) -> Any:
            if not isinstance(task, str) or not task.strip():
                raise ValueError("task must be a nonempty string")
            context = dspy.context(lm=lm) if lm is not None else nullcontext()
            with context:
                result = self.predictor(
                    task=task,
                    skill_document=skill,
                    domain_instructions=domain_instructions,
                )
            return dspy.Prediction(answer=_read_output(result, "answer"))

    return SkillConditionedSolver()


class Solver:
    """One model prediction per task; never supplies grader tests or retries."""

    def __init__(self, lm: Any = None, predictor: Callable[..., Any] | None = None):
        self.lm = lm
        self.supports_dspy_evaluation = predictor is None
        self.predictor = predictor
        self._programs: dict[tuple[str, str], Any] = {}

    def program_for(self, skill: str, domain: str) -> Any:
        """Return a skill-bound DSPy Module for ``dspy.Evaluate``.

        The skill is held by the module so evaluation examples need only expose
        ``task`` as an input; reference answers and tests remain labels.
        """

        if not self.supports_dspy_evaluation:
            raise RuntimeError("an injected predictor is not a DSPy program")
        if not isinstance(skill, str):
            raise TypeError("skill must be a string")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be a nonempty string")
        key = (skill, domain)
        if key not in self._programs:
            self._programs[key] = _solver_program(self.lm, skill, domain)
        return self._programs[key]

    def solve(self, task: str, skill: str, domain: str) -> str:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a nonempty string")
        if not isinstance(skill, str):
            raise TypeError("skill must be a string")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be a nonempty string")
        if self.supports_dspy_evaluation:
            result = self.program_for(skill, domain)(task=task)
        else:
            assert self.predictor is not None
            result = self.predictor(
                task=task,
                skill_document=skill,
                domain_instructions=_domain_instruction(domain),
            )
        return _read_output(result, "answer")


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


__all__ = ["Solver", "SkillProposer", "make_dspy_lm"]
