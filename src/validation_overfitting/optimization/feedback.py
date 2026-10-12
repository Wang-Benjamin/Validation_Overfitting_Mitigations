"""Training feedback for the proposer: serialized records, chunks, and the rolling summary.

Only training records reach the proposer, and only after the training answer
has been graded. Fields are whitelisted so validation or test metadata cannot
enter a prompt.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Sequence

from ..llm.client import _read_output
from ..utils.progress import progress
from .prompts import _MAX_SUMMARY_COMPRESSIONS, _SUMMARY_COMPRESSION_REQUEST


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


def _summarize_feedback(
    skill: str,
    records: list[dict],
    domain: str,
    *,
    summarizer: Callable[..., Any],
    call: Callable[..., Any],
    max_chunk_chars: int,
    max_summary_chars: int,
) -> str:
    """Fold every training record, chunk by chunk, into one rolling memory.

    A memory longer than ``max_summary_chars`` is sent back to be shortened
    up to ``_MAX_SUMMARY_COMPRESSIONS`` times before it is an error.
    """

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
    return memory
