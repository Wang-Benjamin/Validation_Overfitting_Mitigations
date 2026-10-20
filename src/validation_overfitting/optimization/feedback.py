"""Training feedback for the proposer: serialized records, chunks, and the rolling summary.

Only training records reach the proposer, and only after the training answer
has been graded. Fields are whitelisted so validation or test metadata cannot
enter a prompt.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from ..llm.client import _read_output
from ..utils.io import _atomic_write, _json_bytes
from ..utils.parallel import parallel_map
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
    state_path: Path | None = None,
) -> str:
    """Fold every training record, chunk by chunk, into one rolling memory.

    The incumbent skill is deliberately absent from summarizer prompts so the
    memory is based on graded errors instead of paraphrasing that skill.

    A memory longer than ``max_summary_chars`` is sent back to be shortened
    up to ``_MAX_SUMMARY_COMPRESSIONS`` times before it is an error. With
    ``state_path``, the memory is saved after every chunk and a restart
    continues after the last saved chunk.
    """

    started = time.monotonic()
    chunks = _feedback_chunks(records, max_chunk_chars)
    state = _load_summary_state(state_path, "rolling", len(chunks)) or {
        "mode": "rolling", "chunk_count": len(chunks), "next_chunk": 1, "memory": "", "steps": [],
    }
    memory = state["memory"]
    for chunk_number, chunk in enumerate(chunks, start=1):
        if chunk_number < state["next_chunk"]:
            continue
        previous_memory = memory
        result = call(
            summarizer,
            domain=domain,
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
        memory = _compressed(
            memory,
            f"summary chunk {chunk_number}/{len(chunks)}",
            skill=skill,
            domain=domain,
            summarizer=summarizer,
            call=call,
            chunk_number=chunk_number,
            total_chunks=len(chunks),
            max_summary_chars=max_summary_chars,
        )
        state.update(next_chunk=chunk_number + 1, memory=memory)
        state["steps"].append({"chunk": chunk_number, "summary": memory})
        _save_summary_state(state_path, state)
    if not chunks:
        memory = "No training feedback was provided."
    progress(f"summary (rolling): {len(chunks)} chunks in {time.monotonic() - started:.1f} s")
    return memory


def _compressed(
    memory: str,
    label: str,
    *,
    skill: str,
    domain: str,
    summarizer: Callable[..., Any],
    call: Callable[..., Any],
    chunk_number: int,
    total_chunks: int,
    max_summary_chars: int,
) -> str:
    """Return ``memory`` within ``max_summary_chars``, asking the summarizer to shorten it.

    An over-long memory is first sent back to the summarizer to be shortened;
    only a memory that stays too long is an error.
    """

    for _ in range(_MAX_SUMMARY_COMPRESSIONS):
        if len(memory) <= max_summary_chars:
            break
        progress(
            f"{label}: memory {len(memory)} characters exceeds {max_summary_chars}; "
            "asking for a shorter version"
        )
        result = call(
            summarizer,
            domain=domain,
            previous_summary=memory,
            feedback_chunk=_SUMMARY_COMPRESSION_REQUEST.format(length=len(memory), limit=max_summary_chars),
            chunk_number=chunk_number,
            total_chunks=total_chunks,
            max_summary_chars=max_summary_chars,
        )
        memory = _read_output(result, "updated_summary")
    if len(memory) > max_summary_chars:
        raise ValueError(
            "training feedback summary exceeded max_summary_chars after "
            f"{_MAX_SUMMARY_COMPRESSIONS} compression attempts "
            f"(length={len(memory)}, limit={max_summary_chars}); increase the "
            "limit or shorten the summarizer response"
        )
    return memory


def _merge_groups(summaries: Sequence[str], budget: int) -> list[list[int]]:
    """Pack consecutive summaries into groups of at least two within ``budget`` characters.

    A group may exceed the budget only to reach two members, so every level
    of merging makes progress. A last summary left alone forms its own group
    and passes to the next level unmerged.
    """

    groups: list[list[int]] = []
    current: list[int] = []
    size = 0
    for index, summary in enumerate(summaries):
        if len(current) >= 2 and size + len(summary) > budget:
            groups.append(current)
            current, size = [], 0
        current.append(index)
        size += len(summary)
    if current:
        groups.append(current)
    return groups


def _summarize_map_reduce(
    skill: str,
    records: list[dict],
    domain: str,
    *,
    summarizer: Callable[..., Any],
    merger: Callable[..., Any],
    call: Callable[..., Any],
    max_chunk_chars: int,
    max_summary_chars: int,
    threads: int,
    state_path: Path | None = None,
) -> str:
    """Summarize every chunk concurrently, then merge the summaries into one.

    Each chunk is summarized on its own (the summary instruction with an empty
    previous memory). The chunk summaries are then merged in groups that fit
    in ``max_chunk_chars``, level by level, until one summary remains. Every
    summary, including merged ones, obeys ``max_summary_chars`` and the same
    compression rule. With ``state_path``, every chunk summary and merge result
    is saved as soon as it exists and a restart reuses them.
    """

    chunks = _feedback_chunks(records, max_chunk_chars)
    if not chunks:
        return "No training feedback was provided."
    state = _load_summary_state(state_path, "map_reduce", len(chunks)) or {
        "mode": "map_reduce", "chunk_count": len(chunks), "map": {}, "merge": [],
    }
    lock = threading.Lock()

    def remember(key: str, index: int, text: str, members: list[int] | None = None) -> None:
        with lock:
            if key == "map":
                state["map"][str(index)] = text
            else:
                level = int(key)
                while len(state["merge"]) <= level:
                    state["merge"].append({})
                state["merge"][level][str(index)] = {"members": members, "summary": text}
            _save_summary_state(state_path, state)

    def summarize_chunk(chunk_number: int) -> str:
        cached = state["map"].get(str(chunk_number))
        if cached is not None:
            return cached
        result = call(
            summarizer,
            domain=domain,
            previous_summary="",
            feedback_chunk=chunks[chunk_number - 1],
            chunk_number=chunk_number,
            total_chunks=len(chunks),
            max_summary_chars=max_summary_chars,
        )
        summary = _compressed(
            _read_output(result, "updated_summary"),
            f"summary chunk {chunk_number}/{len(chunks)}",
            skill=skill, domain=domain, summarizer=summarizer, call=call,
            chunk_number=chunk_number, total_chunks=len(chunks), max_summary_chars=max_summary_chars,
        )
        remember("map", chunk_number, summary)
        return summary

    started = time.monotonic()
    summaries = parallel_map(summarize_chunk, list(range(1, len(chunks) + 1)), threads)
    progress(
        f"summary map: {len(chunks)} chunks in {time.monotonic() - started:.1f} s "
        f"({min(threads, len(chunks))} concurrent requests)"
    )

    level = 0
    while len(summaries) > 1:
        started = time.monotonic()
        groups = _merge_groups(summaries, max_chunk_chars)
        saved = state["merge"][level] if level < len(state["merge"]) else {}

        def merge_group(group_index: int, level: int = level, groups=groups, summaries=summaries,
                        saved=saved) -> str:
            members = groups[group_index]
            if len(members) == 1:
                return summaries[members[0]]
            cached = saved.get(str(group_index))
            if cached is not None:
                return cached["summary"]
            partial = "\n\n".join(
                f"[Partial memory {position} of {len(members)}]\n{summaries[member]}"
                for position, member in enumerate(members, start=1)
            )
            result = call(
                merger,
                domain=domain,
                partial_summaries=partial,
                partial_count=len(members),
                max_summary_chars=max_summary_chars,
            )
            merged = _compressed(
                _read_output(result, "merged_summary"),
                f"summary merge level {level + 1} group {group_index + 1}/{len(groups)}",
                skill=skill, domain=domain, summarizer=summarizer, call=call,
                chunk_number=len(chunks), total_chunks=len(chunks), max_summary_chars=max_summary_chars,
            )
            remember(str(level), group_index, merged, [member + 1 for member in members])
            return merged

        summaries = parallel_map(merge_group, list(range(len(groups))), threads)
        progress(
            f"summary merge level {level + 1}: {len(groups)} groups -> {len(summaries)} summaries "
            f"in {time.monotonic() - started:.1f} s"
        )
        level += 1
    return summaries[0]


def _load_summary_state(path: Path | None, mode: str, chunk_count: int) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("mode") != mode or state.get("chunk_count") != chunk_count:
        raise ValueError(
            f"{path} was saved for a {state.get('mode')} summary of {state.get('chunk_count')} chunks, "
            f"not a {mode} summary of {chunk_count}"
        )
    return state


def _save_summary_state(path: Path | None, state: Mapping[str, Any]) -> None:
    if path is not None:
        _atomic_write(path, _json_bytes(dict(state)))


def summary_steps(state_path: Path) -> list[dict[str, Any]]:
    """Every intermediate summary saved in a summary state, in order.

    Rolling: one step per chunk. Map-reduce: every chunk summary, then every
    merge, by level and group; ``members`` are the 1-based positions of the
    merged summaries in the level below.
    """

    if not state_path.exists():
        return []
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["mode"] == "rolling":
        return [{"phase": "rolling", **step} for step in state.get("steps", [])]
    steps: list[dict[str, Any]] = [
        {"phase": "map", "chunk": int(chunk), "summary": summary}
        for chunk, summary in sorted(state["map"].items(), key=lambda item: int(item[0]))
    ]
    for level, groups in enumerate(state["merge"], start=1):
        for group, entry in sorted(groups.items(), key=lambda item: int(item[0])):
            steps.append({"phase": "merge", "level": level, "group": int(group) + 1, **entry})
    return steps
