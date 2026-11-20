"""Atomic, immutable artifact writes and JSONL reading for run directories."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Mapping


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _atomic_write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return path


def _save_immutable_json(path: Path, value: Mapping[str, Any]) -> Path:
    return _save_immutable_bytes(path, _json_bytes(dict(value)))


def _save_immutable_bytes(path: Path, data: bytes) -> Path:
    if path.exists():
        if path.read_bytes() != data:
            previous = path.read_bytes().splitlines()
            requested = data.splitlines()
            difference = f"line counts: saved={len(previous)}, requested={len(requested)}"
            for number, (before, after) in enumerate(zip(previous, requested), 1):
                if before == after:
                    continue
                try:
                    left, right = json.loads(before), json.loads(after)
                    changes = {
                        key: {"saved": left.get(key), "requested": right.get(key)}
                        for key in sorted(set(left) | set(right))
                        if left.get(key) != right.get(key)
                    }
                    difference += f"; first changed row={number}, id={left.get('id')}, changes={str(changes)[:2000]}"
                except (ValueError, AttributeError, TypeError):
                    difference += f"; first changed line={number}"
                break
            raise ValueError(f"Existing artifact differs from the requested value: {path}; {difference}")
        return path
    return _atomic_write(path, data)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    result: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object in {path}:{number}")
            result.append(record)
    return result


def _load_answer_log(path: Path) -> dict[str, str]:
    """Answers recorded so far by :class:`_AnswerLog`, keyed by example ID.

    A crash can leave a torn last line; it is ignored, so that question is
    simply answered again. A malformed line anywhere else is an error.
    """

    if not path.exists():
        return {}
    lines = path.read_bytes().split(b"\n")
    answers: dict[str, str] = {}
    for number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            if number == len(lines):
                break
            raise ValueError(f"Invalid JSON in {path}:{number}") from exc
        answers.setdefault(str(record["id"]), record["answer"])
    return answers


class _AnswerLog:
    """Thread-safe, append-only log of answered questions for one evaluation pass."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._stream: Any = None

    def __enter__(self) -> "_AnswerLog":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            data = self.path.read_bytes()
            if data and not data.endswith(b"\n"):
                # Drop a torn final line before appending after it.
                _atomic_write(self.path, data[: data.rfind(b"\n") + 1])
        self._stream = self.path.open("a", encoding="utf-8")
        return self

    def write(self, example_id: str, answer: str) -> None:
        line = json.dumps({"id": example_id, "answer": answer}, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()

    def __exit__(self, *exc_info: Any) -> None:
        with self._lock:
            self._stream.flush()
            os.fsync(self._stream.fileno())
            self._stream.close()
