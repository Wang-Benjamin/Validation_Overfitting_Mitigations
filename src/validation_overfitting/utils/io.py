"""Atomic, immutable artifact writes and JSONL reading for run directories."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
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
            raise ValueError(f"Existing artifact differs from the requested value: {path}")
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
