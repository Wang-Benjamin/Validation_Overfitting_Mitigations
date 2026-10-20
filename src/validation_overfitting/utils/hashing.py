"""Stable content hashes and filesystem-safe identifiers."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_token(value: object) -> str:
    token = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise ValueError(f"Unsafe artifact identifier: {value!r}")
    return token


def _file_slug(value: object) -> str:
    """Create a readable collision-resistant filename for a model or dataset ID."""

    original = str(value)
    prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", original).strip("_")[:64] or "item"
    digest = hashlib.sha256(original.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def _slug(value: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")[:40] or "item"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"
