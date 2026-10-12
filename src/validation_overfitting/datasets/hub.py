"""Pinned source access: Hugging Face revisions and loaders, required-field checks."""

from __future__ import annotations

import re
from typing import Any, Mapping


def _resolve_revision(repo: str, revision: str | None) -> str:
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("install huggingface_hub to resolve dataset revisions") from exc
    info = HfApi().dataset_info(repo, revision=revision)
    if not info.sha:
        raise RuntimeError(f"could not resolve a commit SHA for {repo}")
    return info.sha


def _hf_loader():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("install datasets to load Hugging Face datasets") from exc
    return load_dataset


def _required_text(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing nonempty {key!r} field")
    return value
