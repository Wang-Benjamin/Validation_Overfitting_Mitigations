"""Pinned source access: Hugging Face revisions and loaders, verified downloads, required-field checks."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping
import urllib.parse
import urllib.request


DEFAULT_CACHE_DIR = Path("~/.cache/validation_overfitting")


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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_pinned(url: str, sha256: str, cache_dir: str | Path | None = None) -> Path:
    """Return a local copy of ``url`` whose content has the given SHA-256.

    The file is downloaded once into ``cache_dir`` (default
    ``~/.cache/validation_overfitting``) under a name that starts with the
    expected hash. Both a fresh download and a cached copy are verified; a
    mismatch raises instead of returning unverified data.
    """

    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError(f"sha256 must be 64 lowercase hex characters, got {sha256!r}")
    directory = Path(cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR).expanduser()
    name = Path(urllib.parse.urlparse(url).path).name or "download"
    path = directory / f"{sha256[:16]}-{name}"
    if path.exists():
        actual = _sha256_file(path)
        if actual != sha256:
            raise ValueError(
                f"cached file {path} has SHA-256 {actual}, expected {sha256}; delete it to download again"
            )
        return path
    directory.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{name}.", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream, urllib.request.urlopen(url, timeout=120) as response:
            shutil.copyfileobj(response, stream)
        actual = _sha256_file(Path(temp_name))
        if actual != sha256:
            raise ValueError(f"download from {url} has SHA-256 {actual}, expected {sha256}")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return path
