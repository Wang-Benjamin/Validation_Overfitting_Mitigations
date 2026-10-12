"""Compatibility shim; dataset adapters now live in :mod:`validation_overfitting.datasets`."""

from __future__ import annotations

from .datasets import load_dataset_bundle
from .datasets.base import DatasetBundle, Example
from .datasets.hub import _required_text
from .datasets.splits import (
    _assert_disjoint,
    _category_seed,
    _normalize_task,
    _proportional_quotas,
    _shuffle,
)
from .utils.hashing import _stable_hash

__all__ = [
    "DatasetBundle",
    "Example",
    "load_dataset_bundle",
    "_assert_disjoint",
    "_category_seed",
    "_normalize_task",
    "_proportional_quotas",
    "_required_text",
    "_shuffle",
    "_stable_hash",
]
