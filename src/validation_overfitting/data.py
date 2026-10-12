"""Compatibility shim; dataset adapters now live in :mod:`validation_overfitting.datasets`."""

from __future__ import annotations

from .datasets import load_dataset_bundle
from .datasets.base import DatasetBundle, Example
from .datasets.bigcodebench import BIGCODE_REPO, _load_bigcode_rows
from .datasets.hub import _hf_loader, _required_text, _resolve_revision
from .datasets.math import MATH_REPO, MATH_SUBJECTS, _deduplicate_math_train, _load_math_rows
from .datasets.mmlu_pro import MMLU_REPO, _load_mmlu_rows
from .datasets.splits import (
    _assert_disjoint,
    _category_seed,
    _deduplicate_examples,
    _normalize_task,
    _proportional_quotas,
    _random_70_15_15,
    _shuffle,
    _stratified_70_15_15,
)
from .utils.hashing import _stable_hash

__all__ = [
    "BIGCODE_REPO",
    "MATH_REPO",
    "MATH_SUBJECTS",
    "MMLU_REPO",
    "DatasetBundle",
    "Example",
    "load_dataset_bundle",
    "_assert_disjoint",
    "_category_seed",
    "_deduplicate_examples",
    "_deduplicate_math_train",
    "_hf_loader",
    "_load_bigcode_rows",
    "_load_math_rows",
    "_load_mmlu_rows",
    "_normalize_task",
    "_proportional_quotas",
    "_random_70_15_15",
    "_required_text",
    "_resolve_revision",
    "_shuffle",
    "_stable_hash",
    "_stratified_70_15_15",
]
