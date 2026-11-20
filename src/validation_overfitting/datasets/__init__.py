"""Dataset adapters, split construction, and pinned source access.

``REGISTRY`` maps each canonical dataset name (also the examples' ``domain``)
to its adapter. Only ``load_dataset_bundle`` performs I/O. Importing this
package never downloads datasets, and ``rows_by_split`` permits deterministic,
network-free fixture runs.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from .base import Dataset, DatasetBundle, Example
from .harp import HarpDataset
from .math import MathDataset
from .livemath import LiveMathDataset
from .splits import _assert_disjoint


REGISTRY: dict[str, Dataset] = {
    dataset.name: dataset for dataset in (HarpDataset(), MathDataset(), LiveMathDataset())
}

# Accepted spellings after lowercasing and removing non-alphanumerics.
ALIASES = {
    "harp": "harp",
    "math": "math",
    "livemath": "livemath",
    "livemathematicianbench": "livemath",
}


def load_dataset_bundle(
    name: str,
    seed: int,
    rows_by_split: Mapping[str, Any] | None = None,
    **options: Any,
) -> DatasetBundle:
    """Load one dataset and make fixed, disjoint splits.

    ``harp`` and ``math`` use a seeded 70/15/15 split. ``livemath`` (also
    ``LiveMathematicianBench``) preserves SkillOpt's released 35/17/125 ID split.
    ``rows_by_split`` bypasses the download and accepts split-shaped rows.
    Remaining ``options`` go to the dataset's loader:
    ``source_url``, ``sha256``, ``split_seed``.
    """

    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    if normalized not in ALIASES:
        raise ValueError(f"unsupported dataset: {name!r}")
    dataset = REGISTRY[ALIASES[normalized]]
    bundle = dataset.load(seed, rows_by_split=rows_by_split, **options)
    _assert_disjoint(bundle)
    return bundle


__all__ = ["ALIASES", "REGISTRY", "Dataset", "DatasetBundle", "Example", "load_dataset_bundle"]
