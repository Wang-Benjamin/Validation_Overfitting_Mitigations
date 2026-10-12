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
from .bigcodebench import BigCodeBenchDataset
from .harp import HarpDataset
from .hub import _resolve_revision
from .mmlu_pro import MmluProDataset
from .splits import _assert_disjoint


REGISTRY: dict[str, Dataset] = {
    dataset.name: dataset for dataset in (HarpDataset(), BigCodeBenchDataset(), MmluProDataset())
}

# Accepted spellings after lowercasing and removing non-alphanumerics.
ALIASES = {
    "harp": "harp",
    "bigcodebench": "bigcodebench",
    "bigcodebenchinstruct": "bigcodebench",
    "mmlupro": "mmlu_pro",
}


def load_dataset_bundle(
    name: str,
    seed: int,
    revision: str | None = None,
    bigcode_version: str = "v0.1.4",
    rows_by_split: Mapping[str, Any] | None = None,
    **options: Any,
) -> DatasetBundle:
    """Load one dataset and make fixed, disjoint splits.

    ``name`` accepts ``harp``, ``bigcodebench``, or ``mmlu_pro`` (with common
    punctuation variants). All three use seeded 70/15/15 splits; HARP keeps
    one test split per ``split_seed``. ``rows_by_split`` bypasses the download
    and accepts split-shaped rows. Remaining ``options`` go to the dataset's
    loader (for HARP: ``source_url``, ``sha256``, ``split_seed``).
    """

    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    if normalized not in ALIASES:
        raise ValueError(f"unsupported dataset: {name!r}")
    dataset = REGISTRY[ALIASES[normalized]]
    if rows_by_split is not None:
        pinned_revision = revision or "fixture"
    elif dataset.repo is None:
        # The dataset pins its own source, e.g. by URL and SHA-256.
        pinned_revision = revision
    else:
        source_ref = revision or dataset.default_revision
        pinned_revision = _resolve_revision(dataset.repo, source_ref)

    bundle = dataset.load(
        seed,
        revision=pinned_revision,
        rows_by_split=rows_by_split,
        bigcode_version=bigcode_version,
        **options,
    )

    _assert_disjoint(bundle)
    return bundle


__all__ = ["ALIASES", "REGISTRY", "Dataset", "DatasetBundle", "Example", "load_dataset_bundle"]
