"""Seeded split construction, deduplication, and per-run subsets.

Every function here is deterministic given its seed, so a run's splits and
subsets can be rebuilt exactly from its manifest.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from random import Random
import random
import re
from typing import Mapping, Sequence

from .base import DatasetBundle, Example


def _shuffle(examples: Sequence[Example], seed: int) -> list[Example]:
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    return shuffled


def _stratified_fixed_test_70_15_15(
    examples: Sequence[Example], *, split_seed: int, seed: int
) -> tuple[tuple[Example, ...], ...]:
    """Stratified 70/15/15 split whose test set depends only on ``split_seed``.

    Test takes 15% of the examples, spread over categories by largest-remainder
    quotas, from an order seeded by ``split_seed`` alone. Validation and train
    then split the remainder the same way, seeded by ``seed``. Every run seed
    therefore shares one test set while train and validation vary per seed.
    """

    n = round(len(examples) * 0.15)
    return _stratified_fixed_test(examples, split_seed, seed, n, n)


def _stratified_fixed_test(examples, split_seed, seed, n_test, n_val):
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        groups[example.category or ""].append(example)
    total = len(examples)
    if min(total - n_test - n_val, n_val, n_test) <= 0:
        raise ValueError("dataset needs enough rows for nonempty stratified splits")
    by_id = {category: sorted(group, key=lambda example: example.id) for category, group in sorted(groups.items())}
    test_order = {category: _shuffle(group, _category_seed(split_seed, category)) for category, group in by_id.items()}
    test_quotas = _proportional_quotas({k: len(v) for k, v in by_id.items()}, n_test)
    test: list[Example] = []
    remaining: dict[str, list[Example]] = {}
    for category, group in test_order.items():
        test.extend(group[: test_quotas[category]])
        remaining[category] = sorted(group[test_quotas[category]:], key=lambda example: example.id)
    run_order = {category: _shuffle(group, _category_seed(seed, category)) for category, group in remaining.items()}
    val_quotas = _proportional_quotas({k: len(v) for k, v in run_order.items()}, n_val)
    train: list[Example] = []
    validation: list[Example] = []
    for category, group in run_order.items():
        validation.extend(group[: val_quotas[category]])
        train.extend(group[val_quotas[category]:])
    return tuple(_shuffle(train, seed)), tuple(_shuffle(validation, seed + 1)), tuple(_shuffle(test, split_seed + 2))


def _proportional_quotas(group_sizes: Mapping[str, int], target: int) -> dict[str, int]:
    total = sum(group_sizes.values())
    if not 0 <= target <= total:
        raise ValueError("invalid stratified split target")
    if total == 0:
        return {group: 0 for group in group_sizes}
    ideals = {group: target * size / total for group, size in group_sizes.items()}
    quotas = {group: math.floor(ideal) for group, ideal in ideals.items()}
    remainder = target - sum(quotas.values())
    by_remainder = sorted(group_sizes, key=lambda group: (-(ideals[group] - quotas[group]), group))
    for group in by_remainder[:remainder]:
        quotas[group] += 1
    return quotas


def _category_seed(seed: int, category: str) -> int:
    digest = hashlib.sha256(f"{seed}:{category}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _assert_disjoint(bundle: DatasetBundle) -> None:
    seen_ids: dict[str, str] = {}
    seen_tasks: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        for example in getattr(bundle, split):
            if example.id in seen_ids:
                raise ValueError(f"duplicate example ID {example.id!r} in {seen_ids[example.id]} and {split}")
            seen_ids[example.id] = split
            normalized_task = re.sub(r"\s+", " ", example.task).strip()
            other_split = seen_tasks.get(normalized_task)
            if other_split is not None and other_split != split:
                raise ValueError(f"task text appears in both {other_split} and {split}: {example.id}")
            seen_tasks[normalized_task] = split


def _normalize_task(task: str) -> str:
    return re.sub(r"\s+", " ", task).strip()


def validation_subset(examples: Sequence[Example], fraction: float, seed: int) -> tuple[Example, ...]:
    """Return a prefix of one seeded order, making subset sizes nested."""

    if not examples:
        raise ValueError("Validation pool is empty")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    ordered = sorted(examples, key=lambda example: example.id)
    Random(seed).shuffle(ordered)
    return tuple(ordered[: max(1, math.ceil(len(ordered) * fraction))])


def training_subset(
    examples: Sequence[Example],
    size: int | None,
    *,
    seed: int,
    epoch: int,
    mode: str = "fixed",
) -> tuple[Example, ...]:
    """Return the training examples used in one epoch.

    ``size=None`` (or a size covering the whole split) keeps every example in
    its original order. Otherwise a seeded sample is drawn from the split
    sorted by ID: ``fixed`` reuses one sample for every epoch, ``per_epoch``
    draws a new one each epoch. Retries of an epoch get the same sample.
    """

    if size is None or size >= len(examples):
        return tuple(examples)
    if size < 1:
        raise ValueError("training subset size must be positive")
    if mode not in {"fixed", "per_epoch"}:
        raise ValueError("mode must be 'fixed' or 'per_epoch'")
    ordered = sorted(examples, key=lambda example: example.id)
    key = f"train-sample:{seed}" if mode == "fixed" else f"train-sample:{seed}:epoch:{epoch}"
    return tuple(Random(key).sample(ordered, size))


def _ids_hash(examples: Sequence[Example]) -> str:
    payload = json.dumps(sorted(example.id for example in examples), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def candidate_test_subset(test: Sequence[Example], size: int | str, split_seed: int) -> tuple[Example, ...]:
    """The fixed test subset every candidate is scored on (recorded, never used for selection).

    ``size`` 0 gives no subset and ``"all"`` (or a size covering the split)
    the whole test split. Otherwise questions are drawn per level (the part of
    the category before ``/``) by largest-remainder quotas, in an order seeded
    by ``split_seed`` alone, so every run seed shares the subset. The subset
    keeps the test split's order.
    """

    if size == "all":
        return tuple(test)
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("candidate test subset size must be a nonnegative integer or 'all'")
    if size == 0:
        return ()
    if size >= len(test):
        return tuple(test)
    levels: dict[str, list[Example]] = defaultdict(list)
    for example in test:
        levels[(example.category or "").split("/")[0]].append(example)
    quotas = _proportional_quotas({level: len(group) for level, group in levels.items()}, size)
    chosen: set[str] = set()
    for level, group in sorted(levels.items()):
        ordered = _shuffle(sorted(group, key=lambda example: example.id), _category_seed(split_seed, f"candidate-test:{level}"))
        chosen.update(example.id for example in ordered[: quotas[level]])
    return tuple(example for example in test if example.id in chosen)


def harp_plateau_split(examples, split_seed, seed):
    """Allocate global seats first, then apply level/subject quotas within each draw."""
    seats = {"train": 75, "active": 10, "reserve": 5, "test": 10}
    # Hamilton apportionment for an arbitrary pool size (ties by split name).
    n = len(examples)
    counts = {key: n * weight // 100 for key, weight in seats.items()}
    order = sorted(seats, key=lambda key: (-(n * seats[key] % 100), key))
    for key in order[:n - sum(counts.values())]:
        counts[key] += 1
    if min(counts.values()) == 0:
        raise ValueError("HARP plateau experiment needs four nonempty splits")
    train, pool, test = _stratified_fixed_test(
        examples, split_seed, seed, counts["test"], counts["active"] + counts["reserve"])
    groups = defaultdict(list)
    for ex in pool:
        groups[ex.category].append(ex)
    quotas = _proportional_quotas({key: len(group) for key, group in groups.items()}, counts["reserve"])
    reserve_ids = {ex.id for key, group in groups.items() for ex in group[:quotas[key]]}
    return train, tuple(ex for ex in pool if ex.id not in reserve_ids), tuple(
        ex for ex in pool if ex.id in reserve_ids), test
