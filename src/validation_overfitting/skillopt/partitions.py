"""Deterministic, disjoint validation partitions for SkillOpt."""

from __future__ import annotations

from collections import defaultdict
from random import Random
from typing import Sequence

from ..datasets.base import Example


def stratified_partitions(
    examples: Sequence[Example], count: int, seed: int,
) -> tuple[tuple[Example, ...], ...]:
    if not 1 <= count <= len(examples):
        raise ValueError(f"Cannot divide {len(examples)} validation items into {count} nonempty partitions")
    strata: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        strata[example.category or ""].append(example)

    partitions: list[list[Example]] = [[] for _ in range(count)]
    offset = 0
    for category, stratum in sorted(strata.items()):
        ordered = sorted(stratum, key=lambda example: example.id)
        Random(f"validation-partition:{seed}:{category}").shuffle(ordered)
        # Continue the round robin across strata to balance both each stratum
        # and the total partition sizes, even when many strata are small.
        for index, example in enumerate(ordered, start=offset):
            partitions[index % count].append(example)
        offset += len(ordered)
    for index, partition in enumerate(partitions, start=1):
        Random(f"validation-partition-order:{seed}:{index}").shuffle(partition)
    return tuple(tuple(partition) for partition in partitions)


def partition_for_epoch(epoch: int, count: int) -> int:
    return (epoch - 1) % count + 1


def selection_cache_key(skill_digest: str, partition: int | None, *, epoch: int | None = None) -> str:
    if partition is None:
        return skill_digest
    if epoch is not None and epoch != partition:
        return f"partition_{partition}:epoch_{epoch}:{skill_digest}"
    return f"partition_{partition}:{skill_digest}"
