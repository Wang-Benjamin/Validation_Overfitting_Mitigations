from collections import Counter

import pytest

from validation_overfitting.datasets.base import Example
from validation_overfitting.skillopt.partitions import stratified_partitions


def test_stratified_partitions_are_balanced_disjoint_and_seeded():
    examples = tuple(
        Example(id=f"{category}-{index}", domain="harp", task=f"{category} {index}",
                grading_payload={}, category=category)
        for category, size in (("algebra", 11), ("geometry", 6), ("counting", 2))
        for index in range(size)
    )
    partitions = stratified_partitions(examples, 4, seed=2)
    assert partitions == stratified_partitions(tuple(reversed(examples)), 4, seed=2)
    assert partitions != stratified_partitions(examples, 4, seed=3)
    assert sorted(map(len, partitions)) == [4, 5, 5, 5]
    assert Counter(example.id for partition in partitions for example in partition) == Counter(
        example.id for example in examples
    )
    strata = [Counter(example.category for example in partition) for partition in partitions]
    for category in ("algebra", "geometry", "counting"):
        counts = [partition[category] for partition in strata]
        assert max(counts) - min(counts) <= 1
    with pytest.raises(ValueError, match="nonempty partitions"):
        stratified_partitions(examples, 20, seed=2)
