"""Partition balance and the two independent requirements of the pooled gate."""

from collections import Counter
from random import Random

import pytest

from validation_overfitting.skillopt.holdouts import HoldoutEnsemble


def test_stratified_holdouts_balance_rare_strata_and_total_sizes():
    strata_by_id = {
        f"{category}/{index}": category
        for category, size in (("level_1/algebra", 137), ("level_2/geometry", 304),
                               ("level_3/algebra", 322), ("level_4/calculus", 2))
        for index in range(size)
    }
    example_ids = list(strata_by_id)
    Random(4).shuffle(example_ids)
    strata = [strata_by_id[example_id] for example_id in example_ids]
    ensemble = HoldoutEnsemble(example_ids, 3, strategy="majority_pooled", strata=strata)

    assert [len(partition) for partition in ensemble.partitions] == [255, 255, 255]
    assert Counter(example_id for partition in ensemble.partitions for example_id in partition) == Counter(example_ids)
    for category in set(strata):
        counts = [sum(strata_by_id[example_id] == category for example_id in partition)
                  for partition in ensemble.partitions]
        assert max(counts) - min(counts) <= 1
    assert ensemble.partitions == HoldoutEnsemble(
        example_ids, 3, strategy="majority_pooled", strata=strata,
    ).partitions


@pytest.mark.parametrize("before,after,votes,accepted", [
    ((1, 1, 3), (2, 2, 0), 2, False),  # Majority improves, pooled accuracy falls.
    ((1, 1, 2), (2, 2, 0), 2, False),  # Majority improves, pooled accuracy ties.
    ((3, 0, 1), (1, 1, 2), 2, False),  # Unweighted fold mean rises, pooled accuracy ties.
    ((1, 1, 2), (2, 2, 1), 2, True),
    ((1, 1, 1), (3, 1, 1), 1, False),  # Pooled accuracy improves on just one holdout.
    ((0, 0, 0), (1, 1, 0), 2, True),
])
def test_pooled_gate_uses_both_votes_and_total_correct(before, after, votes, accepted):
    example_ids = [str(index) for index in range(10)]
    ensemble = HoldoutEnsemble(example_ids, 3, strategy="majority_pooled", strata=["algebra"] * 10)
    # Ten examples give unequal holdout sizes, so the pooled comparison must
    # count items rather than average the three holdout accuracies.
    scores = []
    for correct_counts in (before, after):
        solved = {example_id for partition, count in zip(ensemble.partitions, correct_counts)
                  for example_id in partition[:count]}
        scores.append(ensemble.score([
            {"example_id": example_id, "hard": int(example_id in solved)}
            for example_id in reversed(example_ids)
        ]))
    comparison = ensemble.compare(*scores)
    assert comparison["improved_holdouts"] == votes
    assert comparison["candidate_validation_correct_delta"] == sum(after) - sum(before)
    assert comparison["validation_gate_passed"] is accepted
    if accepted:
        denominator = sum(before)
        losses = sum(max(old - new, 0) for old, new in zip(before, after))
        assert comparison["regression_numerator"] == losses
        assert comparison["validation_wins"] == sum(max(new - old, 0) for old, new in zip(before, after))
        assert comparison["regression_denominator"] == denominator
        assert comparison["regression_rate"] == (losses / denominator if denominator else 0.0)
    else:
        assert "regression_rate" not in comparison
