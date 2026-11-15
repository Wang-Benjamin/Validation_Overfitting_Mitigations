"""Fixed validation partitions and paired correctness for SkillOpt selection."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence


HOLDOUT_STRATEGIES = ("majority", "majority_pooled")


class HoldoutEnsemble:
    def __init__(self, example_ids: Sequence[str], count: int, *,
                 strategy: str = "majority", strata: Sequence[str] | None = None) -> None:
        if not 2 <= count <= len(example_ids):
            raise ValueError("The validation subset needs at least one example per holdout")
        if strategy not in HOLDOUT_STRATEGIES:
            raise ValueError(f"Unknown validation holdout strategy: {strategy}")
        self.strategy = strategy
        self.required_votes = count // 2 + 1
        self._example_indices = {example_id: index for index, example_id in enumerate(example_ids)}
        if len(self._example_indices) != len(example_ids):
            raise ValueError("Validation holdouts require unique example IDs")
        partition_order = list(example_ids)
        if strategy == "majority_pooled":
            if strata is None or len(strata) != len(example_ids):
                raise ValueError("Stratified holdouts require one stratum per validation example")
            groups: dict[str, list[str]] = defaultdict(list)
            for example_id, stratum in zip(example_ids, strata):
                groups[stratum].append(example_id)
            # Preserve the seeded order within each stratum. Continuing the
            # round-robin across strata balances total sizes and every stratum
            # to within one item, including strata smaller than the fold count.
            partition_order = [example_id for stratum in sorted(groups) for example_id in groups[stratum]]
        self.partitions = tuple(tuple(partition_order[index::count]) for index in range(count))

    def score(self, rollouts: Sequence[dict]) -> dict:
        """Cache per-item correctness, aligned by ID, and per-holdout accuracy."""
        outcomes = {row["example_id"]: row["hard"] for row in rollouts}
        if (len(outcomes) != len(rollouts) or outcomes.keys() != self._example_indices.keys()
                or any(value not in (0, 1) for value in outcomes.values())):
            raise ValueError("Expected exactly one binary grade for every validation item")
        correct = [index for example_id, index in self._example_indices.items() if outcomes[example_id]]
        return {
            "correct_indices": correct,
            "holdout_accuracies": [
                sum(outcomes[example_id] for example_id in partition) / len(partition)
                for partition in self.partitions
            ],
        }

    def compare(self, incumbent: dict, candidate: dict) -> dict:
        previous = incumbent["holdout_accuracies"]
        proposed = candidate["holdout_accuracies"]
        votes = sum(new > old for old, new in zip(previous, proposed))
        decision = {
            "previous_holdout_accuracies": previous,
            "candidate_holdout_accuracies": proposed,
            "improved_holdouts": votes,
        }
        accepted = votes >= self.required_votes
        if self.strategy == "majority_pooled":
            net_correct = len(candidate["correct_indices"]) - len(incumbent["correct_indices"])
            decision["candidate_validation_correct_delta"] = net_correct
            accepted = accepted and net_correct > 0
        decision["validation_gate_passed"] = accepted
        if accepted:
            solved = set(incumbent["correct_indices"])
            proposed_solved = set(candidate["correct_indices"])
            losses = len(solved - proposed_solved)
            decision.update(
                validation_wins=len(proposed_solved - solved),
                regression_numerator=losses,
                regression_denominator=len(solved),
                regression_rate=losses / len(solved) if solved else 0.0,
            )
        return decision
