"""Fixed validation partitions and paired correctness for SkillOpt selection."""

from __future__ import annotations

from typing import Sequence


class HoldoutEnsemble:
    def __init__(self, example_ids: Sequence[str], count: int) -> None:
        # The validation subset is already in seeded random order. Deal it
        # round-robin to keep both the rollout order and near-equal fold sizes.
        if not 2 <= count <= len(example_ids):
            raise ValueError("The validation subset needs at least one example per holdout")
        self.partitions = tuple(tuple(example_ids[index::count]) for index in range(count))
        self.required_votes = count // 2 + 1
        self._example_indices = {example_id: index for index, example_id in enumerate(example_ids)}
        if len(self._example_indices) != len(example_ids):
            raise ValueError("Validation holdouts require unique example IDs")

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
        if votes >= self.required_votes:
            solved = set(incumbent["correct_indices"])
            losses = len(solved.difference(candidate["correct_indices"]))
            decision.update(
                regression_numerator=losses,
                regression_denominator=len(solved),
                regression_rate=losses / len(solved) if solved else 0.0,
            )
        return decision
