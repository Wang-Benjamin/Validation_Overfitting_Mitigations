"""Small, explicit metrics for the skill-selection experiment.

The helpers deliberately do not turn missing evaluations into incorrect answers:
an infrastructure failure must be handled by the caller before calculating a
metric.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from math import isfinite
import statistics
from typing import Any, Iterable, Mapping


def accuracy(correctness: Iterable[bool | int]) -> float | None:
    """Return the fraction of correct examples, or ``None`` for no examples.

    Only booleans and integer 0/1 labels are accepted. In particular, ``None``
    cannot quietly count as an incorrect prediction after a grading failure.
    """

    total = 0
    correct = 0
    for value in correctness:
        if not isinstance(value, (bool, int)) or value not in (False, True, 0, 1):
            raise ValueError(f"Correctness must be bool or integer 0/1, got {value!r}")
        total += 1
        correct += int(value)
    return correct / total if total else None


@dataclass(frozen=True)
class FARSummary:
    """False-acceptance rate and its counts.

    A false acceptance is an accepted skill update with zero or negative test
    accuracy change. The rate is undefined when nothing has been accepted.
    """

    numerator: int
    denominator: int
    rate: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return asdict(self)


def false_acceptance_rate(
    updates: Iterable[float | Mapping[str, Any]],
) -> FARSummary:
    """Calculate FAR from accepted test deltas or update records.

    A numeric item represents one accepted update's test-accuracy delta. A
    mapping may contain ``accepted`` and must contain ``test_delta`` for an
    accepted update. Rejected mappings are ignored. This supports both a
    runner's event stream and a direct list of deltas.
    """

    numerator = 0
    denominator = 0
    for update in updates:
        if isinstance(update, Mapping):
            if not update.get("accepted", False):
                continue
            delta = update.get("test_delta")
            if delta is None and all(
                key in update for key in ("test_accuracy", "previous_test_accuracy")
            ):
                delta = update["test_accuracy"] - update["previous_test_accuracy"]
        else:
            delta = update
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise ValueError("Each accepted update needs a numeric test_delta")
        if not isfinite(float(delta)):
            raise ValueError("test_delta must be finite")
        denominator += 1
        numerator += delta <= 0
    return FARSummary(
        numerator=numerator,
        denominator=denominator,
        rate=numerator / denominator if denominator else None,
    )


def validation_test_gain_gap(
    validation_accuracy: float,
    test_accuracy: float,
    baseline_validation_accuracy: float,
    baseline_test_accuracy: float,
) -> float:
    """Return validation gain minus test gain relative to a run's baseline."""

    values = (
        validation_accuracy,
        test_accuracy,
        baseline_validation_accuracy,
        baseline_test_accuracy,
    )
    if any(not isinstance(value, (int, float)) or not isfinite(value) for value in values):
        raise ValueError("Accuracy values must be finite numbers")
    return (validation_accuracy - baseline_validation_accuracy) - (
        test_accuracy - baseline_test_accuracy
    )


def mean_std(values: Iterable[float | int | None]) -> dict[str, float | int | None]:
    """Mean and sample standard deviation of the defined values (std is None for fewer than two)."""

    defined = [float(value) for value in values if value is not None]
    if not defined:
        return {"mean": None, "std": None, "n": 0}
    std = statistics.stdev(defined) if len(defined) > 1 else None
    return {"mean": statistics.fmean(defined), "std": std, "n": len(defined)}


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman(x: Iterable[float], y: Iterable[float]) -> float | None:
    """Spearman rank correlation with average ranks for ties; None if undefined."""

    xs, ys = [float(value) for value in x], [float(value) for value in y]
    if len(xs) != len(ys):
        raise ValueError("x and y must have equal lengths")
    if len(xs) < 2 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    rx, ry = _average_ranks(xs), _average_ranks(ys)
    mean_x, mean_y = statistics.fmean(rx), statistics.fmean(ry)
    covariance = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    spread = math.sqrt(sum((a - mean_x) ** 2 for a in rx) * sum((b - mean_y) ** 2 for b in ry))
    return covariance / spread


def rank_of(values: list[float], index: int) -> float:
    """Rank of ``values[index]`` with 1 for the highest value; ties share their average rank."""

    higher = sum(value > values[index] for value in values)
    tied = sum(value == values[index] for value in values)
    return higher + (tied + 1) / 2


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs.

    ``gained`` counts questions the new skill answers correctly and the old
    one does not; ``lost`` the reverse. Under no difference, each discordant
    pair is a fair coin flip, so the p-value is twice the smaller binomial tail.
    """

    if gained < 0 or lost < 0:
        raise ValueError("discordant counts must be nonnegative")
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)
