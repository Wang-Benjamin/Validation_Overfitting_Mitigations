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
