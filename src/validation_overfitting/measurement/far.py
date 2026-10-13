"""Reference values for the false acceptance rate (FAR), from saved answers only.

- ``far_if_real``: for an accepted epoch, the probability that test accuracy
  does not rise if the new skill's true effect equals its validation gain.
  The paired per-question test differences (new minus old correctness) are
  shifted to have that mean, and a bootstrap over test questions gives the
  share of resampled mean differences at or below zero. It is the FAR to
  expect from test-set noise alone if validation gains were real.
- ``far_if_placebo``: the FAR of placebo acceptances (see placebo.py): of
  the fractions where the best placebo would be accepted, the share whose
  test accuracy did not rise.
- the observed FAR next to both, all with bootstrap 95% intervals over the
  accepted events.

The bootstrap uses a fixed random seed, so the values are reproducible.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

RESAMPLES = 2000
RANDOM_SEED = 0


def far_if_real(
    previous: Mapping[str, bool],
    current: Mapping[str, bool],
    validation_gain: float,
    *,
    resamples: int = RESAMPLES,
    seed: int = RANDOM_SEED,
) -> float | None:
    """Probability that test accuracy does not rise when the true effect equals ``validation_gain``."""

    common = sorted(set(previous) & set(current))
    if not common:
        return None
    differences = np.array([int(current[q]) - int(previous[q]) for q in common], dtype=float)
    shifted = differences - differences.mean() + validation_gain
    rng = np.random.default_rng(seed)
    means = shifted[rng.integers(0, len(shifted), size=(resamples, len(shifted)))].mean(axis=1)
    return float((means <= 0).mean())


def mean_with_ci(
    values: Sequence[float], *, resamples: int = RESAMPLES, seed: int = RANDOM_SEED
) -> dict[str, Any]:
    """Mean of ``values`` with a percentile bootstrap 95% interval (None without values)."""

    if not values:
        return {"value": None, "ci95": None, "n": 0}
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), size=(resamples, len(array)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"value": float(array.mean()), "ci95": [float(low), float(high)], "n": int(len(array))}


def far_references(
    accepted_events: Sequence[Mapping[str, Any]], placebo_entries: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Observed FAR, far_if_real and far_if_placebo for one validation fraction.

    ``accepted_events`` hold ``test_did_not_rise`` and ``far_if_real`` per
    accepted epoch; ``placebo_entries`` are the fraction's placebo results.
    """

    real = [event["far_if_real"] for event in accepted_events if event.get("far_if_real") is not None]
    placebo = [float(entry["test_did_not_rise"]) for entry in placebo_entries if entry.get("accepted")]
    return {
        "observed_far": mean_with_ci([float(event["test_did_not_rise"]) for event in accepted_events]),
        "far_if_real": mean_with_ci(real),
        "far_if_placebo": mean_with_ci(placebo),
        "placebo_runs": len(placebo_entries),
        "bootstrap": {"resamples": RESAMPLES, "random_seed": RANDOM_SEED},
    }
