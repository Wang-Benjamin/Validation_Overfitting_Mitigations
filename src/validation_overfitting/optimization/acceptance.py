"""Acceptance rules: which candidate, if any, replaces the incumbent skill.

A rule sees only validation accuracies (the candidates' and the incumbent's);
no test-split score ever reaches it. Its name is the ``<method>`` folder of
the runs that use it (``greedy``, ``threshold_0p01``, ...).

- ``greedy``: accept the best candidate if it is strictly better than the
  incumbent (the original protocol).
- ``threshold``: accept the best candidate only if it beats the incumbent by
  at least ``min_gain`` (e.g. 0.01).

TODO, not implemented until the protocols are confirmed:
- ``fresh_validation``: score the winning candidate on a fresh validation
  sample before accepting it, so the acceptance test does not reuse the
  questions that picked the winner.
- ``thresholdout``: answer each acceptance query through a noisy holdout
  comparison (Dwork et al., 2015), limiting how much the repeated reuse of
  one validation set can overfit it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

RULES = ("greedy", "threshold")
TODO_RULES = ("fresh_validation", "thresholdout")


@dataclass(frozen=True)
class Decision:
    best_index: int
    accepted: bool


@dataclass(frozen=True)
class AcceptanceRule:
    rule: str = "greedy"
    min_gain: float = 0.0

    def __post_init__(self) -> None:
        if self.rule in TODO_RULES:
            raise NotImplementedError(
                f"acceptance rule {self.rule!r} is a documented TODO (see optimization/acceptance.py); "
                "confirm its protocol before using it"
            )
        if self.rule not in RULES:
            raise ValueError(f"acceptance rule must be one of {RULES}")
        if self.rule == "threshold" and not self.min_gain > 0:
            raise ValueError("the threshold rule needs min_gain > 0")
        if self.rule == "greedy" and self.min_gain != 0:
            raise ValueError("the greedy rule takes no min_gain")

    @property
    def method(self) -> str:
        """The ``<method>`` folder name: ``greedy``, or e.g. ``threshold_0p01`` (``p`` for the decimal point)."""

        return self.rule if self.rule == "greedy" else f"{self.rule}_{self.min_gain:g}".replace(".", "p")

    def decide(self, candidate_validation: Sequence[float], incumbent_validation: float) -> Decision:
        """Pick the best candidate (the first on ties) and decide whether it replaces the incumbent."""

        if not candidate_validation:
            raise ValueError("no candidates to decide on")
        best = max(range(len(candidate_validation)), key=candidate_validation.__getitem__)
        gain = candidate_validation[best] - incumbent_validation
        if self.rule == "greedy":
            return Decision(best, gain > 0)
        # A tiny tolerance keeps e.g. 0.53 - 0.52 >= 0.01 true despite rounding.
        return Decision(best, gain > 0 and gain >= self.min_gain - 1e-12)


GREEDY = AcceptanceRule()
