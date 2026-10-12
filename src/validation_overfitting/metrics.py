"""Compatibility shim; metrics now live in :mod:`validation_overfitting.evaluation.metrics`."""

from __future__ import annotations

from .evaluation.metrics import FARSummary, accuracy, false_acceptance_rate, validation_test_gain_gap

__all__ = ["FARSummary", "accuracy", "false_acceptance_rate", "validation_test_gain_gap"]
