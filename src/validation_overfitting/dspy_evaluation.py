"""Compatibility shim; evaluation now lives in :mod:`validation_overfitting.evaluation.evaluate`."""

from __future__ import annotations

from .evaluation.evaluate import SkillBoundSolver, _num_threads, evaluate_with_dspy

__all__ = ["SkillBoundSolver", "_num_threads", "evaluate_with_dspy"]
