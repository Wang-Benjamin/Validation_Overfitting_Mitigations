"""Compatibility shim; the selection loop now lives in :mod:`validation_overfitting.optimization.loop`."""

from __future__ import annotations

from .datasets.splits import _ids_hash, training_subset, validation_subset
from .evaluation.evaluate import _evaluate
from .optimization.loop import ProposerProtocol, RunSpec, SolverProtocol, _completed_epochs, run_experiment
from .optimization.proposer import _candidate_texts

__all__ = [
    "ProposerProtocol",
    "RunSpec",
    "SolverProtocol",
    "_candidate_texts",
    "_completed_epochs",
    "_evaluate",
    "_ids_hash",
    "run_experiment",
    "training_subset",
    "validation_subset",
]
