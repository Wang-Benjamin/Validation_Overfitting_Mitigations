"""Compatibility shim; the solver lives in :mod:`validation_overfitting.llm` and the proposer in
:mod:`validation_overfitting.optimization`."""

from __future__ import annotations

from .llm.client import _predictor, _read_output, _require_dspy, make_dspy_lm
from .llm.solver import _DOMAIN_ALIASES, _DOMAIN_INSTRUCTIONS, Solver, _domain_instruction, _solver_program
from .optimization.feedback import _feedback_chunks, _training_record_json
from .optimization.prompts import (
    _DUPLICATE_RETRY_NOTE,
    _MAX_SUMMARY_COMPRESSIONS,
    _PROPOSAL_INSTRUCTIONS,
    _SOLVER_INSTRUCTIONS,
    _SUMMARY_COMPRESSION_REQUEST,
    _SUMMARY_INSTRUCTIONS,
)
from .optimization.proposer import SkillProposer, _run_proposal, _skill_proposer_program

__all__ = [
    "SkillProposer",
    "Solver",
    "make_dspy_lm",
    "_DOMAIN_ALIASES",
    "_DOMAIN_INSTRUCTIONS",
    "_DUPLICATE_RETRY_NOTE",
    "_MAX_SUMMARY_COMPRESSIONS",
    "_PROPOSAL_INSTRUCTIONS",
    "_SOLVER_INSTRUCTIONS",
    "_SUMMARY_COMPRESSION_REQUEST",
    "_SUMMARY_INSTRUCTIONS",
    "_domain_instruction",
    "_feedback_chunks",
    "_predictor",
    "_read_output",
    "_require_dspy",
    "_run_proposal",
    "_skill_proposer_program",
    "_solver_program",
    "_training_record_json",
]
