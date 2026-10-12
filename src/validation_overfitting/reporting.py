"""Compatibility shim; run artifacts, plots and tables now live in :mod:`validation_overfitting.results`."""

from __future__ import annotations

from .results.plots import _matplotlib, _run_label, generate_comparison_plots, generate_run_plots
from .results.store import RunStore, _baseline, _epoch_rows
from .results.tables import write_summary_csv
from .utils.hashing import _file_slug, _safe_token
from .utils.io import _atomic_write, _json_bytes, _load_jsonl, _save_immutable_bytes, _save_immutable_json

__all__ = [
    "RunStore",
    "generate_comparison_plots",
    "generate_run_plots",
    "write_summary_csv",
    "_atomic_write",
    "_baseline",
    "_epoch_rows",
    "_file_slug",
    "_json_bytes",
    "_load_jsonl",
    "_matplotlib",
    "_run_label",
    "_safe_token",
    "_save_immutable_bytes",
    "_save_immutable_json",
]
