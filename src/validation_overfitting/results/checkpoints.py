"""Resumable state inside one stage of a run (an epoch, or the baseline).

A stage folder ``checkpoints/<stage>/`` holds one answer log per evaluation
pass (``<pass>.answers.jsonl``), the proposer's summary state
(``summary.json``), the v3 error tags (``error_tags.jsonl``), per-slot proposal
progress (``proposal.json``), and the final
candidate texts (``candidates.json``), saved before any candidate is scored.
Every attempt at the stage shares the folder; it is deleted only after the
stage's history event is written.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from ..utils.io import _save_immutable_json


class StageCheckpoint:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def answers(self, name: str) -> Path:
        return self.directory / f"{name}.answers.jsonl"

    @property
    def summary_state(self) -> Path:
        return self.directory / "summary.json"

    @property
    def error_tags(self) -> Path:
        return self.directory / "error_tags.jsonl"

    @property
    def proposal_state(self) -> Path:
        return self.directory / "proposal.json"

    @property
    def candidates_path(self) -> Path:
        return self.directory / "candidates.json"

    def load_candidates(self) -> list[str] | None:
        if not self.candidates_path.exists():
            return None
        return list(json.loads(self.candidates_path.read_text(encoding="utf-8"))["candidates"])

    def load_candidate_metadata(self) -> list[dict] | None:
        """Per-candidate proposer metadata (v3 targets), or None when none was saved."""

        if not self.candidates_path.exists():
            return None
        metadata = json.loads(self.candidates_path.read_text(encoding="utf-8")).get("metadata")
        return None if metadata is None else [dict(item) for item in metadata]

    def save_candidates(self, candidates: list[str], metadata: list[dict] | None = None) -> None:
        payload: dict = {"candidates": list(candidates)}
        if metadata is not None:
            if len(metadata) != len(candidates):
                raise ValueError("candidate metadata must have one entry per candidate")
            payload["metadata"] = [dict(item) for item in metadata]
        _save_immutable_json(self.candidates_path, payload)

    def files(self) -> list[str]:
        if not self.directory.is_dir():
            return []
        return sorted(path.name for path in self.directory.iterdir() if path.is_file())

    def remove(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)
