"""Durable per-run artifacts.

Each run owns one directory. JSON and JSONL files are written by atomic
replacement so a resumed run sees only completed artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..utils.hashing import _safe_token
from ..utils.io import (
    _atomic_write,
    _json_bytes,
    _load_jsonl,
    _save_immutable_bytes,
    _save_immutable_json,
)


class RunStore:
    """Read and write one run's reproducible artifact directory.

    ``history.jsonl`` contains chronological baseline, epoch-attempt,
    candidate, and completed-epoch records. Completed-epoch events are the
    durable checkpoint boundary used by ``last_completed_epoch``.
    """

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.run_dir / "history.jsonl"

    def save_config(self, config: Mapping[str, Any]) -> Path:
        return _save_immutable_json(self.run_dir / "config.json", config)

    def load_config(self) -> dict[str, Any] | None:
        path = self.run_dir / "config.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save_manifest(self, manifest: Mapping[str, Any]) -> Path:
        """Save split IDs, hashes, versions, and baseline metrics separately."""

        return _save_immutable_json(self.run_dir / "manifest.json", manifest)

    def load_manifest(self) -> dict[str, Any] | None:
        path = self.run_dir / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save_baseline(self, baseline: Mapping[str, Any]) -> Path:
        """Save the baseline metrics as an immutable, easy-to-find artifact."""

        return _save_immutable_json(self.run_dir / "baseline.json", baseline)

    def load_baseline(self) -> dict[str, Any] | None:
        path = self.run_dir / "baseline.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def append_event(self, record: Mapping[str, Any]) -> Path:
        if not isinstance(record, Mapping):
            raise TypeError("Event must be a mapping")
        if "record_type" not in record:
            raise ValueError("Event needs record_type")
        # Runs have a single writer. Replacing the complete, small event log
        # avoids a torn final JSON line after an interrupted append.
        existing = self.history_path.read_bytes() if self.history_path.exists() else b""
        return _atomic_write(self.history_path, existing + _json_bytes(dict(record)))

    def load_history(self) -> list[dict[str, Any]]:
        return _load_jsonl(self.history_path)

    def last_completed_epoch(self) -> int | None:
        epochs = [
            int(row["epoch"])
            for row in self.load_history()
            if row.get("record_type") == "epoch" and "epoch" in row
        ]
        return max(epochs) if epochs else None

    def save_skill(self, version: int | str, text: str, attempt: int = 0) -> Path:
        name = f"skill_{_safe_token(version)}{self._attempt_suffix(attempt)}.md"
        path = self.run_dir / "skills" / name
        return _save_immutable_bytes(path, text.encode("utf-8"))

    def load_skill(self, version: int | str, attempt: int = 0) -> str:
        path = self.run_dir / "skills" / f"skill_{_safe_token(version)}{self._attempt_suffix(attempt)}.md"
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _attempt_suffix(attempt: int) -> str:
        if not isinstance(attempt, int) or attempt < 0:
            raise ValueError("attempt must be a nonnegative integer")
        return f"_attempt_{attempt:02d}" if attempt else ""

    def save_predictions(
        self,
        split: str,
        epoch: int,
        records: Iterable[Mapping[str, Any]],
        candidate_index: int | None = None,
        attempt: int = 0,
    ) -> Path:
        split = _safe_token(split)
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        name = f"{split}_epoch_{epoch:03d}"
        if candidate_index is not None:
            if not isinstance(candidate_index, int) or candidate_index < 0:
                raise ValueError("candidate_index must be nonnegative")
            name += f"_candidate_{candidate_index:02d}"
        name += self._attempt_suffix(attempt)
        data = b"".join(_json_bytes(dict(record)) for record in records)
        path = self.run_dir / "predictions" / f"{name}.jsonl"
        return _atomic_write(path, data) if epoch == 0 else _save_immutable_bytes(path, data)

    def load_predictions(
        self, split: str, epoch: int, candidate_index: int | None = None, attempt: int = 0
    ) -> list[dict[str, Any]]:
        split = _safe_token(split)
        name = f"{split}_epoch_{epoch:03d}"
        if candidate_index is not None:
            name += f"_candidate_{candidate_index:02d}"
        name += self._attempt_suffix(attempt)
        return _load_jsonl(self.run_dir / "predictions" / f"{name}.jsonl")

    def save_candidate(
        self,
        epoch: int,
        index: int,
        skill: str,
        score: float | None,
        predictions: Iterable[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        attempt: int = 0,
    ) -> dict[str, Any]:
        if not isinstance(epoch, int) or epoch < 1:
            raise ValueError("Candidate epoch must be positive")
        if not isinstance(index, int) or index < 0:
            raise ValueError("Candidate index must be nonnegative")
        suffix = self._attempt_suffix(attempt)
        stem = f"epoch_{epoch:03d}_candidate_{index:02d}{suffix}"
        reserved = {
            "record_type", "epoch", "attempt", "candidate_index", "validation_accuracy",
            "skill_path", "predictions_path", "validation_example_count",
        }
        if metadata and reserved.intersection(metadata):
            raise ValueError(
                f"Candidate metadata would overwrite reserved keys: {sorted(reserved.intersection(metadata))}"
            )
        skill_path = _save_immutable_bytes(
            self.run_dir / "candidates" / f"{stem}.md", skill.encode("utf-8")
        )
        event: dict[str, Any] = {
            "record_type": "candidate",
            "epoch": epoch,
            "attempt": attempt,
            "candidate_index": index,
            "validation_accuracy": score,
            "skill_path": str(skill_path.relative_to(self.run_dir)),
        }
        if predictions is not None:
            prediction_records = list(predictions)
            prediction_path = self.save_predictions(
                "validation", epoch, prediction_records, candidate_index=index, attempt=attempt
            )
            event["predictions_path"] = str(prediction_path.relative_to(self.run_dir))
            event["validation_example_count"] = len(prediction_records)
        if metadata:
            event.update(dict(metadata))
        _save_immutable_json(self.run_dir / "candidates" / f"{stem}.json", event)
        existing = [
            row for row in self.load_history()
            if row.get("record_type") == "candidate"
            and int(row.get("epoch", -1)) == epoch
            and int(row.get("attempt", 0)) == attempt
            and int(row.get("candidate_index", -1)) == index
        ]
        if existing:
            if len(existing) != 1 or existing[0] != event:
                raise ValueError(f"Conflicting candidate event for epoch {epoch}, attempt {attempt}, index {index}")
            return event
        self.append_event(event)
        return event

    def reconcile_candidate_events(self) -> int:
        """Recover candidate events whose artifact committed before history append."""

        recovered = 0
        known = {
            (int(row["epoch"]), int(row.get("attempt", 0)), int(row["candidate_index"]))
            for row in self.load_history()
            if row.get("record_type") == "candidate"
        }
        for path in sorted((self.run_dir / "candidates").glob("epoch_*_candidate_*.json")):
            event = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(event, dict) or event.get("record_type") != "candidate":
                raise ValueError(f"Invalid candidate artifact: {path}")
            key = (int(event["epoch"]), int(event.get("attempt", 0)), int(event["candidate_index"]))
            if key in known:
                continue
            for artifact_key in ("skill_path", "predictions_path"):
                relative = event.get(artifact_key)
                if relative and not (self.run_dir / relative).exists():
                    raise ValueError(f"Missing candidate {artifact_key} for {path}")
            self.append_event(event)
            known.add(key)
            recovered += 1
        return recovered


def _epoch_rows(store: RunStore) -> list[dict[str, Any]]:
    rows = [row for row in store.load_history() if row.get("record_type") == "epoch"]
    return sorted(rows, key=lambda row: int(row["epoch"]))


def _baseline(store: RunStore) -> dict[str, Any] | None:
    rows = [row for row in store.load_history() if row.get("record_type") == "baseline"]
    if rows:
        return rows[-1]
    baseline_file = store.load_baseline()
    if baseline_file is not None:
        return baseline_file
    manifest = store.load_manifest() or {}
    baseline = manifest.get("baseline")
    return baseline if isinstance(baseline, dict) else None
