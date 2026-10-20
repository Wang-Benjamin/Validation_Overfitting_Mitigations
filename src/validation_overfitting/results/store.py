"""Durable per-run artifacts.

Each run owns one directory. JSON and JSONL files are written by atomic
replacement so a resumed run sees only completed artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..datasets.base import DatasetBundle
from ..datasets.splits import _ids_hash
from ..utils.hashing import _safe_token
from .checkpoints import StageCheckpoint
from ..utils.io import (
    _atomic_write,
    _json_bytes,
    _load_jsonl,
    _save_immutable_bytes,
    _save_immutable_json,
)


# Version of the run-folder format. Folders written by older code lack it in
# config.json and must not be resumed: their records follow other rules.
LAYOUT_VERSION = 2


class RunStore:
    """Read and write one run's reproducible artifact directory.

    Layout inside the run folder::

        config.json, manifest.json
        baseline/{baseline.json,validation.jsonl,test.jsonl}
        metrics/baseline.json, metrics/history.jsonl
        skills/accepted/skill_VVV.md
        skills/candidates/epoch_EEE/candidate_CC.{md,json}
        train/epoch_EEE.jsonl
        validation/epoch_000.jsonl, validation/epoch_EEE_candidate_CC.jsonl
        test/epoch_EEE.jsonl
        plots/
        checkpoints/<stage>/  (resumable state of an unfinished stage)

    ``metrics/history.jsonl`` contains chronological baseline, candidate, and
    completed-epoch records; it is identical whether or not the run was
    interrupted. Completed-epoch events are the durable boundary used by
    ``last_completed_epoch``. Restarts are logged separately in
    ``metrics/restarts.jsonl``.
    """

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.run_dir / "metrics" / "history.jsonl"

    def save_config(self, config: Mapping[str, Any]) -> Path:
        existing = self.load_config()
        if existing is not None and existing.get("layout_version") != LAYOUT_VERSION:
            raise ValueError(
                f"{self.run_dir} holds a run written by an older version of this code "
                f"(config.json has no layout_version {LAYOUT_VERSION}); it cannot be resumed. "
                "Start new runs in a new output_dir such as results_v2."
            )
        return _save_immutable_json(self.run_dir / "config.json", {**config, "layout_version": LAYOUT_VERSION})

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

        return _save_immutable_json(self.run_dir / "metrics" / "baseline.json", baseline)

    def load_baseline(self) -> dict[str, Any] | None:
        path = self.run_dir / "metrics" / "baseline.json"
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

    def checkpoint(self, stage: str) -> StageCheckpoint:
        """Resumable state of one stage: ``baseline`` or ``epoch_NNN``."""

        return StageCheckpoint(self.run_dir / "checkpoints" / _safe_token(stage))

    def log_restart(self, record: Mapping[str, Any]) -> Path:
        """Note that a stage resumed from a checkpoint, outside the history."""

        path = self.run_dir / "metrics" / "restarts.jsonl"
        existing = path.read_bytes() if path.exists() else b""
        return _atomic_write(path, existing + _json_bytes(dict(record)))

    def last_completed_epoch(self) -> int | None:
        epochs = [
            int(row["epoch"])
            for row in self.load_history()
            if row.get("record_type") == "epoch" and "epoch" in row
        ]
        return max(epochs) if epochs else None

    @staticmethod
    def _index(value: int, name: str, minimum: int = 0) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
        return value

    def _skill_path(self, version: int) -> Path:
        return self.run_dir / "skills" / "accepted" / f"skill_{self._index(version, 'skill version'):03d}.md"

    def save_skill(self, version: int, text: str) -> Path:
        return _save_immutable_bytes(self._skill_path(version), text.encode("utf-8"))

    def load_skill(self, version: int) -> str:
        return self._skill_path(version).read_text(encoding="utf-8")

    def _predictions_path(self, split: str, epoch: int, candidate_index: int | None) -> Path:
        name = f"epoch_{self._index(epoch, 'epoch'):03d}"
        if candidate_index is not None:
            name += f"_candidate_{self._index(candidate_index, 'candidate_index'):02d}"
        return self.run_dir / _safe_token(split) / f"{name}.jsonl"

    def save_predictions(
        self,
        split: str,
        epoch: int,
        records: Iterable[Mapping[str, Any]],
        candidate_index: int | None = None,
    ) -> Path:
        path = self._predictions_path(split, epoch, candidate_index)
        data = b"".join(_json_bytes(record) for record in slim_records(records, split=split, baseline=epoch == 0))
        return _atomic_write(path, data) if epoch == 0 else _save_immutable_bytes(path, data)

    def load_predictions(
        self, split: str, epoch: int, candidate_index: int | None = None
    ) -> list[dict[str, Any]]:
        return _load_jsonl(self._predictions_path(split, epoch, candidate_index))

    def save_summary(self, epoch: int, summary: str, steps: Iterable[Mapping[str, Any]]) -> None:
        """Save an epoch's final feedback summary and every intermediate summary."""

        stem = self.run_dir / "train" / f"epoch_{self._index(epoch, 'epoch', 1):03d}_summary"
        _save_immutable_bytes(stem.with_suffix(".md"), summary.encode("utf-8"))
        data = b"".join(_json_bytes(dict(step)) for step in steps)
        _save_immutable_bytes(stem.parent / f"{stem.name}_chunks.jsonl", data)

    def save_training_evidence(self, epoch: int, text: str) -> Path:
        """Record the training-only error dossier given to candidate writers."""

        path = self.run_dir / "train" / f"epoch_{self._index(epoch, 'epoch', 1):03d}_error_evidence.jsonl"
        return _save_immutable_bytes(path, (text + "\n").encode("utf-8"))

    def save_error_table(
        self, epoch: int, table: Mapping[str, Any], tags: Mapping[str, Mapping[str, Any]]
    ) -> Path:
        """Save the v3 error table and the per-answer tags it was counted from."""

        stem = self.run_dir / "train" / f"epoch_{self._index(epoch, 'epoch', 1):03d}_error"
        data = b"".join(_json_bytes(dict(tag)) for tag in tags.values())
        _save_immutable_bytes(stem.parent / f"{stem.name}_tags.jsonl", data)
        return _save_immutable_json(stem.parent / f"{stem.name}_table.json", table)

    def save_proposal_report(self, epoch: int, checkpoint_path: Path) -> Path:
        """Retain candidate-slot outcomes after the transient checkpoint is removed."""
        path = self.run_dir / "train" / f"epoch_{self._index(epoch, 'epoch', 1):03d}_proposals.json"
        return _save_immutable_bytes(path, checkpoint_path.read_bytes())

    def _candidate_dir(self, epoch: int) -> Path:
        return self.run_dir / "skills" / "candidates" / f"epoch_{self._index(epoch, 'epoch', 1):03d}"

    def prior_candidate_skills(self, epoch: int) -> list[str]:
        """Text of earlier proposals, without their validation or test scores."""

        self._index(epoch, "epoch", 1)
        root = self.run_dir / "skills" / "candidates"
        paths = sorted(root.glob("epoch_*/candidate_*.md"))
        return [
            path.read_text(encoding="utf-8")
            for path in paths
            if int(path.parent.name.removeprefix("epoch_")) < epoch
        ]

    def save_candidate(
        self,
        epoch: int,
        index: int,
        skill: str,
        score: float | None,
        predictions: Iterable[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save a scored candidate and its history event; repeating it is a no-op."""

        stem = f"candidate_{self._index(index, 'candidate index'):02d}"
        directory = self._candidate_dir(epoch)
        reserved = {
            "record_type", "epoch", "candidate_index", "validation_accuracy",
            "skill_path", "predictions_path", "validation_example_count",
        }
        if metadata and reserved.intersection(metadata):
            raise ValueError(
                f"Candidate metadata would overwrite reserved keys: {sorted(reserved.intersection(metadata))}"
            )
        skill_path = _save_immutable_bytes(directory / f"{stem}.md", skill.encode("utf-8"))
        event: dict[str, Any] = {
            "record_type": "candidate",
            "epoch": epoch,
            "candidate_index": index,
            "validation_accuracy": score,
            "skill_path": skill_path.relative_to(self.run_dir).as_posix(),
        }
        if predictions is not None:
            prediction_records = list(predictions)
            prediction_path = self.save_predictions("validation", epoch, prediction_records, candidate_index=index)
            event["predictions_path"] = prediction_path.relative_to(self.run_dir).as_posix()
            event["validation_example_count"] = len(prediction_records)
        if metadata:
            event.update(dict(metadata))
        _save_immutable_json(directory / f"{stem}.json", event)
        existing = [
            row for row in self.load_history()
            if row.get("record_type") == "candidate"
            and int(row.get("epoch", -1)) == epoch
            and int(row.get("candidate_index", -1)) == index
        ]
        if existing:
            if len(existing) != 1 or existing[0] != event:
                raise ValueError(f"Conflicting candidate event for epoch {epoch}, index {index}")
            return event
        self.append_event(event)
        return event

def slim_records(
    records: Iterable[Mapping[str, Any]], *, split: str, baseline: bool
) -> list[dict[str, Any]]:
    """The fields of graded records that are saved to disk.

    Task text is dropped everywhere (``with_tasks`` rejoins it from the
    dataset). Training files keep only ``id``, ``answer``, ``correct`` and
    ``gold_answer``; the parsed gold answer is kept only in baseline files.
    """

    slim: list[dict[str, Any]] = []
    for record in records:
        details = dict(record.get("details") or {})
        if split == "train":
            slim.append({
                "id": record["id"], "answer": record["answer"], "correct": record["correct"],
                "gold_answer": details.get("gold_answer"),
            })
            continue
        if not baseline:
            details.pop("parsed_gold", None)
        kept = {key: value for key, value in record.items() if key not in {"task", "details"}}
        slim.append(kept | {"details": details} if "details" in record else kept)
    return slim


def with_tasks(records: Iterable[Mapping[str, Any]], bundle: DatasetBundle) -> list[dict[str, Any]]:
    """Saved prediction records with their task text rejoined from the dataset by ``id``."""

    tasks = {
        example.id: example.task
        for split in (bundle.train, bundle.validation, bundle.test)
        for example in split
    }
    missing = [record["id"] for record in records if record["id"] not in tasks]
    if missing:
        raise ValueError(f"records not in the dataset: {missing[:3]}")
    return [{**record, "task": tasks[record["id"]]} for record in records]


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


def save_dataset_info(output_root: str | Path, bundle: DatasetBundle) -> Path:
    """Write ``<output_root>/<dataset>/dataset_info.json``: source, split sizes and dedup log.

    The file is immutable, so every run seed's bundle must agree with it. That
    holds while the test split and the per-stratum split sizes depend only on
    the dataset's split settings, not on the run seed.
    """

    splits = {split: getattr(bundle, split) for split in ("train", "validation", "test")}
    strata = sorted({example.category or "" for examples in splits.values() for example in examples})
    info = {
        "dataset": bundle.name,
        "revision": bundle.revision,
        **{key: value for key, value in bundle.metadata.items() if key != "dedup_log"},
        "split_sizes": {split: len(examples) for split, examples in splits.items()},
        "split_sizes_by_stratum": {
            stratum: {
                split: sum(1 for example in examples if (example.category or "") == stratum)
                for split, examples in splits.items()
            }
            for stratum in strata
        },
        "test_ids_sha256": _ids_hash(bundle.test),
        "dedup_log": bundle.metadata.get("dedup_log"),
    }
    return _save_immutable_json(Path(output_root) / _safe_token(bundle.name) / "dataset_info.json", info)
