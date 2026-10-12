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
        metrics/baseline.json, metrics/history.jsonl
        skills/accepted/skill_VVV.md
        skills/candidates/epoch_EEE/candidate_CC.{md,json}
        train/epoch_EEE.jsonl
        validation/epoch_000.jsonl, validation/epoch_EEE_candidate_CC.jsonl
        test/epoch_EEE.jsonl
        plots/
        _incomplete/attempt_NN/epoch_EEE/...

    ``metrics/history.jsonl`` contains chronological baseline, epoch-attempt,
    candidate, and completed-epoch records. Completed-epoch events are the
    durable checkpoint boundary used by ``last_completed_epoch``. The main
    folders hold the files of the latest attempt of each epoch; when an
    interrupted epoch is retried, :meth:`quarantine_attempt` first moves the
    abandoned attempt's files to ``_incomplete/attempt_NN/epoch_EEE/`` under
    the same relative paths.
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
        data = b"".join(_json_bytes(dict(record)) for record in records)
        return _atomic_write(path, data) if epoch == 0 else _save_immutable_bytes(path, data)

    def load_predictions(
        self, split: str, epoch: int, candidate_index: int | None = None
    ) -> list[dict[str, Any]]:
        return _load_jsonl(self._predictions_path(split, epoch, candidate_index))

    def _candidate_dir(self, epoch: int) -> Path:
        return self.run_dir / "skills" / "candidates" / f"epoch_{self._index(epoch, 'epoch', 1):03d}"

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
        stem = f"candidate_{self._index(index, 'candidate index'):02d}"
        directory = self._candidate_dir(epoch)
        reserved = {
            "record_type", "epoch", "attempt", "candidate_index", "validation_accuracy",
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
            "attempt": attempt,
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
        for path in sorted((self.run_dir / "skills" / "candidates").glob("epoch_*/candidate_*.json")):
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

    def incomplete_dir(self, epoch: int, attempt: int) -> Path:
        return (
            self.run_dir / "_incomplete" / f"attempt_{self._index(attempt, 'attempt'):02d}"
            / f"epoch_{self._index(epoch, 'epoch', 1):03d}"
        )

    def quarantine_attempt(self, epoch: int, attempt: int, *, keep_skill_version: int) -> list[Path]:
        """Move an abandoned attempt's files of ``epoch`` to ``_incomplete/``.

        Moves that epoch's training, validation-candidate and test predictions,
        its candidate skills, and accepted skills newer than
        ``keep_skill_version``. Returns the new paths. Call it before the
        retry writes anything, so the main folders hold only the retry.
        """

        epoch_name = f"epoch_{self._index(epoch, 'epoch', 1):03d}"
        sources: list[Path] = [
            self.run_dir / "train" / f"{epoch_name}.jsonl",
            self.run_dir / "test" / f"{epoch_name}.jsonl",
            *sorted((self.run_dir / "validation").glob(f"{epoch_name}_candidate_*.jsonl")),
            *sorted(self._candidate_dir(epoch).glob("candidate_*")),
            *sorted(
                path for path in (self.run_dir / "skills" / "accepted").glob("skill_*.md")
                if int(path.stem.removeprefix("skill_")) > keep_skill_version
            ),
        ]
        destination_root = self.incomplete_dir(epoch, attempt)
        moved: list[Path] = []
        for source in sources:
            if not source.exists():
                continue
            destination = destination_root / source.relative_to(self.run_dir)
            if destination.exists():
                raise ValueError(f"Cannot move {source}: {destination} already exists")
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
            moved.append(destination)
        return moved

    def candidate_artifact(self, event: Mapping[str, Any], key: str = "skill_path") -> Path:
        """Locate a candidate event's file, in the main folders or under ``_incomplete/``."""

        relative = event[key]
        moved = self.incomplete_dir(int(event["epoch"]), int(event.get("attempt", 0))) / relative
        return moved if moved.exists() else self.run_dir / relative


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
