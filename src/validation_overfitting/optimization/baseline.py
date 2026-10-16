"""Empty-skill baseline artifacts for runs and full-split noise measurements.

A training run scores only its selected validation questions and the full test
split. Noise measurements still score the full validation split. The folder
holds ``validation.jsonl``,
``test.jsonl`` (graded records), ``baseline.json`` (accuracies and file
hashes) and, while unfinished, ``checkpoints/``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..datasets.base import DatasetBundle, Example
from ..datasets.splits import _ids_hash
from ..evaluation.evaluate import evaluate_pass
from ..results.checkpoints import StageCheckpoint
from ..results.store import RunStore, slim_records
from ..utils.io import _json_bytes, _load_jsonl, _save_immutable_bytes, _save_immutable_json
from ..utils.progress import progress


@dataclass(frozen=True)
class SharedBaseline:
    directory: Path
    sha256: str
    validation: Mapping[str, Mapping[str, Any]]
    test: Sequence[Mapping[str, Any]]

    @property
    def test_accuracy(self) -> float:
        return sum(bool(record["correct"]) for record in self.test) / len(self.test)

    def validation_accuracy(self, examples: Sequence[Example]) -> float:
        """Accuracy on ``examples``, which must have been scored for this baseline."""

        missing = [example.id for example in examples if example.id not in self.validation]
        if missing:
            raise ValueError(f"the baseline has no answer for {missing[:3]}")
        return sum(bool(self.validation[example.id]["correct"]) for example in examples) / len(examples)

    def reference(self, run_dir: Path) -> dict[str, str]:
        """How a run's history names this baseline: a path relative to the run folder and a hash."""

        return {"path": Path(os.path.relpath(self.directory, run_dir)).as_posix(), "sha256": self.sha256}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_shared_baseline(
    directory: str | Path,
    bundle: DatasetBundle,
    *,
    solver: Any,
    model: str,
    seed: int,
    validation_examples: Sequence[Example] | None = None,
) -> SharedBaseline:
    """Score the empty skill on the chosen validation questions and full test split.

    Omitting ``validation_examples`` retains the full-split baseline used by
    noise measurements. Training runs pass their selected validation subset.
    """

    directory = Path(directory)
    info_path = directory / "baseline.json"
    selected_validation = tuple(bundle.validation if validation_examples is None else validation_examples)
    if not selected_validation:
        raise ValueError("baseline validation subset must be nonempty")
    allowed_ids = {example.id for example in bundle.validation}
    if any(example.id not in allowed_ids for example in selected_validation):
        raise ValueError("baseline validation subset contains questions outside the validation split")
    validation_ids, test_ids = _ids_hash(selected_validation), _ids_hash(bundle.test)
    if not info_path.exists():
        checkpoint = StageCheckpoint(directory / "checkpoints")
        if checkpoint.files():
            progress(f"baseline: resuming from checkpoint {', '.join(checkpoint.files())}")
        progress(
            f"baseline: scoring {len(selected_validation)} validation and {len(bundle.test)} test "
            "problems with an empty skill"
        )
        validation_accuracy, validation_records = evaluate_pass(
            selected_validation, solver=solver, skill="", answer_log=checkpoint.answers("validation")
        )
        test_accuracy, test_records = evaluate_pass(
            bundle.test, solver=solver, skill="", answer_log=checkpoint.answers("test")
        )
        files = {}
        for split, records in (("validation", validation_records), ("test", test_records)):
            data = b"".join(_json_bytes(record) for record in slim_records(records, split=split, baseline=True))
            files[split] = _save_immutable_bytes(directory / f"{split}.jsonl", data)
        _save_immutable_json(info_path, {
            "dataset": bundle.name,
            "model": model,
            "seed": seed,
            "skill": "",
            "validation_ids_sha256": validation_ids,
            "test_ids_sha256": test_ids,
            "validation_accuracy": validation_accuracy,
            "test_accuracy": test_accuracy,
            "validation_predictions_sha256": _sha256(files["validation"]),
            "test_predictions_sha256": _sha256(files["test"]),
        })
        checkpoint.remove()
        progress(f"baseline done: validation {validation_accuracy:.2%}, test {test_accuracy:.2%}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if (info["validation_ids_sha256"], info["test_ids_sha256"]) != (validation_ids, test_ids):
        raise ValueError(f"{directory} was scored on different splits than this run's")
    for split in ("validation", "test"):
        if _sha256(directory / f"{split}.jsonl") != info[f"{split}_predictions_sha256"]:
            raise ValueError(f"{directory / f'{split}.jsonl'} does not match baseline.json")
    return SharedBaseline(
        directory=directory,
        sha256=_sha256(info_path),
        validation={record["id"]: record for record in _load_jsonl(directory / "validation.jsonl")},
        test=_load_jsonl(directory / "test.jsonl"),
    )


def load_run_baseline(store: RunStore) -> SharedBaseline:
    """The baseline a run used, as recorded in its history (path checked against the hash)."""

    event = next(row for row in store.load_history() if row.get("record_type") == "baseline")
    reference = event["shared_baseline"]
    directory = (store.run_dir / reference["path"]).resolve()
    if _sha256(directory / "baseline.json") != reference["sha256"]:
        raise ValueError(f"{directory} changed since the run recorded it")
    return SharedBaseline(
        directory=directory,
        sha256=reference["sha256"],
        validation={record["id"]: record for record in _load_jsonl(directory / "validation.jsonl")},
        test=_load_jsonl(directory / "test.jsonl"),
    )
