"""Per-run metric files, refreshed after every epoch: epochs.csv, candidates.csv, run_summary.json."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..evaluation.metrics import validation_test_gain_gap
from ..utils.io import _atomic_write
from .store import RunStore, _baseline, _epoch_rows

EPOCH_COLUMNS = [
    "epoch", "accepted", "accepted_candidate", "pre_skill_version", "skill_version",
    "train_accuracy", "validation_accuracy", "test_accuracy", "test_evaluated",
    "validation_delta", "test_delta", "validation_gain", "test_gain",
    "cumulative_validation_evaluations", "far_numerator", "far_denominator", "far_rate",
]
CANDIDATE_COLUMNS = [
    "epoch", "candidate_index", "validation_accuracy", "test_subset_accuracy", "validation_example_count",
    "skill_chars", "accepted",
]


def _csv_bytes(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> bytes:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: "" if row.get(column) is None else row.get(column) for column in columns})
    return output.getvalue().encode("utf-8")


def run_summary(store: RunStore) -> dict[str, Any]:
    """Final and baseline accuracies, gains, acceptances and FAR of one run, from its history."""

    baseline = _baseline(store)
    if baseline is None:
        raise ValueError(f"Missing baseline for {store.run_dir}")
    rows = _epoch_rows(store)
    final = rows[-1] if rows else baseline
    config = store.load_config() or {}
    return {
        "dataset": baseline.get("dataset", config.get("dataset")),
        "model": baseline.get("model"),
        "acceptance": config.get("acceptance"),
        "seed": baseline.get("seed"),
        "validation_fraction": baseline.get("validation_fraction"),
        "validation_size": baseline.get("validation_size"),
        "completed_epochs": int(final.get("epoch", 0)),
        "skill_version": int(final.get("skill_version", 0)),
        "baseline_validation_accuracy": baseline["validation_accuracy"],
        "baseline_test_accuracy": baseline["test_accuracy"],
        "final_validation_accuracy": final["validation_accuracy"],
        "final_test_accuracy": final["test_accuracy"],
        "validation_gain": final["validation_accuracy"] - baseline["validation_accuracy"],
        "test_gain": final["test_accuracy"] - baseline["test_accuracy"],
        "gain_gap": validation_test_gain_gap(
            final["validation_accuracy"], final["test_accuracy"],
            baseline["validation_accuracy"], baseline["test_accuracy"],
        ),
        "accepted_epochs": sum(bool(row.get("accepted")) for row in rows),
        "far_numerator": int(final.get("far_numerator", 0)),
        "far_denominator": int(final.get("far_denominator", 0)),
        "far_rate": final.get("far_rate"),
        "cumulative_validation_evaluations": final.get("cumulative_validation_evaluations"),
        "shared_baseline": baseline.get("shared_baseline"),
    }


def candidate_rows(store: RunStore) -> list[dict[str, Any]]:
    history = store.load_history()
    accepted = {
        int(row["epoch"]): row.get("accepted_candidate")
        for row in history
        if row.get("record_type") == "epoch" and row.get("accepted")
    }
    rows = []
    for event in history:
        if event.get("record_type") != "candidate":
            continue
        skill_path = store.run_dir / event["skill_path"]
        rows.append({
            **event,
            "skill_chars": len(skill_path.read_text(encoding="utf-8")) if skill_path.exists() else None,
            "accepted": accepted.get(int(event["epoch"])) == event["candidate_index"],
        })
    return rows


def write_run_metrics(store: RunStore) -> list[Path]:
    """Rewrite metrics/epochs.csv, metrics/candidates.csv and metrics/run_summary.json."""

    metrics = store.run_dir / "metrics"
    baseline = _baseline(store)
    epoch_rows = ([{**baseline, "epoch": 0}] if baseline else []) + _epoch_rows(store)
    return [
        _atomic_write(metrics / "epochs.csv", _csv_bytes(epoch_rows, EPOCH_COLUMNS)),
        _atomic_write(metrics / "candidates.csv", _csv_bytes(candidate_rows(store), CANDIDATE_COLUMNS)),
        _atomic_write(
            metrics / "run_summary.json",
            (json.dumps(run_summary(store), indent=2, sort_keys=True) + "\n").encode("utf-8"),
        ),
    ]
