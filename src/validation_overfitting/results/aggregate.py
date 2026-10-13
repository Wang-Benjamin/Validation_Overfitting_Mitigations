"""Aggregate finished runs over seeds: aggregate.json and summary.csv per (dataset, method, model).

Runs are found as ``<root>/<dataset>/<method>/<model>/val_<fraction>/seed_<seed>/``.
For every validation fraction, aggregate.json holds the mean and standard
deviation over seeds of each run-summary metric and the pooled FAR. For HARP
it also holds the final skill's test accuracy per level and per subject, and
an exact McNemar test of every accepted skill against the previous skill on
the test split, since raw differences on about 765 questions are noisy. Each
fraction also gets FAR reference values (measurement/far.py): the observed
FAR, far_if_real and, from the placebo reports, far_if_placebo, plus the
Spearman correlation between candidates' validation and test-subset scores
and the test rank of the candidate the rule selected.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Callable, Mapping

from ..datasets import load_dataset_bundle
from ..evaluation.metrics import mcnemar_exact, mean_std, rank_of, spearman
from ..measurement.far import far_if_real, far_references
from ..optimization.baseline import load_run_baseline
from ..utils.io import _atomic_write
from .run_metrics import run_summary
from .store import RunStore, _epoch_rows
from .tables import write_summary_csv

SUMMARY_METRICS = (
    "baseline_validation_accuracy", "baseline_test_accuracy", "final_validation_accuracy",
    "final_test_accuracy", "validation_gain", "test_gain", "gain_gap", "accepted_epochs", "far_rate",
    "cumulative_validation_evaluations",
)


def _harp_categories(store: RunStore, cache: dict[tuple, Mapping[str, str]]) -> Mapping[str, str] | None:
    """Test-question categories (``level_N/subject``) from the pinned HARP source, or None."""

    manifest = store.load_manifest() or {}
    metadata = manifest.get("dataset_metadata") or {}
    if manifest.get("dataset") != "harp" or "source_sha256" not in metadata:
        return None
    key = (metadata["source_url"], metadata["source_sha256"], metadata["split_seed"])
    if key not in cache:
        bundle = load_dataset_bundle(
            "harp", int(manifest["seed"]), source_url=key[0], sha256=key[1], split_seed=key[2]
        )
        cache[key] = {example.id: example.category or "" for example in bundle.test}
    return cache[key]


def _skill_test_records(store: RunStore) -> list[tuple[int, list[dict[str, Any]]]]:
    """(epoch, test records) of the baseline (epoch 0) and of every accepted skill, in order."""

    records = [(0, list(load_run_baseline(store).test))]
    for row in _epoch_rows(store):
        if row.get("accepted"):
            records.append((int(row["epoch"]), store.load_predictions("test", int(row["epoch"]))))
    return records


def mcnemar_tests(store: RunStore) -> list[dict[str, Any]]:
    """Every accepted skill against the previous skill, on the test questions both answered."""

    tests = []
    sequence = _skill_test_records(store)
    for (_, previous), (epoch, current) in zip(sequence, sequence[1:]):
        before = {record["id"]: bool(record["correct"]) for record in previous}
        after = {record["id"]: bool(record["correct"]) for record in current}
        common = sorted(set(before) & set(after))
        gained = sum(after[i] and not before[i] for i in common)
        lost = sum(before[i] and not after[i] for i in common)
        tests.append({
            "epoch": epoch,
            "questions": len(common),
            "gained": gained,
            "lost": lost,
            "test_delta": (gained - lost) / len(common) if common else None,
            "p_value": mcnemar_exact(gained, lost),
        })
    return tests


def _accuracy_by(records: list[dict[str, Any]], categories: Mapping[str, str], part: int) -> dict[str, float]:
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        category = categories.get(record["id"])
        if category is None:
            continue
        key = category.split("/")[part]
        totals[key][0] += bool(record["correct"])
        totals[key][1] += 1
    return {key: correct / count for key, (correct, count) in sorted(totals.items())}


def accepted_events(store: RunStore) -> list[dict[str, Any]]:
    """Every accepted epoch: whether test accuracy failed to rise, and far_if_real."""

    sequence = _skill_test_records(store)
    gains = {int(row["epoch"]): float(row["validation_delta"]) for row in _epoch_rows(store) if row.get("accepted")}
    events = []
    for (_, previous), (epoch, current) in zip(sequence, sequence[1:]):
        before = {record["id"]: bool(record["correct"]) for record in previous}
        after = {record["id"]: bool(record["correct"]) for record in current}
        common = set(before) & set(after)
        test_delta = (sum(after[q] for q in common) - sum(before[q] for q in common)) / len(common)
        events.append({
            "epoch": epoch,
            "validation_gain": gains[epoch],
            "test_delta": test_delta,
            "test_did_not_rise": test_delta <= 0,
            "far_if_real": far_if_real(before, after, gains[epoch]),
        })
    return events


def candidate_test_rows(store: RunStore) -> list[dict[str, Any]]:
    """Per epoch: candidates' validation and test-subset accuracies and the selected candidate."""

    history = store.load_history()
    selected = {int(row["epoch"]): row.get("selected_candidate") for row in history if row.get("record_type") == "epoch"}
    by_epoch: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in history:
        if event.get("record_type") == "candidate" and event.get("test_subset_accuracy") is not None:
            by_epoch[int(event["epoch"])].append(event)
    rows = []
    for epoch, events in sorted(by_epoch.items()):
        if epoch not in selected:
            continue
        events.sort(key=lambda event: event["candidate_index"])
        rows.append({
            "epoch": epoch,
            "validation": [event["validation_accuracy"] for event in events],
            "test_subset": [event["test_subset_accuracy"] for event in events],
            "selected": selected[epoch],
        })
    return rows


def _candidate_test_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Spearman correlation of candidate validation and test-subset scores; test rank of the selected one."""

    pooled_validation = [value for row in rows for value in row["validation"]]
    pooled_test = [value for row in rows for value in row["test_subset"]]
    ranks = [rank_of(row["test_subset"], row["selected"]) for row in rows if row["selected"] is not None]
    return {
        "epochs": len(rows),
        "candidates": len(pooled_validation),
        "spearman_pooled": spearman(pooled_validation, pooled_test),
        "spearman_per_epoch": mean_std(spearman(row["validation"], row["test_subset"]) for row in rows),
        "selected_test_rank": mean_std(ranks),
        "selected_test_rank_counts": {f"{rank:g}": ranks.count(rank) for rank in sorted(set(ranks))},
    }


def _placebo_entries(root: Path, dataset: str, method: str, model: str, fraction: str) -> list[dict[str, Any]]:
    entries = []
    for path in sorted((root / dataset / "noise" / model).glob("seed_*/placebo_report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("acceptance") == method and fraction in report.get("fractions", {}):
            entries.append({"seed": report["seed"], **report["fractions"][fraction]})
    return entries


def _run_entry(store: RunStore, categories: Mapping[str, str] | None) -> dict[str, Any]:
    entry = {
        "summary": run_summary(store),
        "mcnemar": mcnemar_tests(store),
        "accepted_events": accepted_events(store),
        "candidate_tests": candidate_test_rows(store),
    }
    if categories is not None:
        final_records = _skill_test_records(store)[-1][1]
        entry["test_accuracy_by_level"] = _accuracy_by(final_records, categories, 0)
        entry["test_accuracy_by_subject"] = _accuracy_by(final_records, categories, 1)
    return entry


def _by_key(entries: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    keys = sorted({key for entry in entries for key in entry.get(field, {})})
    return {key: mean_std(entry[field].get(key) for entry in entries if field in entry) for key in keys}


def aggregate_runs(
    root: str | Path,
    *,
    categories: Callable[[RunStore], Mapping[str, str] | None] | None = None,
) -> list[Path]:
    """Write ``<root>/summary/<dataset>/<method>/<model>/{aggregate.json,summary.csv}``."""

    root = Path(root)
    cache: dict[tuple, Mapping[str, str]] = {}
    category_source = categories or (lambda store: _harp_categories(store, cache))
    groups: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    for manifest in sorted(root.rglob("manifest.json")):
        parts = manifest.parent.relative_to(root).parts
        if len(parts) == 5 and parts[3].startswith("val_") and parts[4].startswith("seed_"):
            groups[parts[:3]].append(manifest.parent)
    written: list[Path] = []
    for (dataset, method, model), run_dirs in sorted(groups.items()):
        by_fraction: dict[float, list[dict[str, Any]]] = defaultdict(list)
        for run_dir in run_dirs:
            store = RunStore(run_dir)
            if not any(row.get("record_type") == "baseline" for row in store.load_history()):
                continue
            entry = _run_entry(store, category_source(store))
            by_fraction[float(entry["summary"]["validation_fraction"])].append(entry)
        fractions = {}
        for fraction, entries in sorted(by_fraction.items()):
            summaries = [entry["summary"] for entry in entries]
            numerator = sum(summary["far_numerator"] for summary in summaries)
            denominator = sum(summary["far_denominator"] for summary in summaries)
            fractions[f"{fraction:g}"] = {
                "seeds": sorted(summary["seed"] for summary in summaries),
                "metrics": {name: mean_std(summary[name] for summary in summaries) for name in SUMMARY_METRICS},
                "far_pooled": {
                    "numerator": numerator, "denominator": denominator,
                    "rate": numerator / denominator if denominator else None,
                },
                "test_accuracy_by_level": _by_key(entries, "test_accuracy_by_level"),
                "test_accuracy_by_subject": _by_key(entries, "test_accuracy_by_subject"),
                "mcnemar": [
                    {"seed": entry["summary"]["seed"], **test}
                    for entry in sorted(entries, key=lambda e: e["summary"]["seed"])
                    for test in entry["mcnemar"]
                ],
                "candidate_test_subset": _candidate_test_report(
                    [row for entry in entries for row in entry["candidate_tests"]]
                ),
                "far_reference": far_references(
                    [event for entry in entries for event in entry["accepted_events"]],
                    _placebo_entries(root, dataset, method, model, f"{fraction:g}"),
                ),
            }
        destination = root / "summary" / dataset / method / model
        report = {"dataset": dataset, "method": method, "model": model, "fractions": fractions}
        written.append(_atomic_write(
            destination / "aggregate.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ))
        written.append(write_summary_csv(run_dirs, destination / "summary.csv"))
    return written
