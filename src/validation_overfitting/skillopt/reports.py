"""Offline reporting for SkillOpt experiments, including legacy measurements.

The event stream is authoritative. Pending epoch-end tests do not contribute
to FAR, and intermediate unmeasured skills have no current test accuracy.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import io
from itertools import groupby
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..evaluation.metrics import false_acceptance_rate, mean_std, validation_test_gain_gap
from ..utils.hashing import _file_slug
from ..utils.io import _atomic_write, _json_bytes, _load_jsonl
from .recovery import (
    ANALYST_LENGTH_RETRY_RECORD, LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD, RECOVERY_RECORD, protocol_metadata,
)


EVENT_COLUMNS = [
    "event_id", "record_type", "epoch", "step", "update_index", "update_type", "accepted",
    "skill_version", "train_accuracy", "candidate_validation_accuracy", "validation_accuracy",
    "test_accuracy", "validation_delta", "test_delta", "validation_gain", "test_gain", "gain_gap",
    "accepted_update_count", "measurement_complete", "test_evaluated", "test_reused", "test_source_event_id", "far_unit",
    "far_numerator", "far_denominator", "far_rate", "cumulative_validation_evaluations",
    "action", "previous_validation_accuracy", "candidate_validation_delta", "candidate_hash",
    "candidate_repeated", "validation_cache_hit", "generated_edit_count", "selected_edit_count",
    "candidate_test_accuracy", "candidate_test_delta",
]
PARTITION_COLUMNS = ["validation_partition", "validation_size", "validation_rebaseline_evaluations"]
SUMMARY_METRICS = (
    "baseline_validation_accuracy", "baseline_test_accuracy", "final_validation_accuracy",
    "final_test_accuracy", "validation_gain", "test_gain", "gain_gap", "accepted_updates",
    "far_rate", "cumulative_validation_evaluations",
)


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _csv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> bytes:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in columns})
    return stream.getvalue().encode("utf-8")


def event_rows(run_dir: str | Path) -> list[dict[str, Any]]:
    """Read chronological records and derive gains and measured cumulative FAR."""

    epoch_end = _json(Path(run_dir) / "config.json").get("test_evaluation_schedule") == "epoch_end"
    events = _load_jsonl(Path(run_dir) / "metrics" / "events.jsonl")
    baseline = next((event for event in events if event.get("record_type") == "baseline"), None)
    seen: set[str] = set()
    measured: list[dict[str, Any]] = []
    rows = []
    update_index = 0
    for event in events:
        row = dict(event)
        event_id = row.get("event_id")
        if event_id is not None:
            if str(event_id) in seen:
                raise ValueError(f"Duplicate SkillOpt event_id {event_id!r} in {run_dir}")
            seen.add(str(event_id))
        if row.get("record_type") == "update":
            update_index += 1
        if row.get("record_type") == ("epoch" if epoch_end else "update"):
            if row.get("accepted") and row.get("test_delta") is not None:
                measured.append(row)
        row["far_unit"] = "epoch" if epoch_end else "update"
        row["update_index"] = update_index
        far = false_acceptance_rate(measured)
        row.update({f"far_{key}": value for key, value in far.to_dict().items()})
        if row.get("candidate_test_accuracy") is not None and row.get("previous_test_accuracy") is not None:
            # Same comparison the gate made on validation, measured on test.
            row["candidate_test_delta"] = row["candidate_test_accuracy"] - row["previous_test_accuracy"]
        if baseline:
            # Absolute validation scores from different partitions have
            # distinct item populations. Only within-partition gains compare.
            same_partition = row.get("validation_partition") == baseline.get("validation_partition")
            for name in (("validation", "test") if same_partition else ("test",)):
                current, initial = row.get(f"{name}_accuracy"), baseline.get(f"{name}_accuracy")
                row[f"{name}_gain"] = current - initial if current is not None and initial is not None else None
            values = [row.get("validation_accuracy"), row.get("test_accuracy"),
                      baseline.get("validation_accuracy"), baseline.get("test_accuracy")]
            row["gain_gap"] = (validation_test_gain_gap(*values)
                               if same_partition and all(value is not None for value in values) else None)
        rows.append(row)
    return rows


def proposal_outcomes(rows: Sequence[Mapping[str, Any]]) -> dict:
    """Separate validation decisions from skips; missing legacy data stays unknown."""
    result = {}
    for kind in ("fast", "slow", "all"):
        selected = [row for row in rows if row.get("record_type") == "update"
                    and (kind == "all" or row.get("update_type", "fast") == kind)]
        counts = {key: 0 for key in ("accepted", "rejected", "tied", "worse", "skipped",
                                    "force_accepted", "unclassified", "cached_candidates",
                                    "repeated_candidates")}
        hashes = set()
        for row in selected:
            action, score = row.get("action"), row.get("candidate_validation_accuracy")
            if row.get("accepted"):
                counts["accepted"] += 1
            elif action and action.startswith("skip"):
                counts["skipped"] += 1
            elif action == "force_accept":
                # Upstream's ungated slow update: no validation decision.
                counts["force_accepted"] += 1
            elif action == "reject" or score is not None:
                counts["rejected"] += 1
                delta = row.get("candidate_validation_delta")
                if delta is None and score is not None and row.get("validation_accuracy") is not None:
                    delta = score - row["validation_accuracy"]
                if delta is not None:
                    counts["tied" if abs(delta) < 1e-12 else "worse" if delta < 0 else "unclassified"] += 1
            else:
                counts["unclassified"] += 1
            counts["cached_candidates"] += int(row.get("validation_cache_hit") is True)
            fingerprint = row.get("candidate_hash")
            counts["repeated_candidates"] += int(row.get("candidate_repeated") is True
                                                 or bool(fingerprint and fingerprint in hashes))
            if fingerprint:
                hashes.add(fingerprint)
        denominator = counts["accepted"] + counts["rejected"]
        if selected and not any(row.get("validation_cache_hit") is not None for row in selected):
            counts["cached_candidates"] = None
        if selected and not hashes and not any(row.get("candidate_repeated") is not None for row in selected):
            counts["repeated_candidates"] = None
        result[kind] = {"updates": len(selected), **counts, "evaluated_candidates": denominator,
                        "acceptance_rate": counts["accepted"] / denominator if denominator else None,
                        "unique_candidate_hashes": len(hashes) if hashes else None}
    return result


def candidate_selection(rows: Sequence[Mapping[str, Any]]) -> dict | None:
    """Validation versus test change of every gated candidate (candidate_test_evaluation).

    For accepted candidates the mean of (validation delta - test delta) is the
    optimism the selection itself adds; rejected candidates show the noise the
    gate filtered out. None when candidates were not tested.
    """
    scored = [row for row in rows if row.get("record_type") == "update"
              and row.get("candidate_validation_delta") is not None and row.get("candidate_test_delta") is not None]
    if not scored:
        return None

    def group(selected):
        if not selected:
            return {"n": 0}
        validation = [row["candidate_validation_delta"] for row in selected]
        test = [row["candidate_test_delta"] for row in selected]
        return {"n": len(selected), "mean_validation_delta": sum(validation) / len(selected),
                "mean_test_delta": sum(test) / len(selected),
                "mean_gap": sum(v - t for v, t in zip(validation, test)) / len(selected),
                "test_worse": sum(t < 0 for t in test)}

    return {"accepted": group([row for row in scored if row.get("accepted")]),
            "rejected": group([row for row in scored if not row.get("accepted")])}


def run_summary(run_dir: str | Path) -> dict[str, Any]:
    """Summarize completed and partial runs without loading a model or dataset."""

    run_dir = Path(run_dir)
    config, plan, manifest = (_json(run_dir / name) for name in ("config.json", "training_plan.json", "manifest.json"))
    rows = event_rows(run_dir)
    baseline = next((row for row in rows if row.get("record_type") == "baseline"), {})
    final = rows[-1] if rows else {}
    epochs = [row for row in rows if row.get("record_type") == "epoch"]
    updates = [row for row in rows if row.get("record_type") == "update"]
    epoch_end = config.get("test_evaluation_schedule") == "epoch_end"
    completed = max((int(row.get("epoch", 0)) for row in epochs
                     if not epoch_end or row.get("measurement_complete")), default=0)
    target = plan.get("target_epochs", config.get("initial_epochs", config.get("epochs")))
    pending = (sum(row.get("test_accuracy") is None for row in rows
                   if row.get("record_type") in {"baseline", "epoch"}) if epoch_end else
               sum(bool(row.get("accepted")) and row.get("test_delta") is None for row in updates))
    measured = [row for row in rows if (not epoch_end or row.get("record_type") in {"baseline", "epoch"})
                and row.get("test_accuracy") is not None]
    outcomes = proposal_outcomes(rows)
    metadata = protocol_metadata(config, _json(run_dir / RECOVERY_RECORD) or None,
                                 _json(run_dir / LEGACY_RECOVERY_RECORD) or None,
                                 _json(run_dir / PREVIOUS_RECOVERY_RECORD) or None,
                                 _json(run_dir / ANALYST_LENGTH_RETRY_RECORD) or None)
    if plan.get("reuse_validation_partitions"):
        metadata["protocol"] += "+validation_partition_reuse"
        metadata["reuse_validation_partitions"] = True
    return {
        "engine": "skillopt", "dataset": config.get("dataset", manifest.get("dataset", "harp")),
        **metadata,
        "model": config.get("model"), "seed": config.get("seed"),
        "validation_fraction": config.get("validation_fraction"),
        "validation_size": baseline.get("validation_size", manifest.get("validation_size")),
        "initial_epochs": plan.get("initial_epochs", config.get("initial_epochs", config.get("epochs"))),
        "target_epochs": target, "completed_epochs": completed,
        "status": "complete" if target is not None and completed >= target and not pending else "partial",
        "skill_version": final.get("skill_version", 0),
        "baseline_validation_accuracy": baseline.get("validation_accuracy"),
        "baseline_test_accuracy": baseline.get("test_accuracy"),
        "final_validation_accuracy": final.get("validation_accuracy"),
        "final_test_accuracy": final.get("test_accuracy"),
        "last_measured_test_accuracy": measured[-1]["test_accuracy"] if measured else None,
        "test_evaluation_schedule": "epoch_end" if epoch_end else "accepted_update",
        "far_unit": "epoch" if epoch_end else "update",
        "validation_gain": final.get("validation_gain"), "test_gain": final.get("test_gain"),
        "gain_gap": final.get("gain_gap"), "accepted_updates": sum(bool(row.get("accepted")) for row in updates),
        **({"changed_epochs": sum(bool(row.get("accepted")) for row in epochs),
            "measured_changed_epochs": final.get("far_denominator", 0)} if epoch_end else
           {"measured_accepted_updates": final.get("far_denominator", 0)}),
        "pending_test_evaluations": pending,
        "far_numerator": final.get("far_numerator", 0), "far_denominator": final.get("far_denominator", 0),
        "far_rate": final.get("far_rate"),
        "cumulative_validation_evaluations": final.get("cumulative_validation_evaluations", 0),
        "proposal_outcomes": outcomes,
        "acceptance_rate": outcomes["all"]["acceptance_rate"],
        "candidate_selection": candidate_selection(rows),
        **({"validation_partition_schedule": manifest["validation_partition_schedule"],
            "validation_partition_sizes": [item["size"] for item in manifest["validation_partitions"]],
            "final_validation_partition": final.get("validation_partition"),
            "validation_rebaseline_evaluations": sum(row.get("validation_rebaseline_evaluations", 0) for row in updates)}
           if "validation_partitions" in manifest else {}),
    }


def write_metrics(run_dir: str | Path) -> list[Path]:
    """Atomically refresh step/epoch CSVs and the current run summary."""

    run_dir = Path(run_dir)
    rows = event_rows(run_dir)
    destination = run_dir / "metrics"
    columns = EVENT_COLUMNS
    if any("validation_partition" in row for row in rows):
        columns = EVENT_COLUMNS + PARTITION_COLUMNS
    return [
        _atomic_write(destination / "steps.csv", _csv([row for row in rows if row.get("record_type") == "update"], columns)),
        _atomic_write(destination / "epochs.csv", _csv([row for row in rows if row.get("record_type") in {"baseline", "epoch"}], columns)),
        _atomic_write(destination / "run_summary.json", _json_bytes(run_summary(run_dir))),
    ]


def _matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Plotting requires matplotlib") from exc
    return plt


def plot_run(run_dir: str | Path) -> list[Path]:
    """Plot a baseline-only, partial, or completed run; no endpoint calls."""

    run_dir = Path(run_dir)
    rows = event_rows(run_dir)
    if not rows:
        return []
    plt = _matplotlib()
    summary = run_summary(run_dir)
    label = f"{summary['dataset']} · {summary['model']} · seed {summary['seed']} · validation {summary['validation_fraction']}"
    destination = run_dir / "plots"
    destination.mkdir(parents=True, exist_ok=True)
    written = []

    def save(fig, filename):
        path = destination / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    for xkey, kinds, xlabel, filename in (
        ("epoch", {"baseline", "epoch"}, "Epoch", "accuracy_vs_epoch.png"),
        ("update_index", {"baseline", "update"}, "Optimization update", "accuracy_vs_step.png"),
    ):
        selected = [row for row in rows if row.get("record_type") in kinds]
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        for key, title, color in (
            ("train_accuracy", "Train (actual rollouts)", "#2864a8"),
            ("validation_accuracy", "Retained validation", "#e08522"),
            ("test_accuracy", "Retained test", "#33805b"),
        ):
            points = selected
            if summary["far_unit"] == "epoch" and xkey == "update_index" and key == "test_accuracy":
                points = [row for row in rows if row.get("record_type") in {"baseline", "epoch"}]
            # NaNs preserve gaps while a measurement is pending.
            if any(row.get(key) is not None for row in points):
                if key == "validation_accuracy" and summary.get("validation_partition_schedule") == "per_epoch":
                    for index, (_, visit) in enumerate(groupby(points, key=lambda row: row["validation_partition"])):
                        part = list(visit)
                        ax.plot([row[xkey] for row in part], [row[key] for row in part], marker="o", color=color,
                                label="Retained validation (within partition)" if index == 0 else None)
                    continue
                ax.plot([row.get(xkey, 0) for row in points],
                        [row.get(key) if row.get(key) is not None else float("nan") for row in points],
                        marker="o", label=title, color=color)
        ax.set(xlabel=xlabel, ylabel="Accuracy", ylim=(-0.03, 1.03), title=label)
        if xkey == "update_index":
            candidates = [row for row in selected if row.get("candidate_validation_accuracy") is not None]
            if candidates:
                ax.scatter([row[xkey] for row in candidates], [row["candidate_validation_accuracy"] for row in candidates],
                           label="Candidate validation", marker="x", color="#b44a76", alpha=0.7)
        ax.grid(alpha=0.25)
        if ax.lines or ax.collections:
            ax.legend()
        save(fig, filename)

    epoch_end = summary["far_unit"] == "epoch"
    updates = [row for row in rows if row.get("record_type") == ("epoch" if epoch_end else "update")]
    xkey, unit = ("epoch", "Epoch") if epoch_end else ("update_index", "Optimization update")
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    measured = [row for row in updates if row.get("far_rate") is not None]
    if measured:
        ax.plot([row[xkey] for row in measured], [row["far_rate"] for row in measured], marker="o", color="#a43b43")
    else:
        ax.text(0.5, 0.5, "No measured changed epochs" if epoch_end else "No measured accepted updates", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel=unit, ylabel="False acceptance rate", ylim=(-0.03, 1.03), title=label)
    ax.grid(alpha=0.25)
    save(fig, "far_vs_epoch.png" if epoch_end else "far_vs_step.png")

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    accepted = [row for row in updates if row.get("accepted") and row.get("validation_delta") is not None and row.get("test_delta") is not None]
    if accepted:
        xs, ys = [row["validation_delta"] for row in accepted], [row["test_delta"] for row in accepted]
        ax.scatter(xs, ys, color="#2864a8")
        for row, x, y in zip(accepted, xs, ys):
            ax.annotate(str(row[xkey]), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
        low, high = min(xs + ys + [0]), max(xs + ys + [0])
        ax.plot([low, high], [low, high], "--", color="#777777")
    else:
        ax.text(0.5, 0.5, "No measured changed epochs" if epoch_end else "No measured accepted updates", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(0, color="#aaaaaa", linewidth=0.8)
    ax.axvline(0, color="#aaaaaa", linewidth=0.8)
    gain_unit = "Per-epoch" if epoch_end else "Per-update"
    ax.set(xlabel=f"{gain_unit} validation gain", ylabel=f"{gain_unit} test gain", title=label)
    ax.grid(alpha=0.25)
    save(fig, "validation_vs_test_gain.png")
    return written


def _run_dirs(root: Path) -> list[Path]:
    paths = [root / "config.json"] if (root / "config.json").exists() else sorted(root.rglob("config.json"))
    return [path.parent for path in paths if _json(path).get("engine") == "skillopt"]


def aggregate_directory(root: str | Path) -> list[Path]:
    """Write seed mean/std and pooled FAR, grouped by model and validation fraction.

    Partial runs remain visible with completed/target epoch counts. Aggregate
    comparisons should therefore use runs with matched training budgets.
    """

    root = Path(root)
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for run_dir in _run_dirs(root):
        write_metrics(run_dir)
        summary = run_summary(run_dir)
        if summary["baseline_validation_accuracy"] is not None:
            groups[(str(summary["dataset"]), str(summary["model"]), summary["protocol"], summary["far_unit"])].append(summary)
    written = []
    for (dataset, model, protocol, far_unit), summaries in sorted(groups.items()):
        by_fraction: dict[float, list[dict[str, Any]]] = defaultdict(list)
        for summary in summaries:
            by_fraction[float(summary["validation_fraction"])].append(summary)
        fractions, csv_rows = {}, []
        for fraction, runs in sorted(by_fraction.items()):
            numerator, denominator = sum(row["far_numerator"] for row in runs), sum(row["far_denominator"] for row in runs)
            metrics = {name: mean_std(row.get(name) for row in runs) for name in SUMMARY_METRICS}
            fractions[f"{fraction:g}"] = {
                "seeds": sorted(row["seed"] for row in runs), "runs": runs, "metrics": metrics,
                "completed_runs": sum(row["status"] == "complete" for row in runs),
                "far_pooled": {"numerator": numerator, "denominator": denominator,
                               "rate": numerator / denominator if denominator else None},
            }
            csv_rows.append({"dataset": dataset, "method": "skillopt", "model": model,
                             "far_unit": far_unit, "protocol": protocol,
                             "validation_fraction": fraction, "runs": len(runs),
                             **{f"{name}_{stat}": value for name, stats in metrics.items() for stat, value in stats.items()},
                             "far_pooled_numerator": numerator, "far_pooled_denominator": denominator,
                             "far_pooled_rate": numerator / denominator if denominator else None})
        destination = root / "summary" / _file_slug(dataset) / "skillopt" / _file_slug(model)
        if sum(key[:2] == (dataset, model) for key in groups) > 1:
            if len({key[2] for key in groups if key[:2] == (dataset, model)}) > 1:
                destination /= _file_slug(protocol)
            destination /= f"far_per_{far_unit}"
        written.extend([
            _atomic_write(destination / "aggregate.json", _json_bytes({"dataset": dataset, "method": "skillopt", "model": model, "protocol": protocol, "far_unit": far_unit, "fractions": fractions})),
            _atomic_write(destination / "summary.csv", _csv(csv_rows, list(csv_rows[0]))),
        ])
    return written


def _comparison_plots(run_dirs: Sequence[Path], destination: Path) -> list[Path]:
    grouped: dict[tuple[str, str, str, str], list[tuple[dict[str, Any], list[dict[str, Any]]]]] = defaultdict(list)
    for run_dir in run_dirs:
        summary = run_summary(run_dir)
        if summary.get("gain_gap") is not None:
            grouped[(str(summary["dataset"]), str(summary["model"]), summary["protocol"], summary["far_unit"])].append((summary, event_rows(run_dir)))
    if not grouped:
        return []
    plt = _matplotlib()
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for (dataset, model, protocol, far_unit), runs in sorted(grouped.items()):
        plot_destination = destination
        if sum(key[:2] == (dataset, model) for key in grouped) > 1:
            plot_destination /= _file_slug(protocol) + "_far_per_" + far_unit
        plot_destination.mkdir(parents=True, exist_ok=True)
        by_fraction: dict[float, list[float]] = defaultdict(list)
        for summary, _ in runs:
            by_fraction[float(summary["validation_fraction"])].append(summary["gain_gap"])
        fractions = sorted(by_fraction)
        stats = [mean_std(by_fraction[fraction]) for fraction in fractions]
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        ax.errorbar(fractions, [item["mean"] for item in stats], yerr=[item["std"] or 0 for item in stats], marker="o", capsize=4)
        ax.axhline(0, color="#aaaaaa", linewidth=0.8)
        ax.set(xlabel="Validation fraction", ylabel="Validation gain − test gain", title=f"{dataset} · {model} · seed mean ± sample std")
        ax.grid(alpha=0.25)
        path = plot_destination / f"gain_gap_by_fraction_{_file_slug(dataset)}_{_file_slug(model)}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
        for seed in sorted({summary["seed"] for summary, _ in runs}):
            selected = sorted([(summary, rows) for summary, rows in runs if summary["seed"] == seed], key=lambda item: item[0]["validation_fraction"])
            epochs = sorted({int(row["epoch"]) for _, rows in selected for row in rows if row.get("record_type") in {"baseline", "epoch"}})
            if not epochs:
                continue
            matrix = []
            for _, rows in selected:
                lookup = {int(row["epoch"]): row.get("gain_gap") for row in rows if row.get("record_type") in {"baseline", "epoch"}}
                matrix.append([lookup.get(epoch) if lookup.get(epoch) is not None else float("nan") for epoch in epochs])
            limit = max([abs(value) for row in matrix for value in row if value == value] + [0.01])
            fig, ax = plt.subplots(figsize=(max(6, len(epochs) * 0.6), max(3, len(selected) * 0.6 + 1.5)), constrained_layout=True)
            image = ax.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
            ax.set_xticks(range(len(epochs)), labels=epochs)
            ax.set_yticks(range(len(selected)), labels=[f"{summary['validation_fraction']:g}" for summary, _ in selected])
            ax.set(xlabel="Epoch", ylabel="Validation fraction", title=f"{dataset} · {model} · seed {seed}")
            fig.colorbar(image, ax=ax, label="Validation gain − test gain")
            path = plot_destination / f"gain_gap_heatmap_{_file_slug(dataset)}_{_file_slug(model)}_seed_{seed}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            written.append(path)
    return written


def plot_directory(root: str | Path) -> list[Path]:
    """Refresh metrics, per-run figures, and cross-fraction comparisons."""

    root = Path(root)
    run_dirs = _run_dirs(root)
    written = []
    for run_dir in run_dirs:
        written.extend(write_metrics(run_dir))
        written.extend(plot_run(run_dir))
    written.extend(_comparison_plots(run_dirs, root / "summary" / "comparison_plots"))
    return written
