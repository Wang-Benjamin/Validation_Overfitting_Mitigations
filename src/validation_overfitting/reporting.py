"""Durable experiment artifacts and per-run, seed-aware plots.

Each run owns one directory. JSON and JSONL files are written by atomic
replacement so a resumed run sees only completed artifacts. Plotting imports
matplotlib lazily; recording experiments does not depend on it.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
import csv
import io
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .metrics import validation_test_gain_gap


def _safe_token(value: object) -> str:
    token = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise ValueError(f"Unsafe artifact identifier: {value!r}")
    return token


def _file_slug(value: object) -> str:
    """Create a readable collision-resistant filename for a model or dataset ID."""

    original = str(value)
    prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", original).strip("_")[:64] or "item"
    digest = hashlib.sha256(original.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _atomic_write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return path


def _save_immutable_json(path: Path, value: Mapping[str, Any]) -> Path:
    return _save_immutable_bytes(path, _json_bytes(dict(value)))


def _save_immutable_bytes(path: Path, data: bytes) -> Path:
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing artifact differs from the requested value: {path}")
        return path
    return _atomic_write(path, data)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    result: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object in {path}:{number}")
            result.append(record)
    return result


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


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Plotting requires matplotlib") from exc
    return plt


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


def _run_label(store: RunStore, rows: Sequence[dict[str, Any]]) -> str:
    source = rows[0] if rows else (_baseline(store) or {})
    return (
        f"{source.get('dataset', 'dataset')} · {source.get('model', 'model')} · "
        f"seed {source.get('seed', '?')} · validation {source.get('validation_fraction', '?')}"
    )


def generate_run_plots(run_dir: str | Path, output_dir: str | Path | None = None) -> list[Path]:
    """Write three plots for a run and return their paths.

    Accuracy trajectories include baseline validation and test points when
    available. Gain scatter uses only accepted updates. FAR remains absent
    until the first accepted update, rather than being rendered as zero.
    """

    store = RunStore(run_dir)
    rows = _epoch_rows(store)
    if not rows:
        return []
    plt = _matplotlib()
    destination = Path(output_dir) if output_dir is not None else store.run_dir / "plots"
    destination.mkdir(parents=True, exist_ok=True)
    label = _run_label(store, rows)
    paths: list[Path] = []

    baseline = _baseline(store)
    epochs = [int(row["epoch"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for key, title, color in (
        ("train_accuracy", "Train (before selection)", "#2864a8"),
        ("validation_accuracy", "Validation", "#e08522"),
        ("test_accuracy", "Test", "#33805b"),
    ):
        xs = [epoch for epoch, row in zip(epochs, rows) if row.get(key) is not None]
        ys = [row[key] for row in rows if row.get(key) is not None]
        if baseline is not None and key != "train_accuracy" and baseline.get(key) is not None:
            xs.insert(0, 0)
            ys.insert(0, baseline[key])
        if xs:
            ax.plot(xs, ys, marker="o", color=color, label=title)
    ax.set(xlabel="Epoch", ylabel="Accuracy", ylim=(-0.03, 1.03), title=f"Accuracy · {label}")
    ax.grid(alpha=0.25)
    ax.legend()
    path = destination / "accuracy_vs_epoch.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(5.8, 5.2), constrained_layout=True)
    accepted = [row for row in rows if row.get("accepted")]
    gains = [
        (
            row.get("validation_delta", row.get("validation_gain")),
            row.get("test_delta", row.get("test_gain")),
            int(row["epoch"]),
        )
        for row in accepted
        if row.get("validation_delta", row.get("validation_gain")) is not None
        and row.get("test_delta", row.get("test_gain")) is not None
    ]
    if gains:
        ax.scatter([item[0] for item in gains], [item[1] for item in gains], color="#2864a8")
        for x, y, epoch in gains:
            ax.annotate(str(epoch), (x, y), xytext=(4, 4), textcoords="offset points")
        bounds = [value for x, y, _ in gains for value in (x, y)]
        lower, upper = min(bounds + [0]), max(bounds + [0])
        ax.plot([lower, upper], [lower, upper], linestyle="--", color="#777777")
    else:
        ax.text(0.5, 0.5, "No accepted updates", ha="center", va="center", transform=ax.transAxes)
    ax.axhline(0, color="#aaaaaa", linewidth=0.8)
    ax.axvline(0, color="#aaaaaa", linewidth=0.8)
    ax.set(
        xlabel="Per-update validation accuracy gain",
        ylabel="Per-update test accuracy gain",
        title=f"Accepted update gains · {label}",
    )
    ax.grid(alpha=0.2)
    path = destination / "validation_vs_test_gain.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    far_points = [
        (int(row["epoch"]), row.get("far_rate", row.get("far")))
        for row in rows
        if row.get("far_rate", row.get("far")) is not None
    ]
    if far_points:
        ax.plot(
            [item[0] for item in far_points],
            [item[1] for item in far_points],
            marker="o",
            color="#a43b43",
        )
        for row in rows:
            if row.get("far_denominator"):
                ax.annotate(
                    f"{row.get('far_numerator', '?')}/{row['far_denominator']}",
                    (int(row["epoch"]), row.get("far_rate", row.get("far"))),
                    xytext=(3, 5),
                    textcoords="offset points",
                    fontsize=8,
                )
    else:
        ax.text(0.5, 0.5, "No accepted updates", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Epoch", ylabel="False acceptance rate", ylim=(-0.03, 1.03), title=f"FAR · {label}")
    ax.grid(alpha=0.25)
    path = destination / "far_vs_epoch.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths


def generate_comparison_plots(
    run_dirs: Iterable[str | Path], output_dir: str | Path
) -> list[Path]:
    """Make one validation-size × epoch gain-gap heatmap per model/domain/seed.

    A cell is (validation gain from baseline) minus (test gain from baseline).
    Runs from different datasets, models, or seeds never share a heatmap.
    """

    grouped: dict[tuple[str, str, int], list[tuple[float, RunStore]]] = defaultdict(list)
    for run_dir in run_dirs:
        store = RunStore(run_dir)
        rows = _epoch_rows(store)
        if not rows:
            continue
        config = store.load_config() or {}
        source = rows[0]
        dataset = str(source.get("dataset", config.get("dataset", "unknown")))
        model = str(source.get("model", config.get("model", "unknown")))
        seed = int(source.get("seed", config.get("seed", 0)))
        fraction = float(
            source.get("validation_fraction", config.get("validation_fraction", 1.0))
        )
        grouped[(dataset, model, seed)].append((fraction, store))
    if not grouped:
        return []

    plt = _matplotlib()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for (dataset, model, seed), runs in sorted(grouped.items()):
        fractions = [fraction for fraction, _ in runs]
        if len(set(fractions)) != len(fractions):
            raise ValueError(f"Duplicate validation fractions for {dataset}/{model}/seed {seed}")
        runs.sort(key=lambda item: item[0])
        epoch_numbers = sorted(
            {int(row["epoch"]) for _, store in runs for row in _epoch_rows(store)}
        )
        matrix: list[list[float]] = []
        for _, store in runs:
            baseline = _baseline(store)
            if baseline is None:
                raise ValueError(f"Missing baseline for {store.run_dir}")
            per_epoch = {int(row["epoch"]): row for row in _epoch_rows(store)}
            matrix.append(
                [
                    validation_test_gain_gap(
                        per_epoch[epoch]["validation_accuracy"],
                        per_epoch[epoch]["test_accuracy"],
                        baseline["validation_accuracy"],
                        baseline["test_accuracy"],
                    )
                    if epoch in per_epoch
                    else float("nan")
                    for epoch in epoch_numbers
                ]
            )
        import numpy as np

        data = np.asarray(matrix, dtype=float)
        finite = data[np.isfinite(data)]
        limit = max(float(np.max(np.abs(finite))) if len(finite) else 0.0, 0.01)
        fig, ax = plt.subplots(
            figsize=(max(6, len(epoch_numbers) * 0.65), max(3, len(runs) * 0.55 + 1.8)),
            constrained_layout=True,
        )
        heatmap = ax.imshow(data, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(epoch_numbers)), labels=epoch_numbers)
        ax.set_yticks(range(len(runs)), labels=[f"{fraction:g}" for fraction, _ in runs])
        ax.set(
            xlabel="Epoch",
            ylabel="Validation fraction",
            title=f"Validation–test gain gap · {dataset} · {model} · seed {seed}",
        )
        fig.colorbar(heatmap, ax=ax, label="Validation gain − test gain")
        filename = (
            f"gain_gap_heatmap_{_file_slug(dataset)}_{_file_slug(model)}_seed_{seed}.png"
        )
        path = destination / filename
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def write_summary_csv(run_dirs: Iterable[str | Path], output_path: str | Path) -> Path:
    """Summarize final outcomes across seeds without combining datasets.

    Each CSV row represents one dataset, model, and validation fraction. FAR
    uses summed accepted-update counts, rather than averaging per-seed rates.
    Standard deviation is blank for a single seed.
    """

    groups: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for run_dir in run_dirs:
        store = RunStore(run_dir)
        rows = _epoch_rows(store)
        if not rows:
            continue
        final = rows[-1]
        baseline = _baseline(store)
        if baseline is None:
            raise ValueError(f"Missing baseline for {store.run_dir}")
        config = store.load_config() or {}
        dataset = str(final.get("dataset", config.get("dataset", "unknown")))
        model = str(final.get("model", config.get("model", "unknown")))
        fraction = float(
            final.get("validation_fraction", config.get("validation_fraction", 1.0))
        )
        seed = int(final.get("seed", config.get("seed", 0)))
        groups[(dataset, model, fraction)].append(
            {
                "seed": seed,
                "validation_accuracy": float(final["validation_accuracy"]),
                "test_accuracy": float(final["test_accuracy"]),
                "gain_gap": validation_test_gain_gap(
                    final["validation_accuracy"],
                    final["test_accuracy"],
                    baseline["validation_accuracy"],
                    baseline["test_accuracy"],
                ),
                "far_numerator": int(final.get("far_numerator", 0)),
                "far_denominator": int(final.get("far_denominator", 0)),
            }
        )

    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=[
            "dataset",
            "model",
            "validation_fraction",
            "seed_count",
            "validation_accuracy_mean",
            "validation_accuracy_std",
            "test_accuracy_mean",
            "test_accuracy_std",
            "gain_gap_mean",
            "gain_gap_std",
            "far_numerator",
            "far_denominator",
            "far_rate",
        ],
    )
    writer.writeheader()
    for (dataset, model, fraction), entries in sorted(groups.items()):
        seeds = [entry["seed"] for entry in entries]
        if len(set(seeds)) != len(seeds):
            raise ValueError(
                f"Duplicate seeds for {dataset}/{model}/validation fraction {fraction}"
            )

        def mean_and_std(key: str) -> tuple[float, float | None]:
            values = [entry[key] for entry in entries]
            return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else None

        val_mean, val_std = mean_and_std("validation_accuracy")
        test_mean, test_std = mean_and_std("test_accuracy")
        gap_mean, gap_std = mean_and_std("gain_gap")
        far_numerator = sum(entry["far_numerator"] for entry in entries)
        far_denominator = sum(entry["far_denominator"] for entry in entries)
        writer.writerow(
            {
                "dataset": dataset,
                "model": model,
                "validation_fraction": fraction,
                "seed_count": len(seeds),
                "validation_accuracy_mean": val_mean,
                "validation_accuracy_std": val_std,
                "test_accuracy_mean": test_mean,
                "test_accuracy_std": test_std,
                "gain_gap_mean": gap_mean,
                "gain_gap_std": gap_std,
                "far_numerator": far_numerator,
                "far_denominator": far_denominator,
                "far_rate": far_numerator / far_denominator if far_denominator else None,
            }
        )
    return _atomic_write(Path(output_path), output.getvalue().encode("utf-8"))
