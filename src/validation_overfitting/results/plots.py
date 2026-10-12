"""Per-run and cross-run, seed-aware plots.

Plotting imports matplotlib lazily; recording experiments does not depend on it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..evaluation.metrics import validation_test_gain_gap
from ..utils.hashing import _file_slug
from .store import RunStore, _baseline, _epoch_rows


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Plotting requires matplotlib") from exc
    return plt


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
