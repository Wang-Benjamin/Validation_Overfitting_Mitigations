"""Summary tables across runs."""

from __future__ import annotations

import csv
import io
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..evaluation.metrics import validation_test_gain_gap
from ..utils.io import _atomic_write
from .store import RunStore, _baseline, _epoch_rows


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
