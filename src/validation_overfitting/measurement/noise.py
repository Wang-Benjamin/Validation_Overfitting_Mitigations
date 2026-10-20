"""Evaluation noise: score the empty skill repeatedly on the same questions.

The shared baseline is repeat 0. Repeats 1..R-1 answer the FULL validation
split again, and repeat 1 answers the test split again, through the same
solver. Each repeat's per-question correctness is saved, and the report gives
the accuracy of every repeat, their mean and standard deviation, and the
per-question flip rate: the share of questions whose correctness is not the
same in every repeat. At solver temperature 0 the repeats can only differ
through serving nondeterminism (request batching, numerics), which the
report states.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..datasets.base import DatasetBundle
from ..evaluation.evaluate import evaluate_pass
from ..evaluation.metrics import mean_std
from ..optimization.baseline import SharedBaseline
from ..results.checkpoints import StageCheckpoint
from ..utils.io import _atomic_write, _json_bytes, _load_jsonl, _save_immutable_bytes
from ..utils.progress import progress


def _correctness_file(path: Path, records: Sequence[Mapping[str, Any]]) -> Path:
    data = b"".join(
        _json_bytes({"id": record["id"], "answer": record["answer"], "correct": bool(record["correct"])})
        for record in records
    )
    return _save_immutable_bytes(path, data)


def flip_rate(repeats: Sequence[Mapping[str, bool]]) -> float | None:
    """Share of questions answered in every repeat whose correctness is not always the same."""

    if len(repeats) < 2:
        return None
    common = set.intersection(*(set(repeat) for repeat in repeats))
    if not common:
        return None
    return sum(len({repeat[q] for repeat in repeats}) > 1 for q in common) / len(common)


def _split_report(repeats: Sequence[Mapping[str, bool]]) -> dict[str, Any]:
    accuracies = [sum(repeat.values()) / len(repeat) for repeat in repeats]
    return {
        "repeats": len(repeats),
        "accuracies": accuracies,
        "accuracy": mean_std(accuracies),
        "flip_rate": flip_rate(repeats),
    }


def measure_noise(
    directory: str | Path,
    bundle: DatasetBundle,
    baseline: SharedBaseline,
    *,
    solver: Any,
    repeats: int,
    temperature: float,
    seed_sent: int | None = None,
) -> dict[str, Any]:
    """Run the missing repeats (resumable) and write ``noise_report.json``."""

    if repeats < 2:
        raise ValueError("repeats must be at least 2 (the shared baseline is repeat 0)")
    directory = Path(directory)
    checkpoint = StageCheckpoint(directory / "checkpoints")
    progress(
        f"noise: solver temperature {temperature}, sampling seed sent to the server: "
        f"{'none' if seed_sent is None else seed_sent}"
    )
    plan = [("validation", bundle.validation, number) for number in range(1, repeats)]
    plan.append(("test", bundle.test, 1))
    for split, examples, number in plan:
        path = directory / f"{split}_repeat_{number:02d}.jsonl"
        if path.exists():
            continue
        progress(f"noise: {split} repeat {number} on {len(examples)} questions with the empty skill")
        _, records = evaluate_pass(
            examples, solver=solver, skill="", answer_log=checkpoint.answers(f"{split}_repeat_{number:02d}")
        )
        _correctness_file(path, records)
    checkpoint.remove()

    def correctness(split: str, count: int) -> list[dict[str, bool]]:
        base = baseline.validation.values() if split == "validation" else baseline.test
        loaded = [{record["id"]: bool(record["correct"]) for record in base}]
        for number in range(1, count):
            loaded.append({
                record["id"]: bool(record["correct"])
                for record in _load_jsonl(directory / f"{split}_repeat_{number:02d}.jsonl")
            })
        return loaded

    report = {
        "dataset": bundle.name,
        "seed": bundle.seed,
        "shared_baseline": {"path": str(baseline.directory), "sha256": baseline.sha256},
        "solver_temperature": temperature,
        "sampling_seed_sent": seed_sent,
        "validation": _split_report(correctness("validation", repeats)),
        "test": _split_report(correctness("test", 2)),
    }
    if temperature == 0:
        report["note"] = (
            "The solver temperature is 0, so repeats differ only through serving "
            "nondeterminism (request batching, numerics), not through sampling."
        )
    _atomic_write(directory / "noise_report.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return report
