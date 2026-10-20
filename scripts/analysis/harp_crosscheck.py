"""Cross-check HARP grading (math-verify) against HARP's own reference checker.

Two modes, both offline and read-only:

  gold      Grade the boxed answer of each problem's first human solution with
            both graders. Every gold answer must parse, and both graders should
            accept nearly all solutions; disagreements are listed by problem ID.
  run DIR   Re-grade the saved predictions of one HARP run directory with the
            reference checker and compare with the recorded verdicts.

Prints a JSON summary with problem IDs only, never problem text. The
reference checker parses LaTeX with sympy's lark backend in this environment:
pip install -e '.[crosscheck]'.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.datasets.harp import (
    HARP_RAW_SHA256,
    HARP_RAW_URL,
    _boxed_choice,
    _grade_harp,
    _harp_example,
    _load_harp_rows,
    extract_last_boxed,
    harp_reference_check,
)
from validation_overfitting.evaluation.solution import final_answer
from validation_overfitting.evaluation.types import GraderExecutionError
from validation_overfitting.utils.io import _load_jsonl


def _reference_correct(example: Any, prediction: str) -> bool:
    payload = example.grading_payload
    if payload["format"] == "choice":
        return _boxed_choice(prediction) == payload["answer_choice"]
    return bool(harp_reference_check(prediction, payload["answer"])["is_correct"])


def _gold(args: argparse.Namespace) -> dict[str, Any]:
    rows = _load_harp_rows(None, args.source_url, args.sha256)
    counts: Counter[str] = Counter()
    disagreements: dict[str, list[str]] = {"math_verify_only": [], "reference_only": []}
    both_reject: list[str] = []
    gold_parse_failures: list[str] = []
    for row in rows:
        example = _harp_example(row)
        if example is None:
            continue
        solution = row.get("solution_1") or ""
        boxed = extract_last_boxed(solution)
        if boxed is None:
            counts["solution_without_box"] += 1
            continue
        prediction = f"\\boxed{{{boxed}}}"
        if example.grading_payload["format"] == "choice":
            counts["choice_problems_skipped"] += 1
            continue
        counts["checked"] += 1
        try:
            ours = _grade_harp(example, prediction).correct
        except GraderExecutionError:
            gold_parse_failures.append(example.id)
            continue
        reference = _reference_correct(example, prediction)
        counts[f"math_verify_{'accepts' if ours else 'rejects'}"] += 1
        counts[f"reference_{'accepts' if reference else 'rejects'}"] += 1
        if ours and not reference:
            disagreements["math_verify_only"].append(example.id)
        elif reference and not ours:
            disagreements["reference_only"].append(example.id)
        elif not ours:
            both_reject.append(example.id)
    return {
        "mode": "gold",
        "counts": dict(sorted(counts.items())),
        "gold_parse_failures": gold_parse_failures,
        "disagreements": disagreements,
        "both_reject": both_reject,
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset"] != "harp":
        raise SystemExit(f"{run_dir} is not a HARP run")
    metadata = manifest["dataset_metadata"]
    bundle = load_dataset_bundle(
        "harp", manifest["seed"], source_url=metadata["source_url"], sha256=metadata["source_sha256"],
        split_seed=metadata["split_seed"],
    )
    examples = {example.id: example for split in (bundle.train, bundle.validation, bundle.test) for example in split}
    counts: Counter[str] = Counter()
    disagreements: list[dict[str, Any]] = []
    for path in sorted(p for split in ("train", "validation", "test") for p in (run_dir / split).glob("*.jsonl")):
        for record in _load_jsonl(path):
            reference = _reference_correct(examples[record["id"]], final_answer(record["answer"]))
            counts["checked"] += 1
            if reference != record["correct"]:
                disagreements.append({"file": path.name, "id": record["id"], "recorded": record["correct"], "reference": reference})
    counts["disagreements"] = len(disagreements)
    return {"mode": "run", "run_dir": str(run_dir), "counts": dict(counts), "disagreements": disagreements}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="mode", required=True)
    gold = commands.add_parser("gold", help="Grade each problem's own solution with both graders")
    gold.add_argument("--source-url", default=HARP_RAW_URL)
    gold.add_argument("--sha256", default=HARP_RAW_SHA256)
    run = commands.add_parser("run", help="Re-grade one HARP run's predictions with the reference checker")
    run.add_argument("run_dir")
    args = parser.parse_args(argv)
    summary = _gold(args) if args.mode == "gold" else _run(args)
    json.dump(summary, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
