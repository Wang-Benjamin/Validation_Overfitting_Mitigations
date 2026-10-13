"""Measure vLLM output throughput and accuracy on fixed HARP validation prompts (report only).

Sends the same questions (the first ``--questions`` of the seed's validation
order) with the empty skill through the experiment's own solver path, and
appends one JSON line per measurement to ``--out``: wall time, prompt and
completion tokens, output tokens per second, and accuracy. Run it against the
vLLM server as configured for the experiment; scripts/server/bench_vllm.sh
restarts vLLM with each variant and calls this script. It never changes the
experiment's model or settings.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence
import urllib.request

from validation_overfitting.config import load_config
from validation_overfitting.datasets import load_dataset_bundle
from validation_overfitting.datasets.base import Example
from validation_overfitting.datasets.splits import validation_subset
from validation_overfitting.evaluation.evaluate import evaluate_pass
from validation_overfitting.llm.client import make_dspy_lm, token_delta
from validation_overfitting.llm.solver import Solver


def measure(questions: Sequence[Example], solver: Any, counter: Any) -> dict[str, Any]:
    before = counter.snapshot()
    started = time.monotonic()
    accuracy, _ = evaluate_pass(questions, solver=solver, skill="")
    wall = time.monotonic() - started
    tokens = token_delta(counter.snapshot(), before)
    return {
        "questions": len(questions),
        "wall_s": round(wall, 3),
        **tokens,
        "output_tokens_per_s": round(tokens["completion_tokens"] / wall, 2) if wall > 0 else None,
        "accuracy": accuracy,
    }


def _served_models(api_base: str, api_key: str | None) -> list[str]:
    request = urllib.request.Request(api_base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {api_key or ''}"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return [f"{entry.get('id')} (root {entry.get('root')})" for entry in json.load(response).get("data", [])]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model", default="qwen", help="model name in the config")
    parser.add_argument("--label", required=True, help="variant label, e.g. a_current")
    parser.add_argument("--vllm-args", default="", help="the vLLM flags of this variant, for the record")
    parser.add_argument("--questions", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="logs/vllm_throughput.jsonl")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    model = next(m for m in config.models if m.name == args.model)
    dataset = next(d for d in config.datasets if d.name == "harp")
    bundle = load_dataset_bundle("harp", args.seed, **dataset.loader_options())
    questions = validation_subset(bundle.validation, 1.0, args.seed)[: args.questions]
    lm = make_dspy_lm(
        model.model, model.resolved_api_base(), model.resolved_api_key(),
        temperature=model.solver_temperature, max_tokens=model.max_tokens, num_retries=model.api_retries,
    )
    result = {
        "label": args.label,
        "vllm_args": args.vllm_args,
        "served_models": _served_models(model.resolved_api_base(), model.resolved_api_key() or os.environ.get("OPENAI_API_KEY")),
        "solver_temperature": model.solver_temperature,
        "concurrent_requests": int(os.environ.get("VO_NUM_THREADS", "1") or 1),
        **measure(questions, Solver(lm=lm), lm.token_counter),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")
    json.dump(result, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
