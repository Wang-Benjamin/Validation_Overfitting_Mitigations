"""Seed-zero Qwen non-thinking pilot using the paired SkillOpt plateau runner."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random

from . import harp_plateau
from .config import DatasetConfig
from .datasets import load_dataset_bundle
from .datasets.livemath import LiveMathDataset, extract_answer
from .skillopt import runner
from .skillopt.adapter import HarpAdapter
from .skillopt.compat import atomic_json
from .skillopt.config import load_config
from .utils.io import _save_immutable_json

MODEL = "Qwen/Qwen3-4B"


def diagnostics(rows):
    n = len(rows)
    correct = sum(row["hard"] for row in rows)
    unparsed = sum(row["grading"]["extracted"] is None for row in rows)
    return dict(n=n, correct=correct, wrong=n-correct-unparsed, unparsed=unparsed,
                truncated=sum(row["usage"]["finish_reason"] == "length" for row in rows),
                accuracy=correct/n, extraction_rate=1-unparsed/n)


class LiveMathAdapter(HarpAdapter):
    instruction = LiveMathDataset.instruction

    @staticmethod
    def _math_prompt():
        return ("Diagnose theorem comprehension, quantifier scope, hypotheses and choice extraction. "
                "Derive reusable checks from the supplied training evidence. Return an empty edits "
                "list when no generalizable change is supported.")

    def rollout(self, env_manager, skill_content, out_dir, **kwargs):
        rows = super().rollout(env_manager, skill_content, out_dir, **kwargs)
        atomic_json(Path(out_dir) / "diagnostics.json", diagnostics(rows))
        return rows


def pilot_bundle(bundle):
    parts = bundle.metadata["partition_ids"].copy()
    lookup = {ex.id: ex for ex in bundle.validation}
    rng = Random(bundle.seed)
    parts["initial_active"] = rng.sample(parts["initial_active"], 10)
    parts["reserve"] = rng.sample(parts["reserve"], 5)
    return replace(bundle, validation=tuple(lookup[i] for i in parts["initial_active"] + parts["reserve"]),
                   metadata={**bundle.metadata, "full_partition_ids": bundle.metadata["partition_ids"],
                             "pilot_partition_sizes": {k: len(v) for k, v in parts.items()},
                             "partition_ids": parts})


def inspect_probe(root, bundle):
    rows = runner._read(root / "native/selection_eval_baseline/rollouts.json")
    labels = {ex.id: ex.grading_payload["answer_choice"] for ex in bundle.train}
    if len(rows) != 20 or {r["example_id"] for r in rows} != set(labels):
        raise ValueError("Preflight must cover exactly the 20 selected train IDs")
    examples = {}
    for row in rows:
        answer = extract_answer(row["predicted_answer"])
        if row["hard"] != (answer == labels[row["example_id"]]) or row["grading"]["extracted"] != answer:
            raise ValueError("Preflight score disagrees with the official label")
        kind = "truncated" if row["usage"]["finish_reason"] == "length" else row["grading"]["outcome"]
        examples.setdefault(kind, row)
    sample = list(examples.values())
    for row in rows:
        if len(sample) >= 3:
            break
        if row not in sample:
            sample.append(row)
    report = dict(**diagnostics(rows), examples=[
        dict(id=r["example_id"], gold=labels[r["example_id"]], extracted=r["grading"]["extracted"],
             finish_reason=r["usage"]["finish_reason"], raw=r["predicted_answer"]) for r in sample])
    roles = {}
    for path in (root / "calls").glob("*/*.json"):
        call = runner._read(path)
        pair = (call["request"]["model"], call["response"].get("model"))
        roles.setdefault(call["role"], set()).add(pair)
    report["models"] = {role: sorted(pairs) for role, pairs in roles.items()}
    candidate = root / "native/steps/step_0001/candidate_skill.md"
    edits = runner._read(candidate.with_name("edit_apply_report.json"))
    report["applied_candidate"] = bool(candidate.exists() and candidate.read_text().strip()
                                       and any(e["status"].startswith("applied") for e in edits))
    report["passed"] = (report["extraction_rate"] > 0 and report["applied_candidate"]
                        and all(roles.get(role) == {(MODEL, MODEL)} for role in ("target", "optimizer")))
    atomic_json(root / "probe.json", report)
    if not report["passed"]:
        raise RuntimeError(f"Pilot preflight failed. Inspect {root / 'probe.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "resume", "compare"))
    parser.add_argument("--model", choices=["qwen"], default="qwen")
    parser.add_argument("--seed", type=int, choices=[0], default=0)
    parser.add_argument("--arm", choices=harp_plateau.ARMS)
    parser.add_argument("--output-dir", type=Path, default=Path("pilots/livemath"))
    args = parser.parse_args()
    root = args.output_dir / args.model / f"seed_{args.seed}"
    if args.action == "compare":
        result = harp_plateau.compare([root / arm for arm in harp_plateau.ARMS])
        atomic_json(root / "comparison.json", result)
    else:
        original = load_config("configs/skillopt.yaml")
        dataset = DatasetConfig("livemath")
        model = next(m for m in original.models if m.name == args.model)
        if model.model != "openai/" + MODEL or model.tokenizer_model != MODEL or model.enable_thinking:
            raise ValueError("Expected the repository's non-thinking Qwen3-4B configuration")
        config = replace(original, models=(model,), datasets=(dataset,), epochs=6, train_examples=4,
                         batch_size=4, minibatch_size=2, use_slow_update=False, use_meta_skill=False)
        full = load_dataset_bundle(dataset.name, args.seed)
        bundle = pilot_bundle(full)
        manifest = bundle.manifest()
        _save_immutable_json(root / "shared_manifest.json", manifest)
        if args.action == "prepare":
            result = dict(full=full.metadata["partition_sizes"],
                          pilot={k: len(v) for k, v in bundle.metadata["partition_ids"].items()},
                          papers=full.metadata["paper_count"], revision=full.revision)
        else:
            probe = args.action == "preflight"
            probe_root = root / "preflight"
            identity = dict(model=model.public_dict(), endpoint=model.resolved_api_base(),
                            revision=full.revision, partitions=bundle.split_hashes, seed=args.seed)
            if probe:
                sample = tuple(Random(args.seed).sample(full.train, 20))
                bundle = replace(full, train=sample, validation=sample, test=(), metadata={
                    "partition_ids": {"initial_active": [ex.id for ex in sample], "reserve": []}})
                config = replace(config, epochs=1)
                _save_immutable_json(probe_root / "identity.json", identity)
            else:
                if not args.arm:
                    parser.error("run and resume require --arm")
                if (runner._read(probe_root / "identity.json") != identity or
                        not runner._read(probe_root / "probe.json").get("passed")):
                    parser.error("Run a successful matching train-only preflight first")
            result = harp_plateau.run(config, model, dataset, args.seed, "fixed" if probe else args.arm,
                                      probe_root if probe else root / args.arm, bundle=bundle,
                                      adapter_type=LiveMathAdapter, after_training=inspect_probe if probe else None,
                                      resume=args.action == "resume")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
