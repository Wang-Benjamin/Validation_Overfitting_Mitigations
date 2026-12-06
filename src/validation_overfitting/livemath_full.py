"""Full frozen-snapshot, paired seed-zero LiveMathematicianBench experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from threading import Event

from . import harp_plateau
from .config import DatasetConfig
from .datasets import load_dataset_bundle
from .harp_pilot import export_epochs, watch
from .livemath_plateau import LiveMathAdapter, MODEL
from .skillopt.adapter import BatchSpec, HarpDataLoader
from .skillopt.compat import atomic_json
from .skillopt.config import load_config
from .utils.io import _atomic_write, _save_immutable_json

PARENT = Path("runs/livemath_full_12epoch")
ROOT = PARENT / "qwen/seed_0"
PILOT = Path("pilots/livemath/qwen/seed_0")
ROUNDS = 12


def read(path):
    return json.loads(path.read_bytes())


class ScheduledLoader(HarpDataLoader):
    def plan_train_epoch(self, *, epoch, steps_per_epoch, accumulation, batch_size, seed, **kwargs):
        ids = self.bundle.metadata["train_schedule"][epoch - 1]
        if steps_per_epoch != 1 or accumulation != 1 or batch_size != len(ids):
            raise ValueError("Expected one complete disjoint train batch per update")
        items = {row["example_id"]: row for row in self.train_items}
        return [BatchSpec(phase="train", split="train", seed=seed + epoch * 1000 + 1,
                          batch_size=len(ids), payload=[items[i] for i in ids],
                          metadata={"epoch": epoch, "batch_index": 0, "example_ids": ids})]


class FullAdapter(LiveMathAdapter):
    def __init__(self, bundle, validation, config, backend):
        super().__init__(bundle, validation, config, backend)
        self.dataloader = ScheduledLoader(bundle, validation, config)


def prepare():
    full = load_dataset_bundle("livemath", 0)
    prior = read(PILOT / "shared_manifest.json")
    groups = full.metadata["partition_ids"]
    if full.revision != prior["revision"] or groups != prior["metadata"]["full_partition_ids"]:
        raise ValueError("Full snapshot or split has drifted from the completed pilot")
    papers = full.metadata["source_paper_ids"]
    seen_ids, seen_papers = set(), set()
    for values in groups.values():
        ids = set(values)
        sources = {papers[i] for i in ids}
        if len(ids) != len(values) or ids & seen_ids or sources & seen_papers:
            raise ValueError("Duplicate question or cross-partition paper")
        seen_ids.update(ids)
        seen_papers.update(sources)
    if len(seen_ids) != len(papers) or len(groups["reserve"]) < round(.2 * len(groups["initial_active"])):
        raise ValueError("Incomplete partition or insufficient reserve")
    order = sorted(groups["train"])
    Random(0).shuffle(order)
    width, remainder = divmod(len(order), ROUNDS)
    if remainder:
        raise ValueError("Unexpected pinned training split size")
    schedule = [order[i:i+width] for i in range(0, len(order), width)]
    full = replace(full, metadata={**full.metadata, "train_schedule": schedule})
    config = load_config("configs/skillopt.yaml")
    model = next(m for m in config.models if m.name == "qwen")
    old_settings = read(PILOT / "fixed/experiment.json")
    if model.public_dict() != old_settings["model_config"] or model.model != "openai/" + MODEL:
        raise ValueError("Model configuration differs from the pilot")
    dataset = DatasetConfig("livemath")
    config = replace(config, models=(model,), datasets=(dataset,), epochs=ROUNDS, batch_size=width,
                     train_examples=width, minibatch_size=old_settings["training"]["minibatch_size"],
                     use_slow_update=False, use_meta_skill=False)
    _save_immutable_json(ROOT / "shared_manifest.json", full.manifest())
    _save_immutable_json(ROOT / "config.json", config.public_dict())
    return full, config, model, dataset


def compare():
    result = harp_plateau.compare([ROOT / arm for arm in harp_plateau.ARMS])
    manifest = read(ROOT / "shared_manifest.json")
    tables = []
    for arm in harp_plateau.ARMS:
        root = ROOT / arm
        scores = result[arm]
        epochs = scores["rounds"]
        if len(epochs) != ROUNDS or scores["test_size"] != len(manifest["split_ids"]["test"]):
            raise ValueError("Incomplete run")
        for epoch, planned in enumerate(manifest["metadata"]["train_schedule"], 1):
            step = root / f"native/steps/step_{epoch:04d}"
            paths = sorted((step / "rollout").rglob("rollouts.json"))
            actual = [r["example_id"] for path in paths for r in read(path)]
            if actual != planned:
                raise ValueError(f"Training exposure mismatch in {step}")
        for i, skill in enumerate(scores["skills"]):
            rows = read(root / f"test/skill_{i:04d}/rollouts.json")
            if [r["example_id"] for r in rows] != manifest["split_ids"]["test"]:
                raise ValueError("Test IDs changed")
            skill["test_correct"] = sum(r["hard"] for r in rows)
            if skill["test_correct"] / len(rows) != skill["test_accuracy"]:
                raise ValueError("Test score mismatch")
        n = scores["accepted_updates"]
        scores.update(initial_test_correct=scores["skills"][0]["test_correct"],
                      final_test_correct=scores["skills"][-1]["test_correct"],
                      test_improvements=n-scores["test_ties"]-scores["test_regressions"],
                      far=scores["test_regressions_or_ties"]/n if n else None)
        export_epochs(root)
        csvfile = root / "metrics/epochs.csv"
        with csvfile.open() as stream:
            records = list(csv.DictReader(stream))
        if len(records) != ROUNDS or any(not r["retained_test_accuracy"] for r in records):
            raise ValueError("Incomplete epoch measurements")
        lines = csvfile.read_text().splitlines(keepends=True)
        tables.extend(lines if not tables else lines[1:])
    result["partition_sizes"] = manifest["metadata"]["partition_sizes"]
    result["final_test_difference_pp_refresh_minus_fixed"] = 100 * (
        result["refresh_on_plateau"]["final_test_accuracy"] - result["fixed"]["final_test_accuracy"])
    _atomic_write(ROOT / "epochs.csv", "".join(tables).encode())
    atomic_json(ROOT / "comparison.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "resume", "compare"))
    parser.add_argument("--arm", choices=harp_plateau.ARMS)
    args = parser.parse_args()
    full, config, model, dataset = prepare()
    if args.action == "prepare":
        print(full.revision, full.metadata["partition_sizes"])
        return
    if args.action == "compare":
        compare()
        return
    if not args.arm:
        parser.error("--arm is required")
    probe = PARENT / "checks/qwen/seed_0/preflight"
    identity = read(probe / "identity.json")
    if (not read(probe / "probe.json")["passed"] or identity["revision"] != full.revision
            or identity["endpoint"] != model.resolved_api_base() or identity["model"] != model.public_dict()):
        raise ValueError("Matching real preflight required")
    root = ROOT / args.arm
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        progress = pool.submit(watch, root, stop)
        try:
            harp_plateau.run(config, model, dataset, 0, args.arm, root, bundle=full,
                             adapter_type=FullAdapter, resume=args.action == "resume")
        finally:
            stop.set()
            progress.result()
            export_epochs(root)


if __name__ == "__main__":
    main()
