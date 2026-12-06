"""Paired HARP pilot with an atomic CSV of completed epochs per arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from random import Random
from threading import Event

from . import harp_plateau
from .datasets import load_dataset_bundle
from .skillopt.compat import atomic_json
from .skillopt.config import load_config
from .utils.io import _atomic_write, _save_immutable_json


def export_epochs(root):
    native = root / "native"
    pointer = native / "checkpoints/latest.json"
    if not pointer.exists():
        return
    snapshot = json.loads((native / json.loads(pointer.read_bytes())["path"]).read_bytes())
    selection = snapshot["state"]["progress"].get("selection", {})
    decisions = {r["epoch"]: r for r in snapshot["history"]}
    refreshes = {r["epoch"]: r for r in selection.get("refreshes", [])}
    summary = root / "metrics/plateau_summary.json"
    scores = {}
    if summary.exists():
        scores = {s["epoch"]: s["test_accuracy"] for s in json.loads(summary.read_bytes())["skills"]}
    test_accuracy = scores.get(0)
    rows = []
    for epoch_row in selection.get("rounds", []):
        epoch = epoch_row["epoch"]
        step = decisions[epoch]  # One fast proposal per epoch in this pilot.
        refresh = refreshes.get(epoch, {})
        test_accuracy = scores.get(epoch, test_accuracy)
        rows.append(dict(arm=root.name, epoch=epoch, active_version=epoch_row["version"],
                         active_size=epoch_row["size"], train_accuracy=step["rollout_hard"],
                         incumbent_start_correct=epoch_row["start_correct"],
                         candidate_accuracy=step.get("selection_hard"), action=step["action"],
                         incumbent_end_correct=epoch_row["end_correct"], plateau_count=epoch_row["counter"],
                         refresh_predictions=refresh.get("predictions", 0),
                         refreshed_incumbent_correct=refresh.get("baseline_correct"),
                         outgoing=json.dumps(refresh.get("outgoing", [])), incoming=json.dumps(refresh.get("incoming", [])),
                         retained_test_accuracy=test_accuracy))
    if rows:
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = root / "metrics/epochs.csv"
        content = buf.getvalue().encode()
        if not path.exists() or path.read_bytes() != content:
            _atomic_write(path, content)


def watch(root, stop):
    while not stop.wait(5):
        export_epochs(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "compare"))
    parser.add_argument("--arm", choices=harp_plateau.ARMS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full", action="store_true",
                        help="Use complete HARP partitions and 200 training examples per epoch")
    args = parser.parse_args()
    output = "runs/harp_full_12epoch" if args.full else "pilots/harp_12epoch"
    parent = Path(output) / "qwen" / f"seed_{args.seed}"
    if args.action == "compare":
        result = harp_plateau.compare([parent / a for a in harp_plateau.ARMS])
        atomic_json(parent / "comparison.json", result)
        tables = []
        for arm in harp_plateau.ARMS:
            export_epochs(parent / arm)
            table = (parent / arm / "metrics/epochs.csv").read_text().splitlines(keepends=True)
            tables.extend(table if not tables else table[1:])
        _atomic_write(parent / "epochs.csv", "".join(tables).encode())
        return
    if not args.arm:
        parser.error("select --arm")
    root = parent / args.arm
    base_config = load_config("configs/skillopt.yaml")
    samples = base_config.train_examples if args.full else 4
    config = replace(base_config, epochs=12, train_examples=samples, batch_size=samples,
                     minibatch_size=base_config.minibatch_size if args.full else 2,
                     use_slow_update=False, use_meta_skill=False)
    model = next(m for m in config.models if m.name == "qwen")
    dataset = next(d for d in config.datasets if d.name == "harp")
    full = load_dataset_bundle("harp", args.seed, plateau_split=True, **dataset.loader_options())
    bundle = full
    if not args.full:
        rng = Random(args.seed)
        ids = full.metadata["partition_ids"].copy()
        lookup = {ex.id: ex for ex in full.validation}
        ids["initial_active"] = rng.sample(ids["initial_active"], 10)
        ids["reserve"] = rng.sample(ids["reserve"], 10)
        test = tuple(rng.sample(full.test, 61))
        ids["test"] = [ex.id for ex in test]
        bundle = replace(full, validation=tuple(lookup[i] for i in ids["initial_active"] + ids["reserve"]),
                         test=test, metadata={**full.metadata, "full_partition_ids": full.metadata["partition_ids"],
                                              "partition_ids": ids, "pilot_partition_sizes": {k: len(v) for k, v in ids.items()}})
    _save_immutable_json(parent / "shared_manifest.json", bundle.manifest())
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        watcher = pool.submit(watch, root, stop)
        try:
            harp_plateau.run(config, model, dataset, args.seed, args.arm, root, bundle=bundle,
                             resume=args.action == "resume")
        finally:
            stop.set()
            watcher.result()
            export_epochs(root)


if __name__ == "__main__":
    main()
