"""Paired HARP validation-refresh experiment using the frozen SkillOpt trainer."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from random import Random

import yaml

from .skillopt import runner
from .skillopt.compat import atomic_json, restore_runtime_snapshot, run_lock
from .skillopt.config import load_config
from .utils.io import _save_immutable_bytes, _save_immutable_json

ARMS = ("fixed", "refresh_on_plateau")


class SelectionPolicy:
    def __init__(self, adapter, arm, patience, fraction, seed, root):
        self.adapter = adapter
        self.arm, self.patience, self.fraction = arm, patience, fraction
        self.seed, self.root = seed, root
        bundle = adapter.dataloader.bundle
        self.pool = {ex.id: ex for ex in bundle.validation}
        self.groups = bundle.metadata["partition_ids"]

    def _activate(self, ids):
        from .skillopt.adapter import _item

        loader = self.adapter.dataloader
        loader.validation_examples = tuple(self.pool[key] for key in ids)
        loader.val_items = [_item(ex, "validation") for ex in loader.validation_examples]

    def restore(self, progress):
        self.state = progress.setdefault("selection", {
            "active": list(self.groups["initial_active"]), "reserve": list(self.groups["reserve"]),
            "retired": [], "version": 0, "counter": 0, "exhausted": False,
            "rounds": [], "refreshes": [],
        })
        self._activate(self.state["active"])

    def _replacement(self, count):
        state = self.state
        rng = Random(f"{self.seed}:refresh:{state['version']}")
        outgoing = rng.sample(state["active"], count)
        reserve = state["reserve"].copy()
        rng.shuffle(reserve)
        # Satisfy all exact matches before assigning any fallback seats.
        by_category = defaultdict(list)
        for key in reserve:
            by_category[self.pool[key].category].append(key)
        incoming, unmatched = [], []
        for key in outgoing:
            matches = by_category[self.pool[key].category]
            if matches:
                incoming.append(matches.pop())
            else:
                unmatched.append(key)
        chosen = set(incoming)
        remaining = [key for key in reserve if key not in chosen]
        for key in unmatched:
            level, _, subject = (self.pool[key].category or "").partition("/")
            def similarity(candidate):
                other_level, _, other_subject = (self.pool[candidate].category or "").partition("/")
                return int(level == other_level) + int(subject == other_subject)
            match = max(remaining, key=similarity)
            incoming.append(match)
            remaining.remove(match)
        return outgoing, incoming

    def finish_epoch(self, progress, epoch, before, after, skill):
        from skillopt.utils import compute_score

        state = progress["selection"]
        size = len(state["active"])
        start, end = round(before * size), round(after * size)
        state["counter"] = 0 if end > start else state["counter"] + 1
        state["rounds"].append(dict(epoch=epoch, version=state["version"], size=size,
                                    start_correct=start, end_correct=end, counter=state["counter"]))
        if self.arm == "fixed" or state["exhausted"] or state["counter"] < self.patience:
            return None
        count = max(1, math.floor(size * self.fraction + 0.5))
        if len(state["reserve"]) < count:
            state["exhausted"] = True
            return None
        outgoing, incoming = self._replacement(count)
        removed, added = set(outgoing), set(incoming)
        active = [key for key in state["active"] if key not in removed] + incoming
        version = state["version"] + 1
        self._activate(active)
        env = self.adapter.build_eval_env(0, "valid_seen", self.seed)
        with self.adapter.backend.operation(f"refresh/version_{version}"):
            rows = self.adapter.rollout(env, skill, str(self.root / "native" / f"refresh_{version:04d}"))
        if [r["example_id"] for r in rows] != active:
            raise ValueError("Refresh baseline does not cover the new active set")
        scores = compute_score(rows)
        state.update(active=active, reserve=[key for key in state["reserve"] if key not in added],
                     retired=state["retired"] + outgoing, version=version, counter=0)
        state["refreshes"].append(dict(epoch=epoch, version=version, outgoing=outgoing, incoming=incoming,
                                       predictions=size, baseline_correct=sum(row["hard"] for row in rows)))
        return scores


class OfflineObserver(runner.ExperimentObserver):
    """Only route backend stages during evolution. All measurements follow training."""

    def __call__(self, event, **payload):
        if event in ("stage", "optimizer_check"):
            super().__call__(event, **payload)

    def measure(self, state):
        native = self.run_dir / "native"
        history = defaultdict(list)
        for row in runner._read_native_history(self.run_dir):
            history[row["epoch"]].append((row, native / "steps" / f"step_{row['step']:04d}"))
        measurements = []

        def score(directory, filename, **details):
            version = len(measurements)
            skill = (directory / filename).read_bytes().decode()
            path = self._save_skill(version, skill)
            key = f"skill_{version:04d}"
            output = self.run_dir / "test" / key / "measurement.json"
            saved = runner._read(output)
            if not saved:
                saved = dict(test_accuracy=self._test(key, skill), skill_path=path, **details)
                _save_immutable_json(output, saved)
            measurements.append(saved)
            return saved["test_accuracy"]

        previous_test = score(native / "skills", "skill_v0000.md", epoch=0)
        initial = previous_test
        attempts = 0
        for epoch_row in state["rounds"]:
            epoch = epoch_row["epoch"]
            decisions = history[epoch]
            slow_dir = native / "slow_update" / f"epoch_{epoch:02d}"
            decisions.append((runner._read(slow_dir / "slow_result.json"), slow_dir))
            previous_correct = epoch_row["start_correct"]
            size = epoch_row["size"]
            for row, directory in decisions:
                if row.get("selection_hard") is None:
                    continue
                attempts += 1
                if row["action"] not in {"accept", "accept_new_best"}:
                    continue
                correct = round(row["selection_hard"] * size)
                gain = (correct - previous_correct) / size
                current = score(directory, "candidate_skill.md", epoch=epoch, decision=str(directory.relative_to(native)),
                                set_version=epoch_row["version"], validation_gain=gain)
                test_gain = current - previous_test
                measurements[-1].update(test_gain=test_gain, divergence=gain - test_gain)
                previous_correct, previous_test = correct, current
            if previous_correct != epoch_row["end_correct"]:
                raise ValueError(f"Accepted skill trajectory disagrees with epoch {epoch} checkpoint")
        updates = measurements[1:]
        settings = runner._read(self.run_dir / "experiment.json")
        summary = dict(arm=settings["arm"], model=settings["model"], seed=settings["seed"],
                       test_size=len(self.adapter.dataloader.bundle.test),
                       initial_test_accuracy=initial, final_test_accuracy=previous_test,
                       test_gain=previous_test - initial, candidate_attempts=attempts,
                       accepted_updates=len(updates), update_denominator=len(updates),
                       test_regressions=sum(r["test_gain"] < 0 for r in updates),
                       test_ties=sum(r["test_gain"] == 0 for r in updates),
                       test_regressions_or_ties=sum(r["test_gain"] <= 0 for r in updates),
                       refresh_count=len(state["refreshes"]), refreshes=state["refreshes"],
                       extra_validation_predictions=sum(r["predictions"] for r in state["refreshes"]),
                       reserve_exhausted=state["exhausted"], rounds=state["rounds"], skills=measurements)
        atomic_json(self.run_dir / "metrics" / "plateau_summary.json", summary)
        return summary


def run(config, model, dataset, seed, arm, root, *, patience=3, fraction=0.2, resume=False,
        bundle=None, adapter_type=None, after_training=None):
    from .skillopt.adapter import HarpAdapter
    from .skillopt.backend import backend_session
    from .skillopt._vendor.trainer import ReflACTTrainer

    if (arm not in ARMS or type(patience) is not int or patience < 1
            or type(fraction) not in (int, float) or not 0 < fraction <= 1):
        raise ValueError("Expected a known arm, positive integer patience and refresh_fraction in (0, 1]")
    runner.check_dependency()
    if resume and not (root / "experiment.json").exists():
        raise FileNotFoundError(f"No experiment to resume at {root}")
    with run_lock(root):
        settings = runner._settings(config, model, dataset, seed, 1.0, config.epochs)
        settings.pop("validation_fraction")
        settings.update(protocol=f"{dataset.name}_plateau_v1", arm=arm, patience=patience, refresh_fraction=fraction,
                        experiment_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        test_evaluation_schedule="offline_accepted_skills")
        _save_immutable_json(root / "experiment.json", settings)
        if bundle is None:
            bundle = runner.load_dataset_bundle("harp", seed, plateau_split=True, **dataset.loader_options())
        _save_immutable_json(root / "manifest.json", bundle.manifest())
        _save_immutable_bytes(root / "initial_skill.md", b"")
        plan = dict(initial_epochs=config.epochs, target_epochs=config.epochs,
                    samples_per_epoch=min(config.train_examples, len(bundle.train)))
        _save_immutable_json(root / "training_plan.json", plan)
        restore_runtime_snapshot(root / "native")
        flat = runner.native_config(config, model, seed, root, plan)
        flat["env"] = dataset.name
        with backend_session({**model.public_dict(), "dataset_name": dataset.name}, root, seed=seed) as backend:
            backend.preflight()
            active_ids = set(bundle.metadata["partition_ids"]["initial_active"])
            adapter = (adapter_type or HarpAdapter)(bundle, [ex for ex in bundle.validation if ex.id in active_ids], flat, backend)
            selection = SelectionPolicy(adapter, arm, patience, fraction, seed, root)
            adapter.selection_policy = selection
            observer = OfflineObserver(root, adapter, backend, plot=False)
            try:
                ReflACTTrainer(flat, adapter, observer=observer).train()
                if after_training is not None:
                    return after_training(root, bundle)
                return observer.measure(selection.state)
            finally:
                observer.close()


def compare(directories):
    pair, controls = {}, []
    for arm, root in zip(ARMS, directories):
        settings = runner._read(root / "experiment.json")
        if settings.pop("arm", None) != arm:
            raise ValueError(f"Missing or incorrect {arm} arm in {root}")
        controls.append((settings, (root / "manifest.json").read_bytes(),
                         (root / "training_plan.json").read_bytes(),
                         (root / "skills/accepted/skill_0000.md").read_bytes()))
        pair[arm] = json.loads((root / "metrics/plateau_summary.json").read_text())
    if controls[0] != controls[1]:
        raise ValueError("Pair has different settings, split, budget or initial skill")
    return dict(**pair, refresh_minus_fixed_test_gain=pair[ARMS[1]]["test_gain"] - pair[ARMS[0]]["test_gain"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "compare"))
    parser.add_argument("--config", type=Path, default=Path("configs/harp_plateau.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    experiment = yaml.safe_load(args.config.read_text())
    config = load_config(args.config.parent / experiment["skillopt_config"])
    models = {m.name: m for m in config.models}
    datasets = {d.name: d for d in config.datasets}
    if args.model not in models or "harp" not in datasets:
        parser.error("Select a configured model and a configuration containing HARP")
    parent = Path(experiment["output_dir"]) / args.model / f"seed_{args.seed}"
    if args.action == "compare":
        result = compare([parent / arm for arm in ARMS])
        atomic_json(parent / "comparison.json", result)
    else:
        if not args.arm:
            parser.error("run and resume require --arm")
        result = run(config, models[args.model], datasets["harp"], args.seed, args.arm, parent / args.arm,
                     patience=experiment["patience"], fraction=experiment["refresh_fraction"],
                     resume=args.action == "resume")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
