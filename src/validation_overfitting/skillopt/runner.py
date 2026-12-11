"""Run selection, incremental epoch plans, and observation of upstream SkillOpt.

The optimizer remains SkillOpt's trainer. This module owns experimental I/O
and measurements, and never returns test feedback to that trainer.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from ..datasets import load_dataset_bundle
from ..datasets.splits import validation_subset
from ..evaluation.metrics import accuracy
from ..utils.hashing import _safe_token, _stable_hash
from ..utils.io import _atomic_write, _json_bytes, _load_jsonl, _save_immutable_bytes, _save_immutable_json
from . import PROTOCOL_VERSION, UPSTREAM_COMMIT
from .compat import atomic_json, check_dependency, restore_runtime_snapshot, run_lock
from .config import SkillOptConfig, samples_per_epoch
from . import livemath, reports
from .partitions import partition_for_epoch, selection_cache_key, stratified_partitions
from .text_integrity import TEXT_VALIDATION_VERSION, PROPOSAL_GUIDANCE_VERSION, validate_generated_text
from .recovery import ANALYST_LENGTH_RETRY_VERSION, OPTIMIZER_RECOVERY_VERSION, uses_analyst_length_retry


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def selections(config: SkillOptConfig, filters: dict | None = None):
    filters = filters or {}
    dimensions = (
        ("models", config.models, lambda value: value.name),
        ("datasets", config.datasets, lambda value: value.name),
        ("seeds", config.seeds, lambda value: value),
        ("validation_fractions", config.validation_fractions, lambda value: value),
    )
    selected = []
    for name, available, key in dimensions:
        requested = filters.get(name)
        if requested:
            unknown = set(requested) - {key(value) for value in available}
            if unknown:
                raise ValueError(f"Unknown configured {name}: {sorted(unknown)}")
        selected.append([value for value in available if not requested or key(value) in requested])
    if config.validation_partitions > 1 and any(dataset.name not in {"harp", "math"} for dataset in selected[1]):
        raise ValueError("Validation partitions are supported for HARP and MATH")
    for model in selected[0]:
        for dataset in selected[1]:
            for seed in selected[2]:
                for fraction in selected[3]:
                    yield model, dataset, seed, fraction


def run_directory(config, model, dataset, seed, fraction) -> Path:
    root = (Path(config.output_dir) / _safe_token(dataset.name) / "skillopt" / _safe_token(model.name)
            / f"val_{round(fraction * 10000):05d}")
    if config.validation_partitions > 1:
        root /= f"partitions_{config.validation_partitions}_{config.validation_partition_schedule}"
    return root / f"seed_{seed}"


def _validation(config, bundle, fraction, seed):
    selected = validation_subset(bundle.validation, fraction, seed)
    if config.validation_partitions == 1:
        return selected, ()
    partitions = stratified_partitions(selected, config.validation_partitions, seed)
    return partitions[0], partitions


def _validate_partition_horizon(target: int, available: int | None, *, reuse: bool = False) -> None:
    if available is not None and target > available and not reuse:
        raise ValueError(f"Per-epoch validation needs a fresh partition for each epoch ({target} epochs, {available} partitions). "
                         "Use --reuse-validation-partitions when extending to cycle through the existing partitions.")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def extend_plan(run_dir: Path, additional_epochs: int, *, available_partitions: int | None = None,
                reuse_validation_partitions: bool = False) -> dict:
    """Commit a completed run's new target exactly once before any model calls."""
    _positive(additional_epochs, "additional_epochs")
    plan = _read(run_dir / "training_plan.json")
    if not plan:
        raise FileNotFoundError(f"No existing SkillOpt training plan in {run_dir}")
    summary = reports.run_summary(run_dir)
    if summary["status"] != "complete":
        raise ValueError("The current target is unfinished; use skillopt resume before extending it")
    old = plan["target_epochs"]
    target = old + additional_epochs
    reuse = plan.get("reuse_validation_partitions", False) or reuse_validation_partitions
    _validate_partition_horizon(target, available_partitions, reuse=reuse)
    extension = {
        "index": len(plan["extensions"]) + 1, "previous_target_epochs": old,
        "additional_epochs": additional_epochs, "target_epochs": target,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if available_partitions is not None and target > available_partitions:
        extension["reuse_validation_partitions"] = True
        plan["reuse_validation_partitions"] = True
    plan = {**plan, "target_epochs": target, "extensions": [*plan["extensions"], extension]}
    atomic_json(run_dir / "training_plan.json", plan)
    return plan


def _settings(config, model, dataset, seed, fraction, initial_epochs):
    training = config.public_dict()
    for key in ("models", "datasets", "seeds", "validation_fractions", "output_dir", "epochs"):
        training.pop(key)
    protocol = PROTOCOL_VERSION.replace("harp_", dataset.name + "_", 1)
    if config.validation_partitions > 1:
        protocol += f"_partitions_{config.validation_partitions}_{config.validation_partition_schedule}"
    else:
        training.pop("validation_partitions")
        training.pop("validation_partition_schedule")
    source = Path(__file__).parent
    implementation = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        implementation.update(str(path.relative_to(source)).encode())
        implementation.update(path.read_bytes())
    return {
        "engine": "skillopt", "protocol": protocol,
        "upstream_commit": UPSTREAM_COMMIT,
        "implementation_sha256": implementation.hexdigest(),
        "trainer_sha256": hashlib.sha256((source / "_vendor" / "trainer.py").read_bytes()).hexdigest(),
        "layout_version": 2, "test_evaluation_schedule": "epoch_end",
        "text_validation_version": TEXT_VALIDATION_VERSION,
        "proposal_guidance_version": PROPOSAL_GUIDANCE_VERSION,
        "optimizer_recovery_version": OPTIMIZER_RECOVERY_VERSION,
        **({"optimizer_analyst_length_retry_version": ANALYST_LENGTH_RETRY_VERSION}
           if uses_analyst_length_retry(model.model, model.separate_optimizer) else {}),
        "model": model.name, "model_config": model.public_dict(),
        "resolved_api_base": model.resolved_api_base(), "dataset": dataset.name,
        "dataset_config": {"name": dataset.name, **dataset.loader_options()}, "seed": seed,
        "validation_fraction": fraction, "initial_epochs": initial_epochs, "training": training,
    }


def native_config(config, model, seed, run_dir, plan):
    """Translate the public experiment settings to the pinned trainer's flat API."""
    served_model = model.model.removeprefix("openai/")
    sample_count = plan["samples_per_epoch"]
    steps = math.ceil(sample_count / (config.batch_size * config.accumulation))
    public = config.public_dict()
    if config.validation_partitions == 1:
        public.pop("validation_partitions")
        public.pop("validation_partition_schedule")
    return {
        **public, "env": "harp", "out_root": str(run_dir / "native"),
        "skill_init": str(run_dir / "initial_skill.md"), "seed": seed,
        "num_epochs": plan["target_epochs"], "train_size": sample_count,
        "schedule_total_steps": plan["initial_epochs"] * steps,
        "model_backend": "openai_compatible", "optimizer_backend": "openai_compatible",
        "target_backend": "openai_compatible", "target_model": served_model,
        # The transport sends optimizer calls to model.optimizer_model when set;
        # the trainer only records this name.
        "optimizer_model": model.optimizer_model or served_model,
        "openai_compatible_base_url": model.resolved_api_base(),
        "openai_compatible_api_key": model.resolved_api_key() or os.getenv("OPENAI_API_KEY") or "local",
        "model_config": model.public_dict(),
        "optimizer_openai_compatible_temperature": model.proposer_temperature,
        "target_openai_compatible_temperature": model.solver_temperature,
        "optimizer_openai_compatible_max_tokens": model.optimizer_max_tokens,
        "target_openai_compatible_max_tokens": model.max_tokens,
        "openai_compatible_timeout_seconds": model.api_timeout,
        "edit_budget": config.learning_rate, "min_edit_budget": config.min_learning_rate,
        "skill_update_mode": "patch", "lr_control_mode": "fixed", "failure_only": False,
        # False is upstream SkillOpt's default: slow guidance is force-injected
        # into the training skill only; best_skill (tested) is unchanged.
        "slow_update_gate_with_selection": config.slow_update_gate, "longitudinal_pair_policy": "mixed",
        "use_gate": True, "gate_metric": "hard", "use_semantic_density": False,
        "use_skill_aware_reflection": False, "reasoning_effort": "",
        "sel_env_num": 0, "test_env_num": 0,
        # Observer owns full-test baseline and retained epoch-end skills. Native
        # final-only evaluation would duplicate these and is disabled.
        "eval_test": False,
    }


class ExperimentObserver:
    """Record updates and test only the retained epoch-end skill, with recovery."""

    def __init__(self, run_dir: Path, adapter, backend, *, plot=True, eval_seed=0, candidate_tests=False):
        self.run_dir, self.adapter, self.backend, self.plot = run_dir, adapter, backend, plot
        # The environment's evaluation seed (LiveMathematicianBench shuffles
        # answer choices with it; the trainer validates with the run seed).
        self.eval_seed = eval_seed
        # Also test every validated candidate (recorded, never fed back).
        self.candidate_tests = candidate_tests
        self.path = run_dir / "metrics" / "events.jsonl"
        self.events = _load_jsonl(self.path)
        self._operation = None

    def close(self):
        if self._operation is not None:
            self._operation.__exit__(None, None, None)
            self._operation = None

    def _stage(self, name):
        self.close()
        self._operation = self.backend.operation(name) if self.backend else nullcontext()
        self._operation.__enter__()

    def _flush(self):
        _atomic_write(self.path, b"".join(_json_bytes(row) for row in self.events))
        reports.write_metrics(self.run_dir)
        if self.plot:
            reports.plot_run(self.run_dir)

    def _find(self, event_id):
        return next((row for row in self.events if row["event_id"] == event_id), None)

    def _last_measurement(self):
        return next(row for row in reversed(self.events)
                    if row["record_type"] in {"baseline", "epoch"}
                    and row.get("test_accuracy") is not None)

    def _test(self, event_id, skill):
        context = self.backend.operation(f"measurement/{event_id}") if self.backend else nullcontext()
        with context:
            environment = self.adapter.build_eval_env(env_num=0, split="valid_unseen", seed=self.eval_seed)
            predictions = self.adapter.rollout(environment, skill, str(self.run_dir / "test" / event_id))
        result = accuracy(row["hard"] for row in predictions)
        if result is None:
            raise ValueError("Cannot measure test accuracy on an empty test split")
        return result

    def _save_skill(self, version, skill):
        validate_generated_text(skill, field="$.accepted_skill")
        relative = Path("skills") / "accepted" / f"skill_{version:04d}.md"
        _save_immutable_bytes(self.run_dir / relative, skill.encode("utf-8"))
        return str(relative)

    def _baseline(self, skill, validation_accuracy):
        event = self._find("baseline")
        if event is None:
            settings = _read(self.run_dir / "config.json")
            manifest = _read(self.run_dir / "manifest.json")
            event = {
                "event_id": "baseline", "record_type": "baseline", "epoch": 0, "step": 0,
                "skill_version": 0, "skill_path": self._save_skill(0, skill),
                "model": settings["model"], "dataset": settings["dataset"], "seed": settings["seed"],
                "validation_fraction": settings["validation_fraction"],
                "validation_size": manifest["validation_size"],
                "validation_accuracy": validation_accuracy, "test_accuracy": None,
                "measurement_complete": False, "test_evaluated": False,
                "test_reused": False, "test_source_event_id": "baseline",
                "train_accuracy": None, "cumulative_validation_evaluations": manifest["validation_size"],
            }
            if "validation_partitions" in manifest:
                event["validation_partition"] = 1
            self.events.append(event)
            self._flush()
        if event["test_accuracy"] is None:
            print("[test baseline] evaluating full test split", flush=True)
            event["test_accuracy"] = self._test("baseline", skill)
            event.update(measurement_complete=True, test_evaluated=True,
                         test_reused=False, test_source_event_id="baseline")
            self._flush()
            print(f"[test baseline] accuracy={event['test_accuracy']:.4f}", flush=True)

    def _update(self, event_id, record, skill, epoch, step, update_type):
        event = self._find(event_id)
        if event is not None:
            return
        previous = self.events[-1]
        measured = self._last_measurement()
        accepted = record.get("action") in {"accept", "accept_new_best"}
        version = previous["skill_version"] + int(accepted)
        skill_path = self._save_skill(version, skill) if accepted else previous["skill_path"]
        validation_accuracy = record.get("current_score")
        if validation_accuracy is None:
            validation_accuracy = record.get("selection_hard") if accepted else previous["validation_accuracy"]
        native_eval = (self.run_dir / "native" / "steps" / f"step_{step:04d}" / "selection_eval"
                       if update_type == "fast" else self.run_dir / "native" / "slow_update" / f"epoch_{epoch:02d}" / "selection_eval")
        partition = record.get("validation_partition")
        manifest = _read(self.run_dir / "manifest.json")
        validation_size = (manifest["validation_size"] if partition is None
                           else manifest["validation_partitions"][partition - 1]["size"])
        rebaseline_evaluations = record.get("validation_rebaseline_evaluations", 0)
        validation_count = rebaseline_evaluations + (validation_size if native_eval.exists() else 0)
        incumbent_score = record.get("validation_incumbent_score", previous["validation_accuracy"])
        same_skill = version == measured["skill_version"]
        candidate_score = record.get("selection_hard")
        candidate_hash = record.get("candidate_hash")
        event = {
            "event_id": event_id, "record_type": "update", "epoch": epoch, "step": step,
            "update_type": update_type, "accepted": accepted, "action": record.get("action"),
            "skill_version": version, "skill_path": skill_path,
            "train_accuracy": record.get("rollout_hard"),
            "candidate_validation_accuracy": record.get("selection_hard"),
            "previous_validation_accuracy": incumbent_score,
            "candidate_validation_delta": candidate_score - incumbent_score if candidate_score is not None else None,
            "candidate_hash": candidate_hash,
            "candidate_repeated": any(row.get("candidate_hash") == candidate_hash for row in self.events)
                if candidate_hash else None,
            "validation_cache_hit": not native_eval.exists() if candidate_score is not None else None,
            "generated_edit_count": record.get("n_edits_merged"),
            "selected_edit_count": record.get("n_edits_ranked"),
            "validation_accuracy": validation_accuracy,
            "validation_delta": validation_accuracy - incumbent_score if accepted else None,
            "previous_test_accuracy": measured["test_accuracy"],
            "test_accuracy": measured["test_accuracy"] if same_skill else None,
            "test_delta": None, "test_evaluated": False, "test_reused": same_skill,
            "test_source_event_id": measured["test_source_event_id"] if same_skill else None,
            "cumulative_validation_evaluations": previous["cumulative_validation_evaluations"] + validation_count,
        }
        if partition is not None:
            event.update(validation_partition=partition, validation_size=validation_size,
                         validation_rebaseline_evaluations=rebaseline_evaluations)
        if self.candidate_tests and candidate_score is not None:
            # Measurement only: the candidate the gate just scored, on the full
            # test split. Results never reach the optimizer or the gate.
            directory = (self.run_dir / "native" / "steps" / f"step_{step:04d}" if update_type == "fast"
                         else self.run_dir / "native" / "slow_update" / f"epoch_{epoch:02d}")
            candidate = directory / "candidate_skill.md"
            if candidate.exists():
                event["candidate_test_accuracy"] = self._test(f"candidate_{event_id}", candidate.read_text(encoding="utf-8"))
        if record.get("action") == "force_accept":
            # Upstream's ungated slow update: the guidance enters the training
            # skill without a validation pass, while the retained best skill
            # (validated, and the one tested) is unchanged.
            validate_generated_text(skill, field="$.training_skill")
            relative = Path("skills") / "training" / f"{event_id}.md"
            _save_immutable_bytes(self.run_dir / relative, skill.encode("utf-8"))
            event.update(unvalidated_training_change=True, training_skill_path=str(relative))
        self.events.append(event)
        self._flush()

    def _epoch(self, epoch, step):
        event_id = f"epoch_{epoch:04d}"
        event = self._find(event_id)
        if event is not None and event.get("measurement_complete"):
            return
        if event is None:
            previous = self._last_measurement()
            retained = self.events[-1]
            updates = [row for row in self.events if row["record_type"] == "update" and row["epoch"] == epoch]
            accepted = sum(bool(row.get("accepted")) for row in updates)
            validation_at_start = (updates[0]["previous_validation_accuracy"] if retained.get("validation_partition") is not None
                                   else previous["validation_accuracy"])
            rows = [row for row in _read_native_history(self.run_dir) if row["epoch"] == epoch]
            n = sum(row.get("rollout_n", 0) for row in rows)
            correct = sum(round(row.get("rollout_hard", 0) * row.get("rollout_n", 0)) for row in rows)
            event = {
                **retained, "record_type": "epoch", "event_id": event_id,
                "epoch": epoch, "step": step, "update_type": None, "action": None,
                "accepted": bool(accepted), "accepted_update_count": accepted,
                "candidate_validation_accuracy": None,
                "previous_validation_accuracy": validation_at_start,
                "candidate_validation_delta": None, "candidate_hash": None,
                "candidate_repeated": None, "validation_cache_hit": None,
                "generated_edit_count": None, "selected_edit_count": None,
                "unvalidated_training_change": None, "training_skill_path": None,
                "train_accuracy": correct / n if n else None, "training_examples": n,
                "validation_delta": retained["validation_accuracy"] - validation_at_start if accepted else None,
                "previous_test_accuracy": previous["test_accuracy"],
                "test_accuracy": None if accepted else previous["test_accuracy"],
                "test_delta": None, "test_evaluated": False, "test_reused": not accepted,
                "measurement_complete": not accepted,
                "test_source_event_id": event_id if accepted
                    else previous.get("test_source_event_id", previous["event_id"]),
            }
            if retained.get("validation_partition") is not None:
                event["validation_rebaseline_evaluations"] = sum(row.get("validation_rebaseline_evaluations", 0) for row in updates)
            self.events.append(event)
            self._flush()
            if not accepted:
                print(f"[test epoch {epoch}] no accepted changes; reusing accuracy={event['test_accuracy']:.4f}", flush=True)
                return
        skill = (self.run_dir / event["skill_path"]).read_bytes().decode("utf-8")
        print(f"[test epoch {epoch}] evaluating retained best skill v{event['skill_version']} on full test split", flush=True)
        result = self._test(event["test_source_event_id"], skill)
        event.update(test_accuracy=result, test_delta=result - event["previous_test_accuracy"],
                     test_evaluated=True, measurement_complete=True)
        self._flush()
        print(f"[test epoch {epoch}] accuracy={result:.4f}", flush=True)

    def __call__(self, event, **payload):
        if event == "stage":
            self._stage(payload["name"])
        elif event == "optimizer_check":
            if self.backend and hasattr(self.backend, "check_errors"):
                self.backend.check_errors()
        elif event == "baseline":
            self._baseline(payload["skill"], payload["validation_accuracy"])
        elif event == "step":
            record = payload["record"]
            self._update(f"step_{record['step']:04d}", record, payload["skill"], record["epoch"], record["step"], "fast")
        elif event == "slow":
            record = payload["record"]
            if record.get("action") in {"accept", "accept_new_best", "reject", "force_accept"}:
                self._update(f"slow_epoch_{payload['epoch']:04d}", record, payload["skill"], payload["epoch"], payload["step"], "slow")
        elif event == "epoch":
            self._epoch(payload["epoch"], payload["step"])

    def reconcile(self, state):
        """Finish callbacks missing after a crash between trainer and metric commits."""
        if not state:
            return
        native = self.run_dir / "native"
        skill0 = (native / "skills" / "skill_v0000.md").read_text(encoding="utf-8")
        first_partition = 1 if state.get("progress", {}).get("validation_partition") is not None else None
        baseline_key = selection_cache_key(_upstream_skill_hash(skill0), first_partition)
        initial = self.events[0]["validation_accuracy"] if self.events else state["selection_cache"].get(baseline_key, [None])[0]
        if initial is None:
            raise ValueError("Checkpoint lacks its baseline validation score")
        self._baseline(skill0, initial)
        history = _read_native_history(self.run_dir)
        epochs = sorted({row["epoch"] for row in history})
        for epoch in epochs:
            rows = [row for row in history if row["epoch"] == epoch]
            for record in rows:
                candidate = native / "steps" / f"step_{record['step']:04d}" / "candidate_skill.md"
                skill = candidate.read_text(encoding="utf-8") if candidate.exists() else ""
                self("step", record=record, skill=skill)
            slow = native / "slow_update" / f"epoch_{epoch:02d}" / "slow_result.json"
            candidate = slow.parent / "candidate_skill.md"
            if slow.exists():
                self("slow", record=_read(slow), skill=candidate.read_text(encoding="utf-8") if candidate.exists() else "", epoch=epoch, step=rows[-1]["step"])
            if epoch <= state.get("progress", {}).get("completed_epochs", 0):
                self._epoch(epoch, rows[-1]["step"])


def _upstream_skill_hash(skill):
    from skillopt.utils import skill_hash
    return skill_hash(skill)


def _read_native_history(run_dir):
    path = Path(run_dir) / "native" / "history.json"
    return json.loads(path.read_text()) if path.exists() else []


def execute(config: SkillOptConfig, *, action="run", filters=None, epochs=None,
            additional_epochs=None, reuse_validation_partitions=False, plot=True, preflight=True):
    if action not in {"run", "resume", "extend"}:
        raise ValueError(f"Unknown SkillOpt action: {action}")
    if epochs is not None:
        _positive(epochs, "epochs")
        if action != "run":
            raise ValueError("Initial epochs can only be specified on run")
    if action == "extend":
        _positive(additional_epochs, "additional_epochs")
    elif additional_epochs is not None:
        raise ValueError("additional_epochs is only valid for extend")
    if reuse_validation_partitions and (action != "extend" or config.validation_partition_schedule != "per_epoch"):
        raise ValueError("--reuse-validation-partitions requires extending a per_epoch validation run")
    chosen = list(selections(config, filters))
    check_dependency()
    from .adapter import HarpAdapter
    from .math_adapter import MathAdapter
    from .backend import backend_session
    from ._vendor.trainer import ReflACTTrainer

    summaries = []
    bundles = {}
    for model, dataset, seed, fraction in chosen:
        run_dir = run_directory(config, model, dataset, seed, fraction)
        existing = _read(run_dir / "config.json")
        if action != "run" and not existing:
            raise FileNotFoundError(f"No existing SkillOpt run in {run_dir}")
        initial = existing.get("initial_epochs", epochs if epochs is not None else config.epochs)
        if existing and epochs is not None and epochs != initial:
            raise ValueError("Cannot change initial epochs of an existing run; use skillopt extend")
        available = config.validation_partitions if config.validation_partition_schedule == "per_epoch" else None
        _validate_partition_horizon(initial, available)
        settings = _settings(config, model, dataset, seed, fraction, initial)
        from .migration import check_run_settings
        check_run_settings(run_dir, settings)
        with run_lock(run_dir):
            from .migration import prepare_run
            key = (dataset.name, seed, _stable_hash(dataset.loader_options()))
            if key not in bundles:
                bundles[key] = load_dataset_bundle(dataset.name, seed, **dataset.loader_options())
            bundle = bundles[key]
            selected_validation, partitions = _validation(config, bundle, fraction, seed)
            prepare_run(run_dir, settings)
            if bundle.name == "livemath":
                # Keep the published split's order for the materialized subset.
                chosen = {example.id for example in selected_validation}
                selected_validation = tuple(example for example in bundle.validation if example.id in chosen)
            manifest = {**bundle.manifest(), "validation_size": len(selected_validation),
                        "selected_validation_ids": [example.id for example in selected_validation],
                        "selected_validation_hash": _stable_hash([example.id for example in selected_validation])}
            if partitions:
                manifest["validation_partition_schedule"] = config.validation_partition_schedule
                manifest["validation_partitions"] = []
                for index, partition in enumerate(partitions, start=1):
                    ids = [example.id for example in partition]
                    manifest["validation_partitions"].append({
                        "partition": index, "size": len(ids), "ids": ids, "sha256": _stable_hash(ids),
                    })
            _save_immutable_json(run_dir / "manifest.json", manifest)
            # Upstream seeds LiveMathematicianBench with its own initial skill;
            # HARP and MATH start empty.
            seed_skill = livemath.initial_skill() if bundle.name == "livemath" else ""
            _save_immutable_bytes(run_dir / "initial_skill.md", seed_skill.encode("utf-8"))
            plan = _read(run_dir / "training_plan.json")
            if not plan:
                plan = {"initial_epochs": initial, "target_epochs": initial, "extensions": [],
                        "samples_per_epoch": samples_per_epoch(config, len(bundle.train))}
                atomic_json(run_dir / "training_plan.json", plan)
            if action == "extend":
                plan = extend_plan(run_dir, additional_epochs, available_partitions=available,
                                   reuse_validation_partitions=reuse_validation_partitions)
            _validate_partition_horizon(plan["target_epochs"], available,
                                        reuse=plan.get("reuse_validation_partitions", False))
            state = restore_runtime_snapshot(run_dir / "native")
            backend_config = model.public_dict()
            if dataset.name == "math":
                backend_config["dataset_name"] = dataset.name
            backend_config["proposal_guidance"] = config.proposal_guidance
            with backend_session(backend_config, run_dir, seed=seed) as backend:
                if preflight:
                    backend.preflight()
                flat = native_config(config, model, seed, run_dir, plan)
                flat["env"] = bundle.name
                if bundle.name == "livemath":
                    flat["env"] = livemath.ENV_NAME
                    adapter = livemath.make_adapter(bundle, selected_validation, flat, run_dir)
                else:
                    adapter_type = {"harp": HarpAdapter, "math": MathAdapter}[bundle.name]
                    options = {"validation_partitions": partitions} if partitions else {}
                    adapter = adapter_type(bundle, selected_validation, flat, backend, **options)
                adapter.setup(flat)
                observer = ExperimentObserver(
                    run_dir, adapter, backend, plot=plot,
                    eval_seed=seed if bundle.name == "livemath" else 0,
                    candidate_tests=config.candidate_test_evaluation)
                try:
                    observer.reconcile(state)
                    ReflACTTrainer(flat, adapter, observer=observer).train()
                finally:
                    observer.close()
            reports.write_metrics(run_dir)
            summaries.append({"run_dir": str(run_dir), **reports.run_summary(run_dir)})
    return summaries


def estimate(config: SkillOptConfig, filters=None):
    result, bundles = [], {}
    for model, dataset, seed, fraction in selections(config, filters):
        key = (dataset.name, seed, _stable_hash(dataset.loader_options()))
        if key not in bundles:
            bundles[key] = load_dataset_bundle(dataset.name, seed, **dataset.loader_options())
        bundle = bundles[key]
        n = samples_per_epoch(config, len(bundle.train))
        steps = math.ceil(n / (config.batch_size * config.accumulation))
        selected_validation, partitions = _validation(config, bundle, fraction, seed)
        validation_size = len(selected_validation)
        run_dir = run_directory(config, model, dataset, seed, fraction)
        plan = _read(run_dir / "training_plan.json")
        target = plan.get("target_epochs", config.epochs)
        rotates = config.validation_partition_schedule == "per_epoch"
        _validate_partition_horizon(target, config.validation_partitions if rotates else None,
                                    reuse=plan.get("reuse_validation_partitions", False))
        completed = reports.run_summary(run_dir)["completed_epochs"] if plan else 0
        working_sizes = ([len(partitions[partition_for_epoch(epoch, len(partitions)) - 1])
                          for epoch in range(1, target + 1)] if rotates else [validation_size])
        result.append({
            "model": model.name, "dataset": dataset.name, "seed": seed,
            "validation_fraction": fraction, "validation_size": validation_size,
            "test_size": len(bundle.test), "train_examples_per_epoch": n,
            "steps_per_epoch": steps, "target_epochs": target, "completed_epochs": completed,
            "target_predictions_per_epoch_before_test": n + steps * max(working_sizes),
            "test_evaluation_schedule": "epoch_end",
            "test_predictions_per_changed_epoch": len(bundle.test),
            "test_predictions_per_unchanged_epoch": 0,
            "max_epoch_test_predictions": target * len(bundle.test),
            "baseline_target_predictions": validation_size + len(bundle.test),
            "validation_predictions_per_slow_candidate": max(working_sizes) if config.use_slow_update else 0,
            "note": "Excludes optimizer calls and slow/meta training probes; unchanged candidates can reuse validation scores.",
            **({"validation_partition_schedule": config.validation_partition_schedule,
                "validation_partition_sizes": [len(partition) for partition in partitions],
                "validation_incumbent_predictions_on_switch": sum(working_sizes[1:]) if rotates else 0,
                **({"reuse_validation_partitions": True} if plan.get("reuse_validation_partitions") else {})}
                if partitions else {}),
        })
    return result


def status(config: SkillOptConfig, filters=None):
    return [
        {"run_dir": str(path), **reports.run_summary(path)} if (path / "config.json").exists()
        else {"run_dir": str(path), "status": "not_started"}
        for model, dataset, seed, fraction in selections(config, filters)
        for path in [run_directory(config, model, dataset, seed, fraction)]
    ]
