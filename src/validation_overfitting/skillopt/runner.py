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
from .config import SkillOptConfig
from .holdouts import HoldoutEnsemble
from . import reports
from .text_integrity import TEXT_VALIDATION_VERSION, PROPOSAL_GUIDANCE_VERSION, validate_generated_text
from .recovery import COMPLETION_RECOVERY_VERSION, OPTIMIZER_RECOVERY_VERSION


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
    for model in selected[0]:
        for dataset in selected[1]:
            for seed in selected[2]:
                for fraction in selected[3]:
                    yield model, dataset, seed, fraction


def run_directory(config, model, dataset, seed, fraction) -> Path:
    root = Path(config.output_dir) / _safe_token(dataset.name) / "skillopt" / _safe_token(model.name)
    if config.validation_holdouts > 1:
        root /= f"holdouts_{config.validation_holdouts}"
        if config.validation_holdout_strategy != "majority":
            root = root.with_name(root.name + "_" + config.validation_holdout_strategy)
    return root / f"val_{round(fraction * 10000):05d}" / f"seed_{seed}"


def _validation(config, bundle, fraction, seed):
    selected = validation_subset(bundle.validation, fraction, seed)
    ensemble = (HoldoutEnsemble([example.id for example in selected], config.validation_holdouts,
                               strategy=config.validation_holdout_strategy,
                               strata=[example.category or "" for example in selected])
                if config.validation_holdouts > 1 else None)
    return selected, ensemble


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def extend_plan(run_dir: Path, additional_epochs: int) -> dict:
    """Commit a completed run's new target exactly once before any model calls."""
    _positive(additional_epochs, "additional_epochs")
    plan = _read(run_dir / "training_plan.json")
    if not plan:
        raise FileNotFoundError(f"No existing SkillOpt training plan in {run_dir}")
    summary = reports.run_summary(run_dir)
    if summary["status"] != "complete":
        raise ValueError("The current target is unfinished; use skillopt resume before extending it")
    old = plan["target_epochs"]
    extension = {
        "index": len(plan["extensions"]) + 1, "previous_target_epochs": old,
        "additional_epochs": additional_epochs, "target_epochs": old + additional_epochs,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    plan = {**plan, "target_epochs": old + additional_epochs, "extensions": [*plan["extensions"], extension]}
    atomic_json(run_dir / "training_plan.json", plan)
    return plan


def _settings(config, model, dataset, seed, fraction, initial_epochs):
    training = config.public_dict()
    for key in ("models", "datasets", "seeds", "validation_fractions", "output_dir", "epochs"):
        training.pop(key)
    source = Path(__file__).parent
    implementation = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        implementation.update(str(path.relative_to(source)).encode())
        implementation.update(path.read_bytes())
    protocol = PROTOCOL_VERSION.replace("harp_", dataset.name + "_", 1)
    if config.guard_fast_edits or config.grounded_slow_updates:
        protocol = dataset.name + "_skillopt_v4"
        if config.guard_fast_edits:
            protocol += "_edit_guard_v1"
        if config.grounded_slow_updates:
            protocol += "_grounded_slow_v1"
    if config.validation_holdouts > 1:
        protocol += f"_multi_holdout_{config.validation_holdouts}"
        if config.validation_holdout_strategy != "majority":
            protocol += "_stratified_majority_pooled_v1"
    settings = {
        "engine": "skillopt", "protocol": protocol,
        "upstream_commit": UPSTREAM_COMMIT,
        "implementation_sha256": implementation.hexdigest(),
        "trainer_sha256": hashlib.sha256((source / "_vendor" / "trainer.py").read_bytes()).hexdigest(),
        "layout_version": 2, "test_evaluation_schedule": "epoch_end",
        "text_validation_version": TEXT_VALIDATION_VERSION,
        "proposal_guidance_version": PROPOSAL_GUIDANCE_VERSION,
        "optimizer_recovery_version": OPTIMIZER_RECOVERY_VERSION,
        "optimizer_completion_recovery_version": COMPLETION_RECOVERY_VERSION,
        "model": model.name, "model_config": model.public_dict(),
        "resolved_api_base": model.resolved_api_base(), "dataset": dataset.name,
        "dataset_config": {"name": dataset.name, **dataset.loader_options()}, "seed": seed,
        "validation_fraction": fraction, "initial_epochs": initial_epochs, "training": training,
    }
    if config.grounded_slow_updates:
        from .grounded import GROUNDED_ID_VERSION
        settings["grounded_evidence_id_version"] = GROUNDED_ID_VERSION
    return settings


def native_config(config, model, seed, run_dir, plan):
    """Translate the public experiment settings to the pinned trainer's flat API."""
    served_model = model.model.removeprefix("openai/")
    sample_count = plan["samples_per_epoch"]
    steps = math.ceil(sample_count / (config.batch_size * config.accumulation))
    return {
        **config.public_dict(), "env": "harp", "out_root": str(run_dir / "native"),
        "skill_init": str(run_dir / "initial_skill.md"), "seed": seed,
        "num_epochs": plan["target_epochs"], "train_size": sample_count,
        "schedule_total_steps": plan["initial_epochs"] * steps,
        "model_backend": "openai_compatible", "optimizer_backend": "openai_compatible",
        "target_backend": "openai_compatible", "target_model": served_model, "optimizer_model": served_model,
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
        "slow_update_gate_with_selection": True, "longitudinal_pair_policy": "mixed",
        "use_gate": True, "gate_metric": "hard", "use_semantic_density": False,
        "use_skill_aware_reflection": False, "reasoning_effort": "",
        "sel_env_num": 0, "test_env_num": 0,
        # Observer owns full-test baseline and retained epoch-end skills. Native
        # final-only evaluation would duplicate these and is disabled.
        "eval_test": False,
    }


class ExperimentObserver:
    """Record updates and test only the retained epoch-end skill, with recovery."""

    def __init__(self, run_dir: Path, adapter, backend, *, plot=True):
        self.run_dir, self.adapter, self.backend, self.plot = run_dir, adapter, backend, plot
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
            environment = self.adapter.build_eval_env(env_num=0, split="valid_unseen", seed=0)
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

    def _baseline(self, skill, validation_accuracy, holdout_accuracies=None):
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
            if holdout_accuracies is not None:
                event["holdout_accuracies"] = holdout_accuracies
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
        validation_count = _read(self.run_dir / "manifest.json")["validation_size"] if native_eval.exists() else 0
        same_skill = version == measured["skill_version"]
        candidate_score = record.get("selection_hard")
        candidate_hash = record.get("candidate_hash")
        event = {
            "event_id": event_id, "record_type": "update", "epoch": epoch, "step": step,
            "update_type": update_type, "accepted": accepted, "action": record.get("action"),
            "skill_version": version, "skill_path": skill_path,
            "train_accuracy": record.get("rollout_hard"),
            "candidate_validation_accuracy": record.get("selection_hard"),
            "previous_validation_accuracy": previous["validation_accuracy"],
            "candidate_validation_delta": candidate_score - previous["validation_accuracy"] if candidate_score is not None else None,
            "candidate_hash": candidate_hash,
            "candidate_repeated": any(row.get("candidate_hash") == candidate_hash for row in self.events)
                if candidate_hash else None,
            "validation_cache_hit": not native_eval.exists() if candidate_score is not None else None,
            "generated_edit_count": record.get("n_edits_merged"),
            "selected_edit_count": record.get("n_edits_ranked"),
            "validation_accuracy": validation_accuracy,
            "validation_delta": validation_accuracy - previous["validation_accuracy"] if accepted else None,
            "previous_test_accuracy": measured["test_accuracy"],
            "test_accuracy": measured["test_accuracy"] if same_skill else None,
            "test_delta": None, "test_evaluated": False, "test_reused": same_skill,
            "test_source_event_id": measured["test_source_event_id"] if same_skill else None,
            "cumulative_validation_evaluations": previous["cumulative_validation_evaluations"] + validation_count,
        }
        if "n_edits_eligible" in record:
            summary = record.get("edit_apply_summary", {})
            event.update(eligible_edit_count=record["n_edits_eligible"],
                         filtered_edit_count=record.get("n_edits_filtered", 0),
                         applied_edit_count=summary.get("applied", 0),
                         skipped_edit_count=summary.get("skipped", 0),
                         edit_regeneration_attempted=record.get("edit_regeneration_attempted", False))
        if "holdout_accuracies" in previous:
            event["holdout_accuracies"] = (record["candidate_holdout_accuracies"] if accepted
                                           else previous["holdout_accuracies"])
            for field in ("candidate_holdout_accuracies", "previous_holdout_accuracies", "improved_holdouts",
                          "candidate_validation_correct_delta", "validation_gate_passed",
                          "validation_wins", "regression_numerator", "regression_denominator", "regression_rate"):
                if field in record:
                    event[field] = record[field]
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
            accepted = sum(row["record_type"] == "update" and row["epoch"] == epoch
                           and bool(row.get("accepted")) for row in self.events)
            rows = [row for row in _read_native_history(self.run_dir) if row["epoch"] == epoch]
            n = sum(row.get("rollout_n", 0) for row in rows)
            correct = sum(round(row.get("rollout_hard", 0) * row.get("rollout_n", 0)) for row in rows)
            event = {
                "record_type": "epoch", "event_id": event_id,
                "epoch": epoch, "step": step, "update_type": None, "action": None,
                "accepted": bool(accepted), "accepted_update_count": accepted,
                "skill_version": retained["skill_version"], "skill_path": retained["skill_path"],
                "validation_accuracy": retained["validation_accuracy"],
                "cumulative_validation_evaluations": retained["cumulative_validation_evaluations"],
                "candidate_validation_accuracy": None,
                "previous_validation_accuracy": previous["validation_accuracy"],
                "candidate_validation_delta": None, "candidate_hash": None,
                "candidate_repeated": None, "validation_cache_hit": None,
                "generated_edit_count": None, "selected_edit_count": None,
                "train_accuracy": correct / n if n else None, "training_examples": n,
                "validation_delta": retained["validation_accuracy"] - previous["validation_accuracy"] if accepted else None,
                "previous_test_accuracy": previous["test_accuracy"],
                "test_accuracy": None if accepted else previous["test_accuracy"],
                "test_delta": None, "test_evaluated": False, "test_reused": not accepted,
                "measurement_complete": not accepted,
                "test_source_event_id": event_id if accepted
                    else previous.get("test_source_event_id", previous["event_id"]),
            }
            if "holdout_accuracies" in retained:
                event["holdout_accuracies"] = retained["holdout_accuracies"]
            self.events.append(event)
            self._flush()
            if not accepted:
                print(f"[test epoch {epoch}] no accepted changes; reusing accuracy={event['test_accuracy']:.4f}", flush=True)
                return
        skill = (self.run_dir / event["skill_path"]).read_bytes().decode("utf-8")
        print(f"[test epoch {epoch}] evaluating retained skill v{event['skill_version']} on full test split", flush=True)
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
            self._baseline(payload["skill"], payload["validation_accuracy"], payload.get("holdout_accuracies"))
        elif event == "step":
            record = payload["record"]
            self._update(f"step_{record['step']:04d}", record, payload["skill"], record["epoch"], record["step"], "fast")
        elif event == "slow":
            record = payload["record"]
            if record.get("action") in {"accept", "accept_new_best", "reject"}:
                self._update(f"slow_epoch_{payload['epoch']:04d}", record, payload["skill"], payload["epoch"], payload["step"], "slow")
        elif event == "epoch":
            self._epoch(payload["epoch"], payload["step"])

    def reconcile(self, state):
        """Finish callbacks missing after a crash between trainer and metric commits."""
        if not state:
            return
        native = self.run_dir / "native"
        skill0 = (native / "skills" / "skill_v0000.md").read_text(encoding="utf-8")
        initial_hash = _upstream_skill_hash(skill0)
        initial = self.events[0]["validation_accuracy"] if self.events else state["selection_cache"].get(initial_hash, [None])[0]
        if initial is None:
            raise ValueError("Checkpoint lacks its baseline validation score")
        initial_outcomes = state.get("validation_outcomes", {}).get(initial_hash, {})
        self._baseline(skill0, initial, initial_outcomes.get("holdout_accuracies"))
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
            additional_epochs=None, plot=True, preflight=True):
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
    chosen = list(selections(config, filters))
    check_dependency()
    from .adapter import HarpAdapter
    from .math_adapter import MathAdapter
    from .livemath_adapter import LiveMathAdapter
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
        settings = _settings(config, model, dataset, seed, fraction, initial)
        from .migration import check_run_settings
        check_run_settings(run_dir, settings)
        with run_lock(run_dir):
            from .migration import prepare_run
            prepare_run(run_dir, settings)
            key = (dataset.name, seed, _stable_hash(dataset.loader_options()))
            if key not in bundles:
                bundles[key] = load_dataset_bundle(dataset.name, seed, **dataset.loader_options())
            bundle = bundles[key]
            selected_validation, ensemble = _validation(config, bundle, fraction, seed)
            manifest = {**bundle.manifest(), "validation_size": len(selected_validation),
                        "selected_validation_ids": [example.id for example in selected_validation],
                        "selected_validation_hash": _stable_hash([example.id for example in selected_validation])}
            if ensemble is not None:
                manifest.update(validation_holdout_ids=[list(ids) for ids in ensemble.partitions],
                                validation_required_votes=ensemble.required_votes)
                if ensemble.strategy != "majority":
                    manifest.update(validation_holdout_strategy=ensemble.strategy,
                                    validation_holdout_stratify_by=list(bundle.metadata.get("stratify_by", ["category"])))
            _save_immutable_json(run_dir / "manifest.json", manifest)
            _save_immutable_bytes(run_dir / "initial_skill.md", b"")
            plan = _read(run_dir / "training_plan.json")
            if not plan:
                plan = {"initial_epochs": initial, "target_epochs": initial, "extensions": [],
                        "samples_per_epoch": min(config.train_examples, len(bundle.train))}
                atomic_json(run_dir / "training_plan.json", plan)
            if action == "extend":
                plan = extend_plan(run_dir, additional_epochs)
            state = restore_runtime_snapshot(run_dir / "native")
            backend_config = model.public_dict()
            if dataset.name != "harp":
                backend_config["dataset_name"] = dataset.name
            with backend_session(backend_config, run_dir, seed=seed) as backend:
                if preflight:
                    backend.preflight()
                flat = native_config(config, model, seed, run_dir, plan)
                flat["env"] = bundle.name
                adapter_type = {"harp": HarpAdapter, "math": MathAdapter,
                                "livemath": LiveMathAdapter}[bundle.name]
                adapter = adapter_type(bundle, selected_validation, flat, backend)
                adapter.setup(flat)
                observer = ExperimentObserver(run_dir, adapter, backend, plot=plot)
                try:
                    observer.reconcile(state)
                    ReflACTTrainer(flat, adapter, observer=observer, validation_ensemble=ensemble).train()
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
        n = min(config.train_examples, len(bundle.train))
        steps = math.ceil(n / (config.batch_size * config.accumulation))
        selected_validation, ensemble = _validation(config, bundle, fraction, seed)
        validation_size = len(selected_validation)
        run_dir = run_directory(config, model, dataset, seed, fraction)
        plan = _read(run_dir / "training_plan.json")
        target = plan.get("target_epochs", config.epochs)
        completed = reports.run_summary(run_dir)["completed_epochs"] if plan else 0
        result.append({
            "model": model.name, "dataset": dataset.name, "seed": seed,
            "validation_fraction": fraction, "validation_size": validation_size,
            **({"validation_holdout_sizes": [len(ids) for ids in ensemble.partitions],
                "validation_required_votes": ensemble.required_votes,
                "validation_holdout_strategy": ensemble.strategy} if ensemble is not None else {}),
            "test_size": len(bundle.test), "train_examples_per_epoch": n,
            "steps_per_epoch": steps, "target_epochs": target, "completed_epochs": completed,
            "target_predictions_per_epoch_before_test": n + steps * validation_size,
            "test_evaluation_schedule": "epoch_end",
            "test_predictions_per_changed_epoch": len(bundle.test),
            "test_predictions_per_unchanged_epoch": 0,
            "max_epoch_test_predictions": target * len(bundle.test),
            "baseline_target_predictions": validation_size + len(bundle.test),
            "validation_predictions_per_slow_candidate": validation_size if config.use_slow_update else 0,
            "note": "Excludes optimizer calls and slow/meta training probes; unchanged candidates can reuse validation scores.",
        })
    return result


def status(config: SkillOptConfig, filters=None):
    return [
        {"run_dir": str(path), **reports.run_summary(path)} if (path / "config.json").exists()
        else {"run_dir": str(path), "status": "not_started"}
        for model, dataset, seed, fraction in selections(config, filters)
        for path in [run_directory(config, model, dataset, seed, fraction)]
    ]
