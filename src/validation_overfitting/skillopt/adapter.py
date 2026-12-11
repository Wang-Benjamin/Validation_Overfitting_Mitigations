"""HARP's dataset and rollout contracts for the pinned SkillOpt pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from random import Random
import re
import threading
from typing import Any, Sequence

from skillopt.datasets.base import BaseDataLoader, BatchSpec
from skillopt.envs.base import EnvAdapter

from ..datasets.base import DatasetBundle, Example, reference_solution
from ..datasets.harp import INSTRUCTION
from ..datasets.splits import training_subset
from ..evaluation.grading import grade_many
from ..utils.io import _atomic_write, _json_bytes
from .text_integrity import validate_generated_text
from .context import ContextBudgetError, OptimizerResponseError, fit_reflection_item


def safe_id(example_id: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9_.-]+", "_", example_id).strip("._")[:90] or "example"
    return readable + "_" + hashlib.sha256(example_id.encode()).hexdigest()[:12]


def _item(example: Example, split: str) -> dict:
    item = {"id": safe_id(example.id), "example_id": example.id,
            "question": example.task, "task_type": example.category or example.domain,
            "split": split}
    if split == "train":
        answer = (example.grading_payload.get("answer_choice")
                  if example.grading_payload.get("format") == "choice"
                  else example.grading_payload.get("answer"))
        item["reference_text"] = f"Correct final answer: {answer}\n\n" + reference_solution(example)
    return item


class HarpDataLoader(BaseDataLoader):
    """Reuse this project's split membership and deterministic epoch sampler."""

    def __init__(self, bundle: DatasetBundle, validation_examples: Sequence[Example], config: dict, *,
                 validation_partitions: Sequence[Sequence[Example]] = ()) -> None:
        self.bundle = bundle
        self.validation_examples = tuple(validation_examples)
        self.config = dict(config)
        self.train_items = [_item(ex, "train") for ex in bundle.train]
        self.val_items = [_item(ex, "validation") for ex in validation_examples]
        self.partition_items = tuple([_item(ex, "validation") for ex in partition]
                                     for partition in validation_partitions)
        self.test_items = [_item(ex, "test") for ex in bundle.test]

    def get_train_size(self) -> int:
        configured = self.config.get("train_examples", 200)
        if configured == "all":
            return len(self.bundle.train)
        return min(int(configured), len(self.bundle.train))

    def plan_train_epoch(self, *, epoch: int, steps_per_epoch: int, accumulation: int,
                         batch_size: int, seed: int, **kwargs) -> list[BatchSpec]:
        sample = training_subset(self.bundle.train, self.get_train_size(), seed=seed,
            epoch=epoch, mode=self.config.get("train_sampling", "per_epoch"))
        items = [_item(ex, "train") for ex in sample]
        batches: list[BatchSpec] = []
        total_batches = steps_per_epoch * accumulation
        if total_batches * batch_size < len(items):
            raise ValueError("SkillOpt steps_per_epoch would omit selected training examples")
        for index in range(total_batches):
            selected = items[index * batch_size:(index + 1) * batch_size]
            batches.append(BatchSpec(phase="train", split="train", seed=seed + epoch * 1000 + index + 1,
                batch_size=len(selected), payload=selected,
                metadata={"epoch": epoch, "batch_index": index,
                          "example_ids": [item["example_id"] for item in selected]}))
        return batches

    def build_train_batch(self, batch_size: int, seed: int, **kwargs) -> BatchSpec:
        # Slow updates draw from training only, independently of the current fast batch.
        items = list(self.train_items)
        Random(seed).shuffle(items)
        items = items[:batch_size]
        return BatchSpec(phase="train", split="train", seed=seed,
                         batch_size=len(items), payload=items, metadata={"purpose": "slow_update"})

    def build_eval_batch(self, env_num: int, split: str, seed: int, *,
                         validation_partition: int | None = None, **kwargs) -> BatchSpec:
        if split in {"valid_seen", "validation", "val", "selection"}:
            items, canonical = self.val_items, "validation"
            if validation_partition is not None:
                items = self.partition_items[validation_partition - 1]
        elif split in {"valid_unseen", "test"}:
            items, canonical = self.test_items, "test"
        else:
            raise ValueError(f"Unknown {self.bundle.name.upper()} evaluation split {split!r}")
        selected = list(items[:env_num] if env_num else items)
        return BatchSpec(phase="eval", split=canonical, seed=seed,
                         batch_size=len(selected), payload=selected)


class HarpEnvironment(list):
    """Item-list interface expected upstream, with explicit privacy metadata."""

    def __init__(self, batch: BatchSpec) -> None:
        super().__init__(batch.payload or [])
        self.split = batch.split
        self.phase = batch.phase
        self.seed = batch.seed
        self.metadata = batch.metadata


class HarpAdapter(EnvAdapter):
    def __init__(self, bundle: DatasetBundle, validation_examples: Sequence[Example],
                 config: dict, backend: Any = None, *, validation_partitions: Sequence[Sequence[Example]] = ()) -> None:
        self.config = dict(config)
        self.backend = backend
        self.dataloader = HarpDataLoader(bundle, validation_examples, config,
                                         validation_partitions=validation_partitions)
        self._examples = {safe_id(ex.id): ex for split in (bundle.train, bundle.validation, bundle.test) for ex in split}
        self.workers = int(config.get("workers", 4))
        self.analyst_workers = int(config.get("analyst_workers", self.workers))
        self.failure_only = bool(config.get("failure_only", False))
        self.minibatch_size = int(config.get("minibatch_size", 8))
        self.edit_budget = int(config.get("learning_rate", config.get("edit_budget", 4)))
        model = config.get("model_config", {})
        if hasattr(model, "public_dict"):
            model = model.public_dict()
        self.model_config = model
        self.max_completion_tokens = int(model.get("max_tokens", config.get("max_completion_tokens", 4096)))

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self.dataloader.setup(cfg)

    def get_dataloader(self) -> HarpDataLoader:
        return self.dataloader

    def build_env_from_batch(self, batch: BatchSpec, **kwargs) -> HarpEnvironment:
        return HarpEnvironment(batch)

    def build_train_env(self, batch_size: int, seed: int, **kwargs) -> HarpEnvironment:
        return self.build_env_from_batch(self.dataloader.build_train_batch(batch_size, seed, **kwargs))

    def build_eval_env(self, env_num: int, split: str, seed: int, **kwargs) -> HarpEnvironment:
        return self.build_env_from_batch(self.dataloader.build_eval_batch(env_num, split, seed, **kwargs))

    def rollout(self, env_manager: HarpEnvironment, skill_content: str, out_dir: str, **kwargs) -> list[dict]:
        validate_generated_text(skill_content, field="$.skill")
        from skillopt.model import chat_target

        items = list(env_manager)
        root = Path(out_dir)
        system = INSTRUCTION + ("\n\nCurrent skill:\n" + skill_content if skill_content else "")
        operation = getattr(self.backend, "operation_identity", "rollout")

        def predict(item: dict) -> tuple[str, dict]:
            scope = (self.backend.operation(f"{operation}/rollout/{root.name}/{item['id']}")
                     if self.backend is not None else nullcontext())
            with scope:
                answer, usage = chat_target(system=system, user=item["question"],
                    max_completion_tokens=self.max_completion_tokens,
                    retries=max(1, int(self.model_config.get("api_retries", 3))),
                    stage=self.dataloader.bundle.name + "_" + item["split"])
            conversation = [{"role": "system", "content": system},
                            {"role": "user", "content": item["question"]},
                            {"role": "assistant", "content": answer}]
            # Persist unscored raw answers before invoking potentially fallible graders.
            directory = root / "predictions" / item["id"]
            _atomic_write(directory / "conversation.json", _json_bytes(conversation))
            _atomic_write(directory / "response.json", _json_bytes({"example_id": item["example_id"],
                "prediction": answer, "usage": usage}))
            return answer, usage

        if items:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                predictions = list(pool.map(predict, items))
            # math-verify's signal timeouts require grading on the main thread.
            examples = [self._examples[item["id"]] for item in items]
            grades = grade_many(examples, [prediction[0] for prediction in predictions])
        else:
            predictions, grades = [], []
        results: list[dict] = []
        for item, (answer, usage), grade in zip(items, predictions, grades):
            hard = int(grade.correct)
            row = {**item, "hard": hard, "soft": float(hard), "predicted_answer": answer,
                   "task_description": item["question"], "target_system_prompt": system,
                   "target_user_prompt": item["question"], "n_turns": 1,
                   "fail_reason": "" if hard else "Incorrect or missing final answer",
                   "grading": dict(grade.details), "usage": usage}
            # Defense in depth: held-out references are never carried by a rollout result.
            if item["split"] != "train":
                row.pop("reference_text", None)
            results.append(row)
            _atomic_write(root / "predictions" / item["id"] / "scored.json", _json_bytes(row))
        _atomic_write(root / "rollouts.json", _json_bytes(results))
        return results

    def get_task_types(self) -> list[str]:
        return sorted({item["task_type"] for item in self.dataloader.train_items}) or [self.dataloader.bundle.name]

    def _with_guidance(self, prompt: str) -> str:
        # proposal_guidance "none" keeps upstream SkillOpt's analyst prompts.
        if self.config.get("proposal_guidance", "dataset") == "none":
            return prompt
        return prompt + "\n\n" + self._math_prompt()

    def get_error_minibatch_prompt(self) -> str:
        return self._with_guidance(super().get_error_minibatch_prompt())

    def get_success_minibatch_prompt(self) -> str:
        return self._with_guidance(super().get_success_minibatch_prompt())

    @staticmethod
    def _math_prompt() -> str:
        return ("These are HARP competition mathematics problems. Diagnose algebra, arithmetic, geometry, "
                "counting, domain constraints, and answer extraction using the supplied training references. "
                "Expression answers must end in \\boxed{expression}; multiple-choice problems require the "
                "boxed choice letter. Distinguish faulty mathematics from formatting failures. Encode concise "
                "reusable solving/checking procedures; never copy problem-specific numbers, answers, or "
                "reference solutions into the skill. A missing patch must be represented by a valid JSON "
                "patch with an empty edits list.")

    def reflect(self, results: list[dict], skill_content: str, out_dir: str, **kwargs) -> list[dict]:
        """Fit evidence, then delegate each group to the upstream analyst helpers.

        This bounded override avoids the shared dispatcher's swallowed errors
        and completion-order nondeterminism without replacing reflection logic.
        """
        if not results:
            return []
        if any(row.get("split") != "train" for row in results):
            raise ValueError("Only training rollouts may enter SkillOpt reflection")
        validate_generated_text(skill_content, field="$.skill")
        validate_generated_text(kwargs.get("meta_skill_context", ""), field="$.meta_memory")
        import skillopt.gradient.reflect as shared
        from skillopt.optimizer.meta_skill import format_meta_skill_context

        root = Path(out_dir)
        view_dir = root / "reflection_view"
        prediction_dir = view_dir / "predictions"
        patches_dir = Path(kwargs.get("patches_dir", root / "patches"))
        seed = kwargs.get("random_seed", 0)
        buffer = kwargs.get("step_buffer_context", "")
        meta = format_meta_skill_context(kwargs.get("meta_skill_context", ""))
        prompts = {"failure": self.get_error_minibatch_prompt(), "success": self.get_success_minibatch_prompt()}
        records: list[dict] = []

        def view(row: dict) -> dict:
            result = deepcopy(row)
            # The skill and task are rendered once by the analyst; full context stays raw.
            result.pop("target_system_prompt", None)
            result.pop("target_user_prompt", None)
            return result

        def persist(row: dict) -> None:
            conversation = [{"role": "assistant", "content": row["predicted_answer"]},
                            {"role": "system", "content": f"Grading: hard={row['hard']}; {row.get('fail_reason', '')}"}]
            _atomic_write(prediction_dir / row["id"] / "conversation.json", _json_bytes(conversation))

        def messages(group: list[dict], kind: str) -> list[dict]:
            for row in group:
                persist(row)
            label = "Failed" if kind == "failure" else "Successful"
            user = f"## Current Skill\n{skill_content}\n\n## Edits Budget\nProduce at most L={self.edit_budget} edits.\n\n"
            if buffer.strip():
                user += f"## Previous Steps in This Epoch\n{buffer}\n\n"
            if meta:
                user += meta + "\n\n"
            user += f"## {label} Trajectories ({len(group)} total)\n" + shared.fmt_minibatch_trajectories(group, str(prediction_dir))
            return [{"role": "system", "content": prompts[kind]}, {"role": "user", "content": user}]

        def fits(group: list[dict], kind: str) -> bool:
            if self.backend is None:
                return True
            try:
                self.backend.ensure_budget(messages(group, kind))
                return True
            except ContextBudgetError:
                return False

        planned: list[tuple[str, list[dict]]] = []
        for kind, selected in (("failure", [r for r in results if not r["hard"]]),
                               ("success", [] if self.failure_only else [r for r in results if r["hard"]])):
            Random(seed + (kind == "success") if seed is not None else 0).shuffle(selected)
            pending: list[dict] = []
            for row in selected:
                candidate = view(row)
                if pending and (len(pending) >= self.minibatch_size or not fits(pending + [candidate], kind)):
                    planned.append((kind, pending))
                    pending = []
                if not fits([candidate], kind):
                    candidate, shortened = fit_reflection_item(candidate, fits=lambda item: fits([item], kind))
                    records.extend(shortened)
                pending.append(candidate)
            if pending:
                planned.append((kind, pending))
        _atomic_write(view_dir / "truncations.json", _json_bytes(records))
        _atomic_write(view_dir / "groups.json", _json_bytes([
            {"kind": kind, "ids": [row["id"] for row in rows]} for kind, rows in planned]))

        # Upstream helpers catch Exception. Record any failure inside their chat
        # function and rethrow outside so an API outage cannot count as no edits.
        original_chat = shared.chat_optimizer
        errors: list[Exception] = []
        errors_lock = threading.Lock()

        def strict_chat(*args, **chat_kwargs):
            try:
                response, usage = original_chat(*args, **chat_kwargs)
                parsed = shared.extract_json(response)
                patch = parsed.get("patch") if isinstance(parsed, dict) else None
                if not isinstance(patch, dict) or not isinstance(patch.get("edits"), list):
                    raise OptimizerResponseError(
                        f"Invalid analyst JSON (finish_reason={usage.get('finish_reason')!r}); inspect saved full call response")
                for edit in patch["edits"]:
                    if not isinstance(edit, dict) or edit.get("op") not in {"append", "insert_after", "replace", "delete"}:
                        raise OptimizerResponseError("Analyst returned a malformed edit operation")
                validate_generated_text(parsed, field="$.analyst")
                return response, usage
            except Exception as exc:
                with errors_lock:
                    errors.append(exc)
                raise

        base_operation = getattr(self.backend, "operation_identity", "reflect")

        def analyze(entry: tuple[int, tuple[str, list[dict]]]) -> dict:
            index, (kind, group) = entry
            tag = f"minibatch_{kind}_{index:03d}"
            fingerprint = hashlib.sha256(_json_bytes({"group": group, "skill": skill_content,
                "buffer": buffer, "meta": meta, "prompt": prompts[kind], "budget": self.edit_budget})).hexdigest()
            path = patches_dir / f"{tag}.json"
            if path.exists():
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached.get("input_hash") != fingerprint:
                    raise ValueError(f"Reflection inputs differ from saved patch {path}")
                try:
                    validate_generated_text(cached["result"], field="$.cached_patch")
                except OptimizerResponseError as error:
                    invalid = patches_dir / "invalid" / f"{tag}_{hashlib.sha256(path.read_bytes()).hexdigest()}.json"
                    _atomic_write(invalid, _json_bytes({"cached_patch": cached, "validation_error": str(error)}))
                    path.unlink()
                else:
                    return cached["result"]
            for row in group:
                persist(row)
            method = shared.run_error_analyst_minibatch if kind == "failure" else shared.run_success_analyst_minibatch
            scope = self.backend.operation(f"{base_operation}/reflect/{root.name}/{tag}") if self.backend else nullcontext()
            with scope:
                result = method(skill_content, group, str(prediction_dir), edit_budget=self.edit_budget,
                    system_prompt=prompts[kind], step_buffer_context=buffer,
                    meta_skill_context=kwargs.get("meta_skill_context", ""),
                    update_mode="patch", skill_aware_reflection=False)
            if result is None:
                raise OptimizerResponseError(f"Analyst returned no usable patch for {tag}; inspect full call artifacts")
            validate_generated_text(result, field="$.analyst_result")
            _atomic_write(path, _json_bytes({"input_hash": fingerprint, "result": result}))
            return result

        shared.chat_optimizer = strict_chat
        try:
            with ThreadPoolExecutor(max_workers=self.analyst_workers) as pool:
                # map preserves planned order even when completion order differs.
                patches = list(pool.map(analyze, enumerate(planned)))
        except Exception as exc:
            _atomic_write(view_dir / "error.json", _json_bytes({"type": type(exc).__name__, "message": str(exc)}))
            if errors:
                raise errors[0] from exc
            raise
        finally:
            shared.chat_optimizer = original_chat
        return patches
