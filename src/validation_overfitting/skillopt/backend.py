"""Scoped, resumable transport for SkillOpt's OpenAI-compatible dispatcher.

The optimizer implementation remains upstream. Only its low-level chat
transport is replaced, adding exact context checks, role decoding settings,
and durable full-response caching. Operation names must identify an epoch /
step or evaluation; worker threads inherit the session's current operation.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterator

from ..utils.io import _atomic_write, _json_bytes
from .context import ChatTokenCounter, ContextBudgetError, OptimizerResponseError, ensure_budget
from .recovery import (
    ANALYST_LENGTH_RETRY_VERSION, ANALYST_REPETITION_PENALTY, OPTIMIZER_RECOVERY_VERSION,
    correction_messages, uses_analyst_length_retry,
)
from .structured import GRAMMAR_VERSION, constrained_extra_body
from .text_integrity import OptimizerJSONError, parse_optimizer_json, prepare_optimizer_messages, validate_generated_text


def _mapping(config: Any) -> dict[str, Any]:
    return config.public_dict() if hasattr(config, "public_dict") else dict(config)


def resolve_model_config(config: Any) -> dict[str, Any]:
    resolved = _mapping(config)
    endpoint = os.getenv(resolved.get("api_base_env") or "", "").strip()
    resolved["api_base"] = endpoint or resolved.get("api_base") or resolved.get("base_url")
    if not resolved["api_base"]:
        raise ValueError(f"Configure an explicit endpoint for model {resolved.get('name', resolved.get('model'))!r}")
    if resolved.get("api_key_env"):
        key = os.getenv(resolved["api_key_env"])
        if not key:
            raise ValueError(f"Model requires {resolved['api_key_env']} to be set")
        resolved["api_key"] = key
    else:
        resolved["api_key"] = resolved.get("api_key") or os.getenv("OPENAI_API_KEY") or "local"
    resolved["model"] = str(resolved["model"]).removeprefix("openai/")
    resolved.setdefault("context_window", 32768)
    resolved.setdefault("max_tokens", 4096)
    resolved.setdefault("optimizer_max_tokens", 4096)
    resolved["optimizer"] = _resolve_optimizer(resolved)
    return resolved


def _resolve_optimizer(resolved: dict[str, Any]) -> dict[str, Any] | None:
    """A separate optimizer endpoint, or None when the target also optimizes."""
    model = resolved.get("optimizer_model")
    if not model:
        return None
    endpoint = os.getenv(resolved.get("optimizer_api_base_env") or "", "").strip()
    base = endpoint or resolved.get("optimizer_api_base")
    if not base:
        raise ValueError(f"Configure an endpoint for optimizer model {model!r}")
    key_env = resolved.get("optimizer_api_key_env")
    key = os.getenv(key_env) if key_env else None
    if key_env and not key:
        raise ValueError(f"Optimizer model requires {key_env} to be set")
    return {
        "model": str(model), "api_base": str(base).rstrip("/"), "api_key": key or "local",
        "reasoning_effort": resolved.get("optimizer_reasoning_effort"),
        "context_window": int(resolved.get("optimizer_context_window") or resolved["context_window"]),
    }


def make_optimizer_client(optimizer: dict[str, Any], timeout: float) -> Any:
    """OpenAI client for a separate optimizer endpoint (replaced in tests)."""
    from openai import OpenAI

    return OpenAI(base_url=optimizer["api_base"], api_key=optimizer["api_key"], timeout=timeout,
                  max_retries=0, default_headers={"User-Agent": "SkillOpt"})


class CachedBackend:
    def __init__(self, model_config: Any, run_dir: str | Path, *, seed: int = 0,
                 module: Any = None, token_counter: Any = None) -> None:
        self.config = resolve_model_config(model_config)
        self.run_dir = Path(run_dir)
        self.seed = int(seed)
        self.module = module
        self.token_counter = token_counter or ChatTokenCounter(self.config)
        self._default_operation = "preflight"
        self._local = threading.local()
        self._lock = threading.Lock()
        self._request_locks: dict[str, threading.Lock] = {}
        self._count_cache: dict[str, int] = {}
        self._errors: list[Exception] = []
        self.optimizer = self.config.get("optimizer")
        self._optimizer_client = None

    def _external(self, role: str) -> bool:
        return role == "optimizer" and self.optimizer is not None

    def _prepare(self, messages: list[dict], role: str) -> list[dict]:
        if self.config.get("proposal_guidance", "dataset") == "none":
            return messages
        return prepare_optimizer_messages(messages, role=role, dataset=self.config.get("dataset_name", "harp"))

    def _client(self, role: str) -> Any:
        if not self._external(role):
            return self.module._get_client(role)
        with self._lock:
            if self._optimizer_client is None:
                self._optimizer_client = make_optimizer_client(
                    self.optimizer, float(self.config.get("api_timeout", 300)))
            return self._optimizer_client

    def _context_window(self, role: str) -> int:
        return int(self.optimizer["context_window"] if self._external(role) else self.config["context_window"])

    def check_errors(self) -> None:
        """Rethrow transport/response failures that upstream helpers may swallow."""
        with self._lock:
            error = self._errors[0] if self._errors else None
        if error is not None:
            raise error

    @contextmanager
    def operation(self, identity: str) -> Iterator["CachedBackend"]:
        """Set the current resumable operation, including helper worker threads."""
        if not identity:
            raise ValueError("operation identity cannot be empty")
        if threading.current_thread() is threading.main_thread():
            previous = self._default_operation
            self._default_operation = str(identity)
            try:
                yield self
            finally:
                self._default_operation = previous
        else:
            previous = getattr(self._local, "operation", None)
            self._local.operation = str(identity)
            try:
                yield self
            finally:
                self._local.operation = previous

    @property
    def operation_identity(self) -> str:
        return getattr(self._local, "operation", None) or self._default_operation

    def count_messages(self, messages: list[dict], *, tools: Any = None) -> int:
        key = hashlib.sha256(_json_bytes({"messages": messages, "tools": tools})).hexdigest()
        with self._lock:
            if key in self._count_cache:
                return self._count_cache[key]
        count = self.token_counter.count(messages, tools=tools)
        with self._lock:
            self._count_cache[key] = count
        return count

    def ensure_budget(self, messages: list[dict], max_tokens: int | None = None,
                      *, role: str = "optimizer", tools: Any = None) -> int:
        messages = self._prepare(messages, role)
        cap = int(self.config["optimizer_max_tokens"] if role == "optimizer" else self.config["max_tokens"])
        return ensure_budget(messages, count=self.count_messages,
                             context_window=self._context_window(role),
                             max_tokens=min(int(max_tokens or cap), cap), tools=tools)

    def chat_messages(self, *args: Any, **kwargs: Any) -> tuple[Any, dict]:
        try:
            return self._chat_messages(*args, **kwargs)
        except Exception as exc:
            with self._lock:
                self._errors.append(exc)
            raise

    def _correction_request(self, request: dict, invalid: dict, *, tools: Any = None,
                            concise_analyst: bool = False) -> tuple[dict, int]:
        """Fit feedback without dropping original evidence or overflowing context."""
        cap_key = "max_completion_tokens" if "max_completion_tokens" in request else "max_tokens"
        for detail_chars in ((0,) if concise_analyst else (768, 256, 0)):
            messages = correction_messages(request["messages"], invalid, detail_chars=detail_chars,
                                           concise_analyst=concise_analyst)
            try:
                tokens = self.ensure_budget(messages, request[cap_key], tools=tools)
            except ContextBudgetError:
                continue
            return {**request, "messages": messages}, tokens
        # A packed prompt may leave no room for feedback. Prefer a small,
        # explicitly recorded completion-cap reduction to changing its evidence.
        tokens = self.count_messages(messages, tools=tools)
        available = self._context_window("optimizer") - tokens
        if available < min(256, request[cap_key]):
            raise ContextBudgetError(
                "Optimizer correction cannot fit its feedback and completion while retaining "
                "the original evidence. Increase context_window or reduce evidence batches; "
                "the invalid response is archived and the checkpoint remains resumable."
            )
        return {**request, "messages": messages, cap_key: min(request[cap_key], available)}, tokens

    def _chat_messages(self, messages: list[dict[str, Any]], max_completion_tokens: int,
                      retries: int, stage: str, *, role: str,
                      tools: Any = None, tool_choice: Any = None,
                      return_message: bool = False, deployment: str | None = None,
                      timeout: float | None = None) -> tuple[Any, dict]:
        messages = self._prepare(messages, role)
        cap = int(self.config["optimizer_max_tokens"] if role == "optimizer" else self.config["max_tokens"])
        max_tokens = min(int(max_completion_tokens), cap)
        external = self._external(role)
        request: dict[str, Any]
        if external:
            # Upstream SkillOpt's request form for reasoning models such as
            # gpt-5.5: no temperature or seed; effort only without tools.
            request = {"model": self.optimizer["model"], "messages": messages,
                       "max_completion_tokens": max_tokens}
            if self.optimizer.get("reasoning_effort") and not tools:
                request["reasoning_effort"] = self.optimizer["reasoning_effort"]
        elif role == "target" and self.config.get("target_request") == "upstream":
            # Upstream's OpenAI-compatible target request: server defaults for
            # sampling and thinking.
            request = {"model": (deployment or self.config["model"]).removeprefix("openai/"),
                       "messages": messages, "max_tokens": max_tokens}
        else:
            temperature = float(self.config.get("proposer_temperature", 0.7) if role == "optimizer"
                                else self.config.get("solver_temperature", 0.0))
            request = {
                "model": (deployment or self.config["model"]).removeprefix("openai/"),
                "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "seed": self.seed,
            }
            # Qwen3's default thinking mode consumes the output budget before JSON.
            if "qwen" in str(request["model"]).lower():
                request["extra_body"] = {"chat_template_kwargs": {
                    "enable_thinking": bool(self.config.get("enable_thinking", False))}}
            if role == "optimizer" and stage == "preflight_optimizer_grammar":
                request["extra_body"] = constrained_extra_body(request.get("extra_body"))
        if tools:
            request["tools"] = tools
            if tool_choice is not None:
                request["tool_choice"] = tool_choice
        request["timeout"] = timeout or self.config.get("api_timeout", 300)
        identity = {"operation": self.operation_identity, "stage": stage, "role": role,
                    "base_url": self.optimizer["api_base"] if external else self.config["api_base"],
                    "request": request}
        key = hashlib.sha256(_json_bytes(identity)).hexdigest()
        path = self.run_dir / "calls" / key[:2] / f"{key}.json"
        with self._lock:
            request_lock = self._request_locks.setdefault(key, threading.Lock())
        with request_lock:
            invalid_dir = self.run_dir / "calls" / "invalid" / key

            def next_attempt() -> int:
                return max((int(item.stem) for item in invalid_dir.glob("*.json")
                            if item.stem.isdecimal()), default=-1) + 1

            def validate(value: dict) -> None:
                choices = value["response"].get("choices") or []
                content = str(choices[0].get("message", {}).get("content") or "") if choices else ""
                self._validate_optimizer_response(content, value)

            def archive_invalid(value: dict, error: OptimizerResponseError, attempt_index: int) -> dict:
                # Diagnostics are durable before a legacy poisoned cache is removed.
                diagnostic = {
                    **value, "optimizer_attempt": attempt_index, "validation_error": str(error),
                }
                choices = value["response"].get("choices") or []
                content = str(choices[0].get("message", {}).get("content") or "") if choices else ""
                try:
                    parse_optimizer_json(content)
                except OptimizerJSONError as exc:
                    diagnostic["json_issue"] = exc.issue
                _atomic_write(invalid_dir / f"{attempt_index:06d}.json", _json_bytes(diagnostic))
                return diagnostic

            record = None
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                self.token_counter.source = record.get("tokenizer_source", self.token_counter.source)
                if role == "optimizer":
                    try:
                        validate(record)
                    except OptimizerResponseError as exc:
                        archive_invalid(record, exc, next_attempt())
                        path.unlink()
                        record = None
            if record is None:
                prompt_tokens = self.ensure_budget(messages, max_tokens, role=role, tools=tools)
                if self.module is None:
                    raise RuntimeError("CachedBackend must be installed with backend_session before live calls")
                client = self._client(role)
                invalid_budget = max(1, int(self.config.get("api_retries", 3)) + 1) if role == "optimizer" else 1
                attempt_index = next_attempt()
                previous_invalid = None
                if role == "optimizer" and attempt_index:
                    # Resume with the last archived diagnosis, rather than
                    # asking the same question again without error feedback.
                    previous_invalid = json.loads((invalid_dir / f"{attempt_index - 1:06d}.json").read_text())
                for response_attempt in range(invalid_budget):
                    actual_request = dict(request)
                    concise_analyst = False
                    if previous_invalid is not None:
                        concise_analyst = (stage == "analyst" and previous_invalid.get("finish_reason") == "length"
                                           and uses_analyst_length_retry(str(request["model"]), external))
                        actual_request, prompt_tokens = self._correction_request(
                            request, previous_invalid, tools=tools, concise_analyst=concise_analyst,
                        )
                        if not external:
                            # vLLM grammar decoding; hosted optimizers are retried
                            # with the same error feedback, unconstrained.
                            actual_request["extra_body"] = constrained_extra_body(actual_request.get("extra_body"))
                            if concise_analyst:
                                actual_request["extra_body"]["repetition_penalty"] = ANALYST_REPETITION_PENALTY
                        print(f"  [optimizer recovery] {self.operation_identity}/{stage}: "
                              f"correcting invalid attempt {previous_invalid['optimizer_attempt']} "
                              f"(response {response_attempt + 1}/{invalid_budget})", flush=True)
                    if role == "optimizer" and attempt_index and not external:
                        # Keep the reusable key stable while ensuring invalid output
                        # is not deterministically sampled again after a restart.
                        offset = 1 + int(key[:8], 16) % (2**30)
                        actual_request["seed"] = (self.seed + offset + attempt_index) % (2**31)
                    last_error: Exception | None = None
                    for attempt in range(max(1, retries)):
                        try:
                            response = client.chat.completions.create(**actual_request)
                            raw = response.model_dump(mode="json")
                            choices = raw.get("choices") or []
                            if not choices and role != "optimizer":
                                raise RuntimeError("Endpoint returned a chat completion without choices")
                            usage = dict(raw.get("usage") or {})
                            usage.setdefault("prompt_tokens", prompt_tokens)
                            usage.setdefault("completion_tokens", 0)
                            usage.setdefault("total_tokens", usage["prompt_tokens"] + usage["completion_tokens"])
                            record = {**identity, "request": actual_request, "cache_key": key,
                                      "request_sha256": hashlib.sha256(_json_bytes(actual_request)).hexdigest(),
                                      "optimizer_attempt": attempt_index if role == "optimizer" else None,
                                      "response": raw, "usage": usage,
                                      "tokenizer_source": self.token_counter.source,
                                      "finish_reason": choices[0].get("finish_reason") if choices else None}
                            if role == "optimizer":
                                record["optimizer_recovery_version"] = OPTIMIZER_RECOVERY_VERSION
                                if concise_analyst:
                                    record["optimizer_analyst_length_retry_version"] = ANALYST_LENGTH_RETRY_VERSION
                                record["correction_of_attempt"] = (
                                    previous_invalid["optimizer_attempt"] if previous_invalid is not None else None)
                                record["completion_budget_reduced"] = actual_request.get(
                                    "max_completion_tokens", actual_request.get("max_tokens", max_tokens)) < max_tokens
                                if "structured_outputs" in actual_request.get("extra_body", {}):
                                    record["optimizer_grammar_version"] = GRAMMAR_VERSION
                            self.module.tracker.record(stage, usage["prompt_tokens"], usage["completion_tokens"])
                            break
                        except Exception as exc:
                            if ("structured_outputs" in actual_request.get("extra_body", {})
                                    and getattr(exc, "status_code", None) in {400, 422}):
                                raise RuntimeError(
                                    "Endpoint rejected constrained JSON decoding. Enable structured-output "
                                    "grammar support (the project's vLLM 0.11.0 server supports it). "
                                    f"No unconstrained fallback was used: {exc}") from exc
                            last_error = exc
                            if attempt + 1 < max(1, retries):
                                time.sleep(min(2 ** attempt, 30))
                    else:
                        raise RuntimeError(f"{role} call failed in {self.operation_identity}/{stage}: {last_error}") from last_error
                    if role == "optimizer":
                        try:
                            validate(record)
                        except OptimizerResponseError as exc:
                            previous_invalid = archive_invalid(record, exc, attempt_index)
                            attempt_index += 1
                            if response_attempt + 1 == invalid_budget:
                                raise
                            continue
                    _atomic_write(path, _json_bytes(record))
                    break
        message = record["response"]["choices"][0]["message"]
        usage = {**record["usage"], "finish_reason": record.get("finish_reason"), "cache_key": key}
        if return_message:
            from openai.types.chat import ChatCompletionMessage

            original = ChatCompletionMessage.model_validate(message)
            from skillopt.model.common import compat_message_from_chat_message

            return compat_message_from_chat_message(original), usage
        return str(message.get("content") or ""), usage

    @staticmethod
    def _validate_optimizer_response(content: str, record: dict) -> None:
        reason = record.get("finish_reason")
        stage = record["stage"]
        if reason in {"length", "content_filter"} or not content.strip():
            raise OptimizerResponseError(
                f"Incomplete optimizer output in {stage} (finish_reason={reason!r}); "
                f"inspect saved call {record['cache_key']}. Increase optimizer_max_tokens if truncated.")
        try:
            parsed = parse_optimizer_json(content)
        except OptimizerJSONError as exc:
            raise OptimizerResponseError(
                f"Invalid optimizer JSON in {stage}: {exc}; inspect saved call {record['cache_key']}") from exc
        validate_generated_text(parsed, field=f"$[{json.dumps(stage)}]")
        if stage in {"preflight_optimizer", "preflight_optimizer_grammar"} and parsed != {"ready": True}:
            raise OptimizerResponseError(
                f"Optimizer failed the JSON preflight; inspect saved call {record['cache_key']}")
        expected = {"analyst": ("patch", dict), "merge": ("edits", list),
                    "ranking": ("selected_indices", list), "slow_update": ("slow_update_content", str),
                    "meta_skill": ("meta_skill_content", str)}.get(stage)
        if expected and not isinstance(parsed.get(expected[0]), expected[1]):
            raise OptimizerResponseError(
                f"Optimizer JSON in {stage} is missing {expected[0]!r}; inspect saved call {record['cache_key']}")
        if stage in {"analyst", "merge"}:
            edits = parsed["patch"].get("edits") if stage == "analyst" else parsed["edits"]
            if (not isinstance(edits, list)
                    or any(not isinstance(edit, dict)
                           or edit.get("op") not in {"append", "insert_after", "replace", "delete"}
                           for edit in edits)):
                raise OptimizerResponseError(
                    f"Malformed optimizer edit operations in {stage}; inspect saved call {record['cache_key']}")
        if stage == "ranking":
            indices = parsed["selected_indices"]
            pool = re.search(r"Pool \((\d+) edits, budget=", record["request"]["messages"][-1].get("content", ""))
            if (not indices or any(isinstance(index, bool) or not isinstance(index, int) or index < 0
                                   or (pool and index >= int(pool.group(1))) for index in indices)
                    or len(set(indices)) != len(indices)):
                raise OptimizerResponseError(
                    f"Invalid ranked edit indices; inspect saved call {record['cache_key']}")

    def preflight(self) -> dict[str, Any]:
        """Check the served ID, chat/template support, budgets, and optimizer JSON."""
        if self.module is None:
            raise RuntimeError("preflight requires an installed backend_session")
        models = self.module._get_client("target").models.list()
        available = [model.id for model in models.data]
        if self.config["model"] not in available:
            raise ValueError(f"Endpoint does not serve {self.config['model']!r}; available IDs: {available}")
        from skillopt.model import chat_optimizer, chat_target

        with self.operation("preflight/target"):
            chat_target(system="Answer briefly.", user="Reply with ready.",
                        max_completion_tokens=16, stage="preflight_target")
        with self.operation("preflight/optimizer"):
            # Reasoning optimizers spend part of the completion budget thinking.
            answer, usage = chat_optimizer(system="Return only a valid JSON object.",
                user='Return exactly {"ready": true}.',
                max_completion_tokens=64 if self.optimizer is None else 2048,
                stage="preflight_optimizer")
        if self.optimizer is None:
            # Grammar-constrained corrections are a vLLM feature of the local optimizer.
            with self.operation("preflight/optimizer_grammar"):
                chat_optimizer(system="Return only a valid JSON object.",
                    user='Return exactly {"ready": true}.', max_completion_tokens=64,
                    stage="preflight_optimizer_grammar")
        try:
            parsed = json.loads(answer)
            if parsed != {"ready": True}:
                raise ValueError("unexpected JSON")
        except ValueError as exc:
            raise ValueError("Optimizer failed the JSON preflight; inspect calls/ artifacts, the serving "
                             f"chat template, and thinking mode (finish_reason={usage.get('finish_reason')!r})") from exc
        result = {"model": self.config["model"], "available_models": available,
                  "tokenizer_source": self.token_counter.source,
                  "context_window": self.config["context_window"], "optimizer_json": True,
                  "optimizer_model": self.optimizer["model"] if self.optimizer else self.config["model"],
                  "optimizer_grammar_version": GRAMMAR_VERSION if self.optimizer is None else None}
        _atomic_write(self.run_dir / "preflight.json", _json_bytes(result))
        return result


@contextmanager
def backend_session(model_config: Any, run_dir: str | Path, *, seed: int = 0) -> Iterator[CachedBackend]:
    """Install a transport for one serial run and restore process globals afterward."""
    try:
        import skillopt.model as dispatcher
        from skillopt.model import openai_compatible_backend as module
    except ImportError as exc:
        raise ImportError("SkillOpt is optional. Install this project with `pip install -e '.[skillopt]'`.") from exc
    backend = CachedBackend(model_config, run_dir, seed=seed, module=module)
    previous_impl = module._chat_messages_impl
    previous_optimizer = dispatcher.get_optimizer_backend()
    previous_target = dispatcher.get_target_backend()
    previous_configs = (deepcopy(module.OPTIMIZER_CONFIG), deepcopy(module.TARGET_CONFIG))
    managed_keys = {"TARGET_DEPLOYMENT", "OPTIMIZER_DEPLOYMENT", "TARGET_BACKEND", "OPTIMIZER_BACKEND"}
    env_before = {key: value for key, value in os.environ.items()
                  if "OPENAI_COMPATIBLE" in key or key in managed_keys}
    try:
        dispatcher.set_backend("openai_compatible")
        dispatcher.configure_openai_compatible(
            base_url=backend.config["api_base"], api_key=backend.config["api_key"],
            model=backend.config["model"],
            target_temperature=backend.config.get("solver_temperature", 0.0),
            optimizer_temperature=backend.config.get("proposer_temperature", 0.7),
            target_max_tokens=backend.config["max_tokens"],
            optimizer_max_tokens=backend.config["optimizer_max_tokens"],
            timeout_seconds=backend.config.get("api_timeout", 300),
        )
        module._chat_messages_impl = backend.chat_messages
        yield backend
    finally:
        module._chat_messages_impl = previous_impl
        module.OPTIMIZER_CONFIG, module.TARGET_CONFIG = previous_configs
        module._reset_clients()
        dispatcher.set_optimizer_backend(previous_optimizer)
        dispatcher.set_target_backend(previous_target)
        for key in list(os.environ):
            if "OPENAI_COMPATIBLE" in key or key in managed_keys:
                if key not in env_before:
                    del os.environ[key]
        os.environ.update(env_before)


configure_backend = backend_session
