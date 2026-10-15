"""DSPy language-model construction and predictor helpers.

DSPy is imported lazily, so the rest of the package and its tests work
without it; live calls fail with an install hint instead.
"""

from __future__ import annotations

import threading
from typing import Any, Mapping


def _require_dspy() -> Any:
    try:
        import dspy
    except ImportError as exc:
        raise ImportError(
            "DSPy is required for live model calls. Install the project's dspy "
            "dependency, or inject predictor callables for tests."
        ) from exc
    return dspy


def make_dspy_lm(
    model: str,
    api_base: str,
    api_key: str | None = None,
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    cache: bool = False,
    num_retries: int = 0,
) -> Any:
    """Create a DSPy LM for an OpenAI-compatible Llama, DeepSeek, or Qwen API.

    ``api_key=None`` lets LiteLLM read ``OPENAI_API_KEY`` from the environment;
    an explicit empty key is valid for local endpoints that require no secret.
    A model name without ``openai/`` receives that prefix for LiteLLM routing.
    """
    if not model or not model.strip():
        raise ValueError("model must be a nonempty model ID")
    if not api_base or not api_base.strip():
        raise ValueError("api_base must be a nonempty OpenAI-compatible URL")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if num_retries < 0:
        raise ValueError("num_retries cannot be negative")
    dspy = _require_dspy()
    routed_model = model if model.startswith("openai/") else f"openai/{model}"
    kwargs: dict[str, Any] = {
        "api_base": api_base,
        "model_type": "chat",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cache": cache,
        "num_retries": num_retries,
    }
    if api_key is not None:
        kwargs["api_key"] = api_key
    return _counting_lm_class(dspy)(routed_model, **kwargs)


class TokenCounter:
    """Thread-safe running totals of LM calls and their prompt and completion tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def add(self, usage: Any) -> None:
        def field(name: str) -> int:
            value = usage.get(name) if isinstance(usage, Mapping) else getattr(usage, name, None)
            return int(value or 0)

        with self._lock:
            self._totals["calls"] += 1
            if usage is not None:
                self._totals["prompt_tokens"] += field("prompt_tokens")
                self._totals["completion_tokens"] += field("completion_tokens")

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._totals)


def _response_diagnostic(response: Any, usage: Any = None) -> dict[str, Any]:
    """Keep a bounded view of one completion for failed proposal diagnostics."""

    def field(value: Any, name: str) -> Any:
        return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)

    if isinstance(response, (list, tuple)):
        response = response[0] if response else None
    choices = field(response, "choices") or []
    choice = choices[0] if choices else None
    message = field(choice, "message") if choice is not None else field(response, "message")
    content = field(message, "content") if message is not None else None
    if content is None:
        content = field(response, "text")
    if not isinstance(content, str):
        content = "" if content is None else str(content)
    if usage is None:
        usage = field(response, "usage")
    return {
        "finish_reason": field(choice, "finish_reason") if choice is not None else field(response, "finish_reason"),
        "completion_tokens": field(usage, "completion_tokens") if usage is not None else None,
        "content_chars": len(content),
        "content_head": content[:160],
        "content_tail": content[-160:] if len(content) > 160 else "",
    }


def lm_response_diagnostic(lm: Any) -> dict[str, Any] | None:
    """Return the last raw completion on this thread, if this LM recorded one."""

    thread_state = getattr(lm, "_response_thread_state", None)
    return getattr(thread_state, "last_diagnostic", None)


def clear_lm_response_diagnostic(lm: Any) -> None:
    thread_state = getattr(lm, "_response_thread_state", None)
    if thread_state is not None:
        thread_state.last_diagnostic = None


def token_delta(after: Mapping[str, int], before: Mapping[str, int]) -> dict[str, int]:
    return {key: int(after[key]) - int(before.get(key, 0)) for key in after}


_COUNTING_LM: dict[int, type] = {}


def _counting_lm_class(dspy: Any) -> type:
    """A ``dspy.LM`` that adds every response's token usage to ``token_counter``.

    Counting at the call itself works across threads and, unlike DSPy's
    history, has no size cap.
    """

    if not isinstance(dspy.LM, type):
        return dspy.LM  # a stand-in that is not a class cannot be extended
    key = id(dspy.LM)
    if key not in _COUNTING_LM:

        class CountingLM(dspy.LM):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self.token_counter = TokenCounter()
                self._response_thread_state = threading.local()

            def forward(self, prompt: Any = None, messages: Any = None, **kwargs: Any) -> Any:
                response = super().forward(prompt=prompt, messages=messages, **kwargs)
                self.token_counter.add(getattr(response, "usage", None))
                self._response_thread_state.last_diagnostic = _response_diagnostic(response)
                return response

            def update_history(self, entry: Any) -> None:
                # DSPy 3.4 records managed predictor calls here without going
                # through forward(). Keep the diagnostic on the calling thread
                # so concurrent candidate completions cannot be mixed up.
                if isinstance(entry, Mapping):
                    self._response_thread_state.last_diagnostic = _response_diagnostic(
                        entry.get("response"), entry.get("usage")
                    )
                super().update_history(entry)

        _COUNTING_LM[key] = CountingLM
    return _COUNTING_LM[key]


def lm_tokens(owner: Any) -> dict[str, int] | None:
    """Token totals of an object's ``lm`` (a solver or proposer), or None without counting."""

    counter = getattr(getattr(owner, "lm", None), "token_counter", None)
    return counter.snapshot() if counter is not None else None


def _predictor(signature: str, instructions: str) -> Any:
    dspy = _require_dspy()
    return dspy.Predict(dspy.Signature(signature, instructions))


def _read_output(result: Any, field: str) -> str:
    if isinstance(result, str):
        value = result
    elif isinstance(result, Mapping):
        value = result.get(field)
    else:
        value = getattr(result, field, None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model response has no nonempty {field!r} field")
    return value.strip()
