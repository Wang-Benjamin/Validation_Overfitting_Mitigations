"""DSPy language-model construction and predictor helpers.

DSPy is imported lazily, so the rest of the package and its tests work
without it; live calls fail with an install hint instead.
"""

from __future__ import annotations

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
    return dspy.LM(routed_model, **kwargs)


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
