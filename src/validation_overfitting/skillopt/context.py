"""Exact chat token budgets and bounded reflection evidence.

Token counts must use the serving endpoint or the matching model tokenizer;
an English character heuristic is not safe for mathematical prompts.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Sequence


class ContextBudgetError(RuntimeError):
    """A prompt cannot fit while retaining its mandatory evidence."""


class TokenizationError(RuntimeError):
    """Neither server tokenization nor the matching chat template is available."""


class OptimizerResponseError(RuntimeError):
    """An optimizer output is malformed or incomplete, rather than an empty patch."""


class ChatTokenCounter:
    def __init__(self, model_config: dict[str, Any], *, client: Any = None,
                 tokenizer: Any = None) -> None:
        self.config = dict(model_config)
        self.client = client
        self.tokenizer = tokenizer
        self._server_unavailable = False
        self.source = ""

    def count(self, messages: Sequence[dict[str, Any]], *, tools: Any = None) -> int:
        if not self._server_unavailable:
            count = self._endpoint_count(list(messages), tools=tools)
            if count is not None:
                self.source = "endpoint"
                return count
        try:
            if self.tokenizer is None:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.config.get("tokenizer_model") or self.config["model"].removeprefix("openai/"),
                    revision=self.config.get("tokenizer_revision"),
                    trust_remote_code=False,
                )
            kwargs: dict[str, Any] = {
                "tokenize": True, "add_generation_prompt": True,
                "enable_thinking": bool(self.config.get("enable_thinking", False)),
            }
            if tools:
                kwargs["tools"] = tools
            encoded = self.tokenizer.apply_chat_template(list(messages), **kwargs)
            self.source = "matching_tokenizer"
            return len(encoded)
        except Exception as exc:
            raise TokenizationError(
                "Cannot count this model's chat tokens. Enable the endpoint's /tokenize "
                "route (with its serving chat template), or configure tokenizer_model and "
                "tokenizer_revision for a matching tokenizer with a chat template. Base "
                "checkpoints may require an explicit serving template."
            ) from exc

    def _endpoint_count(self, messages: list[dict], *, tools: Any = None) -> int | None:
        import httpx

        base = str(self.config.get("api_base") or self.config.get("base_url") or "").rstrip("/")
        if not base:
            self._server_unavailable = True
            return None
        # vLLM exposes tokenization beside /v1, while some proxies mount it below /v1.
        urls = [base.removesuffix("/v1") + "/tokenize", base + "/tokenize"]
        headers = {}
        if self.config.get("api_key"):
            headers["Authorization"] = "Bearer " + self.config["api_key"]
        body: dict[str, Any] = {
            "model": self.config["model"].removeprefix("openai/"),
            "messages": messages, "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": bool(self.config.get("enable_thinking", False))},
        }
        if tools:
            body["tools"] = tools
        for url in dict.fromkeys(urls):
            try:
                request = self.client.post if self.client is not None else httpx.post
                response = request(url, json=body, headers=headers, timeout=15)
                response.raise_for_status()
                payload = response.json()
                value = payload.get("count", payload.get("num_tokens"))
                if value is None and isinstance(payload.get("tokens"), list):
                    value = len(payload["tokens"])
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    return value
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                continue
        self._server_unavailable = True
        return None


def ensure_budget(messages: Sequence[dict[str, Any]], *, count: Callable[..., int],
                  context_window: int, max_tokens: int, tools: Any = None) -> int:
    tokens = count(messages, tools=tools)
    if tokens + max_tokens > context_window:
        raise ContextBudgetError(
            f"Prompt needs {tokens} input tokens plus {max_tokens} completion tokens, "
            f"exceeding context_window={context_window}. Reduce evidence/merge batches "
            "or completion budget, or configure the actual larger serving context."
        )
    return tokens


def shorten_middle(text: str, keep_chars: int) -> str:
    """Keep both reasoning start and final answer, marking the removed middle."""
    if len(text) <= keep_chars:
        return text
    marker = "\n[... middle omitted from reflection view; full text is saved ...]\n"
    # Preserve the complete final boxed answer, including nested braces.
    last_box = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    tail_size = max(keep_chars // 2, len(text) - last_box if last_box >= 0 else 0)
    if tail_size >= len(text):
        return text
    head_size = max(0, keep_chars - tail_size)
    return text[:head_size] + marker + text[-tail_size:]


def fit_reflection_item(item: dict[str, Any], *, fits: Callable[[dict], bool]) -> tuple[dict, list[dict]]:
    """Shorten only optional training reference/answer middles for a singleton.

    The question, score, current skill (owned by the caller), and final boxed
    answer are never truncated. ``fits`` renders the actual upstream prompt.
    """
    view = deepcopy(item)
    records: list[dict] = []
    if fits(view):
        return view, records
    for field in ("reference_text", "predicted_answer"):
        original = str(view.get(field) or "")
        if not original:
            continue
        size = len(original)
        while size > 256:
            size = max(256, size // 2)
            shortened = shorten_middle(original, size)
            if len(shortened) >= len(str(view.get(field) or "")):
                break
            view[field] = shortened
            if fits(view):
                records.append({"id": item["id"], "field": field,
                                "original_chars": len(original), "reflection_chars": len(shortened)})
                return view, records
        if view.get(field) != original:
            records.append({"id": item["id"], "field": field,
                            "original_chars": len(original), "reflection_chars": len(view[field])})
    if fits(view):
        return view, records
    raise ContextBudgetError(
        f"Training example {item.get('example_id', item.get('id'))!r} cannot fit in a "
        "single reflection prompt while retaining its question, score, final answer, "
        "and current skill. Increase context_window or reduce optimizer_max_tokens."
    )
