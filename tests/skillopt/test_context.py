from types import SimpleNamespace

import httpx
import pytest

from validation_overfitting.skillopt.context import (
    ChatTokenCounter, ContextBudgetError, TokenizationError,
    ensure_budget, fit_reflection_item, shorten_middle,
)


def test_token_counter_prefers_serving_chat_template():
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return httpx.Response(200, json={"count": 29}, request=httpx.Request("POST", url))

    counter = ChatTokenCounter({"model": "openai/Qwen/Qwen3-4B", "api_base": "http://server/v1"},
                               client=SimpleNamespace(post=post))
    assert counter.count([{"role": "user", "content": "1+1"}]) == 29
    assert calls[0][0] == "http://server/tokenize"
    assert calls[0][1]["json"]["model"] == "Qwen/Qwen3-4B"
    assert calls[0][1]["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert counter.source == "endpoint"


def test_token_counter_uses_matching_tokenizer_without_estimation():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["tokenize"] and kwargs["add_generation_prompt"]
            return [1, 2, 3]

    counter = ChatTokenCounter({"model": "fixture"}, tokenizer=Tokenizer())
    assert counter.count([{"role": "user", "content": "x" * 10000}]) == 3
    assert counter.source == "matching_tokenizer"


def test_missing_chat_template_fails_instead_of_guessing():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("No chat template")

    counter = ChatTokenCounter({"model": "fixture"}, tokenizer=Tokenizer())
    with pytest.raises(TokenizationError, match="chat template"):
        counter.count([{"role": "user", "content": "x"}])


def test_budget_reserves_completion_tokens():
    with pytest.raises(ContextBudgetError, match="20 input tokens plus 81"):
        ensure_budget([], count=lambda *args, **kwargs: 20, context_window=100, max_tokens=81)
    assert ensure_budget([], count=lambda *args, **kwargs: 20, context_window=100, max_tokens=80) == 20


def test_shortening_preserves_nested_final_box_and_question():
    question = "Mandatory question"
    answer = "reasoning " * 1000 + r"Final: \boxed{\frac{1}{2}}"
    item = {"id": "x", "question": question, "hard": 0, "predicted_answer": answer,
            "reference_text": "reference " * 1000}
    view, records = fit_reflection_item(item,
        fits=lambda row: len(row["predicted_answer"]) + len(row["reference_text"]) < 2000)
    assert view["question"] == question and view["hard"] == 0
    assert view["predicted_answer"].endswith(r"\boxed{\frac{1}{2}}")
    assert "middle omitted" in view["predicted_answer"]
    assert {row["field"] for row in records} == {"predicted_answer", "reference_text"}
    assert item["predicted_answer"] == answer


def test_oversized_mandatory_evidence_fails():
    with pytest.raises(ContextBudgetError, match="cannot fit"):
        fit_reflection_item({"id": "x", "question": "mandatory", "predicted_answer": "short"},
                            fits=lambda row: False)
    # A huge boxed answer must not be partially discarded to meet a budget.
    answer = r"\boxed{" + "a" * 1000 + "}"
    assert shorten_middle(answer, 100) == answer
