"""DSPy language-model construction for OpenAI-compatible endpoints."""

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


from validation_overfitting.llm.client import make_dspy_lm


class LMFactoryTests(unittest.TestCase):
    def test_openai_compatible_model_routing(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_lm(model: str, **kwargs: object) -> object:
            calls.append((model, kwargs))
            return object()

        with patch.dict(sys.modules, {"dspy": SimpleNamespace(LM=fake_lm)}):
            make_dspy_lm("some-qwen-model", "http://localhost:8000/v1", "", max_tokens=100)
        self.assertEqual(calls[0][0], "openai/some-qwen-model")
        self.assertEqual(calls[0][1]["api_base"], "http://localhost:8000/v1")
        self.assertEqual(calls[0][1]["api_key"], "")
        self.assertEqual(calls[0][1]["num_retries"], 0)


if __name__ == "__main__":
    unittest.main()
