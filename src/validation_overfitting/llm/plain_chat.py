"""A DSPy predictor that sends one JSON context as a plain chat message.

DSPy's default ChatAdapter wraps every field in ``[[ ## field ## ]]`` markers;
Qwen3-4B tends to echo that scaffold instead of answering (see
``optimization/candidate_writer.py``). This adapter keeps the DSPy prediction
interface but sends ordinary messages and parses the reply with a function
supplied by the caller. Parsing never raises, so the caller decides whether
to retry an unusable reply.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .client import _require_dspy


def plain_chat_message(signature: Any, inputs: dict[str, Any], preamble: str, request: str) -> str:
    payload = {name: inputs[name] for name in signature.input_fields}
    return preamble + "\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n\n" + request


def plain_chat_predictor(
    signature: str,
    instructions: str,
    *,
    preamble: str,
    request: str,
    parse: Callable[[str], dict[str, str]],
) -> Any:
    """Build a ``dspy.Predict`` whose adapter sends JSON inputs and parses with ``parse``."""

    dspy = _require_dspy()

    class PlainChatAdapter(dspy.Adapter):
        def format(self, signature: Any, demos: list[dict], inputs: dict) -> list[dict]:
            messages = [{"role": "system", "content": signature.instructions + "\n\n" + request}]
            for demo in demos:
                messages.append({"role": "user", "content": plain_chat_message(signature, demo, preamble, request)})
                messages.append({
                    "role": "assistant",
                    "content": json.dumps({name: demo[name] for name in signature.output_fields}),
                })
            messages.append({"role": "user", "content": plain_chat_message(signature, inputs, preamble, request)})
            return messages

        def parse(self, signature: Any, completion: str) -> dict[str, str]:
            parsed = parse(completion)
            return {name: str(parsed.get(name, "")) for name in signature.output_fields}

    adapter = PlainChatAdapter()

    class PlainChatPredict(dspy.Predict):
        def forward(self, **kwargs: Any) -> Any:
            with dspy.context(adapter=adapter):
                return super().forward(**kwargs)

        async def aforward(self, **kwargs: Any) -> Any:
            with dspy.context(adapter=adapter):
                return await super().aforward(**kwargs)

    return PlainChatPredict(dspy.Signature(signature, instructions))


__all__ = ["plain_chat_message", "plain_chat_predictor"]
