"""A DSPy predictor that writes a single Markdown skill without field markers.

The default ChatAdapter's input/output marker scaffold caused Qwen to place
the domain name in the output field and then echo the remaining input fields.
This adapter keeps DSPy's prediction interface but uses ordinary chat messages.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..llm.client import _require_dspy


_FIELD_MARKER = re.compile(r"\[\[\s*##\s*[^\n]+?\s*##\s*\]\]")
_OUTPUT_REQUEST = (
    "Write only the complete replacement skill as Markdown. Start with "
    "'# Reusable skill' and include an '## Error-driven correction' section. "
    "Do not repeat the context, JSON keys, or field labels, and do not solve "
    "the training examples again. End after the last reusable rule."
)


def _candidate_message(signature: Any, inputs: dict[str, Any]) -> str:
    # Only signature inputs reach the model; each string stays inside one JSON
    # value, so headings in source examples cannot become output scaffolding.
    payload = {name: inputs[name] for name in signature.input_fields}
    return (
        "Create one skill document from this TRAINING context:\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n\n"
        + _OUTPUT_REQUEST
    )


def _parse_skill_document(completion: str) -> dict[str, str]:
    text = completion.strip()
    # An echoed DSPy transcript is not a skill, even if it contains a long
    # incumbent or quoted correction rule. Do not salvage its first field.
    if _FIELD_MARKER.search(text):
        return {"skill_document": ""}
    fence = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*?)\n```", text, flags=re.DOTALL)
    if fence is not None:
        text = fence.group(1).strip()
    return {"skill_document": text}


def _candidate_predictor(signature: str, instructions: str) -> Any:
    """Build a normal DSPy Predict with an adapter scoped to this predictor."""

    dspy = _require_dspy()

    class SkillDocumentAdapter(dspy.Adapter):
        def format(self, signature: Any, demos: list[dict], inputs: dict) -> list[dict]:
            if tuple(signature.output_fields) != ("skill_document",):
                raise ValueError("SkillDocumentAdapter requires one skill_document output")
            messages = [{"role": "system", "content": signature.instructions + "\n\n" + _OUTPUT_REQUEST}]
            for demo in demos:
                messages.append({"role": "user", "content": _candidate_message(signature, demo)})
                messages.append({"role": "assistant", "content": demo["skill_document"]})
            messages.append({"role": "user", "content": _candidate_message(signature, inputs)})
            return messages

        def parse(self, signature: Any, completion: str) -> dict[str, str]:
            return _parse_skill_document(completion)

    adapter = SkillDocumentAdapter()

    class SkillDocumentPredict(dspy.Predict):
        def forward(self, **kwargs: Any) -> Any:
            with dspy.context(adapter=adapter):
                return super().forward(**kwargs)

        async def aforward(self, **kwargs: Any) -> Any:
            with dspy.context(adapter=adapter):
                return await super().aforward(**kwargs)

    return SkillDocumentPredict(dspy.Signature(signature, instructions))
