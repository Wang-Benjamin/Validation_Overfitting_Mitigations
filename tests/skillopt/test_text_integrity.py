import json

import pytest

from validation_overfitting.skillopt.context import OptimizerResponseError
from validation_overfitting.skillopt.text_integrity import (
    OPTIMIZER_INSTRUCTIONS, extract_optimizer_json, prepare_optimizer_messages, text_issues, validate_generated_text,
)


@pytest.mark.parametrize("control", ["\b", "\f", "\v", "\x00", "\x1b", "\x7f", "\x85", "\t", "\r"])
def test_non_layout_controls_are_rejected_with_safe_locations(control):
    value = {"patch": {"edits": [{"content": "line one\nnext " + control + "oxed{A}"}]}}
    issues = list(text_issues(value))
    assert issues[0]["field"] == '$["patch"]["edits"][0]["content"]'
    assert issues[0]["line"] == 2 and issues[0]["column"] == 6
    assert issues[0]["code_point"] == f"U+{ord(control):04X}"
    with pytest.raises(OptimizerResponseError) as error:
        validate_generated_text(value)
    assert control not in str(error.value)
    assert not any(ord(c) < 32 for c in str(error.value))


def test_keys_and_nested_meta_memory_are_checked():
    value = {"bad\bkey": [{"meta_skill_content": "bad\x7f"}]}
    issues = list(text_issues(value))
    assert len(issues) == 2 and issues[0]["field"].endswith("<key>")
    assert "\b" not in issues[0]["field"]


def test_valid_latex_unicode_and_layout_round_trip_without_repairs():
    value = {"content": r"\boxed{\frac{\theta}{\rho}} \text{answer} \nabla f = α² ∈ ℝ" + "\nnext\r\nline"}
    decoded = json.loads(json.dumps(value))
    validate_generated_text(decoded)
    assert decoded == value
    assert list(text_issues("a\r\n\rb"))[0]["offset"] == 3
    # A valid newline is inherently ambiguous; the policy does not guess intent.
    validate_generated_text(json.loads(r'{"content":"\nabla"}'))


def test_request_preparation_is_idempotent_and_target_messages_are_unchanged():
    original = [{"role": "system", "content": "Analyze."}, {"role": "user", "content": "Evidence."}]
    prepared = prepare_optimizer_messages(original)
    assert prepare_optimizer_messages(prepared) == prepared
    assert prepared[0]["content"].count(OPTIMIZER_INSTRUCTIONS) == 1
    assert original[0]["content"] == "Analyze."
    assert prepare_optimizer_messages(original, role="target") is original
    example = OPTIMIZER_INSTRUCTIONS.split("Example JSON: ", 1)[1].split(" decodes", 1)[0]
    assert json.loads(example)["content"] == r"End with \boxed{A}."


def test_extraction_preserves_strict_json_and_does_not_guess_latex_repairs():
    good = json.dumps({"content": r"\sqrt{2}"})
    assert extract_optimizer_json(good) == {"content": r"\sqrt{2}"}
    assert extract_optimizer_json('```json\n' + good + '\n```') == {"content": r"\sqrt{2}"}
    assert extract_optimizer_json('Here is the JSON: ' + good) == {"content": r"\sqrt{2}"}
    assert extract_optimizer_json(r'{"content":"\sqrt{2}"}') is None
    assert extract_optimizer_json('{"content":"x",}') is None
    assert extract_optimizer_json(good + '\n' + good) is None
    assert extract_optimizer_json('```json\n' + good + '\n```\n```json\n' + good + '\n```') is None
