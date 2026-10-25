import json
from pathlib import Path

import pytest

from validation_overfitting.skillopt.context import OptimizerResponseError
from validation_overfitting.skillopt.text_integrity import (
    OPTIMIZER_INSTRUCTIONS, extract_optimizer_json, prepare_optimizer_messages, text_issues, validate_generated_text,
    OptimizerJSONError, parse_optimizer_json,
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


def test_supplied_missing_quote_reports_exact_location_without_repair():
    raw = (Path(__file__).parent / "fixtures" / "analyst_missing_quote.txt").read_text()
    with pytest.raises(OptimizerJSONError) as error:
        parse_optimizer_json(raw)
    issue = error.value.issue
    assert issue["message"] == "Invalid control character at"
    assert (issue["offset"], issue["line"], issue["column"]) == (554, 7, 123)
    assert issue["code_point"] == "U+000A"
    assert "closing double quote" in issue["hint"]
    assert r"\\boxed{expression}.}" in issue["excerpt"]
    assert extract_optimizer_json(raw) is None
    assert not any(ord(c) < 32 for c in str(error.value))


def test_json_diagnostics_map_fenced_candidate_locations_back_to_raw_response():
    raw = 'Explanation\n```json\n{"content":"unterminated\n}\n```'
    with pytest.raises(OptimizerJSONError) as error:
        parse_optimizer_json(raw)
    issue = error.value.issue
    assert issue["line"] == 1 and issue["response_line"] == 3
    assert raw[issue["response_offset"]] == "\n"


def test_other_json_decoder_value_errors_remain_invalid_responses():
    import sys
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("Python integer conversion is not limited")
    raw = '{"number":' + '1' * (limit + 1) + '}'
    assert extract_optimizer_json(raw) is None
    with pytest.raises(OptimizerJSONError) as error:
        parse_optimizer_json(raw)
    assert error.value.issue["kind"] == "syntax"
