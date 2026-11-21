import json
from pathlib import Path

from validation_overfitting.skillopt.recovery import RECOVERY_MARKER, correction_messages
from validation_overfitting.skillopt.text_integrity import OPTIMIZER_INSTRUCTIONS


def test_correction_preserves_evidence_is_idempotent_and_quotes_bad_output():
    original = [{"role": "system", "content": "Analyze."}, {"role": "user", "content": "Original evidence"}]
    issue = {"field": '$["analyst"]["success_patterns"][0]', "offset": 48,
             "code_point": "U+0008", "excerpt": json.dumps("form \boxed{expression}")}
    invalid = {"stage": "analyst", "validation_error": "Corrupted generated text: " + json.dumps(issue),
               "response": {"choices": [{"message": {"content": 'bad\boutput\t'}}]}}
    messages = correction_messages(original, invalid)
    assert messages[-1] == original[-1]
    assert original[0]["content"] == "Analyze."
    assert correction_messages(messages, invalid) == messages
    system = messages[0]["content"]
    assert system.count(RECOVERY_MARKER) == system.count(OPTIMIZER_INSTRUCTIONS) == 1
    assert "success_patterns" in system and "U+0008" in system
    assert "\b" not in system and "\t" not in system
    assert r"\b" in system and r"\t" in system


def test_large_invalid_response_does_not_grow_the_correction_conversation():
    invalid = {"stage": "merge", "validation_error": "Invalid optimizer JSON",
               "response": {"choices": [{"message": {"content": "X" * 100000}}]}}
    original = [{"role": "user", "content": "Mandatory evidence"}]
    messages = correction_messages(original, invalid, detail_chars=256)
    assert "X" * 257 not in messages[0]["content"]
    assert '"excerpt_truncated": true' in messages[0]["content"]
    assert len(correction_messages(messages, invalid)) == len(messages)


def test_old_generic_archive_is_rediagnosed_and_old_recovery_instruction_is_replaced():
    raw = (Path(__file__).parent / "fixtures" / "analyst_missing_quote.txt").read_text()
    invalid = {"stage": "analyst", "validation_error": "Invalid optimizer JSON in analyst",
               "response": {"choices": [{"message": {"content": raw}}]}}
    original = [{"role": "system", "content": "Analyze.\n[SkillOpt recovery error_aware_regeneration_v1]\nold feedback"},
                {"role": "user", "content": "Original evidence"}]
    messages = correction_messages(original, invalid)
    system = messages[0]["content"]
    assert "old feedback" not in system and system.count("[SkillOpt recovery ") == 1
    assert '"json_issue"' in system and '"line": 7' in system and '"column": 123' in system
    assert "closing double quote" in system
    assert "\x00" not in system and "\b" not in system
    assert messages[-1] == original[-1]


def test_json_failure_far_beyond_prefix_still_gets_focused_error_excerpt():
    raw = '{"reasoning":"' + 'x' * 5000 + '","content":"broken-quote-here\n}'
    invalid = {"stage": "analyst", "validation_error": "Invalid optimizer JSON",
               "response": {"choices": [{"message": {"content": raw}}]}}
    messages = correction_messages([{"role": "user", "content": "Evidence"}], invalid, detail_chars=256)
    system = messages[0]["content"]
    assert "broken-quote-here" in system
    assert '"excerpt_truncated": true' in system
    assert len(system) < 5000


def test_truncation_regenerates_bounded_guidance_without_dropping_training_evidence():
    original = [{"role": "system", "content": "Write guidance; you have no length limit."},
                {"role": "user", "content": "Both skills and all 20 paired training examples."}]
    invalid = {
        "stage": "slow_update", "validation_error": "Incomplete optimizer output",
        "request": {"max_tokens": 4096}, "finish_reason": "length",
        "response": {"choices": [{"message": {"content": '{"reasoning":"' + "x" * 10000}}]},
    }
    messages = correction_messages(original, invalid, max_tokens=1024)
    assert messages[-1] == original[-1]
    system = messages[0]["content"]
    assert "within 1024 output tokens" in system
    assert 'only the required "slow_update_content" string' in system
    assert "128 words" in system and "Omit the optional reasoning" in system
    assert "overrides" in system
    assert "json_issue" not in system
    assert correction_messages(messages, invalid, max_tokens=1024) == messages
    repeated = correction_messages(original, {**invalid, "optimizer_attempt": 2}, max_tokens=1024)
    assert "42 words" in repeated[0]["content"]


def test_grounded_id_feedback_lists_exact_ids_even_without_response_excerpt():
    payload = {"samples": [{"id": "internal_path_id", "training_reference": {"example_id": "202602:45"}}]}
    original = [{"role": "system", "content": "Produce grounded rules."},
                {"role": "user", "content": json.dumps(payload)}]
    invalid = {"stage": "grounded_slow_update",
               "validation_error": "Each grounded rule must cite supplied training example IDs",
               "response": {"choices": [{"message": {"content": '{"decision":"update","rules":[]}'}}]}}
    result = correction_messages(original, invalid, detail_chars=0)
    assert result[-1] == original[-1]
    assert 'allowed_example_ids list: ["202602:45"]' in result[0]["content"]
    assert "decision=keep and rules=[]" in result[0]["content"]
