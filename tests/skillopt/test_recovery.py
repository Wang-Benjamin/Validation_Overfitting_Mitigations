import json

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
