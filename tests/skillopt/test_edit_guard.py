import json
from pathlib import Path

import pytest

pytest.importorskip("skillopt")

from validation_overfitting.skillopt.edit_guard import applicable_patch, edit_context, guard_patch


SKILL = "\n\n<!-- SLOW_UPDATE_START -->\nCheck the hypotheses.\n<!-- SLOW_UPDATE_END -->\n"


def test_guard_replays_all_six_reported_protected_edits():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "livemath_blocked_edits.json").read_text())
    for patch in fixture["patches"]:
        result, reports = applicable_patch(fixture["skill"], patch)
        assert not result["edits"]
        assert [row["status"] for row in reports] == ["skipped_protected_region"] * 2


def test_protected_targets_and_missing_targets_do_not_enter_rank_pool():
    patch = {"edits": [
        {"op": "replace", "target": "Check the hypotheses.", "content": "Different guidance."},
        {"op": "delete", "target": "Missing body text."},
        {"op": "append", "content": "Compare quantifier order before selecting an option."},
    ]}
    valid, reports = applicable_patch(SKILL, patch)
    assert valid["edits"] == patch["edits"][2:]
    assert [r["status"] for r in reports[:2]] == ["skipped_protected_region", "skipped_delete_target_not_found"]
    assert len(patch["edits"]) == 3
    view = edit_context(SKILL)
    assert "(empty; use append" in view
    assert "Check the hypotheses." in view.split("## READ-ONLY GUIDANCE")[1]
    assert "Check the hypotheses." not in view.split("## READ-ONLY GUIDANCE")[0]


def test_regeneration_is_bounded_and_does_not_rewrite_blocked_operations(tmp_path, monkeypatch):
    import skillopt.model

    calls = []
    bad = {"op": "replace", "target": "Check the hypotheses.", "content": "Changed guidance."}
    def chat(**kwargs):
        calls.append(kwargs)
        return json.dumps({"edits": [bad]}), {}
    monkeypatch.setattr(skillopt.model, "chat_optimizer", chat)
    valid, stats = guard_patch(SKILL, {"edits": [bad]}, backend=None, dataset="livemath", out_dir=str(tmp_path))
    assert valid["edits"] == [] and len(calls) == 1
    assert stats == {"n_edits_filtered": 1, "n_edits_eligible": 0, "edit_regeneration_attempted": True}
    assert json.loads((tmp_path / "edit_guard/eligible_patch.json").read_text())["edits"] == []


def test_model_can_repair_to_supported_append_and_budget_matches_request(tmp_path, monkeypatch):
    import skillopt.model
    from types import SimpleNamespace

    messages = []
    calls = []
    def chat(**kwargs):
        calls.append(kwargs)
        return json.dumps({"edits": [{"op": "append", "content": "Test the negated universal claim with a counterexample."}]}), {}
    monkeypatch.setattr(skillopt.model, "chat_optimizer", chat)
    valid, stats = guard_patch(SKILL, {"edits": [{"op": "delete", "target": "Missing"}]},
        backend=SimpleNamespace(ensure_budget=lambda m: messages.extend(m)), dataset="livemath", out_dir=str(tmp_path))
    assert len(valid["edits"]) == 1 and valid["edits"][0]["op"] == "append"
    assert stats["edit_regeneration_attempted"]
    actual = [{"role": "system", "content": calls[0]["system"]}, {"role": "user", "content": calls[0]["user"]}]
    assert messages == actual == json.loads((tmp_path / "edit_guard/regeneration_prompt.json").read_text())


def test_applicable_patch_needs_no_regeneration(tmp_path, monkeypatch):
    import skillopt.model
    monkeypatch.setattr(skillopt.model, "chat_optimizer", lambda **kw: pytest.fail("unexpected regeneration"))
    patch = {"edits": [{"op": "append", "content": "Track quantifier scope explicitly."}]}
    valid, stats = guard_patch(SKILL, patch, backend=None, dataset="livemath", out_dir=str(tmp_path))
    assert valid == patch and not stats["edit_regeneration_attempted"]
