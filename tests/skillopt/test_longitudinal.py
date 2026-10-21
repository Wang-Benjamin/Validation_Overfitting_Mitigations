from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("skillopt")

from validation_overfitting.skillopt.context import ContextBudgetError
from validation_overfitting.skillopt.longitudinal import _messages, fit_longitudinal_pairs


def pairs(n=20, answer_size=3000, trajectory_size=5000):
    return [{"id": f"task_{i}", "task": f"Mandatory complete question {i}", "category": "persistent_fail",
             "prev": {"hard": 0, "soft": 0.0, "predicted_answer": "a" * answer_size + r"\boxed{\frac{1}{2}}", "fail_reason": "incorrect"},
             "curr": {"hard": 0, "soft": 0.0, "predicted_answer": "b" * answer_size + r"\boxed{\frac{2}{3}}", "fail_reason": "incorrect"},
             "prev_trajectory": "x" * trajectory_size, "curr_trajectory": "y" * trajectory_size}
            for i in range(n)]


class Budget:
    def __init__(self, limit):
        self.limit = limit
        self.prompts = []

    def ensure_budget(self, messages, **kwargs):
        self.prompts.append(messages)
        if sum(len(row["content"]) for row in messages) > self.limit:
            raise ContextBudgetError("fixture limit")


@pytest.mark.parametrize("stage", ["slow_update", "meta_skill"])
@pytest.mark.parametrize("memory", ["", "previous memory"])
def test_budget_messages_equal_actual_upstream_messages(monkeypatch, stage, memory):
    import skillopt.optimizer.slow_update as slow
    import skillopt.optimizer.meta_skill as meta

    captured = []
    def optimizer(**kwargs):
        captured.extend([{"role": "system", "content": kwargs["system"]},
                         {"role": "user", "content": kwargs["user"]}])
        return json.dumps({"slow_update_content": "guidance", "meta_skill_content": "memory"}), {}

    values = pairs(2)
    if stage == "slow_update":
        monkeypatch.setattr(slow, "chat_optimizer", optimizer)
        slow.run_slow_update("current", [], [], [], prev_skill="previous",
            prev_slow_update_content=memory, comparison_pairs=values)
    else:
        monkeypatch.setattr(meta, "chat_optimizer", optimizer)
        meta.run_meta_skill("previous", "current", values, prev_meta_skill_content=memory)
    assert captured == _messages(values, prev_skill="previous", curr_skill="current", previous_memory=memory, stage=stage)


@pytest.mark.parametrize("stage", ["slow_update", "meta_skill"])
def test_compaction_preserves_twenty_tasks_scores_boxes_and_raw_evidence(tmp_path, stage):
    original = pairs()
    untouched = deepcopy(original)
    backend = Budget(25000)
    view = fit_longitudinal_pairs(SimpleNamespace(backend=backend), original,
        prev_skill="previous full skill", curr_skill="current full skill", previous_memory="memory",
        stage=stage, out_dir=tmp_path)
    assert len(view) == 20 and original == untouched
    for before, after in zip(original, view):
        assert after["task"] == before["task"] and after["category"] == before["category"]
        assert after["prev"]["hard"] == before["prev"]["hard"]
        assert after["curr"]["soft"] == before["curr"]["soft"]
        assert after["prev"]["predicted_answer"].endswith(r"\boxed{\frac{1}{2}}")
        assert after["curr"]["predicted_answer"].endswith(r"\boxed{\frac{2}{3}}")
        assert not after["prev_trajectory"] and not after["curr_trajectory"]
    root = tmp_path / "evidence" / stage
    assert json.loads((root / "raw_pairs.json").read_text()) == original
    assert json.loads((root / "pairs.json").read_text()) == view
    assert json.loads((root / "truncations.json").read_text())
    prompt = json.loads((root / "prompt.json").read_text())
    assert "previous full skill" in prompt[1]["content"] and "current full skill" in prompt[1]["content"]
    assert sum(len(row["content"]) for row in prompt) <= backend.limit


def test_full_evidence_is_preserved_when_it_fits(tmp_path):
    original = pairs(2, answer_size=5, trajectory_size=5)
    view = fit_longitudinal_pairs(SimpleNamespace(backend=Budget(100000)), original,
        prev_skill="p", curr_skill="c", previous_memory="", stage="slow_update", out_dir=tmp_path)
    assert view == original
    assert json.loads((tmp_path / "evidence/slow_update/truncations.json").read_text()) == []


def test_oversized_mandatory_content_fails_with_recovery_guidance(tmp_path):
    original = pairs(2, answer_size=0, trajectory_size=0)
    with pytest.raises(ContextBudgetError, match="slow_update_samples or optimizer_max_tokens"):
        fit_longitudinal_pairs(SimpleNamespace(backend=Budget(1)), original,
            prev_skill="complete skill", curr_skill="complete skill", previous_memory="memory",
            stage="meta_skill", out_dir=tmp_path)
    assert (tmp_path / "evidence/meta_skill/error.json").exists()


def test_fake_backend_skips_fitting_and_unknown_stage_is_error(tmp_path):
    original = pairs(1)
    assert fit_longitudinal_pairs(SimpleNamespace(backend=None), original,
        prev_skill="", curr_skill="", previous_memory="", stage="slow_update", out_dir=tmp_path) is original
    with pytest.raises(ValueError, match="Unknown"):
        fit_longitudinal_pairs(SimpleNamespace(backend=None), original,
            prev_skill="", curr_skill="", previous_memory="", stage="typo", out_dir=tmp_path)
