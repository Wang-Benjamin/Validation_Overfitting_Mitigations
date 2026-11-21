from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("skillopt")

from validation_overfitting.datasets.base import DatasetBundle, Example
from validation_overfitting.skillopt.adapter import HarpAdapter
from validation_overfitting.skillopt.context import ContextBudgetError, OptimizerResponseError
from validation_overfitting.skillopt.grounded import (
    grounded_messages, normalize_grounded_result, run_grounded_slow_update, training_pairs, validate_grounded_result,
)


class Budget:
    def __init__(self, limit=100000):
        self.limit = limit
        self.prompts = []
        self.budgets = []

    def ensure_budget(self, messages, **kwargs):
        self.prompts.append(messages)
        self.budgets.append(kwargs.get("max_tokens"))
        if sum(len(row["content"]) for row in messages) > self.limit:
            raise ContextBudgetError("fixture limit")


def world(reference_size=0, limit=100000):
    def ex(split):
        return Example(split, "livemath", split + " question", {"format": "choice", "answer_choice": "B"},
                       private_metadata={"reference_solutions": (split + "_PRIVATE_REFERENCE " + "r" * reference_size,)})
    bundle = DatasetBundle("livemath", (ex("train"),), (ex("validation"),), (ex("test"),), "fixture", 0)
    adapter = HarpAdapter(bundle, bundle.validation, {}, Budget(limit))
    pair = {"id": adapter.dataloader.train_items[0]["id"], "task": "Complete question with all choices",
            "category": "persistent_fail", "prev": {"hard": 0, "soft": 0.0, "predicted_answer": "<answer>A</answer>"},
            "curr": {"hard": 0, "soft": 0.0, "predicted_answer": "<answer>C</answer>"}}
    return adapter, [pair]


def rule(example_ids=None):
    return {"example_ids": ["train"] if example_ids is None else example_ids,
            "observed_error": "A necessary hypothesis was dropped.",
            "when": "an option invokes a theorem",
            "procedure": "Match every theorem hypothesis against the stated assumptions.",
            "check": "Reject the invocation if an assumption is unsupported."}


def test_training_references_are_private_and_held_out_ids_fail_closed():
    adapter, pairs = world()
    original = deepcopy(pairs)
    enriched = training_pairs(adapter, pairs)
    assert pairs == original
    assert enriched[0]["training_reference"]["answer"] == "B"
    assert enriched[0]["training_reference"]["solution"].startswith("train_PRIVATE_REFERENCE")
    for split_items in (adapter.dataloader.val_items, adapter.dataloader.test_items):
        with pytest.raises(ValueError, match="training IDs"):
            training_pairs(adapter, [{**pairs[0], "id": split_items[0]["id"]}])


def test_saved_budgeted_and_transmitted_prompts_match_and_only_procedures_reach_skill(tmp_path, monkeypatch):
    import skillopt.model
    adapter, pairs = world()
    captured = []
    def chat(**kwargs):
        captured.extend([{"role": "system", "content": kwargs["system"]}, {"role": "user", "content": kwargs["user"]}])
        return json.dumps({"decision": "update", "reasoning": "TRAINING_METADATA_ONLY", "rules": [rule()]}), {}
    monkeypatch.setattr(skillopt.model, "chat_optimizer", chat)
    result = run_grounded_slow_update(adapter, pairs, prev_skill="same", curr_skill="same", previous_memory="", out_dir=str(tmp_path))
    saved = json.loads((tmp_path / "evidence/slow_update/prompt.json").read_text())
    assert saved == captured == adapter.backend.prompts[-1]
    payload = json.loads(saved[1]["content"])
    assert payload["skills_identical"] is True
    assert payload["allowed_example_ids"] == ["train"]
    assert payload["samples"][0]["id"] == "train"
    assert pairs[0]["id"] not in saved[1]["content"]
    assert payload["outcome_counts"] == {"regressed": 0, "persistent_fail": 1, "improved": 0, "stable_success": 0}
    assert payload["samples"][0]["training_reference"]["answer"] == "B"
    assert "train_PRIVATE_REFERENCE" in saved[1]["content"]
    assert "validation_PRIVATE_REFERENCE" not in saved[1]["content"] and "test_PRIVATE_REFERENCE" not in saved[1]["content"]
    assert "TRAINING_METADATA_ONLY" not in result["slow_update_content"]
    assert "train_PRIVATE_REFERENCE" not in result["slow_update_content"]
    assert rule()["procedure"] in result["slow_update_content"]


def test_reference_compaction_keeps_answer_question_and_records_truncation(tmp_path, monkeypatch):
    import skillopt.model
    adapter, pairs = world(reference_size=10000, limit=3300)
    monkeypatch.setattr(skillopt.model, "chat_optimizer", lambda **kw: (json.dumps({"decision": "keep", "rules": []}), {}))
    result = run_grounded_slow_update(adapter, pairs, prev_skill="", curr_skill="", previous_memory="", out_dir=str(tmp_path))
    assert result["decision"] == "keep" and result["slow_update_content"] == ""
    root = tmp_path / "evidence/slow_update"
    view = json.loads((root / "pairs.json").read_text())
    raw = json.loads((root / "raw_pairs.json").read_text())
    assert view[0]["task"] == pairs[0]["task"]
    assert view[0]["training_reference"]["answer"] == raw[0]["training_reference"]["answer"] == "B"
    assert len(view[0]["training_reference"]["solution"]) < len(raw[0]["training_reference"]["solution"])
    assert any(r["field"] == "training_reference.solution" for r in json.loads((root / "truncations.json").read_text()))


def test_grounded_prompt_fitting_and_request_honor_optimizer_token_override(tmp_path, monkeypatch):
    import skillopt.model
    adapter, pairs = world()
    adapter.model_config["optimizer_max_tokens"] = 8192
    requests = []
    def chat(**kwargs):
        requests.append(kwargs)
        return json.dumps({"decision": "keep", "rules": []}), {}
    monkeypatch.setattr(skillopt.model, "chat_optimizer", chat)
    run_grounded_slow_update(adapter, pairs, prev_skill="", curr_skill="", previous_memory="", out_dir=str(tmp_path))
    assert set(adapter.backend.budgets) == {8192}
    assert requests[0]["max_completion_tokens"] == 8192


def test_historical_visible_sample_id_maps_to_its_exact_training_example():
    adapter, pairs = world()
    samples = training_pairs(adapter, pairs)
    response = {"decision": "update", "rules": [rule([samples[0]["id"]])]}
    original = deepcopy(response)
    fixed = normalize_grounded_result(response, samples)
    assert fixed["rules"][0]["example_ids"] == ["train"]
    assert response == original
    # Similar spellings and IDs outside this sampled evidence are not aliases.
    for bad in ("validation", "test", "train_typo", "train", 0):
        candidate = {"decision": "update", "rules": [rule([bad])]}
        other_samples = [{**samples[0], "id": "other_internal_id",
                          "training_reference": {"example_id": "other_train_id"}}]
        with pytest.raises(OptimizerResponseError, match="supplied training example IDs"):
            normalize_grounded_result(candidate, other_samples)


def test_new_prompt_presents_only_canonical_ids_but_keeps_internal_pairs_unchanged():
    adapter, pairs = world()
    samples = training_pairs(adapter, pairs)
    original = deepcopy(samples)
    messages = grounded_messages(samples, prev_skill="", curr_skill="", previous_memory="", dataset="livemath")
    payload = json.loads(messages[-1]["content"])
    assert samples == original
    assert payload["samples"][0]["id"] == payload["samples"][0]["training_reference"]["example_id"] == "train"
    assert "allowed_example_ids" in messages[0]["content"]


@pytest.mark.parametrize("result", [
    {"decision": "update", "rules": []},
    {"decision": "keep", "rules": [rule()]},
    {"decision": "update", "rules": [rule(["validation"])]},
    {"decision": "update", "rules": [{**rule(), "procedure": ""}]},
])
def test_invalid_grounded_results_are_rejected(result):
    with pytest.raises(OptimizerResponseError):
        validate_grounded_result(result, {"train"})
