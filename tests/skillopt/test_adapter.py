import json
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("skillopt")

from validation_overfitting.datasets.base import DatasetBundle, Example
from validation_overfitting.datasets.splits import training_subset
from validation_overfitting.evaluation.types import GradeResult
from validation_overfitting.skillopt.adapter import HarpAdapter, HarpDataLoader, OptimizerResponseError
import validation_overfitting.skillopt.adapter as adapter_module


def example(split, i):
    return Example(f"harp/{split}/{i}", "harp", f"{split} problem {i}",
        {"format": "expression", "answer": "1"}, "algebra",
        {"reference_solutions": ("PRIVATE REFERENCE",)})


@pytest.fixture
def bundle():
    return DatasetBundle("harp", tuple(example("train", i) for i in range(11)),
        tuple(example("validation", i) for i in range(4)), tuple(example("test", i) for i in range(3)),
        "fixture", 7)


def test_epoch_batches_match_existing_sampler_without_duplicates(bundle):
    loader = HarpDataLoader(bundle, bundle.validation[:2], {"train_examples": 9, "train_sampling": "per_epoch"})
    batches = loader.plan_train_epoch(epoch=2, steps_per_epoch=3, accumulation=1, batch_size=4, seed=7)
    ids = [item["example_id"] for batch in batches for item in batch.payload]
    expected = training_subset(bundle.train, 9, seed=7, epoch=2, mode="per_epoch")
    assert ids == [ex.id for ex in expected]
    assert len(set(ids)) == 9 and [batch.batch_size for batch in batches] == [4, 4, 1]
    assert loader.get_train_size() == 9
    assert [item["example_id"] for item in loader.build_eval_batch(0, "valid_seen", 0).payload] == [ex.id for ex in bundle.validation[:2]]
    assert len(loader.build_eval_batch(0, "valid_unseen", 0).payload) == 3
    with pytest.raises(ValueError, match="Unknown"):
        loader.build_eval_batch(0, "typo", 0)


def test_accumulation_padding_does_not_repeat_training_examples(bundle):
    loader = HarpDataLoader(bundle, bundle.validation, {"train_examples": 9})
    batches = loader.plan_train_epoch(epoch=1, steps_per_epoch=2, accumulation=2, batch_size=4, seed=0)
    assert [batch.batch_size for batch in batches] == [4, 4, 1, 0]


def test_rollout_uses_dispatcher_and_grades_on_main_thread(bundle, tmp_path, monkeypatch):
    import skillopt.model

    target_calls = []
    def target(**kwargs):
        assert threading.current_thread() is not threading.main_thread()
        target_calls.append(kwargs)
        assert "PRIVATE" not in kwargs["system"] + kwargs["user"]
        return r"\boxed{1}", {"prompt_tokens": 1}

    def grade(examples, predictions):
        assert threading.current_thread() is threading.main_thread()
        return [GradeResult(True) for _ in predictions]

    monkeypatch.setattr(skillopt.model, "chat_target", target)
    monkeypatch.setattr(adapter_module, "grade_many", grade)
    adapter = HarpAdapter(bundle, bundle.validation[:2], {"workers": 2})
    train = adapter.rollout(adapter.build_train_env(3, 0), "Helpful skill", str(tmp_path / "train"))
    assert len(train) == 3 and all(row["reference_text"].endswith("PRIVATE REFERENCE") for row in train)
    val = adapter.rollout(adapter.build_eval_env(0, "valid_seen", 0), "Helpful skill", str(tmp_path / "val"))
    assert all("reference_text" not in row and row["hard"] == row["soft"] == 1 for row in val)
    assert len(list((tmp_path / "train").glob("predictions/*/conversation.json"))) == 3
    assert len(target_calls) == 5


def test_reflection_uses_upstream_helpers_and_preserves_cached_order(bundle, tmp_path, monkeypatch):
    import skillopt.gradient.reflect as shared

    calls = []
    def optimizer(**kwargs):
        calls.append(kwargs)
        assert "HARP competition mathematics" in kwargs["system"]
        return json.dumps({"patch": {"reasoning": "no missing rule", "edits": []}}), {}

    monkeypatch.setattr(shared, "chat_optimizer", optimizer)
    adapter = HarpAdapter(bundle, bundle.validation, {"minibatch_size": 2, "analyst_workers": 2})
    adapter.setup({})
    results = [{"id": f"safe_{i}", "split": "train", "hard": int(i > 2), "soft": float(i > 2),
                "task_description": f"problem {i}", "question": f"problem {i}",
                "predicted_answer": r"\boxed{1}", "reference_text": "reference", "n_turns": 1}
               for i in range(5)]
    first = adapter.reflect(results, "skill", str(tmp_path), random_seed=0)
    assert len(first) == 3 and len(calls) == 3
    assert all(row["patch"]["edits"] == [] for row in first)
    assert adapter.reflect(results, "skill", str(tmp_path), random_seed=0) == first
    assert len(calls) == 3
    with pytest.raises(ValueError, match="Only training"):
        adapter.reflect([{**results[0], "split": "test"}], "skill", str(tmp_path))


def test_invalid_optimizer_json_raises_instead_of_silent_empty_patch(bundle, tmp_path, monkeypatch):
    import skillopt.gradient.reflect as shared

    monkeypatch.setattr(shared, "chat_optimizer", lambda **kwargs: ("not JSON", {"finish_reason": "length"}))
    adapter = HarpAdapter(bundle, bundle.validation, {})
    adapter.setup({})
    rows = [{"id": "one", "split": "train", "hard": 0, "soft": 0.0,
             "task_description": "problem", "predicted_answer": "wrong"}]
    with pytest.raises(OptimizerResponseError, match="Invalid analyst JSON"):
        adapter.reflect(rows, "", str(tmp_path))
    assert (tmp_path / "reflection_view" / "error.json").exists()


def test_bad_skill_never_reaches_solver_but_raw_answers_are_graded_unchanged(bundle, tmp_path, monkeypatch):
    import skillopt.model
    calls = []
    raw = "raw\banswer"
    def target(**kwargs):
        calls.append(kwargs)
        return raw, {}
    def grade(examples, predictions):
        assert predictions == [raw]
        return [GradeResult(False)]
    monkeypatch.setattr(skillopt.model, "chat_target", target)
    monkeypatch.setattr(adapter_module, "grade_many", grade)
    adapter = HarpAdapter(bundle, bundle.validation, {})
    environment = adapter.build_train_env(1, 0)
    with pytest.raises(OptimizerResponseError, match="U\\+0008"):
        adapter.rollout(environment, "Use \boxed{A}", str(tmp_path / "invalid"))
    assert not calls and not (tmp_path / "invalid").exists()
    result = adapter.rollout(environment, r"Use \boxed{A}", str(tmp_path / "valid"))
    assert result[0]["predicted_answer"] == raw and result[0]["hard"] == 0


def test_poisoned_patch_cache_is_archived_and_regenerated(bundle, tmp_path, monkeypatch):
    import skillopt.gradient.reflect as shared
    calls = []
    good = {"patch": {"edits": [{"op": "append", "content": r"Use \boxed{A}."}]}}
    def optimizer(**kwargs):
        calls.append(kwargs)
        return json.dumps(good), {}
    monkeypatch.setattr(shared, "chat_optimizer", optimizer)
    adapter = HarpAdapter(bundle, bundle.validation, {})
    adapter.setup({})
    rows = [{"id": "one", "split": "train", "hard": 0, "soft": 0.0,
             "task_description": "problem", "predicted_answer": "wrong"}]
    adapter.reflect(rows, "", str(tmp_path))
    path = next((tmp_path / "patches").glob("*.json"))
    cached = json.loads(path.read_text())
    cached["result"]["patch"]["edits"][0]["content"] = "Use \boxed{A}"
    path.write_text(json.dumps(cached))
    result = adapter.reflect(rows, "", str(tmp_path))
    assert len(calls) == 2
    assert result[0]["patch"]["edits"][0]["content"] == r"Use \boxed{A}."
    assert len(list((tmp_path / "patches" / "invalid").glob("*.json"))) == 1


def test_corrupted_meta_memory_fails_before_reflection(bundle, tmp_path):
    adapter = HarpAdapter(bundle, bundle.validation, {})
    rows = [{"id": "one", "split": "train", "hard": 0}]
    with pytest.raises(OptimizerResponseError, match="meta_memory"):
        adapter.reflect(rows, "", str(tmp_path), meta_skill_context="bad\b")
