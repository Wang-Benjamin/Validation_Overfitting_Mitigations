"""Offline lifecycle integration against the pinned, locally patched trainer.

Only model-dependent operations are replaced: batching, patch application,
gating, scheduling, checkpointing, observation, and resume are the real code.
"""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

pytest.importorskip("skillopt")

from validation_overfitting.config import DatasetConfig
from validation_overfitting.datasets.base import DatasetBundle, Example
from validation_overfitting.skillopt import adapter, backend, reports, runner
from validation_overfitting.skillopt._vendor import trainer
from validation_overfitting.skillopt.config import SkillOptConfig, SkillOptModelConfig


class InjectedInterruption(RuntimeError):
    pass


def _examples(split, n):
    return tuple(Example(
        id=f"{split}-{index:03d}", domain="harp", task=f"{split} problem {index}",
        grading_payload={"format": "expression", "answer": "1"}, category="algebra",
        private_metadata={"reference_solutions": ["Training reference"]} if split == "train" else {},
    ) for index in range(n))


BUNDLE = DatasetBundle("harp", _examples("train", 4), _examples("validation", 64),
                       _examples("test", 4), revision="offline-fixture", seed=0)


@pytest.fixture
def world(monkeypatch):
    state = SimpleNamespace(
        rollout_calls=[], completed_rollouts=[], reflections=[], slow_calls=[], meta_calls=[],
        fail_reflect_step=None, fail_test_event=None, zero_validation=False, preflights=0,
        empty_reflect_steps=set(), test_correct=0, validation_indices=None,
    )

    class FakeBackend:
        operation_identity = "initial"

        def preflight(self):
            state.preflights += 1

        @contextmanager
        def operation(self, identity):
            previous, self.operation_identity = self.operation_identity, identity
            try:
                yield
            finally:
                self.operation_identity = previous

    @contextmanager
    def session(*args, **kwargs):
        yield FakeBackend()

    class FakeAdapter(adapter.HarpAdapter):
        def rollout(self, environment, skill_content, out_dir, **kwargs):
            root = Path(out_dir)
            record = {"path": str(root), "split": environment.split, "skill": skill_content}
            state.rollout_calls.append(record)
            if environment.split == "test" and root.name == state.fail_test_event:
                state.fail_test_event = None
                raise InjectedInterruption("interrupted full-test measurement")
            # Train/test outcomes deliberately remain zero. Validation improves
            # on each fast edit and each successive slow update, allowing FAR
            # to expose validation improvements that do not transfer to test.
            slow = re.search(r"SLOW_EPOCH_(\d+)", skill_content)
            correct = (len(re.findall(r"FAST_STEP_\d+", skill_content))
                       + (int(slow.group(1)) if slow else 0))
            if environment.split != "validation" or state.zero_validation:
                correct = 0
            if environment.split == "test":
                correct = state.test_correct
            correct_indices = (state.validation_indices(skill_content)
                               if environment.split == "validation" and state.validation_indices
                               else range(correct))
            results = [
                {**item, "hard": int(index in correct_indices), "soft": float(index in correct_indices),
                 "predicted_answer": "fixture", "fail_reason": "arithmetic: fixture error"}
                for index, item in enumerate(environment)
            ]
            root.mkdir(parents=True, exist_ok=True)
            (root / "rollouts.json").write_text(json.dumps(results), encoding="utf-8")
            state.completed_rollouts.append(record)
            return results

        def reflect(self, results, skill_content, out_dir, **kwargs):
            step = int(next(part.removeprefix("step_") for part in Path(out_dir).parts if part.startswith("step_")))
            state.reflections.append({
                "path": str(out_dir), "step": step, "skill": skill_content,
                "buffer": kwargs.get("step_buffer_context", ""),
                "meta": kwargs.get("meta_skill_context", ""),
            })
            if step == state.fail_reflect_step:
                state.fail_reflect_step = None
                raise InjectedInterruption("interrupted reflection")
            if step in state.empty_reflect_steps:
                return []
            return [{"source_type": "failure", "batch_size": len(results), "patch": {
                "edits": [{"op": "append", "content": f"FAST_STEP_{step:04d}"}],
            }}]

    def merge(skill, failures, successes, **kwargs):
        return {"edits": [edit for patch in failures + successes for edit in patch["edits"]]}

    def rank(skill, merged, **kwargs):
        return {**merged, "edits": merged["edits"][:kwargs["max_edits"]]}

    def slow(skill, prev, curr, items, **kwargs):
        path = Path(kwargs["prev_rollout_dir"]).parent
        epoch = int(path.name.removeprefix("epoch_"))
        state.slow_calls.append(str(path))
        return {"slow_update_content": f"SLOW_EPOCH_{epoch}"}

    def meta(**kwargs):
        state.meta_calls.append(kwargs["curr_skill"])
        return {"meta_skill_content": "META: check arithmetic and boxed answers"}

    monkeypatch.setattr(runner, "check_dependency", lambda: None)
    monkeypatch.setattr(runner, "load_dataset_bundle", lambda *args, **kwargs: BUNDLE)
    monkeypatch.setattr(adapter, "HarpAdapter", FakeAdapter)
    monkeypatch.setattr(backend, "backend_session", session)
    monkeypatch.setattr(trainer, "merge_patches", merge)
    monkeypatch.setattr(trainer, "rank_and_select", rank)
    monkeypatch.setattr(trainer, "run_slow_update", slow)
    monkeypatch.setattr(trainer, "run_meta_skill", meta)
    return state


def _config(tmp_path, **kwargs):
    return SkillOptConfig(
        models=(SkillOptModelConfig("fixture", "openai/fixture", api_base="http://fake/v1"),),
        datasets=(DatasetConfig("harp"),), seeds=(0,), validation_fractions=(1.0,),
        train_examples=4, batch_size=4, workers=1, analyst_workers=1,
        slow_update_samples=2, output_dir=str(tmp_path), **kwargs,
    )


def _run_dir(config):
    return runner.run_directory(config, config.models[0], config.datasets[0], 0, 1.0)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _execute(config, **kwargs):
    return runner.execute(config, plot=False, **kwargs)[0]


def test_guard_noops_skip_validation_and_resume_extend_cleanly(tmp_path, monkeypatch, world):
    import skillopt.model
    calls = []
    def repair(**kwargs):
        calls.append(kwargs)
        return json.dumps({"edits": []}), {}
    monkeypatch.setattr(skillopt.model, "chat_optimizer", repair)
    monkeypatch.setattr(trainer, "merge_patches", lambda *a, **kw: {
        "edits": [{"op": "replace", "target": "missing target", "content": "New rule."}]})
    config = _config(tmp_path, epochs=2, guard_fast_edits=True, use_slow_update=False, use_meta_skill=False)
    summary = _execute(config)
    assert summary["completed_epochs"] == 2 and summary["accepted_updates"] == 0
    updates = [row for row in reports.event_rows(_run_dir(config)) if row["record_type"] == "update"]
    assert [row["action"] for row in updates] == ["skip_no_change"] * 2
    assert all(row["candidate_validation_accuracy"] is None for row in updates)
    assert all(row["applied_edit_count"] == 0 and row["filtered_edit_count"] == 1 for row in updates)
    validation = [row for row in world.rollout_calls if row["split"] == "validation"]
    assert len(validation) == 1  # baseline only
    _execute(config, action="resume")
    assert len(calls) == 2
    extended = _execute(config, action="extend", additional_epochs=1)
    assert extended["completed_epochs"] == 3 and len(calls) == 3


def test_guard_removes_protected_targets_before_ranking(tmp_path, monkeypatch, world):
    import skillopt.model
    monkeypatch.setattr(skillopt.model, "chat_optimizer", lambda **kw: (json.dumps({"edits": []}), {}))
    bad = {"op": "insert_after", "target": "<!-- SLOW_UPDATE_START -->", "content": "Bad placement."}
    good = {"op": "append", "content": "FAST_STEP_0001"}
    monkeypatch.setattr(trainer, "merge_patches", lambda *a, **kw: {"edits": [bad, good]})
    ranked = []
    def rank(skill, patch, **kwargs):
        assert "EDITABLE BODY" in skill and "READ-ONLY GUIDANCE" in skill
        assert patch["edits"] == [good]
        ranked.append(patch)
        return patch
    monkeypatch.setattr(trainer, "rank_and_select", rank)
    config = _config(tmp_path, epochs=1, guard_fast_edits=True, use_meta_skill=False)
    summary = _execute(config)
    assert summary["completed_epochs"] == 1 and len(ranked) == 1
    row = next(row for row in reports.event_rows(_run_dir(config)) if row["record_type"] == "update")
    assert row["applied_edit_count"] == 1 and row["filtered_edit_count"] == 1
    assert row["generated_edit_count"] == 2 and row["selected_edit_count"] == row["eligible_edit_count"] == 1


def _history(config):
    return _json(_run_dir(config) / "native" / "history.json")


def _canonical_history(config):
    return [{key: value for key, value in row.items() if key not in {"timing", "wall_time_s", "tokens"}}
            for row in _history(config)]


def test_eight_initial_plus_eight_plus_eight_and_schedule(world, tmp_path):
    config = _config(tmp_path)
    first = _execute(config, epochs=8)
    run_dir = _run_dir(config)
    original_config = (run_dir / "config.json").read_bytes()
    assert first["completed_epochs"] == first["target_epochs"] == 8
    assert first["baseline_validation_accuracy"] == 0
    assert first["baseline_test_accuracy"] == 0
    second = _execute(config, action="extend", additional_epochs=8)
    assert second["completed_epochs"] == second["target_epochs"] == 16
    assert [row["epoch"] for row in _history(config)] == list(range(1, 17))
    assert all(row["edit_budget"] == 2 for row in _history(config)[8:])
    third = _execute(config, action="extend", additional_epochs=8)
    assert third["completed_epochs"] == third["target_epochs"] == 24
    assert [row["epoch"] for row in _history(config)] == list(range(1, 25))
    plan = _json(run_dir / "training_plan.json")
    assert plan["initial_epochs"] == 8
    assert [(row["previous_target_epochs"], row["additional_epochs"], row["target_epochs"])
            for row in plan["extensions"]] == [(8, 8, 16), (16, 8, 24)]
    assert (run_dir / "config.json").read_bytes() == original_config
    assert third["far_numerator"] == third["far_denominator"] == third["changed_epochs"] == 24
    assert third["accepted_updates"] > third["changed_epochs"]
    assert third["far_rate"] == 1
    assert len(world.slow_calls) == len(set(world.slow_calls)) == 23
    assert len(world.meta_calls) == 23
    assert world.preflights == 3


def test_existing_initial_epochs_cannot_be_changed_or_shortened(world, tmp_path):
    config = _config(tmp_path, epochs=2)
    _execute(config)
    previous = len(world.rollout_calls)
    for epochs in (1, 3):
        with pytest.raises(ValueError, match="initial epochs"):
            _execute(config, epochs=epochs)
    # YAML epoch edits alone do not alter an existing saved target.
    assert _execute(replace(config, epochs=8), action="resume")["target_epochs"] == 2
    assert len(world.rollout_calls) == previous


def test_multi_holdout_gate_and_regression_metrics_survive_resume(world, tmp_path):
    config = _config(tmp_path, epochs=2, validation_holdouts=3)
    baseline_correct = {2, 5, 8, 11, 14}

    def validation_indices(skill):
        if "SLOW_EPOCH_" in skill:
            return {3, 6, 1, 4}
        if "FAST_STEP_0002" in skill:
            return {0, 1} | baseline_correct
        if "FAST_STEP_0001" in skill:
            return {0, 1}
        return baseline_correct

    world.validation_indices = validation_indices
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config)
    run_dir = _run_dir(config)
    assert "holdouts_3" in run_dir.parts
    manifest = _json(run_dir / "manifest.json")
    holdouts = manifest["validation_holdout_ids"]
    assert holdouts == [manifest["selected_validation_ids"][index::3] for index in range(3)]
    assert sorted(map(len, holdouts)) == [21, 21, 22]
    assert manifest["validation_required_votes"] == 2

    result = _execute(config, action="resume")
    rows = reports.event_rows(run_dir)
    first, second, slow = [row for row in rows if row["record_type"] == "update"]
    assert first["accepted"] and first["improved_holdouts"] == 2
    assert first["validation_delta"] < 0
    assert first["regression_rate"] == 1.0
    assert not second["accepted"] and second["improved_holdouts"] == 1
    assert second["candidate_validation_delta"] > 0
    assert "regression_rate" not in second
    assert slow["accepted"] and slow["improved_holdouts"] == 2
    assert slow["regression_rate"] == 0.5
    assert result["regression_numerator"] == 6 and result["regression_denominator"] == 7
    assert result["regression_rate"] == pytest.approx(6 / 7)
    assert result["final_validation_accuracy"] == 4 / 64
    assert rows[-1]["cumulative_regression_rate"] == result["regression_rate"]
    assert sum(call["split"] == "validation" for call in world.completed_rollouts) == 4
    epoch_one_test = next(call for call in world.completed_rollouts if Path(call["path"]).name == "epoch_0001")
    assert "FAST_STEP_0001" in epoch_one_test["skill"]
    assert _execute(config, action="resume") == result


def test_pooled_holdout_gate_is_monotone_for_fast_and_slow_updates_after_resume(world, tmp_path):
    config = _config(tmp_path, epochs=3, validation_holdouts=3,
                     validation_holdout_strategy="majority_pooled")
    baseline_correct = {2, 5, 8, 11, 14}

    def validation_indices(skill):
        if "SLOW_EPOCH_3" in skill:
            return {0, 3, 6, 1, 4, 7} | (baseline_correct - {2})
        if "SLOW_EPOCH_2" in skill:
            return {3, 6, 1, 4}
        if "FAST_STEP_0003" in skill:
            return {0, 3, 1, 4} | baseline_correct
        if "FAST_STEP_0002" in skill:
            return {0, 1} | baseline_correct
        if "FAST_STEP_0001" in skill:
            return {0, 1}
        return baseline_correct

    world.validation_indices = validation_indices
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config)
    run_dir = _run_dir(config)
    assert "holdouts_3_majority_pooled" in run_dir.parts
    manifest = _json(run_dir / "manifest.json")
    assert manifest["validation_holdout_strategy"] == "majority_pooled"
    assert manifest["validation_holdout_stratify_by"] == ["category"]
    assert _json(run_dir / "config.json")["protocol"].endswith("_stratified_majority_pooled_v1")
    original_manifest = (run_dir / "manifest.json").read_bytes()

    result = _execute(config, action="resume")
    rows = reports.event_rows(run_dir)
    first, second, slow_second, third, slow_third = [row for row in rows if row["record_type"] == "update"]
    for rejected in (first, slow_second):
        assert rejected["improved_holdouts"] == 2
        assert rejected["candidate_validation_correct_delta"] == -3
        assert not rejected["validation_gate_passed"] and not rejected["accepted"]
        assert "regression_rate" not in rejected
    for accepted in (second, third, slow_third):
        assert accepted["improved_holdouts"] == 2
        assert accepted["validation_gate_passed"] and accepted["accepted"]
        assert accepted["validation_delta"] > 0
    assert result["accepted_updates"] == 3
    assert result["regression_numerator"] == 1 and result["regression_denominator"] == 21
    assert result["regression_rate"] == pytest.approx(1 / 21)
    assert slow_third["validation_wins"] == 2 and slow_third["regression_numerator"] == 1
    assert result["final_validation_accuracy"] == 10 / 64
    accuracies = [row["validation_accuracy"] for row in rows]
    assert accuracies == sorted(accuracies)
    assert (run_dir / "manifest.json").read_bytes() == original_manifest
    assert sum(call["split"] == "validation" for call in world.completed_rollouts) == 6
    calls = len(world.rollout_calls)
    assert _execute(config, action="resume") == result
    assert len(world.rollout_calls) == calls
    extended = _execute(config, action="extend", additional_epochs=1)
    assert extended["completed_epochs"] == 4
    assert extended["final_validation_accuracy"] >= result["final_validation_accuracy"]


def test_original_majority_run_resumes_with_its_existing_partitions(world, tmp_path):
    from validation_overfitting.skillopt.migration import _PRE_POOLED_IMPLEMENTATION, _PRE_POOLED_TRAINER

    config = _config(tmp_path, epochs=2, validation_holdouts=3)
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config)
    root = _run_dir(config)
    path = root / "config.json"
    settings = _json(path)
    settings.update(implementation_sha256=_PRE_POOLED_IMPLEMENTATION, trainer_sha256=_PRE_POOLED_TRAINER)
    original = json.dumps(settings)
    path.write_text(original)
    manifest = (root / "manifest.json").read_bytes()
    assert _execute(config, action="resume")["completed_epochs"] == 2
    assert path.read_text() == original
    assert (root / "manifest.json").read_bytes() == manifest

    pooled = replace(config, validation_holdout_strategy="majority_pooled")
    assert _run_dir(pooled) != root
    with pytest.raises(FileNotFoundError, match="No existing SkillOpt run"):
        _execute(pooled, action="resume")


def test_single_holdout_run_can_resume_from_pre_ensemble_settings(world, tmp_path):
    from validation_overfitting.skillopt.migration import _PRE_HOLDOUT_IMPLEMENTATION, _PRE_HOLDOUT_TRAINER

    config = _config(tmp_path, epochs=2)
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config)
    path = _run_dir(config) / "config.json"
    settings = _json(path)
    settings.update(implementation_sha256=_PRE_HOLDOUT_IMPLEMENTATION, trainer_sha256=_PRE_HOLDOUT_TRAINER)
    original = json.dumps(settings)
    path.write_text(original)

    result = _execute(config, action="resume")
    assert result["completed_epochs"] == 2
    assert result["regression_rate"] is None
    assert path.read_text() == original


def test_one_epoch_initial_run_uses_minimum_budget_on_extension(world, tmp_path):
    config = _config(tmp_path, epochs=1)
    _execute(config)
    _execute(config, action="extend", additional_epochs=1)
    assert _history(config)[-1]["edit_budget"] == config.min_learning_rate


def test_extension_minimum_budget_after_original_steps_have_no_patches(world, tmp_path):
    config = _config(tmp_path, epochs=2)
    world.empty_reflect_steps.update({1, 2})
    _execute(config)
    assert [row["action"] for row in _history(config)] == ["skip_no_patches", "skip_no_patches"]
    _execute(config, action="extend", additional_epochs=1)
    assert _history(config)[-1]["edit_budget"] == config.min_learning_rate


def test_native_trainer_forwards_configured_default_endpoint_credential(world, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-default-credential")
    config = _config(tmp_path, epochs=1)
    captured = []
    original = trainer.configure_openai_compatible

    def configure(**kwargs):
        captured.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(trainer, "configure_openai_compatible", configure)
    _execute(config)
    assert captured[-1]["api_key"] == "fixture-default-credential"


def test_pending_epoch_test_resumes_without_regenerating_slow_or_meta_guidance(world, tmp_path):
    config = _config(tmp_path, epochs=2)
    world.fail_test_event = "epoch_0002"
    with pytest.raises(InjectedInterruption):
        _execute(config)
    assert reports.run_summary(_run_dir(config))["pending_test_evaluations"] == 1
    assert len(world.slow_calls) == 1
    assert len(world.meta_calls) == 1
    slow_skill = (_run_dir(config) / "native" / "best_skill.md").read_text()
    result = _execute(config, action="resume")
    assert result["pending_test_evaluations"] == 0
    assert result["completed_epochs"] == 2
    assert len(world.slow_calls) == 1
    assert len(world.meta_calls) == 1
    successful = [call for call in world.completed_rollouts if call["split"] == "test"
                  and Path(call["path"]).name == "epoch_0002"]
    assert len(successful) == 1
    assert successful[0]["skill"] == slow_skill


def test_unfinished_extension_is_rejected_and_resumes_saved_target(world, tmp_path):
    config = _config(tmp_path, epochs=1)
    _execute(config)
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config, action="extend", additional_epochs=2)
    plan_path = _run_dir(config) / "training_plan.json"
    plan = _json(plan_path)
    assert plan["target_epochs"] == 3
    assert len(plan["extensions"]) == 1
    calls = len(world.rollout_calls)
    with pytest.raises(ValueError, match="unfinished"):
        _execute(config, action="extend", additional_epochs=8)
    assert _json(plan_path) == plan
    assert len(world.rollout_calls) == calls
    result = _execute(config, action="resume")
    assert result["completed_epochs"] == result["target_epochs"] == 3
    assert len(_json(plan_path)["extensions"]) == 1


def test_pending_epoch_test_is_finished_once_before_next_epoch(world, tmp_path):
    config = replace(_config(tmp_path, epochs=2), batch_size=2)
    world.fail_test_event = "epoch_0001"
    with pytest.raises(InjectedInterruption, match="full-test"):
        _execute(config)
    partial = reports.run_summary(_run_dir(config))
    assert partial["accepted_updates"] == 2
    assert partial["pending_test_evaluations"] == 1
    assert partial["completed_epochs"] == 0
    assert partial["far_denominator"] == 0
    assert len(_history(config)) == 2
    assert _json(_run_dir(config) / "native" / "runtime_state.json")["progress"]["completed_epochs"] == 1
    call_boundary = len(world.rollout_calls)
    result = _execute(config, action="resume")
    assert world.rollout_calls[call_boundary]["split"] == "test"
    assert Path(world.rollout_calls[call_boundary]["path"]).name == "epoch_0001"
    assert result["completed_epochs"] == 2
    assert result["pending_test_evaluations"] == 0
    completed_tests = [Path(call["path"]).name for call in world.completed_rollouts if call["split"] == "test"]
    assert Counter(completed_tests)["baseline"] == 1
    assert Counter(completed_tests)["epoch_0001"] == 1
    assert [row["step"] for row in _history(config)] == [1, 2, 3, 4]
    assert len({row["event_id"] for row in reports.event_rows(_run_dir(config))}) == len(reports.event_rows(_run_dir(config)))


def test_zero_scores_and_rejected_edit_buffer_survive_resume(world, tmp_path):
    config = replace(_config(tmp_path, epochs=1), batch_size=2)
    world.zero_validation = True
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config)
    native = _run_dir(config) / "native"
    state = _json(native / "runtime_state.json")
    assert state["current_score"] == state["best_score"] == 0
    assert state["step_buffer"][0]["action"] == "reject"
    assert state["step_buffer"][0]["rejected_edits"]
    first_buffer = world.reflections[-1]["buffer"]
    assert "Step 1" in first_buffer and "Rejected edits" in first_buffer
    baseline_calls = sum("selection_eval_baseline" in call["path"] for call in world.rollout_calls)
    _execute(config, action="resume")
    assert world.reflections[-1]["buffer"] == first_buffer
    assert sum("selection_eval_baseline" in call["path"] for call in world.rollout_calls) == baseline_calls == 1
    summary = reports.run_summary(_run_dir(config))
    assert summary["completed_epochs"] == 1
    assert summary["final_validation_accuracy"] == 0
    assert summary["accepted_updates"] == 0
    assert summary["far_rate"] is None
    assert [Path(call["path"]).name for call in world.completed_rollouts if call["split"] == "test"] == ["baseline"]


def test_later_epoch_resume_matches_uninterrupted_without_slow_replay(world, tmp_path):
    full = replace(_config(tmp_path / "full", epochs=3), batch_size=2)
    interrupted = replace(full, output_dir=str(tmp_path / "resumed"))
    _execute(full)
    world.fail_reflect_step = 6
    with pytest.raises(InjectedInterruption):
        _execute(interrupted)
    prior = _json(_run_dir(interrupted) / "native" / "runtime_state.json")
    assert prior["progress"]["completed_epochs"] == 2
    assert prior["last_completed_step"] == 5
    assert "SLOW_EPOCH_2" in world.reflections[-1]["skill"]
    saved_buffer = world.reflections[-1]["buffer"]
    slow_before = list(world.slow_calls)
    _execute(interrupted, action="resume")
    assert world.reflections[-1]["buffer"] == saved_buffer
    assert "SLOW_EPOCH_2" in world.reflections[-1]["skill"]
    assert world.slow_calls[:len(slow_before)] == slow_before
    assert len(world.slow_calls) == len(set(world.slow_calls)) == 4  # epochs 2, 3 in each run
    assert _canonical_history(full) == _canonical_history(interrupted)
    full_events, resumed_events = reports.event_rows(_run_dir(full)), reports.event_rows(_run_dir(interrupted))
    assert full_events == resumed_events
    assert (_run_dir(full) / "native" / "best_skill.md").read_text() == (_run_dir(interrupted) / "native" / "best_skill.md").read_text()


def test_run_filters_and_readonly_estimate_and_status(world, tmp_path):
    config = _config(tmp_path, epochs=2)
    estimate = runner.estimate(config)[0]
    assert estimate["steps_per_epoch"] == 1
    assert estimate["train_examples_per_epoch"] == 4
    assert estimate["baseline_target_predictions"] == 68
    assert estimate["target_predictions_per_epoch_before_test"] == 68
    assert estimate["test_predictions_per_changed_epoch"] == 4
    assert estimate["test_predictions_per_unchanged_epoch"] == 0
    assert estimate["max_epoch_test_predictions"] == 8
    assert not world.rollout_calls
    assert runner.status(config)[0]["status"] == "not_started"
    with pytest.raises(ValueError, match="Unknown configured models"):
        runner.execute(config, filters={"models": ["missing"]}, plot=False)
    with pytest.raises(FileNotFoundError, match="existing"):
        _execute(config, action="resume")


def test_only_final_retained_skill_is_tested_once_per_changed_epoch(world, tmp_path):
    config = replace(_config(tmp_path, epochs=3), batch_size=2)
    summary = _execute(config)
    run_dir = _run_dir(config)
    tests = [call for call in world.completed_rollouts if call["split"] == "test"]
    assert [Path(call["path"]).name for call in tests] == ["baseline", "epoch_0001", "epoch_0002", "epoch_0003"]
    assert "FAST_STEP_0002" in tests[1]["skill"]
    assert "FAST_STEP_0004" in tests[2]["skill"] and "SLOW_EPOCH_2" in tests[2]["skill"]
    assert "SLOW_EPOCH_3" in tests[3]["skill"]
    assert tests[-1]["skill"] == (run_dir / "native" / "best_skill.md").read_text()
    epochs = [row for row in reports.event_rows(run_dir) if row["record_type"] == "epoch"]
    assert [row["accepted_update_count"] for row in epochs] == [2, 3, 3]
    assert summary["accepted_updates"] == 8
    assert summary["far_denominator"] == summary["measured_changed_epochs"] == 3
    assert summary["far_unit"] == "epoch"
    assert all(row["test_accuracy"] is None and row["test_delta"] is None
               for row in reports.event_rows(run_dir) if row["record_type"] == "update")


def test_unchanged_epoch_reuses_previous_accuracy_without_test_calls(world, tmp_path):
    config = _config(tmp_path, epochs=1)
    world.test_correct = 2
    _execute(config)
    world.zero_validation = True
    calls = len(world.rollout_calls)
    summary = _execute(config, action="extend", additional_epochs=2)
    assert not any(call["split"] == "test" for call in world.rollout_calls[calls:])
    epochs = [row for row in reports.event_rows(_run_dir(config)) if row["record_type"] == "epoch"]
    assert [row["test_reused"] for row in epochs] == [False, True, True]
    assert [row["test_source_event_id"] for row in epochs] == ["epoch_0001"] * 3
    assert [row["test_accuracy"] for row in epochs] == [0.5, 0.5, 0.5]
    assert summary["far_denominator"] == 1
    assert summary["completed_epochs"] == 3


def test_mid_epoch_resume_defers_test_until_all_steps_finish(world, tmp_path):
    config = replace(_config(tmp_path, epochs=1), batch_size=2)
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config)
    summary = reports.run_summary(_run_dir(config))
    assert summary["pending_test_evaluations"] == 0
    assert summary["final_test_accuracy"] is None
    assert summary["last_measured_test_accuracy"] == 0
    assert [Path(call["path"]).name for call in world.completed_rollouts if call["split"] == "test"] == ["baseline"]
    _execute(config, action="resume")
    tests = [call for call in world.completed_rollouts if call["split"] == "test"]
    assert [Path(call["path"]).name for call in tests] == ["baseline", "epoch_0001"]
    assert "FAST_STEP_0002" in tests[-1]["skill"]


@pytest.mark.parametrize("protocol", ["harp_skillopt_v1", "harp_skillopt_v2_epoch_end"])
@pytest.mark.parametrize("action", ["run", "resume", "extend"])
def test_legacy_runs_are_refused_before_calls_or_artifact_changes(world, tmp_path, protocol, action):
    config = _config(tmp_path, epochs=1)
    _execute(config)
    root = _run_dir(config)
    path = root / "config.json"
    settings = _json(path)
    settings["protocol"] = protocol
    path.write_text(json.dumps(settings))
    (root / ".run.lock").unlink()
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    calls = len(world.rollout_calls)
    kwargs = {"additional_epochs": 1} if action == "extend" else {}
    with pytest.raises(ValueError, match="fresh run in results_v7"):
        _execute(config, action=action, **kwargs)
    assert len(world.rollout_calls) == calls
    assert {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_fresh_v7_protocol_keeps_split_and_sample_membership(world, tmp_path):
    config = _config(tmp_path / "a", epochs=1)
    _execute(config)
    other = replace(config, output_dir=str(tmp_path / "b"))
    _execute(other)
    assert _json(_run_dir(config) / "manifest.json") == _json(_run_dir(other) / "manifest.json")
    first = _json(_run_dir(config) / "native" / "steps" / "step_0001" / "rollout" / "rollouts.json")
    second = _json(_run_dir(other) / "native" / "steps" / "step_0001" / "rollout" / "rollouts.json")
    assert [row["example_id"] for row in first] == [row["example_id"] for row in second]
    settings = _json(_run_dir(config) / "config.json")
    assert settings["protocol"] == "harp_skillopt_v3_text_integrity"
    assert settings["text_validation_version"] == "strict_json_text_v1"
    assert settings["proposal_guidance_version"] == "harp_evidence_v2"
    from validation_overfitting.skillopt.recovery import OPTIMIZER_RECOVERY_VERSION
    assert settings["optimizer_recovery_version"] == OPTIMIZER_RECOVERY_VERSION


@pytest.mark.parametrize("origin", ["pre_recovery", "v1_from_start", "v1_continuation", "v2_from_start", "v2_continuation"])
def test_pre_recovery_v3_resumes_without_rewriting_settings_or_replaying_completed_steps(world, tmp_path, origin):
    import hashlib
    from validation_overfitting.skillopt.migration import _PRE_RECOVERY_V3_SHA256, _RECOVERY_V1_SHA256, _RECOVERY_V2_SHA256
    from validation_overfitting.skillopt.recovery import LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD, RECOVERY_RECORD
    config = _config(tmp_path, epochs=3)
    world.fail_reflect_step = 2
    with pytest.raises(InjectedInterruption):
        _execute(config)
    root = _run_dir(config)
    settings = _json(root / "config.json")
    if origin == "v1_from_start":
        settings["optimizer_recovery_version"] = "error_aware_regeneration_v1"
        settings["implementation_sha256"] = _RECOVERY_V1_SHA256
    elif origin == "v2_from_start":
        settings["optimizer_recovery_version"] = "error_aware_regeneration_v2_json_diagnostics"
        settings["implementation_sha256"] = _RECOVERY_V2_SHA256
    else:
        settings.pop("optimizer_recovery_version")
        settings["implementation_sha256"] = _PRE_RECOVERY_V3_SHA256
    (root / "config.json").write_text(json.dumps(settings))
    original_config = (root / "config.json").read_bytes()
    if origin in {"v1_continuation", "v2_continuation"}:
        (root / LEGACY_RECOVERY_RECORD).write_text(json.dumps({
            "optimizer_recovery_version": "error_aware_regeneration_v1",
            "original_config_sha256": hashlib.sha256(original_config).hexdigest(),
            "previous_implementation_sha256": _PRE_RECOVERY_V3_SHA256,
            "implementation_sha256": _RECOVERY_V1_SHA256,
            "trainer_sha256": settings["trainer_sha256"],
            "adopted_after_step": 0, "adopted_after_epoch": 0,
        }))
    previous = (root / LEGACY_RECOVERY_RECORD).read_bytes() if (root / LEGACY_RECOVERY_RECORD).exists() else None
    if origin == "v2_continuation":
        (root / PREVIOUS_RECOVERY_RECORD).write_text(json.dumps({
            "optimizer_recovery_version": "error_aware_regeneration_v2_json_diagnostics",
            "original_config_sha256": hashlib.sha256(original_config).hexdigest(),
            "previous_implementation_sha256": _RECOVERY_V1_SHA256,
            "previous_recovery_version": "error_aware_regeneration_v1",
            "previous_recovery_record_sha256": hashlib.sha256(previous).hexdigest(),
            "implementation_sha256": _RECOVERY_V2_SHA256,
            "trainer_sha256": settings["trainer_sha256"],
            "adopted_after_step": 1, "adopted_after_epoch": 1,
        }))
        v2_original = (root / PREVIOUS_RECOVERY_RECORD).read_bytes()
    original_manifest = (root / "manifest.json").read_bytes()
    summary = _execute(config, action="resume")
    assert summary["completed_epochs"] == 3
    assert summary["optimizer_recovery_mode"] == "continued"
    assert summary["protocol"].endswith("continued_after_step_1")
    assert (root / "config.json").read_bytes() == original_config
    if previous is not None:
        assert (root / LEGACY_RECOVERY_RECORD).read_bytes() == previous
    if origin == "v2_continuation":
        assert (root / PREVIOUS_RECOVERY_RECORD).read_bytes() == v2_original
    assert (root / "manifest.json").read_bytes() == original_manifest
    assert [row["step"] for row in world.reflections].count(1) == 1
    adoption = (root / RECOVERY_RECORD).read_bytes()
    assert json.loads(adoption)["adopted_after_step"] == 1
    _execute(config, action="extend", additional_epochs=1)
    assert (root / RECOVERY_RECORD).read_bytes() == adoption
    assert (root / "config.json").read_bytes() == original_config
