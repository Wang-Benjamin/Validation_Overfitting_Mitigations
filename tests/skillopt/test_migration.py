import hashlib
import json

import pytest

from validation_overfitting.skillopt.migration import (
    _PRE_RECOVERY_V3_SHA256, check_run_settings, prepare_run,
)
from validation_overfitting.skillopt.recovery import OPTIMIZER_RECOVERY_VERSION, RECOVERY_RECORD


def settings():
    return {"protocol": "harp_skillopt_v3_text_integrity", "implementation_sha256": "current-source",
            "trainer_sha256": "unchanged-trainer", "model": "qwen",
            "optimizer_recovery_version": OPTIMIZER_RECOVERY_VERSION}


def legacy(root):
    value = settings()
    value.pop("optimizer_recovery_version")
    value["implementation_sha256"] = _PRE_RECOVERY_V3_SHA256
    path = root / "config.json"
    path.write_text(json.dumps(value))
    return value


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_compatible_v3_check_is_read_only_and_adoption_preserves_original_artifacts(tmp_path):
    legacy(tmp_path)
    native = tmp_path / "native"
    pointer = native / "checkpoints" / "latest.json"
    pointer.parent.mkdir(parents=True)
    payload = json.dumps({"state": {"last_completed_step": 14, "progress": {"completed_epochs": 2}}}).encode()
    (native / "generation.json").write_bytes(payload)
    pointer.write_text(json.dumps({"path": "generation.json", "sha256": hashlib.sha256(payload).hexdigest()}))
    before = snapshot(tmp_path)
    check_run_settings(tmp_path, settings())
    assert snapshot(tmp_path) == before
    prepare_run(tmp_path, settings())
    after = snapshot(tmp_path)
    assert {key: value for key, value in after.items() if key != RECOVERY_RECORD} == before
    record = json.loads(after[RECOVERY_RECORD])
    assert record["adopted_after_step"] == 14 and record["adopted_after_epoch"] == 2
    assert record["original_config_sha256"] == hashlib.sha256(before["config.json"]).hexdigest()
    prepare_run(tmp_path, settings())
    assert snapshot(tmp_path) == after
    with pytest.raises(ValueError, match="recovery settings differ"):
        check_run_settings(tmp_path, {**settings(), "implementation_sha256": "unreviewed-source"})
    assert snapshot(tmp_path) == after


@pytest.mark.parametrize("changed", ["implementation_sha256", "trainer_sha256", "model", "protocol"])
def test_adoption_does_not_waive_unrelated_settings_or_source_changes(tmp_path, changed):
    saved = legacy(tmp_path)
    saved[changed] = "other"
    (tmp_path / "config.json").write_text(json.dumps(saved))
    before = snapshot(tmp_path)
    with pytest.raises(ValueError):
        prepare_run(tmp_path, settings())
    assert snapshot(tmp_path) == before


def test_adoption_refuses_corrupted_generation_without_writing_metadata(tmp_path):
    legacy(tmp_path)
    pointer = tmp_path / "native" / "checkpoints" / "latest.json"
    pointer.parent.mkdir(parents=True)
    (tmp_path / "native" / "generation.json").write_text("{}")
    pointer.write_text(json.dumps({"path": "generation.json", "sha256": "wrong"}))
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        prepare_run(tmp_path, settings())
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("position", [True, -1, None, "14"])
def test_invalid_adoption_positions_are_refused(tmp_path, position):
    legacy(tmp_path)
    prepare_run(tmp_path, settings())
    record = tmp_path / RECOVERY_RECORD
    data = json.loads(record.read_text())
    data["adopted_after_step"] = position
    record.write_text(json.dumps(data))
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="recovery settings differ"):
        check_run_settings(tmp_path, settings())
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("origin", ["v1_from_start", "v1_continuation"])
def test_v1_policy_update_checks_known_source_and_preserves_all_original_records(tmp_path, origin):
    from validation_overfitting.skillopt.migration import _RECOVERY_V1_SHA256
    from validation_overfitting.skillopt.recovery import LEGACY_RECOVERY_RECORD
    if origin == "v1_from_start":
        old = {**settings(), "optimizer_recovery_version": "error_aware_regeneration_v1",
               "implementation_sha256": _RECOVERY_V1_SHA256}
        (tmp_path / "config.json").write_text(json.dumps(old))
    else:
        legacy(tmp_path)
        (tmp_path / LEGACY_RECOVERY_RECORD).write_text(json.dumps({
            "optimizer_recovery_version": "error_aware_regeneration_v1",
            "original_config_sha256": hashlib.sha256((tmp_path / "config.json").read_bytes()).hexdigest(),
            "previous_implementation_sha256": _PRE_RECOVERY_V3_SHA256,
            "implementation_sha256": _RECOVERY_V1_SHA256,
            "trainer_sha256": settings()["trainer_sha256"],
            "adopted_after_step": 14, "adopted_after_epoch": 2,
        }))
    before = snapshot(tmp_path)
    check_run_settings(tmp_path, settings())
    assert snapshot(tmp_path) == before
    prepare_run(tmp_path, settings())
    after = snapshot(tmp_path)
    assert {key: value for key, value in after.items() if key != RECOVERY_RECORD} == before
    new = json.loads((tmp_path / RECOVERY_RECORD).read_text())
    assert new["previous_recovery_version"] == "error_aware_regeneration_v1"
    assert new["previous_implementation_sha256"] == _RECOVERY_V1_SHA256
    if origin == "v1_continuation":
        assert new["previous_recovery_record_sha256"] == hashlib.sha256(before[LEGACY_RECOVERY_RECORD]).hexdigest()
        original = json.loads((tmp_path / LEGACY_RECOVERY_RECORD).read_text())
        original["implementation_sha256"] = "unknown-source"
        (tmp_path / LEGACY_RECOVERY_RECORD).write_text(json.dumps(original))
        before = snapshot(tmp_path)
        with pytest.raises(ValueError, match="recovery settings differ"):
            prepare_run(tmp_path, settings())
        assert snapshot(tmp_path) == before


def test_completion_recovery_adoption_preserves_pooled_run_and_records_checkpoint_position(tmp_path):
    from validation_overfitting.skillopt.migration import _PRE_COMPLETION_IMPLEMENTATION, _PRE_COMPLETION_TRAINER
    from validation_overfitting.skillopt.recovery import COMPLETION_RECOVERY_RECORD, COMPLETION_RECOVERY_VERSION
    current = {
        **settings(), "protocol": "harp_skillopt_v3_text_integrity_multi_holdout_3_stratified_majority_pooled_v1",
        "trainer_sha256": _PRE_COMPLETION_TRAINER,
        "optimizer_completion_recovery_version": COMPLETION_RECOVERY_VERSION,
        "model_config": {"optimizer_max_tokens": 4096},
    }
    saved = {**current, "implementation_sha256": _PRE_COMPLETION_IMPLEMENTATION}
    saved.pop("optimizer_completion_recovery_version")
    (tmp_path / "config.json").write_text(json.dumps(saved))
    pointer = tmp_path / "native" / "checkpoints" / "latest.json"
    pointer.parent.mkdir(parents=True)
    payload = json.dumps({"state": {"last_completed_step": 30, "progress": {"completed_epochs": 5}}}).encode()
    (pointer.parent / "generation.json").write_bytes(payload)
    pointer.write_text(json.dumps({"path": "checkpoints/generation.json", "sha256": hashlib.sha256(payload).hexdigest()}))

    before = snapshot(tmp_path)
    check_run_settings(tmp_path, current)
    assert snapshot(tmp_path) == before
    prepare_run(tmp_path, current)
    after = snapshot(tmp_path)
    assert {key: value for key, value in after.items() if key != COMPLETION_RECOVERY_RECORD} == before
    record = json.loads(after[COMPLETION_RECOVERY_RECORD])
    assert record["adopted_after_step"] == 30 and record["adopted_after_epoch"] == 5
    assert record["previous_implementation_sha256"] == _PRE_COMPLETION_IMPLEMENTATION
    prepare_run(tmp_path, current)
    assert snapshot(tmp_path) == after
    for change in ({"implementation_sha256": "unknown-code"}, {"model_config": {"optimizer_max_tokens": 8192}}):
        with pytest.raises(ValueError):
            check_run_settings(tmp_path, {**current, **change})
        assert snapshot(tmp_path) == after


@pytest.mark.parametrize("dataset", ["harp", "math"])
@pytest.mark.parametrize("pooled", [False, True])
def test_livemath_addition_preserves_existing_runs_without_changing_artifacts(tmp_path, dataset, pooled):
    from validation_overfitting.skillopt.migration import _PRE_LIVEMATH_IMPLEMENTATION, _PRE_COMPLETION_TRAINER
    from validation_overfitting.skillopt.recovery import COMPLETION_RECOVERY_VERSION
    protocol = dataset + "_skillopt_v3_text_integrity"
    if pooled:
        protocol += "_multi_holdout_3_stratified_majority_pooled_v1"
    current = {**settings(), "protocol": protocol, "dataset": dataset,
               "trainer_sha256": _PRE_COMPLETION_TRAINER,
               "optimizer_completion_recovery_version": COMPLETION_RECOVERY_VERSION,
               "training": {"validation_holdouts": 3 if pooled else 1,
                            "validation_holdout_strategy": "majority_pooled" if pooled else "majority"}}
    saved = {**current, "implementation_sha256": _PRE_LIVEMATH_IMPLEMENTATION}
    (tmp_path / "config.json").write_text(json.dumps(saved))
    before = snapshot(tmp_path)
    prepare_run(tmp_path, current)
    check_run_settings(tmp_path, current)
    assert snapshot(tmp_path) == before
    for changed in ({"model": "other"}, {"trainer_sha256": "unknown"}):
        with pytest.raises(ValueError):
            prepare_run(tmp_path, {**current, **changed})
        assert snapshot(tmp_path) == before
    (tmp_path / "config.json").write_text(json.dumps({**saved, "implementation_sha256": "unknown-source"}))
    with pytest.raises(ValueError):
        check_run_settings(tmp_path, current)


def test_livemath_addition_preserves_previously_adopted_completion_record(tmp_path):
    from validation_overfitting.skillopt.migration import (
        _PRE_COMPLETION_IMPLEMENTATION, _PRE_LIVEMATH_IMPLEMENTATION, _PRE_COMPLETION_TRAINER,
    )
    from validation_overfitting.skillopt.recovery import COMPLETION_RECOVERY_RECORD, COMPLETION_RECOVERY_VERSION
    previous = {**settings(), "dataset": "harp", "trainer_sha256": _PRE_COMPLETION_TRAINER,
                "implementation_sha256": _PRE_LIVEMATH_IMPLEMENTATION,
                "optimizer_completion_recovery_version": COMPLETION_RECOVERY_VERSION}
    original = {**previous, "implementation_sha256": _PRE_COMPLETION_IMPLEMENTATION}
    original.pop("optimizer_completion_recovery_version")
    (tmp_path / "config.json").write_text(json.dumps(original))
    prepare_run(tmp_path, previous)
    before = snapshot(tmp_path)
    current = {**previous, "implementation_sha256": "current-source"}
    prepare_run(tmp_path, current)
    assert snapshot(tmp_path) == before
    record = json.loads((tmp_path / COMPLETION_RECOVERY_RECORD).read_text())
    record["original_config_sha256"] = "corrupted"
    (tmp_path / COMPLETION_RECOVERY_RECORD).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="recovery settings differ"):
        check_run_settings(tmp_path, current)


def test_v4_changes_refuse_in_place_adoption_before_writing_files(tmp_path):
    from validation_overfitting.skillopt.migration import _PRE_EDIT_GUARD_IMPLEMENTATION, _PRE_EDIT_GUARD_TRAINER
    saved = {**settings(), "protocol": "livemath_skillopt_v3_text_integrity", "dataset": "livemath",
             "implementation_sha256": _PRE_EDIT_GUARD_IMPLEMENTATION,
             "trainer_sha256": _PRE_EDIT_GUARD_TRAINER}
    (tmp_path / "config.json").write_text(json.dumps(saved))
    before = snapshot(tmp_path)
    current = {**saved, "protocol": "livemath_skillopt_v4_edit_guard_v1",
               "training": {"guard_fast_edits": True}}
    with pytest.raises(ValueError, match="cannot be upgraded in place"):
        prepare_run(tmp_path, current)
    assert snapshot(tmp_path) == before


def test_previous_v3_source_still_resumes_with_both_new_policies_disabled(tmp_path):
    from pathlib import Path
    from validation_overfitting.skillopt.config import load_config
    from validation_overfitting.skillopt.runner import _settings
    from validation_overfitting.skillopt.migration import _PRE_EDIT_GUARD_IMPLEMENTATION, _PRE_EDIT_GUARD_TRAINER
    config = load_config(Path(__file__).resolve().parents[2] / "configs/skillopt_livemath.yaml")
    current = _settings(config, config.models[0], config.datasets[0], 0, 1.0, 10)
    previous = {**current, "implementation_sha256": _PRE_EDIT_GUARD_IMPLEMENTATION,
                "trainer_sha256": _PRE_EDIT_GUARD_TRAINER}
    (tmp_path / "config.json").write_text(json.dumps(previous))
    before = snapshot(tmp_path)
    prepare_run(tmp_path, current)
    check_run_settings(tmp_path, current)
    assert snapshot(tmp_path) == before
    with pytest.raises(ValueError):
        check_run_settings(tmp_path, {**current, "trainer_sha256": "unknown-trainer"})


@pytest.mark.parametrize("config_name", ["skillopt_livemath_grounded.yaml", "skillopt_livemath_grounded_multi_holdout.yaml"])
def test_grounded_id_fix_adoption_preserves_config_checkpoint_and_position(tmp_path, config_name):
    from pathlib import Path
    from validation_overfitting.skillopt.config import load_config
    from validation_overfitting.skillopt.runner import _settings
    from validation_overfitting.skillopt.recovery import GROUNDED_ID_RECOVERY_RECORD
    from validation_overfitting.skillopt.migration import _PRE_GROUNDED_IDS_IMPLEMENTATION
    config = load_config(Path(__file__).resolve().parents[2] / "configs" / config_name)
    current = _settings(config, config.models[0], config.datasets[0], 0, 1.0, 10)
    previous = {**current, "implementation_sha256": _PRE_GROUNDED_IDS_IMPLEMENTATION}
    previous.pop("grounded_evidence_id_version")
    (tmp_path / "config.json").write_text(json.dumps(previous))
    pointer = tmp_path / "native/checkpoints/latest.json"
    pointer.parent.mkdir(parents=True)
    payload = json.dumps({"state": {"last_completed_step": 2, "progress": {"completed_epochs": 1}}}).encode()
    (pointer.parent / "generation.json").write_bytes(payload)
    pointer.write_text(json.dumps({"path": "checkpoints/generation.json", "sha256": hashlib.sha256(payload).hexdigest()}))
    before = snapshot(tmp_path)
    check_run_settings(tmp_path, current)
    assert snapshot(tmp_path) == before
    prepare_run(tmp_path, current)
    after = snapshot(tmp_path)
    assert {k: v for k, v in after.items() if k != GROUNDED_ID_RECOVERY_RECORD} == before
    saved = json.loads(after[GROUNDED_ID_RECOVERY_RECORD])
    assert saved["adopted_after_step"] == 2 and saved["adopted_after_epoch"] == 1
    prepare_run(tmp_path, current)
    assert snapshot(tmp_path) == after
    for change in ({"model": "other"}, {"implementation_sha256": "unreviewed-source"}, {"trainer_sha256": "other"}):
        with pytest.raises(ValueError):
            check_run_settings(tmp_path, {**current, **change})
        assert snapshot(tmp_path) == after
