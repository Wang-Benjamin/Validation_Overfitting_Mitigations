import hashlib
import json

import pytest

from validation_overfitting.skillopt.migration import (
    _PRE_ANALYST_LENGTH_RETRY_SHA256,
    _PARTITION_REUSE_ADOPTION, _PRE_PARTITION_REUSE_SHA256, _PRE_PARTITION_REUSE_TRAINER_SHA256,
    _PRE_PARTITION_SHA256, _PRE_PARTITION_TRAINER_SHA256, _PRE_RECOVERY_V3_SHA256,
    check_run_settings, prepare_run,
)
from validation_overfitting.skillopt.recovery import (
    ANALYST_LENGTH_RETRY_RECORD, ANALYST_LENGTH_RETRY_VERSION, OPTIMIZER_RECOVERY_VERSION, RECOVERY_RECORD,
)
from validation_overfitting.skillopt.reports import run_summary
from validation_overfitting.utils.io import _json_bytes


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


def test_pre_partition_run_resumes_with_unchanged_fixed_settings(tmp_path):
    saved = {**settings(), "implementation_sha256": _PRE_PARTITION_SHA256,
             "trainer_sha256": _PRE_PARTITION_TRAINER_SHA256}
    (tmp_path / "config.json").write_bytes(_json_bytes(saved))
    before = snapshot(tmp_path)
    prepare_run(tmp_path, settings())
    assert snapshot(tmp_path) == before
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_run(tmp_path, {**settings(), "model": "different"})
    assert snapshot(tmp_path) == before


def test_known_partition_run_adopts_truncated_analyst_recovery_without_rewriting_config(tmp_path):
    old = {**settings(), "protocol": "harp_skillopt_v3_text_integrity_partitions_10_per_epoch",
           "implementation_sha256": _PRE_ANALYST_LENGTH_RETRY_SHA256}
    current = {**old, "implementation_sha256": "current-source",
               "optimizer_analyst_length_retry_version": ANALYST_LENGTH_RETRY_VERSION}
    (tmp_path / "config.json").write_bytes(_json_bytes(old))
    cache = tmp_path / "calls" / "aa" / "answer.json"
    cache.parent.mkdir(parents=True)
    cache.write_text("cached baseline answer")
    before = snapshot(tmp_path)
    check_run_settings(tmp_path, current)
    assert snapshot(tmp_path) == before
    prepare_run(tmp_path, current)
    after = snapshot(tmp_path)
    assert {key: value for key, value in after.items() if key != ANALYST_LENGTH_RETRY_RECORD} == before
    adoption = json.loads(after[ANALYST_LENGTH_RETRY_RECORD])
    assert adoption["adopted_after_step"] == adoption["adopted_after_epoch"] == 0
    assert adoption["original_config_sha256"] == hashlib.sha256(before["config.json"]).hexdigest()
    assert run_summary(tmp_path)["optimizer_analyst_length_retry_adoption"] == adoption
    prepare_run(tmp_path, current)
    assert snapshot(tmp_path) == after
    with pytest.raises(ValueError, match="configuration differs"):
        prepare_run(tmp_path, {**current, "model": "different"})
    assert snapshot(tmp_path) == after


def test_partition_reuse_build_accepts_existing_analyst_recovery_record(tmp_path):
    old = {**settings(), "protocol": "harp_skillopt_v3_text_integrity_partitions_10_per_epoch",
           "implementation_sha256": _PRE_ANALYST_LENGTH_RETRY_SHA256,
           "trainer_sha256": _PRE_PARTITION_REUSE_TRAINER_SHA256}
    previous = {**old, "implementation_sha256": _PRE_PARTITION_REUSE_SHA256,
                "optimizer_analyst_length_retry_version": ANALYST_LENGTH_RETRY_VERSION}
    (tmp_path / "config.json").write_bytes(_json_bytes(old))
    prepare_run(tmp_path, previous)
    before = snapshot(tmp_path)
    current = {**previous, "implementation_sha256": "partition-reuse-implementation",
               "trainer_sha256": "partition-reuse-trainer"}
    check_run_settings(tmp_path, current)
    assert snapshot(tmp_path) == before
    prepare_run(tmp_path, current)
    after = snapshot(tmp_path)
    assert {key: value for key, value in after.items() if key != _PARTITION_REUSE_ADOPTION} == before
    adoption = json.loads(after[_PARTITION_REUSE_ADOPTION])
    assert adoption["previous_implementation_sha256"] == _PRE_PARTITION_REUSE_SHA256
    assert adoption["trainer_sha256"] == current["trainer_sha256"]
    prepare_run(tmp_path, current)
    assert snapshot(tmp_path) == after
    with pytest.raises(ValueError, match="recovery settings differ"):
        check_run_settings(tmp_path, {**current, "trainer_sha256": "unknown-trainer"})
    with pytest.raises(ValueError, match="configuration differs"):
        check_run_settings(tmp_path, {**current, "model": "different"})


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
