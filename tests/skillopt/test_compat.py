"""Durability checks for the pinned trainer compatibility layer."""

import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from validation_overfitting.skillopt import UPSTREAM_COMMIT
from validation_overfitting.skillopt.compat import (
    atomic_json, atomic_text, check_dependency, restore_runtime_snapshot,
    run_lock, save_runtime_snapshot,
)


def native_run(root: Path, step=2):
    root.mkdir(parents=True)
    current = root / "skills" / f"skill_v{step:04d}.md"
    best = root / "best_skill.md"
    atomic_text(current, "# Current skill\n")
    atomic_text(best, "# Best skill\n")
    atomic_json(root / "history.json", [{"step": step, "current_score": 0.0}])
    state = {
        "last_completed_step": step, "current_skill_path": str(current), "best_skill_path": str(best),
        "current_score": 0.0, "best_score": 0.0, "best_step": step,
        "progress": {"epoch": 1, "phase": "steps", "completed_epochs": 0},
        "scheduler_state": {"current_step": step},
        "selection_cache": {"skill_hash": [0.0, 0.0]},
        "step_buffer": [{"step": 1, "rejected_edits": ["Prior rejected edit"]}],
    }
    return state


def test_snapshot_roundtrip_preserves_zero_scores_buffers_and_progress(tmp_path):
    native = tmp_path / "native"
    state = native_run(native)
    save_runtime_snapshot(str(native), state)
    atomic_text(native / "runtime_state.json", "unfinished write")
    restored = restore_runtime_snapshot(native)
    assert restored == state
    assert restored["current_score"] == 0.0
    assert restored["selection_cache"] == {"skill_hash": [0.0, 0.0]}
    assert restored["step_buffer"][0]["rejected_edits"] == ["Prior rejected edit"]
    assert json.loads((native / "runtime_state.json").read_text()) == state


def test_uncommitted_history_and_boundary_markers_are_rolled_back(tmp_path):
    native = tmp_path / "native"
    state = native_run(native)
    marker = native / "slow_update" / "epoch_01" / "slow_result.json"
    meta = native / "meta_skill" / "epoch_01" / "meta_skill_result.json"
    atomic_json(marker, {"action": "reject", "selection_hard": 0.0})
    atomic_json(meta, {"action": "skip_first_epoch"})
    save_runtime_snapshot(str(native), state)
    atomic_json(native / "history.json", [{"step": 2}, {"step": 3}])
    atomic_text(Path(state["current_skill_path"]), "uncommitted skill")
    atomic_text(Path(state["best_skill_path"]), "uncommitted best")
    atomic_json(marker, {"action": "accept_new_best"})
    stale_slow = native / "slow_update" / "epoch_02" / "slow_result.json"
    stale_meta = native / "meta_skill" / "epoch_02" / "meta_skill_result.json"
    atomic_json(stale_slow, {"action": "accept_new_best"})
    atomic_json(stale_meta, {"action": "write_meta_skill", "meta_skill_content": "uncommitted memory"})
    restore_runtime_snapshot(native)
    assert json.loads((native / "history.json").read_text()) == [{"step": 2, "current_score": 0.0}]
    assert Path(state["current_skill_path"]).read_text() == "# Current skill\n"
    assert Path(state["best_skill_path"]).read_text() == "# Best skill\n"
    assert json.loads(marker.read_text()) == {"action": "reject", "selection_hard": 0.0}
    assert json.loads(meta.read_text()) == {"action": "skip_first_epoch"}
    assert not stale_slow.exists()
    assert not stale_meta.exists()


def test_moving_run_folder_rebuilds_native_skill_paths(tmp_path):
    original = tmp_path / "old" / "native"
    state = native_run(original)
    save_runtime_snapshot(str(original), state)
    moved = tmp_path / "moved"
    original.parent.rename(moved)
    restored = restore_runtime_snapshot(moved / "native")
    assert restored["current_skill_path"] == str(moved / "native" / "skills" / "skill_v0002.md")
    assert restored["best_skill_path"] == str(moved / "native" / "best_skill.md")
    assert Path(restored["current_skill_path"]).read_text() == "# Current skill\n"
    assert not original.exists()


@pytest.mark.parametrize("bad_path", ["../outside.json", "/tmp/outside.json"])
def test_checkpoint_pointer_rejects_paths_outside_native_root(tmp_path, bad_path):
    native = tmp_path / "native"
    atomic_json(native / "checkpoints" / "latest.json", {"path": bad_path, "sha256": "invalid"})
    with pytest.raises(ValueError, match="Invalid checkpoint generation path"):
        restore_runtime_snapshot(native)


def test_corrupt_checkpoint_payload_is_never_silently_recovered(tmp_path):
    native = tmp_path / "native"
    state = native_run(native)
    save_runtime_snapshot(str(native), state)
    reference = json.loads((native / "checkpoints" / "latest.json").read_text())
    atomic_text(native / reference["path"], "{}\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        restore_runtime_snapshot(native)


def test_missing_pointer_distinguishes_fresh_from_unsafe_partial_state(tmp_path):
    native = tmp_path / "native"
    assert restore_runtime_snapshot(native) is None
    atomic_json(native / "history.json", [])
    with pytest.raises(ValueError, match="Missing atomic SkillOpt checkpoint"):
        restore_runtime_snapshot(native)


def test_process_lock_excludes_concurrent_writers_then_releases(tmp_path):
    source = str(Path(__file__).resolve().parents[2] / "src")
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from validation_overfitting.skillopt.compat import run_lock
try:
    with run_lock(sys.argv[2]):
        print('acquired')
except RuntimeError:
    print('busy')
"""
    command = [sys.executable, "-c", code, source, str(tmp_path)]
    with run_lock(tmp_path):
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        assert result.stdout.strip() == "busy"
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    assert result.stdout.strip() == "acquired"


@pytest.mark.parametrize("commit", [None, "0" * 40])
def test_dependency_requires_exact_source_commit(monkeypatch, commit):
    direct = {"vcs_info": {"commit_id": commit}} if commit else {}
    distribution = SimpleNamespace(read_text=lambda filename: json.dumps(direct))
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: distribution)
    with pytest.raises(RuntimeError, match="requires upstream commit"):
        check_dependency()


def test_dependency_accepts_audited_source_pin(monkeypatch):
    distribution = SimpleNamespace(read_text=lambda filename: json.dumps({"vcs_info": {"commit_id": UPSTREAM_COMMIT}}))
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: distribution)
    check_dependency()


def test_missing_dependency_has_install_guidance(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(importlib.metadata, "distribution", missing)
    with pytest.raises(RuntimeError, match="pip install"):
        check_dependency()


@pytest.mark.parametrize("bad_text", ["bad\boxed{A}", "bad\right", "bad\theta"])
def test_bad_retained_skills_cannot_be_committed(tmp_path, bad_text):
    from validation_overfitting.skillopt.context import OptimizerResponseError
    native = tmp_path / "native"
    state = native_run(native)
    atomic_text(state["current_skill_path"], bad_text)
    with pytest.raises(OptimizerResponseError, match="Corrupted generated text"):
        save_runtime_snapshot(str(native), state)
    assert not (native / "checkpoints" / "latest.json").exists()


def test_corrupted_meta_snapshot_is_refused_before_restore_writes(tmp_path):
    from validation_overfitting.skillopt.context import OptimizerResponseError
    import hashlib
    native = tmp_path / "native"
    state = native_run(native)
    save_runtime_snapshot(str(native), state)
    pointer = native / "checkpoints" / "latest.json"
    ref = json.loads(pointer.read_text())
    generation = native / ref["path"]
    snapshot = json.loads(generation.read_text())
    snapshot["boundary_records"] = {"meta_skill/epoch_02/meta_skill_result.json": {"meta_skill_content": "bad\b"}}
    atomic_json(generation, snapshot)
    atomic_json(pointer, {**ref, "sha256": hashlib.sha256(generation.read_bytes()).hexdigest()})
    before = {str(p): p.read_bytes() for p in native.rglob("*") if p.is_file()}
    with pytest.raises(OptimizerResponseError):
        restore_runtime_snapshot(native)
    assert {str(p): p.read_bytes() for p in native.rglob("*") if p.is_file()} == before
