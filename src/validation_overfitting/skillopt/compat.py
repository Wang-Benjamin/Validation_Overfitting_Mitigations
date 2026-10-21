"""Atomic native-trainer checkpoints and the audited upstream compatibility pin."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import uuid

from ..utils.io import _atomic_write, _json_bytes
from . import UPSTREAM_COMMIT
from .text_integrity import validate_generated_text


def check_dependency() -> None:
    """Reject a different source revision even when it has the same version number."""
    try:
        distribution = importlib.metadata.distribution("skillopt")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("Install the pinned integration with pip install -e '.[skillopt]'") from exc
    direct = distribution.read_text("direct_url.json")
    provenance = json.loads(direct) if direct else {}
    commit = provenance.get("vcs_info", {}).get("commit_id")
    if commit != UPSTREAM_COMMIT:
        raise RuntimeError(
            "The SkillOpt integration requires upstream commit " + UPSTREAM_COMMIT
            + "; install pip install -e '.[skillopt]' (an ordinary PyPI 0.2.0 is too old)."
        )


def atomic_json(path: str | Path, value: object) -> None:
    _atomic_write(Path(path), _json_bytes(value))


def atomic_text(path: str | Path, value: str) -> None:
    _atomic_write(Path(path), value.encode("utf-8"))


def save_runtime_snapshot(out_root: str, state: dict) -> None:
    """Commit all mutable native state through a single atomic generation pointer.

    SkillOpt writes skill/history files before runtime state. A power loss in
    that interval must not pair a newer history with an older current skill.
    Completed expensive calls are cached elsewhere and survive a rollback.
    """
    root = Path(out_root)
    current = Path(state["current_skill_path"]).read_bytes().decode("utf-8")
    best_path = Path(state["best_skill_path"])
    best = best_path.read_bytes().decode("utf-8") if best_path.exists() else current
    history_path = root / "history.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    boundary = {}
    for pattern in ("slow_update/epoch_*/slow_result.json", "meta_skill/epoch_*/meta_skill_result.json"):
        for path in root.glob(pattern):
            boundary[str(path.relative_to(root))] = json.loads(path.read_text())
    generation = {
        "schema": 1, "state": state, "current_skill": current, "best_skill": best,
        "history": history, "boundary_records": boundary,
    }
    validate_generated_text(generation, field="$.checkpoint")
    payload = _json_bytes(generation)
    digest = hashlib.sha256(payload).hexdigest()
    relative = Path("checkpoints") / "generations" / f"{uuid.uuid4().hex}.json"
    _atomic_write(root / relative, payload)
    atomic_json(root / "checkpoints" / "latest.json", {"path": str(relative), "sha256": digest})
    atomic_json(root / "runtime_state.json", state)


def restore_runtime_snapshot(out_root: str | Path) -> dict | None:
    """Restore only the last committed generation; never guess past corruption."""
    root = Path(out_root)
    pointer = root / "checkpoints" / "latest.json"
    if not pointer.exists():
        if (root / "runtime_state.json").exists() or (root / "history.json").exists():
            raise ValueError(f"Missing atomic SkillOpt checkpoint in {root}")
        return None
    reference = json.loads(pointer.read_text())
    relative = Path(reference["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid checkpoint generation path")
    payload = (root / relative).read_bytes()
    if hashlib.sha256(payload).hexdigest() != reference["sha256"]:
        raise ValueError("SkillOpt checkpoint checksum mismatch")
    snapshot = json.loads(payload)
    validate_generated_text(snapshot, field="$.checkpoint")
    state = snapshot["state"]
    # Native paths are rebuilt from this run, so copied result folders resume.
    step = int(state["last_completed_step"])
    state["current_skill_path"] = str(root / "skills" / f"skill_v{step:04d}.md")
    state["best_skill_path"] = str(root / "best_skill.md")
    atomic_text(state["current_skill_path"], snapshot["current_skill"])
    atomic_text(state["best_skill_path"], snapshot["best_skill"])
    atomic_json(root / "history.json", snapshot["history"])
    boundary = snapshot.get("boundary_records", {})
    for pattern in ("slow_update/epoch_*/slow_result.json", "meta_skill/epoch_*/meta_skill_result.json"):
        for path in root.glob(pattern):
            if str(path.relative_to(root)) not in boundary:
                path.unlink()
    for relative, record in boundary.items():
        atomic_json(root / relative, record)
    atomic_json(root / "runtime_state.json", state)
    return state


@contextmanager
def run_lock(run_dir: str | Path):
    """A process lock prevents concurrent writers without stale lock cleanup."""
    import fcntl

    path = Path(run_dir) / ".run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns {path.parent}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
