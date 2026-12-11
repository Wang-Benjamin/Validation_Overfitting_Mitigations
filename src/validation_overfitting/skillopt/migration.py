"""Read-only compatibility checks and narrowly versioned v3 recovery adoption."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..utils.io import _save_immutable_json
from .recovery import (
    ANALYST_LENGTH_RETRY_RECORD, ANALYST_LENGTH_RETRY_VERSION, LEGACY_RECOVERY_RECORD,
    OPTIMIZER_RECOVERY_VERSION, PREVIOUS_RECOVERY_RECORD, RECOVERY_RECORD,
)


# Exact pre-recovery implementation shipped with harp_skillopt_v3_text_integrity.
# Do not waive an arbitrary source hash: unrelated local changes remain errors.
_PRE_RECOVERY_V3_SHA256 = "8653c75797bd1389c9ade733a9fc3807cc28b70896ab2df3afd4247e38cfd421"
_RECOVERY_V1_SHA256 = "19f8b5562971d5dc64062154f4fecb81503a4c1a30ec0ab4ebc28e710c565d20"
_RECOVERY_V1 = "error_aware_regeneration_v1"
_RECOVERY_V2_SHA256 = "f0d87863835039466fbc063f1b5b6a87313e9696ea6e526e75b040350141b190"
_RECOVERY_V2 = "error_aware_regeneration_v2_json_diagnostics"
_PRE_PARTITION_SHA256 = "33b0605bdd4806512e7c3af983217d852f079d706ea733dad8c9008a951cdccc"
_PRE_PARTITION_TRAINER_SHA256 = "23f378c3b2277a419585041ffbf07c8bbcd6b0b6ccf8a1861d70737735984b82"
_PRE_ANALYST_LENGTH_RETRY_SHA256 = "1c4da870d449775360389aa9c007654202e60d7cc25fb2d2c04a669886334d6e"
_PRE_PARTITION_REUSE_SHA256 = "3acda2be2713a0c8691c4127aa2484b1bd8cdcd2b4983278dbeed6ad4dee406f"
_PRE_PARTITION_REUSE_TRAINER_SHA256 = "7e822d18fda946d6eecb88282e111eb7ec6c02d767433b7646393ec95a581cc9"
_PARTITION_REUSE_ADOPTION = "validation_partition_reuse_compatibility.json"
_PARTITION_REUSE_VERSION = "validation_partition_reuse_v1"
_ANALYST_LENGTH_KEY = "optimizer_analyst_length_retry_version"


def _fixed_resume_settings(run_dir: Path, existing: dict, settings: dict) -> dict:
    """Accept the audited pre-partition build for existing unpartitioned runs."""
    if ("validation_partitions" in settings.get("training", {})
            or existing.get("trainer_sha256") != _PRE_PARTITION_TRAINER_SHA256):
        return settings
    implementation = existing.get("implementation_sha256")
    record = run_dir / RECOVERY_RECORD
    if record.exists() and existing.get("optimizer_recovery_version") != OPTIMIZER_RECOVERY_VERSION:
        implementation = json.loads(record.read_text()).get("implementation_sha256")
    if implementation != _PRE_PARTITION_SHA256:
        return settings
    return {**settings, "implementation_sha256": _PRE_PARTITION_SHA256,
            "trainer_sha256": _PRE_PARTITION_TRAINER_SHA256}


def _validate_adoption(saved: dict, expected: dict, run_dir: Path) -> None:
    positions = ("adopted_after_step", "adopted_after_epoch")
    if (not isinstance(saved, dict) or set(saved) != set(expected) | set(positions)
            or any(saved.get(key) != value for key, value in expected.items())
            or any(isinstance(saved.get(key), bool) or not isinstance(saved.get(key), int)
                   or saved[key] < 0 for key in positions)):
        raise ValueError(f"Existing SkillOpt recovery settings differ: {run_dir}; use a new output_dir")


def _recovery_adoption(run_dir: Path, existing: dict, settings: dict) -> dict | None:
    if (existing.get("protocol") != "harp_skillopt_v3_text_integrity"
            or settings.get("optimizer_recovery_version") != OPTIMIZER_RECOVERY_VERSION):
        return None
    version = existing.get("optimizer_recovery_version")
    if version is None and "optimizer_recovery_version" not in existing:
        expected = {**settings, "implementation_sha256": _PRE_RECOVERY_V3_SHA256}
        expected.pop("optimizer_recovery_version")
    elif version == _RECOVERY_V1:
        expected = {**settings, "implementation_sha256": _RECOVERY_V1_SHA256,
                    "optimizer_recovery_version": _RECOVERY_V1}
    elif version == _RECOVERY_V2:
        expected = {**settings, "implementation_sha256": _RECOVERY_V2_SHA256,
                    "optimizer_recovery_version": _RECOVERY_V2}
    else:
        return None
    if existing != expected:
        return None
    config_hash = hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest()
    previous = run_dir / LEGACY_RECOVERY_RECORD
    previous_hash, previous_impl = None, existing["implementation_sha256"]
    if previous.exists():
        if version is not None:
            raise ValueError(f"Unexpected original recovery adoption record: {run_dir}")
        saved = json.loads(previous.read_text())
        _validate_adoption(saved, {
            "optimizer_recovery_version": _RECOVERY_V1,
            "original_config_sha256": config_hash,
            "previous_implementation_sha256": _PRE_RECOVERY_V3_SHA256,
            "implementation_sha256": _RECOVERY_V1_SHA256,
            "trainer_sha256": settings["trainer_sha256"],
        }, run_dir)
        previous_hash = hashlib.sha256(previous.read_bytes()).hexdigest()
        previous_impl, version = _RECOVERY_V1_SHA256, _RECOVERY_V1
    intermediate = run_dir / PREVIOUS_RECOVERY_RECORD
    if intermediate.exists():
        if version == _RECOVERY_V2:
            raise ValueError(f"Unexpected v2 recovery adoption record: {run_dir}")
        saved = json.loads(intermediate.read_text())
        _validate_adoption(saved, {
            "optimizer_recovery_version": _RECOVERY_V2,
            "original_config_sha256": config_hash,
            "previous_implementation_sha256": previous_impl,
            "previous_recovery_version": version,
            "previous_recovery_record_sha256": previous_hash,
            "implementation_sha256": _RECOVERY_V2_SHA256,
            "trainer_sha256": settings["trainer_sha256"],
        }, run_dir)
        previous_hash = hashlib.sha256(intermediate.read_bytes()).hexdigest()
        previous_impl, version = _RECOVERY_V2_SHA256, _RECOVERY_V2
    return {
        "optimizer_recovery_version": OPTIMIZER_RECOVERY_VERSION,
        "original_config_sha256": config_hash,
        "previous_implementation_sha256": previous_impl,
        "previous_recovery_version": version,
        "previous_recovery_record_sha256": previous_hash,
        "implementation_sha256": settings["implementation_sha256"],
        "trainer_sha256": settings["trainer_sha256"],
    }


def _resume_settings(run_dir: Path, existing: dict, settings: dict) -> dict:
    """Match known pre-retry source versions while preserving their setting checks."""
    if existing == settings:
        return settings
    without_retry = {key: value for key, value in settings.items() if key != _ANALYST_LENGTH_KEY}
    previous = _fixed_resume_settings(run_dir, existing, {
        **without_retry, "implementation_sha256": _PRE_ANALYST_LENGTH_RETRY_SHA256,
    })
    if existing == previous:
        return previous
    recovery_path = run_dir / RECOVERY_RECORD
    if recovery_path.exists():
        saved = json.loads(recovery_path.read_text())
        if isinstance(saved, dict) and saved.get("implementation_sha256") == previous["implementation_sha256"]:
            if _recovery_adoption(run_dir, existing, previous) is not None:
                return previous
    if existing.get("optimizer_recovery_version") != OPTIMIZER_RECOVERY_VERSION:
        legacy = _fixed_resume_settings(run_dir, existing, without_retry)
        if _recovery_adoption(run_dir, existing, legacy) is not None:
            return legacy
    return _fixed_resume_settings(run_dir, existing, settings)


def _analyst_length_adoption(run_dir: Path, settings: dict, matched: dict) -> dict | None:
    if settings.get(_ANALYST_LENGTH_KEY) != ANALYST_LENGTH_RETRY_VERSION or _ANALYST_LENGTH_KEY in matched:
        return None
    return {
        _ANALYST_LENGTH_KEY: ANALYST_LENGTH_RETRY_VERSION,
        "original_config_sha256": hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest(),
        "previous_implementation_sha256": matched["implementation_sha256"],
        "implementation_sha256": settings["implementation_sha256"],
        "trainer_sha256": settings["trainer_sha256"],
    }


def _settings_for_pre_reuse_run(run_dir: Path, existing: dict, settings: dict) -> dict:
    """Use the last build's fingerprints to validate its immutable records."""
    candidates = [existing]
    for name in (RECOVERY_RECORD, ANALYST_LENGTH_RETRY_RECORD):
        record = run_dir / name
        if record.exists():
            candidates.append(json.loads(record.read_text()))
    if any(isinstance(candidate, dict)
           and candidate.get("implementation_sha256") in (_PRE_PARTITION_REUSE_SHA256, _PRE_ANALYST_LENGTH_RETRY_SHA256)
           and candidate.get("trainer_sha256") == _PRE_PARTITION_REUSE_TRAINER_SHA256 for candidate in candidates):
        return {**settings, "implementation_sha256": _PRE_PARTITION_REUSE_SHA256,
                "trainer_sha256": _PRE_PARTITION_REUSE_TRAINER_SHA256}
    return settings


def _partition_reuse_adoption(run_dir: Path, settings: dict, compatible: dict) -> dict | None:
    if settings == compatible:
        return None
    return {
        "validation_partition_reuse_version": _PARTITION_REUSE_VERSION,
        "original_config_sha256": hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest(),
        "previous_implementation_sha256": compatible["implementation_sha256"],
        "previous_trainer_sha256": compatible["trainer_sha256"],
        "implementation_sha256": settings["implementation_sha256"],
        "trainer_sha256": settings["trainer_sha256"],
    }


def _write_adoption(run_dir: Path, record: Path, adoption: dict, version: str, *, label="optimizer recovery") -> None:
    if record.exists():
        return
    pointer = run_dir / "native" / "checkpoints" / "latest.json"
    state = {}
    if pointer.exists():
        reference = json.loads(pointer.read_text())
        relative = Path(reference["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid checkpoint generation path")
        payload = (run_dir / "native" / relative).read_bytes()
        if hashlib.sha256(payload).hexdigest() != reference["sha256"]:
            raise ValueError("SkillOpt checkpoint checksum mismatch")
        state = json.loads(payload)["state"]
    saved = {**adoption, "adopted_after_step": state.get("last_completed_step", 0),
             "adopted_after_epoch": state.get("progress", {}).get("completed_epochs", 0)}
    _validate_adoption(saved, adoption, run_dir)
    _save_immutable_json(record, saved)
    print(f"  [{label}] enabled {version} after step {saved['adopted_after_step']}; "
          f"original settings preserved in {run_dir / 'config.json'}", flush=True)


def check_run_settings(run_dir: Path, settings: dict) -> None:
    """Read-only guard, called before creating a lock or changing old artifacts."""
    path = run_dir / "config.json"
    if not path.exists():
        if any((run_dir / name).exists() for name in ("native", "metrics", "training_plan.json", "calls", "skills")):
            raise ValueError(f"Existing SkillOpt artifacts lack settings: {run_dir}; use a fresh output root")
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    if existing.get("protocol") != settings["protocol"]:
        raise ValueError(
            f"SkillOpt protocol {existing.get('protocol')!r} cannot be upgraded in place to "
            f"{settings['protocol']!r}. Preserve {run_dir} and start a fresh run in results_v7 "
            "or another new output root. Legacy runs remain available for audit and plotting."
        )
    compatible = _settings_for_pre_reuse_run(run_dir, existing, settings)
    matched = _resume_settings(run_dir, existing, compatible)
    if existing != matched:
        adoption = _recovery_adoption(run_dir, existing, matched)
        if adoption is None:
            raise ValueError(f"Existing SkillOpt configuration differs: {run_dir}; use a new output_dir")
        recovery_path = run_dir / RECOVERY_RECORD
        if recovery_path.exists():
            _validate_adoption(json.loads(recovery_path.read_text()), adoption, run_dir)
    elif any((run_dir / name).exists() for name in (RECOVERY_RECORD, LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD)):
        raise ValueError(f"Unexpected SkillOpt recovery adoption record: {run_dir}; inspect settings before resuming")
    length_record = run_dir / ANALYST_LENGTH_RETRY_RECORD
    if length_record.exists():
        length_adoption = _analyst_length_adoption(run_dir, compatible, matched)
        if length_adoption is None:
            raise ValueError(f"Unexpected SkillOpt analyst recovery adoption record: {run_dir}")
        _validate_adoption(json.loads(length_record.read_text()), length_adoption, run_dir)
    partition_record = run_dir / _PARTITION_REUSE_ADOPTION
    if partition_record.exists():
        partition_adoption = _partition_reuse_adoption(run_dir, settings, compatible)
        if partition_adoption is None:
            raise ValueError(f"Unexpected SkillOpt partition reuse compatibility record: {run_dir}")
        _validate_adoption(json.loads(partition_record.read_text()), partition_adoption, run_dir)


def prepare_run(run_dir: Path, settings: dict):
    """Record authorized recovery adoption without changing original v3 artifacts."""
    check_run_settings(run_dir, settings)
    path = run_dir / "config.json"
    if path.exists():
        existing = json.loads(path.read_text())
        compatible = _settings_for_pre_reuse_run(run_dir, existing, settings)
        matched = _resume_settings(run_dir, existing, compatible)
        adoption = _recovery_adoption(run_dir, existing, matched)
        if adoption is not None:
            _write_adoption(run_dir, run_dir / RECOVERY_RECORD, adoption, OPTIMIZER_RECOVERY_VERSION)
        else:
            _save_immutable_json(path, matched)
        length = _analyst_length_adoption(run_dir, compatible, matched)
        if length is not None:
            _write_adoption(run_dir, run_dir / ANALYST_LENGTH_RETRY_RECORD, length, ANALYST_LENGTH_RETRY_VERSION)
        partition_reuse = _partition_reuse_adoption(run_dir, settings, compatible)
        if partition_reuse is not None:
            _write_adoption(run_dir, run_dir / _PARTITION_REUSE_ADOPTION, partition_reuse,
                            _PARTITION_REUSE_VERSION, label="run compatibility")
    else:
        _save_immutable_json(path, settings)
