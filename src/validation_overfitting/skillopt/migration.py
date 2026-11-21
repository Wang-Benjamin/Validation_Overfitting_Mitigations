"""Read-only compatibility checks and narrowly versioned v3 recovery adoption."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..utils.io import _save_immutable_json
from .recovery import (
    COMPLETION_RECOVERY_RECORD, COMPLETION_RECOVERY_VERSION,
    LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD, OPTIMIZER_RECOVERY_VERSION, RECOVERY_RECORD,
    GROUNDED_ID_RECOVERY_RECORD,
)


# Exact pre-recovery implementation shipped with harp_skillopt_v3_text_integrity.
# Do not waive an arbitrary source hash: unrelated local changes remain errors.
_PRE_RECOVERY_V3_SHA256 = "8653c75797bd1389c9ade733a9fc3807cc28b70896ab2df3afd4247e38cfd421"
_RECOVERY_V1_SHA256 = "19f8b5562971d5dc64062154f4fecb81503a4c1a30ec0ab4ebc28e710c565d20"
_RECOVERY_V1 = "error_aware_regeneration_v1"
_RECOVERY_V2_SHA256 = "f0d87863835039466fbc063f1b5b6a87313e9696ea6e526e75b040350141b190"
_RECOVERY_V2 = "error_aware_regeneration_v2_json_diagnostics"
# Exact single-validation implementation before the opt-in holdout gate.
_PRE_HOLDOUT_IMPLEMENTATION = "ca09926916edfade0d76bf87cc0e81906ecfe4ed88c264362a2e422587530f94"
_PRE_HOLDOUT_TRAINER = "23f378c3b2277a419585041ffbf07c8bbcd6b0b6ccf8a1861d70737735984b82"
# Exact majority-only implementation before the stratified pooled gate.
_PRE_POOLED_IMPLEMENTATION = "7619782e96d808f72fdf1d349d227cc478d1e76fd0087f1ce040051a6d445d40"
_PRE_POOLED_TRAINER = "e85b953376b9ee7fc0b5d0779100516b434a429a376583e51d55571b0c6db195"
_PRE_COMPLETION_IMPLEMENTATION = "7b1cc7219afad1df616577f5417b065e1a430d6de5fde8d138daa7755fd689ed"
_PRE_COMPLETION_TRAINER = "ba411483263dbcce0c5c9d1ad72d7e2e6cf028caef31450dd8535e747cfb7594"
# LiveMath adds an opt-in adapter; HARP/MATH requests and trainer are unchanged.
_PRE_LIVEMATH_IMPLEMENTATION = "4b38fe9cf641540a270144e38a08042ceb9672a295fec34c139e7d7d49637db1"
_PRE_EDIT_GUARD_IMPLEMENTATION = "52ea9d18618ad04ea88df54a48c7a76d86710ed778cd835074134d1318b60cd6"
_PRE_EDIT_GUARD_TRAINER = "ba411483263dbcce0c5c9d1ad72d7e2e6cf028caef31450dd8535e747cfb7594"
_PRE_GROUNDED_IDS_IMPLEMENTATION = "1e558bda4341790741fec4b53f9a5866f29357384dd37f487c05df69e7e33365"
_PRE_GROUNDED_IDS_TRAINER = "0668151de32baecf43e41efa51dd1156eae3591897e88239621fd5d208c2f634"


def _grounded_id_adoption(run_dir: Path, existing: dict, settings: dict) -> dict | None:
    from .grounded import GROUNDED_ID_VERSION
    if (not settings.get("training", {}).get("grounded_slow_updates")
            or settings.get("grounded_evidence_id_version") != GROUNDED_ID_VERSION
            or "grounded_evidence_id_version" in existing
            or settings.get("trainer_sha256") != _PRE_GROUNDED_IDS_TRAINER):
        return None
    expected = {**settings, "implementation_sha256": _PRE_GROUNDED_IDS_IMPLEMENTATION}
    expected.pop("grounded_evidence_id_version")
    if existing != expected:
        return None
    return {
        "grounded_evidence_id_version": GROUNDED_ID_VERSION,
        "original_config_sha256": hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest(),
        "previous_implementation_sha256": _PRE_GROUNDED_IDS_IMPLEMENTATION,
        "implementation_sha256": settings["implementation_sha256"],
        "trainer_sha256": settings["trainer_sha256"],
    }


def _save_adoption(run_dir: Path, record: Path, adoption: dict) -> None:
    """Read the committed position without restoring or modifying a checkpoint."""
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


def _legacy_policy(settings: dict) -> bool:
    training = settings.get("training", {})
    return ("_skillopt_v3_" in settings.get("protocol", "")
            and not training.get("guard_fast_edits") and not training.get("grounded_slow_updates"))


def _compatible_legacy_trainer(settings: dict, previous: str) -> bool:
    current = hashlib.sha256((Path(__file__).parent / "_vendor" / "trainer.py").read_bytes()).hexdigest()
    return settings.get("trainer_sha256") in {previous, current}


def _validate_adoption(saved: dict, expected: dict, run_dir: Path) -> None:
    positions = ("adopted_after_step", "adopted_after_epoch")
    if (not isinstance(saved, dict) or set(saved) != set(expected) | set(positions)
            or any(saved.get(key) != value for key, value in expected.items())
            or any(isinstance(saved.get(key), bool) or not isinstance(saved.get(key), int)
                   or saved[key] < 0 for key in positions)):
        raise ValueError(f"Existing SkillOpt recovery settings differ: {run_dir}; use a new output_dir")


def _completion_adoption(run_dir: Path, existing: dict, settings: dict) -> dict | None:
    if ("optimizer_completion_recovery_version" in existing
            or settings.get("optimizer_completion_recovery_version") != COMPLETION_RECOVERY_VERSION):
        return None
    adoption = {
        "optimizer_completion_recovery_version": COMPLETION_RECOVERY_VERSION,
        "original_config_sha256": hashlib.sha256((run_dir / "config.json").read_bytes()).hexdigest(),
        "previous_implementation_sha256": existing.get("implementation_sha256"),
        "implementation_sha256": settings["implementation_sha256"],
        "trainer_sha256": settings["trainer_sha256"],
    }
    record = run_dir / COMPLETION_RECOVERY_RECORD
    if (record.exists() and _legacy_policy(settings)
            and _compatible_legacy_trainer(settings, _PRE_COMPLETION_TRAINER)):
        saved = json.loads(record.read_text())
        if (isinstance(saved, dict)
                and saved.get("implementation_sha256") in {_PRE_LIVEMATH_IMPLEMENTATION, _PRE_EDIT_GUARD_IMPLEMENTATION}
                and saved.get("trainer_sha256") == _PRE_COMPLETION_TRAINER):
            # Keep a previously adopted recovery record immutable. The caller
            # still validates its config hash, settings, and checkpoint position.
            adoption["implementation_sha256"] = saved["implementation_sha256"]
            adoption["trainer_sha256"] = saved["trainer_sha256"]
    return adoption


def _recovery_adoption(run_dir: Path, existing: dict, settings: dict) -> dict | None:
    if (existing.get("protocol") != "harp_skillopt_v3_text_integrity"
            or settings.get("optimizer_recovery_version") != OPTIMIZER_RECOVERY_VERSION):
        return None
    original_trainer = existing.get("trainer_sha256")
    if original_trainer not in {settings["trainer_sha256"], _PRE_HOLDOUT_TRAINER,
                                _PRE_POOLED_TRAINER, _PRE_COMPLETION_TRAINER}:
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
    expected["trainer_sha256"] = original_trainer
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
            "trainer_sha256": original_trainer,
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
            "trainer_sha256": original_trainer,
        }, run_dir)
        previous_hash = hashlib.sha256(intermediate.read_bytes()).hexdigest()
        previous_impl, version = _RECOVERY_V2_SHA256, _RECOVERY_V2
    adoption = {
        "optimizer_recovery_version": OPTIMIZER_RECOVERY_VERSION,
        "original_config_sha256": config_hash,
        "previous_implementation_sha256": previous_impl,
        "previous_recovery_version": version,
        "previous_recovery_record_sha256": previous_hash,
        "implementation_sha256": settings["implementation_sha256"],
        "trainer_sha256": settings["trainer_sha256"],
    }
    record = run_dir / RECOVERY_RECORD
    if record.exists():
        # The optional gates preserve existing single-set recovery trajectories.
        saved = json.loads(record.read_text())
        known_sources = {
            (_PRE_HOLDOUT_IMPLEMENTATION, _PRE_HOLDOUT_TRAINER),
            (_PRE_POOLED_IMPLEMENTATION, _PRE_POOLED_TRAINER),
            (_PRE_COMPLETION_IMPLEMENTATION, _PRE_COMPLETION_TRAINER),
            (_PRE_LIVEMATH_IMPLEMENTATION, _PRE_COMPLETION_TRAINER),
            (_PRE_EDIT_GUARD_IMPLEMENTATION, _PRE_EDIT_GUARD_TRAINER),
        }
        if isinstance(saved, dict) and (saved.get("implementation_sha256"), saved.get("trainer_sha256")) in known_sources:
            return {**adoption, "implementation_sha256": saved["implementation_sha256"],
                    "trainer_sha256": saved["trainer_sha256"]}
    return adoption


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
    id_adoption = _grounded_id_adoption(run_dir, existing, settings)
    id_record = run_dir / GROUNDED_ID_RECOVERY_RECORD
    if id_adoption is not None:
        if any((run_dir / name).exists() for name in (
            RECOVERY_RECORD, LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD, COMPLETION_RECOVERY_RECORD,
        )):
            raise ValueError(f"Unexpected earlier recovery adoption record: {run_dir}")
        if id_record.exists():
            _validate_adoption(json.loads(id_record.read_text()), id_adoption, run_dir)
        return
    if id_record.exists():
        raise ValueError(f"Unexpected grounded evidence ID recovery record: {run_dir}")
    completion_adoption = _completion_adoption(run_dir, existing, settings)
    completion_record = run_dir / COMPLETION_RECOVERY_RECORD
    if completion_adoption is not None:
        if completion_record.exists():
            _validate_adoption(json.loads(completion_record.read_text()), completion_adoption, run_dir)
        settings = dict(settings)
        settings.pop("optimizer_completion_recovery_version")
    elif completion_record.exists():
        raise ValueError(f"Unexpected SkillOpt completion recovery record: {run_dir}")
    single_set_pre_holdout = (
        settings.get("training", {}).get("validation_holdouts", 1) == 1
        and existing == {**settings, "implementation_sha256": _PRE_HOLDOUT_IMPLEMENTATION,
                         "trainer_sha256": _PRE_HOLDOUT_TRAINER}
    )
    majority_pre_pooled = (
        settings.get("training", {}).get("validation_holdout_strategy", "majority") == "majority"
        and existing == {**settings, "implementation_sha256": _PRE_POOLED_IMPLEMENTATION,
                         "trainer_sha256": _PRE_POOLED_TRAINER}
    )
    pre_completion = (
        _legacy_policy(settings)
        and _compatible_legacy_trainer(settings, _PRE_COMPLETION_TRAINER)
        and existing == {**settings, "implementation_sha256": _PRE_COMPLETION_IMPLEMENTATION,
                         "trainer_sha256": _PRE_COMPLETION_TRAINER}
    )
    pre_livemath = (
        settings.get("dataset") in {"harp", "math"}
        and _legacy_policy(settings)
        and _compatible_legacy_trainer(settings, _PRE_COMPLETION_TRAINER)
        and existing == {**settings, "implementation_sha256": _PRE_LIVEMATH_IMPLEMENTATION,
                         "trainer_sha256": _PRE_COMPLETION_TRAINER}
    )
    pre_edit_guard = (
        _legacy_policy(settings)
        and _compatible_legacy_trainer(settings, _PRE_EDIT_GUARD_TRAINER)
        and existing == {**settings, "implementation_sha256": _PRE_EDIT_GUARD_IMPLEMENTATION,
                         "trainer_sha256": _PRE_EDIT_GUARD_TRAINER}
    )
    pre_grounded_ids_unchanged_policy = (
        not settings.get("training", {}).get("grounded_slow_updates")
        and settings.get("trainer_sha256") == _PRE_GROUNDED_IDS_TRAINER
        and existing == {**settings, "implementation_sha256": _PRE_GROUNDED_IDS_IMPLEMENTATION}
    )
    if (existing != settings and not single_set_pre_holdout and not majority_pre_pooled
            and not pre_completion and not pre_livemath and not pre_edit_guard
            and not pre_grounded_ids_unchanged_policy):
        adoption = _recovery_adoption(run_dir, existing, settings)
        if adoption is not None:
            path = run_dir / RECOVERY_RECORD
            if path.exists():
                _validate_adoption(json.loads(path.read_text()), adoption, run_dir)
            return
        raise ValueError(f"Existing SkillOpt configuration differs: {run_dir}; use a new output_dir")
    if any((run_dir / name).exists() for name in (RECOVERY_RECORD, LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD)):
        raise ValueError(f"Unexpected SkillOpt recovery adoption record: {run_dir}; inspect settings before resuming")


def prepare_run(run_dir: Path, settings: dict):
    """Record authorized recovery adoption without changing original v3 artifacts."""
    check_run_settings(run_dir, settings)
    path = run_dir / "config.json"
    if path.exists():
        existing = json.loads(path.read_text())
        id_adoption = _grounded_id_adoption(run_dir, existing, settings)
        if id_adoption is not None:
            record = run_dir / GROUNDED_ID_RECOVERY_RECORD
            if not record.exists():
                _save_adoption(run_dir, record, id_adoption)
                print(f"  [grounded evidence] enabled {id_adoption['grounded_evidence_id_version']}; "
                      f"original settings preserved in {path}", flush=True)
            return
        completion_adoption = _completion_adoption(run_dir, existing, settings)
        previous_settings = dict(settings)
        if completion_adoption is not None:
            previous_settings.pop("optimizer_completion_recovery_version")
        adoptions = (
            (RECOVERY_RECORD, _recovery_adoption(run_dir, existing, previous_settings)),
            (COMPLETION_RECOVERY_RECORD, completion_adoption),
        )
        for name, adoption in adoptions:
            if adoption is None:
                continue
            record = run_dir / name
            if not record.exists():
                _save_adoption(run_dir, record, adoption)
                version = adoption.get("optimizer_completion_recovery_version", OPTIMIZER_RECOVERY_VERSION)
                saved = json.loads(record.read_text())
                print(f"  [optimizer recovery] enabled {version} after "
                      f"step {saved['adopted_after_step']}; original settings preserved in {path}", flush=True)
        return
    _save_immutable_json(run_dir / "config.json", settings)
