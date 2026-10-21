"""One-time conversion of per-update measurements to the epoch-end protocol.

Native optimization checkpoints are unchanged. Original settings and events
remain archived, including any individual test measurements already collected.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..utils.io import _atomic_write, _json_bytes, _load_jsonl, _save_immutable_bytes, _save_immutable_json
from .compat import atomic_json


def _epoch_events(events):
    previous = None
    accepted = 0
    for original in events:
        row = dict(original)
        kind = row["record_type"]
        if kind == "baseline":
            row.update(measurement_complete=row.get("test_accuracy") is not None,
                       test_evaluated=row.get("test_accuracy") is not None,
                       test_reused=False, test_source_event_id="baseline")
            previous = row
        elif kind == "update":
            accepted += int(bool(row.get("accepted")))
            same = row["skill_version"] == previous["skill_version"]
            row.update(previous_test_accuracy=previous["test_accuracy"],
                       test_accuracy=previous["test_accuracy"] if same else None,
                       test_delta=None, test_evaluated=False, test_reused=same,
                       test_source_event_id=previous["test_source_event_id"] if same else None)
        elif kind == "epoch":
            source = next((event["event_id"] for event in reversed(events)
                           if event["record_type"] == "update" and event.get("accepted")
                           and event["skill_version"] == row["skill_version"]), "baseline")
            result = row.get("test_accuracy") if accepted else previous["test_accuracy"]
            row.update(accepted=bool(accepted), accepted_update_count=accepted,
                       update_type=None, action=None, candidate_validation_accuracy=None,
                       validation_delta=row["validation_accuracy"] - previous["validation_accuracy"] if accepted else None,
                       previous_test_accuracy=previous["test_accuracy"], test_accuracy=result,
                       test_delta=result - previous["test_accuracy"] if accepted and result is not None else None,
                       measurement_complete=result is not None, test_evaluated=bool(accepted) and result is not None,
                       test_reused=not accepted,
                       test_source_event_id=source if accepted else previous["test_source_event_id"])
            previous, accepted = row, 0
        yield row


def prepare_run(run_dir: Path, settings: dict):
    """Validate settings or migrate v1 once, while the caller holds the run lock."""
    path = run_dir / "config.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    archive = run_dir / "migrations" / "epoch_end_v2"
    unfinished = (archive / "previous_config.json").exists() and not (archive / "complete.json").exists()
    if not unfinished and (not existing or existing == settings):
        _save_immutable_json(path, settings)
        return
    original = json.loads((archive / "previous_config.json").read_text()) if unfinished else existing
    # This is a specific measurement-policy upgrade. Model, data, optimization,
    # upstream source and native trainer checksums must still match exactly.
    ignored = {"protocol", "layout_version", "implementation_sha256", "test_evaluation_schedule"}
    comparable = lambda value: {key: item for key, item in value.items() if key not in ignored}
    if original.get("protocol") != "harp_skillopt_v1" or comparable(original) != comparable(settings):
        raise ValueError(f"Existing SkillOpt configuration differs: {run_dir}; use a new output_dir")
    _save_immutable_json(archive / "previous_config.json", original)
    events_path = run_dir / "metrics" / "events.jsonl"
    backup = archive / "previous_events.jsonl"
    if not backup.exists():
        _save_immutable_bytes(backup, events_path.read_bytes() if events_path.exists() else b"")
    events = _load_jsonl(backup)
    sources = {
        row["skill_path"]: {"event_id": row["event_id"], "test_accuracy": row.get("test_accuracy")}
        for row in events if row["record_type"] == "update" and row.get("accepted")
    }
    _save_immutable_json(archive / "test_sources.json", sources)
    _atomic_write(events_path, b"".join(_json_bytes(row) for row in _epoch_events(events)))
    legacy_plot = run_dir / "plots" / "far_vs_step.png"
    if legacy_plot.exists():
        _save_immutable_bytes(archive / legacy_plot.name, legacy_plot.read_bytes())
        legacy_plot.unlink()
    atomic_json(path, settings)
    atomic_json(archive / "complete.json", {"protocol": settings["protocol"], "far_unit": "epoch"})
    print("[migration] using epoch-end test evaluation; original per-update metrics archived in migrations/epoch_end_v2", flush=True)
