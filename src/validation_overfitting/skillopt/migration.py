"""Read-only compatibility checks before creating corrected SkillOpt runs."""

from __future__ import annotations

import json
from pathlib import Path

from ..utils.io import _save_immutable_json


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
    if existing != settings:
        raise ValueError(f"Existing SkillOpt configuration differs: {run_dir}; use a new output_dir")


def prepare_run(run_dir: Path, settings: dict):
    """Recheck settings under the run lock, without upgrading historical runs."""
    check_run_settings(run_dir, settings)
    _save_immutable_json(run_dir / "config.json", settings)
