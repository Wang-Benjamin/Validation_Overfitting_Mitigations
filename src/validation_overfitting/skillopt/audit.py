"""Read-only text-integrity inspection of a skill file or SkillOpt run."""

from __future__ import annotations

import json
from pathlib import Path

from . import PROTOCOL_VERSION
from .text_integrity import extract_optimizer_json, text_issues
from .recovery import COMPLETION_RECOVERY_RECORD, LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD, RECOVERY_RECORD, protocol_metadata


def audit_path(path: str | Path) -> dict:
    root = Path(path).expanduser().absolute()
    report = {"path": str(root), "protocol": None, "current_protocol": PROTOCOL_VERSION,
              "issues": [], "inspection_errors": [], "archived_invalid_attempts": 0,
              "archived_invalid_patches": 0,
              "inspected_files": 0, "proposal_statistics": None}
    try:
        if root.is_file():
            if root.suffix.lower() != ".md":
                raise ValueError("A standalone audit input must be a Markdown skill (.md)")
            paths = [root]
        elif root.is_dir():
            config = root / "config.json"
            if not config.exists():
                raise ValueError("A run directory must contain config.json")
            settings = json.loads(config.read_bytes().decode("utf-8"))
            if not isinstance(settings, dict):
                raise ValueError("Run settings must be a JSON object")
            if settings.get("engine") != "skillopt":
                raise ValueError("The directory is not a SkillOpt run")
            report["protocol"] = settings.get("protocol", "legacy_unspecified")
            adoption_path = root / RECOVERY_RECORD
            adoption = json.loads(adoption_path.read_text()) if adoption_path.exists() else None
            previous_path = root / LEGACY_RECOVERY_RECORD
            previous = json.loads(previous_path.read_text()) if previous_path.exists() else None
            intermediate_path = root / PREVIOUS_RECOVERY_RECORD
            intermediate = json.loads(intermediate_path.read_text()) if intermediate_path.exists() else None
            completion_path = root / COMPLETION_RECOVERY_RECORD
            completion = json.loads(completion_path.read_text()) if completion_path.exists() else None
            recovery = protocol_metadata(settings, adoption, previous, intermediate, completion)
            report["effective_protocol"] = recovery.pop("protocol")
            report.update(recovery)
            patterns = (
                "initial_skill.md", "skills/**/*.md", "native/skills/*.md", "native/best_skill.md",
                "native/steps/*/candidate_skill.md", "native/steps/*/patches/*.json",
                "native/steps/*/merged_patch.json", "native/steps/*/ranked_edits.json",
                "native/steps/*/step_record.json", "native/runtime_state.json",
                "native/slow_update/*/candidate_skill.md", "native/slow_update/*/slow_result.json",
                "native/meta_skill/*/meta_skill_result.json", "calls/??/*.json",
            )
            paths = sorted({item for pattern in patterns for item in root.glob(pattern) if item.is_file()})
            pointer = root / "native" / "checkpoints" / "latest.json"
            if pointer.exists():
                relative = Path(json.loads(pointer.read_bytes().decode("utf-8"))["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Invalid checkpoint generation path")
                paths.append(root / "native" / relative)
            report["archived_invalid_attempts"] = sum(1 for _ in root.glob("calls/invalid/**/*.json"))
            report["archived_invalid_patches"] = sum(1 for _ in root.glob("native/steps/*/patches/invalid/*.json"))
            if (root / "metrics" / "events.jsonl").exists():
                from .reports import run_summary
                report["proposal_statistics"] = run_summary(root)["proposal_outcomes"]
        else:
            raise FileNotFoundError(f"Audit path does not exist: {root}")
        for item in paths:
            try:
                # read_text would translate bare CR and hide corruption.
                raw = item.read_bytes().decode("utf-8")
                value = raw if item.suffix.lower() == ".md" else json.loads(raw)
                if root.is_dir() and item.relative_to(root).parts[0] == "calls":
                    if not isinstance(value, dict):
                        raise ValueError("Cached response must be a JSON object")
                    if value.get("role") != "optimizer":
                        continue  # Raw target answers must remain untouched.
                    choices = value.get("response", {}).get("choices") or []
                    content = str(choices[0].get("message", {}).get("content") or "") if choices else ""
                    value = extract_optimizer_json(content)
                    if value is None:
                        report["issues"].append({"path": str(item), "field": "$.response",
                                                 "error": "Invalid optimizer JSON"})
                        continue
                report["inspected_files"] += 1
                report["issues"].extend({"path": str(item), **issue} for issue in text_issues(value))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                report["inspection_errors"].append({"path": str(item), "error": ascii(str(exc))})
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        report["inspection_errors"].append({"path": str(root), "error": ascii(str(exc))})
    report["exit_code"] = 1 if report["inspection_errors"] else 2 if report["issues"] else 0
    return report
