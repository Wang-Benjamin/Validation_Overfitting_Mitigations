"""Check patch applicability before ranking; retain protected-field semantics."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

from ..utils.io import _atomic_write, _json_bytes
from .context import OptimizerResponseError
from .text_integrity import parse_optimizer_json, prepare_optimizer_messages


EDIT_INSTRUCTIONS = (
    "The current skill is separated into an EDITABLE BODY and READ-ONLY GUIDANCE. "
    "Fast edits must not target text or markers inside read-only guidance. "
    "Each edit must apply independently to the current editable body. "
    "When the editable body is empty, use append with no target for a supported new rule. "
    "Never copy read-only guidance merely to make it editable. "
    "If no supported applicable change exists, return an empty edits list."
)
_REGIONS = (("SLOW_UPDATE_START", "SLOW_UPDATE_END"), ("APPENDIX_START", "APPENDIX_END"))


def edit_context(skill: str) -> str:
    body = skill
    readonly = []
    for start, end in _REGIONS:
        pattern = rf"<!-- {start} -->.*?<!-- {end} -->"
        readonly.extend(re.findall(pattern, body, re.DOTALL))
        body = re.sub(pattern, "", body, flags=re.DOTALL)
    return ("## EDITABLE BODY\n" + (body.strip() or "(empty; use append for a new rule)")
            + "\n\n## READ-ONLY GUIDANCE\n" + ("\n\n".join(readonly) or "(none)"))


def applicable_patch(skill: str, patch: dict) -> tuple[dict, list[dict]]:
    from skillopt.optimizer.skill import apply_patch_with_report

    eligible, reports = [], []
    for index, edit in enumerate(patch.get("edits", []), 1):
        candidate, applied = apply_patch_with_report(skill, {"edits": [edit]})
        report = {**applied[0], "index": index}
        if report["status"].startswith("applied") and candidate.strip() != skill.strip():
            eligible.append(deepcopy(edit))
        elif report["status"].startswith("applied"):
            report["status"] = "skipped_no_change"
        reports.append(report)
    return {**deepcopy(patch), "edits": eligible}, reports


def guard_patch(skill: str, patch: dict, *, backend, dataset: str, out_dir: str) -> tuple[dict, dict]:
    """Retain applicable edits and make at most one request to repair the rest.

    Backend request caching makes an interrupted repair reusable. Repairs are
    model-authored; no blocked replacement is locally converted into an append.
    """
    from skillopt.model import chat_optimizer

    root = Path(out_dir) / "edit_guard"
    eligible, reports = applicable_patch(skill, patch)
    rejected = [row for row in reports if not row["status"].startswith("applied")]
    _atomic_write(root / "input_patch.json", _json_bytes(patch))
    _atomic_write(root / "eligibility_report.json", _json_bytes(reports))
    attempted = bool(rejected)
    if attempted:
        payload = {"current_skill": edit_context(skill), "retained_edits": eligible["edits"],
                   "rejected_edits": [{"edit": patch["edits"][row["index"] - 1], "reason": row["status"]}
                                      for row in rejected]}
        messages = prepare_optimizer_messages([
            {"role": "system", "content": EDIT_INSTRUCTIONS + " Repair only rejected proposals. "
             "Preserve their supported mathematical meaning. Return only a JSON object with an edits list. "
             "Do not repeat retained edits. Use an empty list if no justified repair is possible."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ], dataset=dataset)
        _atomic_write(root / "regeneration_prompt.json", _json_bytes(messages))
        if backend is not None and hasattr(backend, "ensure_budget"):
            backend.ensure_budget(messages)
        completion_budget = int(getattr(backend, "config", {}).get("optimizer_max_tokens", 4096))
        response, _ = chat_optimizer(system=messages[0]["content"], user=messages[1]["content"],
                                     max_completion_tokens=completion_budget, stage="edit_regeneration")
        repaired = parse_optimizer_json(response)
        if not isinstance(repaired.get("edits"), list):
            raise OptimizerResponseError("Edit regeneration must return an edits list")
        valid_repairs, repair_reports = applicable_patch(skill, repaired)
        _atomic_write(root / "regeneration_result.json", _json_bytes(repaired))
        _atomic_write(root / "regeneration_apply_report.json", _json_bytes(repair_reports))
        seen = {_json_bytes(edit) for edit in eligible["edits"]}
        for edit in valid_repairs["edits"]:
            if _json_bytes(edit) not in seen:
                eligible["edits"].append(edit)
                seen.add(_json_bytes(edit))
    _atomic_write(root / "eligible_patch.json", _json_bytes(eligible))
    return eligible, {"n_edits_filtered": len(rejected), "n_edits_eligible": len(eligible["edits"]),
                      "edit_regeneration_attempted": attempted}
