"""Bounded training evidence for slow and optimizer-memory updates.

The sampled tasks, paired outcomes, skills, and final answers remain intact.
Only duplicated trajectories and reasoning middles can leave the optimizer's
view; the full evidence and exact rendered prompts are saved separately.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from ..utils.io import _atomic_write, _json_bytes
from .context import ContextBudgetError, shorten_middle
from .text_integrity import validate_generated_text


def _messages(pairs: list[dict], *, prev_skill: str, curr_skill: str,
              previous_memory: str, stage: str) -> list[dict]:
    """Render byte-identical inputs to the pinned upstream helper functions."""
    from skillopt.optimizer.slow_update import format_comparison_text
    from skillopt.prompts import load_prompt

    comparison_text = format_comparison_text(pairs)
    if stage == "slow_update":
        memory = (previous_memory.strip() if previous_memory and previous_memory.strip()
                  else "(No previous guidance — this is the first slow update.)")
        user = (
            f"## Previous Epoch's Skill\n{prev_skill}\n\n"
            f"## Current Epoch's Skill\n{curr_skill}\n\n"
            f"## Previous Slow Update Guidance\n"
            f"The following guidance was active during the current epoch. "
            f"Reflect on its effectiveness before writing the new version.\n\n"
            f"{memory}\n\n"
            f"## Longitudinal Comparison (same 20 tasks, two skill versions)\n"
            f"{comparison_text}"
        )
    elif stage == "meta_skill":
        memory = (previous_memory.strip() if previous_memory and previous_memory.strip()
                  else "(No previous optimizer meta skill — this is the first update.)")
        user = (
            f"## Previous Epoch Last-Step Skill\n{prev_skill}\n\n"
            f"## Current Epoch Last-Step Skill\n{curr_skill}\n\n"
            f"## Previous Optimizer Meta Skill\n"
            f"The following optimizer memory was available during the current epoch. "
            f"Reflect on whether it improved or harmed the quality of edits.\n\n"
            f"{memory}\n\n"
            f"## Longitudinal Comparison (same tasks, two last-step skills)\n"
            f"{comparison_text}"
        )
    else:
        raise ValueError(f"Unknown longitudinal optimizer stage {stage!r}")
    return [{"role": "system", "content": load_prompt(stage)}, {"role": "user", "content": user}]


def fit_longitudinal_pairs(adapter: Any, pairs: list[dict], *, prev_skill: str, curr_skill: str,
                           previous_memory: str, stage: str, out_dir: str | Path,
                           message_builder: Callable[[list[dict]], list[dict]] | None = None,
                           max_tokens: int = 16384) -> list[dict]:
    """Keep every comparison task and fit only its optional evidence to context."""
    if stage not in {"slow_update", "meta_skill"}:
        raise ValueError(f"Unknown longitudinal optimizer stage {stage!r}")
    validate_generated_text({"previous_skill": prev_skill, "current_skill": curr_skill,
                             "previous_memory": previous_memory}, field="$.longitudinal")
    backend = getattr(adapter, "backend", None)
    if backend is None:
        return pairs
    root = Path(out_dir) / "evidence" / stage
    view = deepcopy(pairs)
    records: list[dict] = []

    def render() -> list[dict]:
        if message_builder is not None:
            return message_builder(view)
        return _messages(view, prev_skill=prev_skill, curr_skill=curr_skill,
                         previous_memory=previous_memory, stage=stage)

    _atomic_write(root / "raw_pairs.json", _json_bytes(pairs))
    _atomic_write(root / "raw_prompt.json", _json_bytes(render()))

    def save() -> None:
        _atomic_write(root / "pairs.json", _json_bytes(view))
        _atomic_write(root / "prompt.json", _json_bytes(render()))
        _atomic_write(root / "truncations.json", _json_bytes(records))

    def fits() -> bool:
        try:
            backend.ensure_budget(render(), max_tokens=max_tokens)
            return True
        except ContextBudgetError:
            return False

    if fits():
        save()
        return view
    # HARP trajectories duplicate the task, target skill, and answer that this
    # upstream comparison already renders in structured fields.
    for pair in view:
        for field in ("prev_trajectory", "curr_trajectory"):
            original = str(pair.get(field) or "")
            if original:
                pair[field] = ""
                records.append({"id": pair["id"], "field": field, "original_chars": len(original),
                                "reflection_chars": 0, "reason": "duplicated HARP chat context"})
    if fits():
        save()
        return view
    for keep_chars in (2048, 1024, 512, 256, 128):
        for pair, raw in zip(view, pairs):
            for phase in ("prev", "curr"):
                original = str(raw[phase].get("predicted_answer") or "")
                shortened = shorten_middle(original, keep_chars)
                current = str(pair[phase].get("predicted_answer") or "")
                if len(shortened) < len(current):
                    pair[phase]["predicted_answer"] = shortened
                    records.append({"id": pair["id"], "field": f"{phase}.predicted_answer",
                        "original_chars": len(original), "reflection_chars": len(shortened),
                        "keep_chars": keep_chars, "reason": "reasoning middle omitted; final answer retained"})
        if fits():
            save()
            return view
    # Grounded references are optional explanation text. The correct answer
    # and complete question remain mandatory even in the smallest view.
    for keep_chars in (2048, 1024, 512, 256, 128):
        changed = False
        for pair, raw in zip(view, pairs):
            reference = pair.get("training_reference")
            if reference is None:
                continue
            original = str(raw["training_reference"].get("solution") or "")
            shortened = shorten_middle(original, keep_chars)
            if len(shortened) < len(reference.get("solution", "")):
                reference["solution"] = shortened
                changed = True
                records.append({"id": pair["id"], "field": "training_reference.solution",
                                "original_chars": len(original), "reflection_chars": len(shortened),
                                "keep_chars": keep_chars, "reason": "training reference explanation shortened"})
        if changed and fits():
            save()
            return view
    save()
    error = ContextBudgetError(
        f"The {stage} prompt cannot fit all {len(pairs)} sampled tasks while retaining complete "
        "questions, both skills, optimizer memory, paired scores, and final answers. Reduce "
        "slow_update_samples or optimizer_max_tokens, or increase the actual serving context_window. "
        f"Full and smallest evidence views are saved in {root}."
    )
    _atomic_write(root / "error.json", _json_bytes({"type": type(error).__name__, "message": str(error)}))
    raise error
