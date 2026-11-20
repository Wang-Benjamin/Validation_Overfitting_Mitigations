"""SkillOpt's own LiveMathematicianBench environment, used unchanged.

The upstream adapter class is instantiated directly (not subclassed): its
analyst prompts are located by its module path, and its rollout prompt,
choice shuffling, answer parsing and training references are upstream's.
This module writes the fixed split in upstream's split_dir layout, makes
transport failures fatal instead of scored, and backports one upstream fix
(see ``_link_raw_ids``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from ..datasets.base import DatasetBundle, Example
from ..datasets.livemath import split_items
from ..utils.io import _save_immutable_bytes

ENV_NAME = "livemathematicianbench"

def initial_skill() -> str:
    """Upstream's seed skill for this environment."""
    from skillopt.envs import livemathematicianbench as environment

    return (Path(environment.__file__).parent / "skills" / "initial.md").read_text(encoding="utf-8")


def materialize_split(run_dir: Path, bundle: DatasetBundle, validation: Sequence[Example]) -> Path:
    root = Path(run_dir) / "data" / "livemath_split"
    for name, examples in (("train", bundle.train), ("val", validation), ("test", bundle.test)):
        payload = json.dumps(split_items(examples), ensure_ascii=False, indent=1, sort_keys=True) + "\n"
        _save_immutable_bytes(root / name / "items.json", payload.encode("utf-8"))
    return root


def _drop_error_rows(out_dir: str) -> int:
    """Remove rows whose call failed, so a resumed rollout asks again."""
    path = Path(out_dir) / "results.jsonl"
    if not path.exists():
        return 0
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            failed = str(json.loads(line).get("fail_reason", "")).startswith("error:")
        except ValueError:
            failed = True
        dropped += failed
        if not failed:
            kept.append(line)
    if dropped:
        temp = path.with_suffix(".jsonl.tmp")
        temp.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
        temp.replace(path)
    return dropped


_ITEM_ID = re.compile(r"\A\d{6}:\d+\Z")


def _link_raw_ids(out_dir: str, rows: Sequence[dict]) -> None:
    """Backport of upstream's fix for #309 (after the pinned commit).

    The pinned rollout writes each item under ``predictions/_mapped-<sha256>``
    because ``202602:12`` is not a portable path segment, while the pinned
    analyst (``gradient.reflect.fmt_minibatch_trajectories``) still reads
    ``predictions/<raw id>``: it finds no trajectory, so every step ends with
    "no usable patches". Upstream main resolves the mapped directory in the
    reader; here a relative link from the raw id gives the pinned reader the
    same files. IDs are checked against the benchmark's ``<month>:<no>`` form.
    """
    from skillopt.envs.task_output import task_output_segment

    predictions = Path(out_dir) / "predictions"
    for row in rows:
        item_id = str(row["id"])
        segment = task_output_segment(item_id, map_unsafe=True)
        if segment == item_id or not (predictions / segment).is_dir():
            continue
        if not _ITEM_ID.match(item_id):
            raise ValueError(f"unexpected LiveMathematicianBench ID {item_id!r}")
        link = predictions / item_id
        if not os.path.lexists(link):
            os.symlink(segment, link, target_is_directory=True)


def _strict_rollout(rollout: Callable[..., list[dict]]) -> Callable[..., list[dict]]:
    """Upstream scores a failed call (``fail_reason: "error: ..."``) as wrong
    and keeps the row on resume. A server or network failure is not a model
    error, so it stops the run before the score is used; resuming retries it.
    Wall-clock timeouts stay scored wrong, as upstream."""

    def wrapped(env_manager: Any, skill_content: str, out_dir: str, **kwargs: Any) -> list[dict]:
        _drop_error_rows(out_dir)
        rows = rollout(env_manager, skill_content, out_dir, **kwargs)
        failed = [row for row in rows if str(row.get("fail_reason", "")).startswith("error:")]
        if failed:
            _drop_error_rows(out_dir)
            raise RuntimeError(f"{len(failed)} target call(s) failed in {out_dir} "
                               f"(first: {failed[0]['fail_reason'][:300]}); resume the run to retry them")
        _link_raw_ids(out_dir, rows)
        return rows

    return wrapped


def make_adapter(bundle: DatasetBundle, validation: Sequence[Example], flat: dict[str, Any], run_dir: Path) -> Any:
    from skillopt.envs.livemathematicianbench.adapter import LiveMathematicianBenchAdapter

    split_dir = materialize_split(run_dir, bundle, validation)
    adapter = LiveMathematicianBenchAdapter(
        split_dir=str(split_dir), split_mode="split_dir", seed=int(flat["seed"]),
        workers=int(flat["workers"]), analyst_workers=int(flat["analyst_workers"]),
        failure_only=bool(flat["failure_only"]), minibatch_size=int(flat["minibatch_size"]),
        edit_budget=int(flat["edit_budget"]), max_turns=1, exec_timeout=int(flat["livemath_exec_timeout"]),
        shuffle_choices=True, use_theorem=False, use_sketch=False,
        max_completion_tokens=int(flat["model_config"]["max_tokens"]),
    )
    adapter.rollout = _strict_rollout(adapter.rollout)
    return adapter
