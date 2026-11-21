"""Re-measure the skills of a finished LiveMathematicianBench SkillOpt run.

Every skill the run produced (accepted versions and every gated candidate) is
evaluated again on the validation and test splits, several times, with fresh
target samples and the run's own presentation (choice order from the run
seed, same prompts, limits and parser). Nothing here reaches the optimizer or
changes the run; results go to ``<run>/remeasure/``.

This separates, for each gate decision,
  * selection luck: the gate's single validation score minus the skill's
    re-measured mean validation score (winner's curse), and
  * validation-to-test transfer: re-measured validation change minus
    re-measured test change between the candidate and the retained skill.

Repetitions run round-robin (repetition 1 of every skill first), so stopping
at any point leaves a balanced, reportable sample; rerunning resumes.

    python -m validation_overfitting.measurement.livemath_remeasure \\
        --run-dir results_v9/livemath/skillopt/qwen35/val_10000/seed_0 --val-reps 5 --test-reps 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

SPLITS = {"val": "valid_seen", "test": "valid_unseen"}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_skills(run_dir: Path) -> tuple[dict[str, dict], list[dict]]:
    """Unique skills by content hash, and one record per gated fast candidate."""
    skills: dict[str, dict] = {}

    def add(label: str, path: Path, **info: Any) -> str:
        text = path.read_text(encoding="utf-8")
        digest = _sha(text)
        entry = skills.setdefault(digest, {"hash": digest, "labels": [], "text": text,
                                           "gate_validation": None, "original_tests": []})
        if label not in entry["labels"]:
            entry["labels"].append(label)
        for key, value in info.items():
            if value is not None and entry.get(key) is None:
                entry[key] = value
        return digest

    events = _read_jsonl(run_dir / "metrics" / "events.jsonl")
    baseline = next(event for event in events if event["record_type"] == "baseline")
    versions = {}
    for path in sorted((run_dir / "skills" / "accepted").glob("skill_*.md")):
        version = int(path.stem.split("_")[1])
        versions[version] = add(f"v{version}", path)
    skills[versions[0]]["gate_validation"] = baseline["validation_accuracy"]

    decisions = []
    for event in events:
        if event.get("update_type") != "fast" or event.get("candidate_validation_accuracy") is None:
            continue
        step = int(event["step"])
        candidate_path = run_dir / "native" / "steps" / f"step_{step:04d}" / "candidate_skill.md"
        if not candidate_path.exists():
            continue
        accepted = bool(event.get("accepted"))
        candidate = add(f"s{step}", candidate_path, gate_validation=event["candidate_validation_accuracy"])
        if event.get("candidate_test_accuracy") is not None:
            skills[candidate]["original_tests"].append(event["candidate_test_accuracy"])
        previous_version = int(event["skill_version"]) - int(accepted)
        decisions.append({
            "step": step, "epoch": event["epoch"], "accepted": accepted,
            "candidate": candidate, "retained": versions[previous_version],
            "retained_version": previous_version,
            "gate_validation_candidate": event["candidate_validation_accuracy"],
            "gate_validation_retained": event["previous_validation_accuracy"],
            "gate_validation_delta": event["candidate_validation_delta"],
            "original_test_delta": (event["candidate_test_accuracy"] - event["previous_test_accuracy"]
                                    if event.get("candidate_test_accuracy") is not None
                                    and event.get("previous_test_accuracy") is not None else None),
        })
    for event in events:
        if event["record_type"] in {"baseline", "epoch"} and event.get("test_evaluated"):
            digest = _sha((run_dir / event["skill_path"]).read_text(encoding="utf-8"))
            if digest in skills:
                skills[digest]["original_tests"].append(event["test_accuracy"])
    return skills, decisions


def _priority(entry: dict) -> tuple:
    """Latest accepted versions first, then later candidates: the decisions
    under question come first in every repetition."""
    versions = [int(label[1:]) for label in entry["labels"] if label.startswith("v")]
    steps = [int(label[1:]) for label in entry["labels"] if label.startswith("s")]
    return (0, -max(versions)) if versions else (1, -max(steps))


def _label(entry: dict) -> str:
    return "=".join(entry["labels"])


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _sd(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _rep_dir(root: Path, digest: str, split: str, rep: int) -> Path:
    return root / digest[:16] / split / f"rep_{rep}"


def _load_reps(root: Path, digest: str, split: str, size: int) -> list[list[dict]]:
    reps = []
    for path in sorted((root / digest[:16] / split).glob("rep_*/results.jsonl"),
                       key=lambda item: int(item.parent.name.split("_")[1])):
        rows = _read_jsonl(path)
        if len(rows) == size:  # complete repetitions only
            reps.append(rows)
    return reps


def summarize(run_dir: Path, skills: dict[str, dict], decisions: list[dict], sizes: dict[str, int]) -> dict:
    root = run_dir / "remeasure"
    measured: dict[str, dict] = {}
    for digest, entry in skills.items():
        row: dict[str, Any] = {"labels": entry["labels"], "gate_validation": entry["gate_validation"],
                               "original_tests": entry["original_tests"]}
        for split, size in sizes.items():
            reps = _load_reps(root, digest, split, size)
            accuracies = [sum(r["hard"] for r in rep) / size for rep in reps]
            per_item: dict[str, list[int]] = {}
            for rep in reps:
                for r in rep:
                    per_item.setdefault(str(r["id"]), []).append(int(r["hard"]))
            row[split] = {
                "reps": len(reps), "accuracies": accuracies, "mean": _mean(accuracies), "sd": _sd(accuracies),
                "no_answer_rate": _mean([sum(not r.get("predicted_label") for r in rep) / size for rep in reps]),
                "per_item": {item: _mean(values) for item, values in per_item.items()},
            }
        measured[digest] = row

    def paired(split: str, a: str, b: str) -> dict | None:
        first, second = measured[a][split]["per_item"], measured[b][split]["per_item"]
        if not first or not second:
            return None
        differences = [first[item] - second[item] for item in first if item in second]
        sd = _sd(differences)
        return {"delta": _mean(differences), "se_items": sd / math.sqrt(len(differences)) if sd is not None else None,
                "n_items": len(differences)}

    rows = []
    for decision in decisions:
        candidate, retained = decision["candidate"], decision["retained"]
        validation, test = paired("val", candidate, retained), paired("test", candidate, retained)
        candidate_val = measured[candidate]["val"]["mean"]
        row = {**{key: value for key, value in decision.items() if key not in ("candidate", "retained")},
               "candidate": _label(skills[candidate]), "retained": _label(skills[retained]),
               "remeasured_validation_candidate": candidate_val,
               "remeasured_validation_retained": measured[retained]["val"]["mean"],
               "remeasured_validation_delta": validation and validation["delta"],
               "remeasured_test_delta": test and test["delta"],
               "remeasured_test_delta_se": test and test["se_items"],
               "selection_luck": (decision["gate_validation_candidate"] - candidate_val
                                  if candidate_val is not None else None)}
        row["validation_to_test_gap"] = (row["remeasured_validation_delta"] - row["remeasured_test_delta"]
                                         if validation and test else None)
        rows.append(row)

    def group(selected: list[dict]) -> dict:
        keys = ("gate_validation_delta", "remeasured_validation_delta", "remeasured_test_delta",
                "selection_luck", "validation_to_test_gap")
        complete = [row for row in selected if all(row[key] is not None for key in keys)]
        result: dict[str, Any] = {"n": len(complete)}
        for key in keys:
            result[f"mean_{key}"] = _mean([row[key] for row in complete])
        result["test_better_than_retained"] = sum(row["remeasured_test_delta"] > 0 for row in complete)
        return result

    return {
        "run_dir": str(run_dir), "sizes": sizes,
        "skills": [{"skill": _label(skills[digest]), "hash": digest[:16],
                    **{key: value for key, value in row.items() if key != "labels"},
                    **{split: {k: v for k, v in row[split].items() if k != "per_item"} for split in sizes}}
                   for digest, row in sorted(measured.items(), key=lambda item: _priority(skills[item[0]]))],
        "decisions": rows,
        "accepted": group([row for row in rows if row["accepted"]]),
        "rejected": group([row for row in rows if not row["accepted"]]),
    }


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "   -  "
    return f"{value * 100:+6.1f}" if signed else f"{value * 100:6.1f}"


def print_report(report: dict) -> None:
    print("\nskill            val reps  val mean  val sd  gate val | test reps test mean test sd  no-answer  original tests")
    for row in report["skills"]:
        print(f"{row['skill']:<16} {row['val']['reps']:>8} {_fmt(row['val']['mean'])}  {_fmt(row['val']['sd'])} "
              f"{_fmt(row['gate_validation'])}  | {row['test']['reps']:>8} {_fmt(row['test']['mean'])}  "
              f"{_fmt(row['test']['sd'])}  {_fmt(row['test']['no_answer_rate'])}     "
              + " ".join(f"{value * 100:.1f}" for value in row["original_tests"]))
    print("\nstep  acc  gate dVal  remeasured dVal  remeasured dTest (±se)  luck  val-test gap")
    for row in report["decisions"]:
        se = row["remeasured_test_delta_se"]
        se_text = f"(±{se * 100:.1f})" if se is not None else "       "
        print(f"{row['step']:>4}  {'yes' if row['accepted'] else ' no'}  {_fmt(row['gate_validation_delta'], True)}"
              f"     {_fmt(row['remeasured_validation_delta'], True)}         "
              f"{_fmt(row['remeasured_test_delta'], True)} {se_text}"
              f"  {_fmt(row['selection_luck'], True)}  {_fmt(row['validation_to_test_gap'], True)}")
    for name in ("accepted", "rejected"):
        group = report[name]
        print(f"\n{name}: n={group['n']}  gate dVal={_fmt(group['mean_gate_validation_delta'], True)}  "
              f"remeasured dVal={_fmt(group['mean_remeasured_validation_delta'], True)}  "
              f"remeasured dTest={_fmt(group['mean_remeasured_test_delta'], True)}  "
              f"luck={_fmt(group['mean_selection_luck'], True)}  "
              f"val-test gap={_fmt(group['mean_validation_to_test_gap'], True)}  "
              f"test better than retained={group['test_better_than_retained']}")


def remeasure(run_dir: Path, *, val_reps: int, test_reps: int, only: set[str] | None = None,
              workers: int | None = None, report_only: bool = False) -> dict:
    run_dir = Path(run_dir)
    settings = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if settings.get("dataset") != "livemath":
        raise ValueError("re-measurement supports LiveMathematicianBench runs")
    skills, decisions = collect_skills(run_dir)
    split_dir = run_dir / "data" / "livemath_split"
    sizes = {"val": len(json.loads((split_dir / "val" / "items.json").read_text())),
             "test": len(json.loads((split_dir / "test" / "items.json").read_text()))}
    root = run_dir / "remeasure"
    root.mkdir(exist_ok=True)
    for digest, entry in skills.items():
        path = root / digest[:16] / "skill.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(entry["text"], encoding="utf-8")
    if not report_only:
        from skillopt.envs.livemathematicianbench.adapter import LiveMathematicianBenchAdapter
        from ..skillopt.backend import backend_session
        from ..skillopt.livemath import _strict_rollout

        training, seed = settings["training"], int(settings["seed"])
        model_config = dict(settings["model_config"])
        model_config["optimizer_model"] = None  # target only; no optimizer calls
        adapter = LiveMathematicianBenchAdapter(
            split_dir=str(split_dir), split_mode="split_dir", seed=seed,
            workers=int(workers or training["workers"]), max_turns=1,
            exec_timeout=int(training["livemath_exec_timeout"]), shuffle_choices=True,
            use_theorem=False, use_sketch=False, max_completion_tokens=int(model_config["max_tokens"]))
        adapter.setup({})
        rollout = _strict_rollout(adapter.rollout)
        chosen = [digest for digest in sorted(skills, key=lambda digest: _priority(skills[digest]))
                  if only is None or only & set(skills[digest]["labels"])]
        if only is not None and not chosen:
            raise ValueError(f"no skill matches {sorted(only)}; labels: {[_label(e) for e in skills.values()]}")
        # Calls are cached under remeasure/calls; the operation names one
        # repetition, so every repetition draws fresh target samples.
        with backend_session(model_config, root, seed=seed) as backend:
            for rep in range(1, max(val_reps, test_reps) + 1):
                for digest in chosen:
                    for split, reps in (("val", val_reps), ("test", test_reps)):
                        if rep > reps:
                            continue
                        out_dir = _rep_dir(root, digest, split, rep)
                        done = out_dir / "results.jsonl"
                        if done.exists() and len(_read_jsonl(done)) == sizes[split]:
                            continue
                        print(f"[remeasure] rep {rep} {_label(skills[digest])} {split}", flush=True)
                        with backend.operation(f"remeasure/{digest[:16]}/{split}/rep{rep}"):
                            environment = adapter.build_eval_env(env_num=0, split=SPLITS[split], seed=seed)
                            rollout(environment, skills[digest]["text"], str(out_dir))
                        backend.check_errors()
                        report = summarize(run_dir, skills, decisions, sizes)
                        (root / "summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    report = summarize(run_dir, skills, decisions, sizes)
    (root / "summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--val-reps", type=int, default=5)
    parser.add_argument("--test-reps", type=int, default=3)
    parser.add_argument("--skills", help="Comma-separated labels to measure, e.g. v3,v4,s7,s8,s12 (default: all)")
    parser.add_argument("--workers", type=int, help="Concurrent target calls (default: the run's)")
    parser.add_argument("--report", action="store_true", help="Only summarize what has been measured")
    args = parser.parse_args(argv)
    only = {label.strip() for label in args.skills.split(",")} if args.skills else None
    report = remeasure(Path(args.run_dir), val_reps=args.val_reps, test_reps=args.test_reps, only=only,
                       workers=args.workers, report_only=args.report)
    print_report(report)


if __name__ == "__main__":
    main()
