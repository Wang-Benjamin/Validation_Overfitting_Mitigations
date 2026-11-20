"""Explicit skill-selection loop with fixed or per-epoch validation sampling.

Each epoch solves training problems with the current skill, asks the proposer
for candidates, scores every candidate on the same validation subset, and
accepts the best according to the acceptance rule (by default only if it is
strictly better). The test split is evaluated only when a candidate is accepted.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import time
from typing import Any, Callable, Iterator, Protocol, Sequence

from ..datasets.base import DatasetBundle, Example
from ..datasets.splits import _ids_hash, candidate_test_subset, training_subset, validation_subset
from ..evaluation.evaluate import evaluate_pass
from ..llm.client import lm_tokens, token_delta
from ..results.checkpoints import StageCheckpoint
from ..results.run_metrics import write_run_metrics
from ..results.store import RunStore
from ..utils.progress import progress
from .acceptance import GREEDY, AcceptanceRule
from .baseline import ensure_shared_baseline
from .error_tagging import build_error_table, render_error_table, training_feedback_records
from .evidence import training_error_dossier
from .feedback import summary_steps
from .proposer import _candidate_texts


class SolverProtocol(Protocol):
    def solve(self, task: str, skill: str, domain: str) -> str: ...


class ProposerProtocol(Protocol):
    def propose(
        self, skill: str, records: list[dict[str, Any]], count: int, domain: str
    ) -> list[str]: ...


@dataclass(frozen=True)
class RunSpec:
    model: str
    dataset: str
    seed: int
    validation_fraction: float
    epochs: int = 10
    candidate_count: int = 4
    train_examples: int | None = None
    train_sampling: str = "fixed"
    validation_sampling: str = "fixed"

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.candidate_count < 1:
            raise ValueError("epochs and candidate_count must be positive")
        if not 0 < self.validation_fraction <= 1:
            raise ValueError("validation_fraction must be in (0, 1]")
        if self.train_examples is not None and self.train_examples < 1:
            raise ValueError("train_examples must be positive")
        if self.train_sampling not in {"fixed", "per_epoch"}:
            raise ValueError("train_sampling must be 'fixed' or 'per_epoch'")
        if self.validation_sampling not in {"fixed", "per_epoch"}:
            raise ValueError("validation_sampling must be 'fixed' or 'per_epoch'")


# Wall clock for stage timings; tests replace it to make timings deterministic.
_clock = time.monotonic


class _StageMeter:
    """Wall time and LM tokens of each stage of one epoch, for its history event.

    Times cover only the work done by this process, so a stage resumed from a
    checkpoint shows less time. Tokens come from the counting LM of the
    solver or the proposer, and are None for models without a counter.
    """

    def __init__(self, solver: Any, proposer: Any, resumed: bool):
        self._owners = {"solver": solver, "proposer": proposer}
        self.timing: dict[str, Any] = {"resumed_from_checkpoint": resumed}
        self.tokens: dict[str, Any] = {}

    @contextmanager
    def stage(self, name: str, owner: str, *, repeated: bool = False) -> Iterator[None]:
        before = lm_tokens(self._owners[owner])
        started = _clock()
        yield
        elapsed = round(_clock() - started, 3)
        after = lm_tokens(self._owners[owner])
        tokens = token_delta(after, before) if before is not None and after is not None else None
        if repeated:
            self.timing.setdefault(name, []).append(elapsed)
            self.tokens.setdefault(name, []).append(tokens)
        else:
            self.timing[name] = elapsed
            self.tokens[name] = tokens


def _completed_epochs(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (event for event in history if event.get("record_type") == "epoch"),
        key=lambda event: int(event["epoch"]),
    )


def _record_extension(store: RunStore, spec: RunSpec, extend_epochs: int) -> int:
    """Record a request for ``extend_epochs`` extra epochs in total; return the recorded total."""

    if isinstance(extend_epochs, bool) or not isinstance(extend_epochs, int) or extend_epochs < 0:
        raise ValueError("extend_epochs must be a nonnegative integer")
    recorded = sum(
        int(event["added_epochs"]) for event in store.load_history() if event.get("record_type") == "epochs_extended"
    )
    if extend_epochs > recorded:
        store.append_event({
            "record_type": "epochs_extended",
            "added_epochs": extend_epochs - recorded,
            "configured_epochs": spec.epochs,
            "last_epoch": spec.epochs + extend_epochs,
        })
        progress(f"extending the run to {spec.epochs + extend_epochs} epochs ({extend_epochs} past the configured {spec.epochs})")
        return extend_epochs
    return recorded


def _open_checkpoint(store: RunStore, stage: str) -> StageCheckpoint:
    checkpoint = store.checkpoint(stage)
    if checkpoint.files():
        store.log_restart({"stage": stage, "checkpoint_files": checkpoint.files()})
        progress(f"{stage}: resuming from checkpoint {', '.join(checkpoint.files())}")
    return checkpoint


def _remove_finished_checkpoints(store: RunStore, baseline_done: bool, last_epoch: int) -> None:
    """Delete checkpoints of stages whose history event was written before a crash."""

    root = store.run_dir / "checkpoints"
    if not root.is_dir():
        return
    for directory in root.iterdir():
        name = directory.name
        if (name == "baseline" and baseline_done) or (
            name.startswith("epoch_") and int(name.removeprefix("epoch_")) <= last_epoch
        ):
            store.checkpoint(name).remove()


def _propose(
    proposer: ProposerProtocol,
    skill: str,
    records: list[dict[str, Any]],
    count: int,
    domain: str,
    checkpoint: StageCheckpoint,
    store: RunStore,
    epoch: int,
    meter: _StageMeter,
) -> list[str]:
    """Summarize then write candidates, resuming the summary from its checkpoint when supported.

    The final and intermediate summaries are saved under ``train/`` before the
    candidates are written.
    """

    if hasattr(proposer, "summarize") and hasattr(proposer, "write_candidates"):
        with meter.stage("summary", "proposer"):
            summary = proposer.summarize(skill, records, domain, state_path=checkpoint.summary_state)
        store.save_summary(epoch, summary, summary_steps(checkpoint.summary_state))
        dossier = training_error_dossier(records)
        store.save_training_evidence(epoch, dossier.text)
        prior_skills = store.prior_candidate_skills(epoch)
        progress(
            f"epoch {epoch}: candidate writer has {len(dossier.focus_ids)} sampled training errors "
            f"and {len(prior_skills)} prior skill texts to avoid"
        )
        with meter.stage("candidate_writing", "proposer"):
            checkpoint_options = (
                {"state_path": checkpoint.proposal_state}
                if getattr(proposer, "supports_proposal_checkpoint", False) else {}
            )
            candidates = proposer.write_candidates(
                skill, summary, count, domain,
                dossier=dossier, avoid_skills=prior_skills,
                **checkpoint_options,
            )
            if checkpoint_options:
                store.save_proposal_report(epoch, checkpoint.proposal_state)
            return candidates
    with meter.stage("summary_and_candidate_writing", "proposer"):
        return proposer.propose(skill, records, count, domain)


def _propose_targeted(
    proposer: Any,
    skill: str,
    examples: Sequence[Example],
    records: list[dict[str, Any]],
    count: int,
    domain: str,
    checkpoint: StageCheckpoint,
    store: RunStore,
    epoch: int,
    meter: _StageMeter,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Proposer protocol v3: tag wrong training answers, save the error table, write targeted candidates.

    ``examples`` are the epoch's training examples; the join refuses any other record.
    """

    feedback = training_feedback_records(examples, records)
    with meter.stage("error_tagging", "proposer"):
        tags = proposer.tag_errors(feedback, state_path=checkpoint.error_tags)
    table = build_error_table(feedback, tags, proposer.error_types)
    store.save_error_table(epoch, table, tags)
    store.save_summary(epoch, render_error_table(table), [])
    prior_skills = store.prior_candidate_skills(epoch)
    progress(
        f"epoch {epoch}: {table['incorrect']} wrong training answers tagged; writing candidates for the "
        f"most frequent error types, avoiding {len(prior_skills)} prior skill texts"
    )
    with meter.stage("candidate_writing", "proposer"):
        candidates, metadata = proposer.write_candidates(
            skill, table, feedback, tags, count, domain,
            avoid_skills=prior_skills, state_path=checkpoint.proposal_state,
        )
    if checkpoint.proposal_state.exists():
        store.save_proposal_report(epoch, checkpoint.proposal_state)
    return candidates, metadata


def run_experiment(
    bundle: DatasetBundle,
    *,
    solver: SolverProtocol,
    proposer: ProposerProtocol,
    store: RunStore,
    spec: RunSpec,
    extend_epochs: int = 0,
    after_epoch: Callable[[RunStore], None] | None = None,
    acceptance: AcceptanceRule = GREEDY,
    candidate_test_examples: int | str = 0,
) -> dict[str, Any]:
    """Run or resume one model–dataset–seed–validation-size experiment.

    This function does not use validation or test records as proposer input.
    Infrastructure failures stop the run. Candidate slots that exhaust their
    quality retries are skipped; an epoch with no valid candidates keeps the
    incumbent. Every stage keeps a checkpoint (answers,
    summary state, candidates), so a restart continues where it stopped and
    the history equals that of an uninterrupted run.

    ``extend_epochs`` lets the run continue past ``spec.epochs``: it is the
    total number of extra epochs wanted, recorded as ``epochs_extended``
    events, so repeating the same request adds nothing. The run stops after
    ``spec.epochs`` plus all recorded extensions.

    The empty-skill baseline is scored on this run's selected validation
    subset and the full test split into the run folder's ``baseline/``.
    After the baseline and after every epoch the
    metric files are rewritten and ``after_epoch`` (e.g. plotting) runs.

    With ``candidate_test_examples`` (a count or ``"all"``), every candidate is
    also scored on a fixed, level-stratified test subset. Those scores are
    recorded in the candidate events for analysis and never reach the
    acceptance rule; an accepted candidate's subset answers are reused for
    its full test pass.
    """

    if spec.dataset != bundle.name:
        raise ValueError(f"Run expects {spec.dataset!r}, got {bundle.name!r}")
    if not bundle.train or not bundle.validation or not bundle.test:
        raise ValueError("Dataset must have nonempty train, validation, and test splits")
    selected_val = validation_subset(bundle.validation, spec.validation_fraction, spec.seed)
    test_subset = candidate_test_subset(
        bundle.test, candidate_test_examples, int(bundle.metadata.get("split_seed", 0))
    )
    manifest = {
        "model": spec.model,
        "dataset": spec.dataset,
        "dataset_revision": bundle.revision,
        "seed": spec.seed,
        "validation_fraction": spec.validation_fraction,
        "validation_size": len(selected_val),
        "selected_validation_ids_sha256": _ids_hash(selected_val),
        "selected_validation_ids": [example.id for example in selected_val],
        "split_ids": {name: list(ids) for name, ids in bundle.split_ids.items()},
        "split_hashes": bundle.split_hashes,
        "dataset_metadata": dict(bundle.metadata),
        "epochs": spec.epochs,
        "candidate_count": spec.candidate_count,
        "starting_skill": "empty",
        "baseline_scope": "selected_validation",
    }
    if spec.train_examples is not None:
        # Recorded only when sampling is on, so existing full-split runs resume unchanged.
        manifest["train_sampling"] = {
            "examples_per_epoch": min(spec.train_examples, len(bundle.train)),
            "mode": spec.train_sampling,
            "pool_size": len(bundle.train),
        }
    rotate_validation = spec.validation_sampling == "per_epoch"
    if rotate_validation:
        manifest["validation_sampling"] = spec.validation_sampling
    store.save_manifest(manifest)
    history = store.load_history()
    if not history:
        recovered_baseline = store.load_baseline()
        if recovered_baseline is not None:
            # The process may have stopped after the atomic baseline artifact
            # was written but before its history event was appended.
            store.append_event(recovered_baseline)
            history = [recovered_baseline]
    baselines = [event for event in history if event.get("record_type") == "baseline"]
    if len(baselines) > 1:
        raise RuntimeError("Run history has more than one baseline")
    completed = _completed_epochs(history)
    _remove_finished_checkpoints(store, bool(baselines), int(completed[-1]["epoch"]) if completed else 0)

    if baselines:
        baseline = baselines[0]
        baseline_val_accuracy = float(baseline["validation_accuracy"])
        baseline_test_accuracy = float(baseline["test_accuracy"])
        if completed:
            latest = completed[-1]
            expected_epochs = list(range(1, int(latest["epoch"]) + 1))
            if [int(event["epoch"]) for event in completed] != expected_epochs:
                raise RuntimeError("Run history has missing or duplicate completed epochs")
            skill_version = int(latest["skill_version"])
            current_skill = store.load_skill(skill_version)
            val_accuracy = float(latest["validation_accuracy"])
            test_accuracy = float(latest["test_accuracy"])
            cumulative_val_evals = int(latest["cumulative_validation_evaluations"])
            far_numerator = int(latest["far_numerator"])
            far_denominator = int(latest["far_denominator"])
            first_epoch = int(latest["epoch"]) + 1
        else:
            skill_version = 0
            current_skill = store.load_skill(0)
            val_accuracy = float(baseline["validation_accuracy"])
            test_accuracy = float(baseline["test_accuracy"])
            cumulative_val_evals = int(baseline["cumulative_validation_evaluations"])
            far_numerator = far_denominator = 0
            first_epoch = 1
    else:
        if history:
            raise RuntimeError("Run history contains events but no baseline")
        current_skill = ""
        skill_version = 0
        store.save_skill(skill_version, current_skill)
        baseline = ensure_shared_baseline(
            store.run_dir / "baseline", bundle, solver=solver, model=spec.model, seed=spec.seed,
            validation_examples=selected_val,
        )
        val_accuracy = baseline.validation_accuracy(selected_val)
        test_accuracy = baseline.test_accuracy
        cumulative_val_evals = len(selected_val)
        baseline_event = {
            "record_type": "baseline",
            "epoch": 0,
            "model": spec.model,
            "dataset": spec.dataset,
            "seed": spec.seed,
            "validation_fraction": spec.validation_fraction,
            "validation_size": len(selected_val),
            "skill_version": 0,
            "train_accuracy": None,
            "validation_accuracy": val_accuracy,
            "test_accuracy": test_accuracy,
            "cumulative_validation_evaluations": cumulative_val_evals,
            "far_numerator": 0,
            "far_denominator": 0,
            "far_rate": None,
            # Keep the historical reference key so older result readers work.
            "shared_baseline": baseline.reference(store.run_dir),
        }
        store.save_baseline(baseline_event)
        store.append_event(baseline_event)
        write_run_metrics(store)
        progress(f"baseline: validation {val_accuracy:.2%} on the selected questions, test {test_accuracy:.2%}")
        far_numerator = far_denominator = 0
        first_epoch = 1
        baseline_val_accuracy = val_accuracy
        baseline_test_accuracy = test_accuracy

    last_epoch = spec.epochs + _record_extension(store, spec, extend_epochs)
    for epoch in range(first_epoch, last_epoch + 1):
        checkpoint = _open_checkpoint(store, f"epoch_{epoch:03d}")
        pre_skill_version = skill_version
        pre_test_accuracy = test_accuracy
        epoch_train = training_subset(
            bundle.train, spec.train_examples, seed=spec.seed, epoch=epoch, mode=spec.train_sampling
        )
        progress(
            f"epoch {epoch}/{last_epoch}: solving {len(epoch_train)} training problems; "
            f"last recorded validation {val_accuracy:.2%}, test {test_accuracy:.2%}"
        )
        meter = _StageMeter(solver, proposer, resumed=bool(checkpoint.files()))
        if rotate_validation:
            selected_val = validation_subset(
                bundle.validation, spec.validation_fraction,
                f"validation-sample:{spec.seed}:epoch:{epoch}",
            )
            with meter.stage("incumbent_validation", "solver"):
                val_accuracy, _ = evaluate_pass(
                    selected_val, solver=solver, skill=current_skill,
                    answer_log=checkpoint.answers("incumbent_validation"),
                )
            cumulative_val_evals += len(selected_val)
        pre_val_accuracy = val_accuracy
        with meter.stage("train_solve", "solver"):
            train_accuracy, train_records = evaluate_pass(
                epoch_train, solver=solver, skill=current_skill, answer_log=checkpoint.answers("train")
            )
        store.save_predictions("train", epoch, train_records)
        candidates = checkpoint.load_candidates()
        candidate_metadata = checkpoint.load_candidate_metadata()
        if candidates is None:
            if getattr(proposer, "protocol", None) == "v3":
                progress(
                    f"epoch {epoch}: training accuracy {train_accuracy:.2%}; tagging wrong answers, "
                    f"then writing up to {spec.candidate_count} targeted candidate skills"
                )
                proposed, candidate_metadata = _propose_targeted(
                    proposer, current_skill, epoch_train, train_records, spec.candidate_count, bundle.name,
                    checkpoint, store, epoch, meter,
                )
            else:
                progress(
                    f"epoch {epoch}: training accuracy {train_accuracy:.2%}; summarizing feedback, "
                    f"then writing {spec.candidate_count} candidate skills"
                )
                proposed = _propose(
                    proposer, current_skill, train_records, spec.candidate_count, bundle.name,
                    checkpoint, store, epoch, meter,
                )
            candidates = _candidate_texts(proposed, spec.candidate_count)
            # Saved before scoring: the proposer samples, so regenerating after
            # a restart would give different candidates.
            checkpoint.save_candidates(candidates, candidate_metadata)
        else:
            candidates = _candidate_texts(candidates, spec.candidate_count)
            progress(f"epoch {epoch}: reusing the {len(candidates)} saved candidate skills")

        candidate_scores: list[float] = []
        subset_answers: dict[int, dict[str, str]] = {}
        for index, candidate_skill in enumerate(candidates):
            progress(
                f"epoch {epoch}: scoring candidate {index + 1}/{len(candidates)} "
                f"on {len(selected_val)} validation problems"
            )
            with meter.stage("candidates", "solver", repeated=True):
                candidate_score, candidate_records = evaluate_pass(
                    selected_val,
                    solver=solver,
                    skill=candidate_skill,
                    answer_log=checkpoint.answers(f"candidate_{index:02d}"),
                )
            progress(
                f"epoch {epoch}: candidate {index + 1} validation {candidate_score:.2%} "
                f"(to beat: {val_accuracy:.2%})"
            )
            # Each (candidate, question) pair counts once, however often the
            # epoch was interrupted.
            cumulative_val_evals += len(selected_val)
            metadata: dict[str, Any] = {"incumbent_skill_version": pre_skill_version}
            if candidate_metadata is not None:
                # v3: the error type (and approach) this candidate's section targets.
                metadata.update(candidate_metadata[index])
            if test_subset:
                # Recorded for analysis only; the acceptance rule never sees it.
                with meter.stage("candidate_tests", "solver", repeated=True):
                    subset_score, subset_records = evaluate_pass(
                        test_subset,
                        solver=solver,
                        skill=candidate_skill,
                        answer_log=checkpoint.answers(f"candidate_{index:02d}_test"),
                    )
                subset_answers[index] = {record["id"]: record["answer"] for record in subset_records}
                subset_path = store.save_predictions("test", epoch, subset_records, candidate_index=index)
                metadata.update(
                    test_subset_accuracy=subset_score,
                    test_subset_size=len(test_subset),
                    test_subset_predictions_path=subset_path.relative_to(store.run_dir).as_posix(),
                )
            store.save_candidate(
                epoch,
                index,
                candidate_skill,
                candidate_score,
                predictions=candidate_records,
                metadata=metadata,
            )
            candidate_scores.append(candidate_score)

        # The rule sees validation accuracies only.
        if candidate_scores:
            decision = acceptance.decide(candidate_scores, val_accuracy)
            best_index, accepted = decision.best_index, decision.accepted
        else:
            best_index, accepted = None, False
            progress(f"epoch {epoch}: no valid candidates; retaining the current skill and advancing")
        if accepted:
            candidate_skill = candidates[best_index]
            reused = subset_answers.get(best_index, {})
            progress(
                f"epoch {epoch}: accepted candidate {best_index + 1}; "
                f"scoring {len(bundle.test) - len(reused)} test problems ({len(reused)} reused from its test subset)"
            )
            with meter.stage("test", "solver"):
                next_test_accuracy, test_records = evaluate_pass(
                    bundle.test, solver=solver, skill=candidate_skill, answer_log=checkpoint.answers("test"),
                    reuse=reused,
                )
            skill_version += 1
            store.save_skill(skill_version, candidate_skill)
            store.save_predictions("test", epoch, test_records)
            current_skill = candidate_skill
            val_accuracy = candidate_scores[best_index]
            test_accuracy = next_test_accuracy
            far_denominator += 1
            if test_accuracy <= pre_test_accuracy:
                far_numerator += 1

        event = {
            "record_type": "epoch",
            "epoch": epoch,
            "model": spec.model,
            "dataset": spec.dataset,
            "seed": spec.seed,
            "validation_fraction": spec.validation_fraction,
            "validation_size": len(selected_val),
            "pre_skill_version": pre_skill_version,
            "skill_version": skill_version,
            "train_accuracy": train_accuracy,
            "validation_accuracy": val_accuracy,
            "test_accuracy": test_accuracy,
            "candidate_validation_accuracies": candidate_scores,
            "accepted": accepted,
            "selected_candidate": best_index,
            "accepted_candidate": best_index if accepted else None,
            "test_evaluated": accepted,
            "validation_delta": val_accuracy - pre_val_accuracy,
            "test_delta": test_accuracy - pre_test_accuracy if accepted else None,
            "validation_gain": val_accuracy - baseline_val_accuracy,
            "test_gain": test_accuracy - baseline_test_accuracy,
            "cumulative_validation_evaluations": cumulative_val_evals,
            "far_numerator": far_numerator,
            "far_denominator": far_denominator,
            "far_rate": far_numerator / far_denominator if far_denominator else None,
        }
        if rotate_validation:
            event["selected_validation_ids"] = [example.id for example in selected_val]
            event["pre_validation_accuracy"] = pre_val_accuracy
        # Per-stage wall time and LM tokens; they differ between otherwise equal runs.
        event["timing_s"] = meter.timing
        event["lm_tokens"] = meter.tokens
        if len(candidates) < spec.candidate_count:
            event.update(
                candidate_count_requested=spec.candidate_count,
                candidate_count_valid=len(candidates),
                candidate_count_skipped=spec.candidate_count - len(candidates),
                proposal_status="partial" if candidates else "no_valid_candidates",
            )
        if spec.train_examples is not None:
            event["train_size"] = len(epoch_train)
            event["train_ids_sha256"] = _ids_hash(epoch_train)
        store.append_event(event)
        checkpoint.remove()
        write_run_metrics(store)
        if after_epoch is not None:
            after_epoch(store)
        progress(
            f"epoch {epoch} done: validation {val_accuracy:.2%}, test {test_accuracy:.2%} "
            f"({'accepted a new skill' if accepted else 'kept the previous skill'})"
        )

    return {
        "model": spec.model,
        "dataset": spec.dataset,
        "seed": spec.seed,
        "validation_fraction": spec.validation_fraction,
        "completed_epochs": last_epoch,
        "skill_version": skill_version,
        "validation_accuracy": val_accuracy,
        "test_accuracy": test_accuracy,
        "far_numerator": far_numerator,
        "far_denominator": far_denominator,
        "far_rate": far_numerator / far_denominator if far_denominator else None,
    }
