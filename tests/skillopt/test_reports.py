import csv
import json
from pathlib import Path

import pytest

from validation_overfitting.skillopt.recovery import LEGACY_RECOVERY_RECORD, PREVIOUS_RECOVERY_RECORD, OPTIMIZER_RECOVERY_VERSION, RECOVERY_RECORD
from validation_overfitting.skillopt.reports import (
    aggregate_directory, event_rows, plot_directory, plot_run, run_summary, write_metrics,
)


def make_run(root: Path, *, seed=0, fraction=0.25, events=None, epoch_end=False):
    run = root / "harp" / "skillopt" / "qwen" / f"val_{round(fraction * 10000)}" / f"seed_{seed}"
    (run / "metrics").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({
        "engine": "skillopt", "dataset": "harp", "model": "qwen", "seed": seed,
        "validation_fraction": fraction, "initial_epochs": 8,
        **({"test_evaluation_schedule": "epoch_end"} if epoch_end else {}),
    }))
    (run / "training_plan.json").write_text(json.dumps({"initial_epochs": 8, "target_epochs": 16, "extensions": [{"additional_epochs": 8}]}))
    rows = [dict(record_type="baseline", event_id="baseline", epoch=0, step=0,
                 skill_version=0, validation_accuracy=0.2, test_accuracy=0.3)]
    rows.extend(events or [])
    (run / "metrics" / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return run


def update(event_id, *, epoch=1, step=1, accepted=True, validation=0.4, test=0.3,
           validation_delta=0.2, test_delta=0.0):
    return dict(record_type="update", event_id=event_id, epoch=epoch, step=step,
                accepted=accepted, skill_version=1, train_accuracy=0.25,
                candidate_validation_accuracy=validation, validation_accuracy=validation,
                test_accuracy=test, validation_delta=validation_delta, test_delta=test_delta)


def test_rejections_and_pending_measurements_do_not_inflate_far(tmp_path):
    first = update("fast-1")
    rejected = update("rejected", accepted=False, validation=0.4, test_delta=None)
    rejected["candidate_validation_accuracy"] = 0.1
    pending = update("slow-pending", validation=0.5, test=None, test_delta=None)
    pending["update_type"] = "slow"
    run = make_run(tmp_path, events=[first, rejected, pending])
    write_metrics(run)
    rows = event_rows(run)
    assert [row["far_denominator"] for row in rows] == [0, 1, 1, 1]
    assert rows[0]["far_rate"] is None
    assert rows[-1]["far_rate"] == 1.0
    summary = run_summary(run)
    assert summary["accepted_updates"] == 2
    assert summary["measured_accepted_updates"] == 1
    assert summary["pending_test_evaluations"] == 1
    assert summary["final_test_accuracy"] is None
    assert summary["gain_gap"] is None
    with (run / "metrics" / "steps.csv").open() as stream:
        steps = list(csv.DictReader(stream))
    assert steps[1]["validation_accuracy"] == "0.4"
    assert steps[1]["candidate_validation_accuracy"] == "0.1"
    assert steps[-1]["test_accuracy"] == ""


def test_far_counts_each_fast_and_slow_acceptance_within_an_epoch(tmp_path):
    fast = update("fast", validation=0.4, test=0.4, test_delta=0.1)
    slow = update("slow", validation=0.5, test=0.35, validation_delta=0.1, test_delta=-0.05)
    slow["update_type"] = "slow"
    end = dict(record_type="epoch", event_id="epoch-1", epoch=1, step=1,
               train_accuracy=0.37, validation_accuracy=0.5, test_accuracy=0.35, skill_version=2)
    run = make_run(tmp_path, events=[fast, slow, end])
    summary = run_summary(run)
    assert summary["far_numerator"] == 1
    assert summary["far_denominator"] == 2
    assert summary["far_rate"] == 0.5
    assert summary["completed_epochs"] == 1
    assert summary["initial_epochs"] == 8
    assert summary["target_epochs"] == 16
    assert summary["status"] == "partial"
    assert summary["gain_gap"] == pytest.approx(0.25)
    assert [row["update_index"] for row in event_rows(run)] == [0, 1, 2, 2]
    write_metrics(run)
    with (run / "metrics" / "epochs.csv").open() as stream:
        epochs = list(csv.DictReader(stream))
    assert len(epochs) == 2
    assert epochs[-1]["train_accuracy"] == "0.37"


def test_baseline_zero_scores_and_no_acceptances_are_defined(tmp_path):
    run = make_run(tmp_path)
    path = run / "metrics" / "events.jsonl"
    path.write_text(json.dumps(dict(record_type="baseline", event_id="baseline", epoch=0,
                                    validation_accuracy=0.0, test_accuracy=0.0)) + "\n")
    summary = run_summary(run)
    assert summary["final_validation_accuracy"] == 0
    assert summary["gain_gap"] == 0
    assert summary["far_rate"] is None
    assert summary["far_denominator"] == 0
    assert len(plot_run(run)) == 4
    assert all(path.stat().st_size > 0 for path in (run / "plots").glob("*.png"))


def test_aggregation_is_seed_aware_and_reports_partial_budgets(tmp_path):
    make_run(tmp_path, seed=0, events=[update("accept", test=0.4, test_delta=0.1)])
    make_run(tmp_path, seed=1, events=[update("accept", test=0.3, test_delta=0)])
    paths = aggregate_directory(tmp_path)
    report = json.loads(next(path for path in paths if path.name == "aggregate.json").read_text())
    fraction = report["fractions"]["0.25"]
    assert fraction["seeds"] == [0, 1]
    assert fraction["completed_runs"] == 0
    assert fraction["far_pooled"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert fraction["metrics"]["final_test_accuracy"]["mean"] == pytest.approx(0.35)
    assert fraction["metrics"]["final_test_accuracy"]["std"] == pytest.approx(0.1 / 2**0.5)
    assert fraction["runs"][0]["target_epochs"] == 16
    assert len(plot_directory(tmp_path)) == 17  # 2 × (3 CSV/JSON + 4 plots) + 3 comparisons


def test_completed_epoch_extensions_are_reported_from_saved_target(tmp_path):
    run = make_run(tmp_path, events=[dict(record_type="epoch", event_id="epoch-16", epoch=16,
                                          validation_accuracy=0.2, test_accuracy=0.3)])
    assert run_summary(run)["status"] == "complete"
    plan = run / "training_plan.json"
    plan.write_text(json.dumps({"initial_epochs": 8, "target_epochs": 24}))
    assert run_summary(run)["status"] == "partial"
    assert run_summary(run)["completed_epochs"] == 16


def test_corrupt_event_stream_and_duplicate_ids_fail_explicitly(tmp_path):
    run = make_run(tmp_path, events=[update("duplicate"), update("duplicate")])
    with pytest.raises(ValueError, match="Duplicate SkillOpt event_id"):
        write_metrics(run)
    (run / "metrics" / "events.jsonl").write_text('{"record_type":')
    with pytest.raises(ValueError, match="Invalid JSON"):
        write_metrics(run)


def test_epoch_far_counts_one_retained_skill_and_skips_unchanged_or_pending_epochs(tmp_path):
    first = update("fast", test=None, test_delta=None)
    second = update("slow", validation=0.5, test=None, test_delta=None)
    first_epoch = dict(record_type="epoch", event_id="epoch-1", epoch=1, step=2,
                       accepted=True, accepted_update_count=2, measurement_complete=True,
                       validation_accuracy=0.5, test_accuracy=0.4, validation_delta=0.3, test_delta=0.1)
    unchanged = dict(first_epoch, event_id="epoch-2", epoch=2, accepted=False,
                     accepted_update_count=0, test_delta=None, validation_delta=None, test_reused=True)
    pending = dict(first_epoch, event_id="epoch-3", epoch=3, measurement_complete=False,
                   test_accuracy=None, test_delta=None, validation_accuracy=0.6)
    run = make_run(tmp_path, epoch_end=True, events=[first, second, first_epoch, unchanged, pending])
    summary = run_summary(run)
    assert summary["far_unit"] == "epoch"
    assert summary["accepted_updates"] == 2
    assert summary["changed_epochs"] == 2
    assert summary["measured_changed_epochs"] == summary["far_denominator"] == 1
    assert summary["far_numerator"] == 0
    assert summary["pending_test_evaluations"] == 1
    assert summary["completed_epochs"] == 2
    assert summary["final_test_accuracy"] is None
    assert summary["last_measured_test_accuracy"] == 0.4
    assert [row["far_denominator"] for row in event_rows(run)] == [0, 0, 0, 1, 1, 1]
    paths = plot_run(run)
    assert len(paths) == 4
    assert "far_vs_epoch.png" in {path.name for path in paths}
    write_metrics(run)
    with (run / "metrics" / "epochs.csv").open() as stream:
        epochs = list(csv.DictReader(stream))
    assert epochs[2]["test_reused"] == "True"
    assert epochs[3]["test_accuracy"] == ""


def test_legacy_and_epoch_far_are_aggregated_separately(tmp_path):
    make_run(tmp_path, seed=0, events=[update("legacy")])
    end = dict(record_type="epoch", event_id="epoch-1", epoch=1, accepted=True,
               measurement_complete=True, validation_accuracy=0.5, test_accuracy=0.4,
               validation_delta=0.3, test_delta=0.1)
    make_run(tmp_path, seed=1, epoch_end=True, events=[end])
    paths = aggregate_directory(tmp_path)
    reports = [json.loads(path.read_text()) for path in paths if path.name == "aggregate.json"]
    assert {report["far_unit"] for report in reports} == {"update", "epoch"}
    assert len(reports) == 2
    assert all(len(report["fractions"]["0.25"]["runs"]) == 1 for report in reports)
    assert {path.parent.name for path in paths} == {"far_per_update", "far_per_epoch"}


def test_proposal_statistics_exclude_skips_and_keep_fast_slow_separate(tmp_path):
    accepted = dict(update("accept", test=None, test_delta=None), update_type="fast", action="accept_new_best",
                    previous_validation_accuracy=0.2, candidate_validation_delta=0.2, candidate_hash="a")
    tied = dict(update("tie", accepted=False), update_type="fast", action="reject",
                candidate_validation_delta=0, validation_cache_hit=True, candidate_hash="a", candidate_repeated=True)
    worse = dict(update("worse", accepted=False), update_type="fast", action="reject", candidate_validation_delta=-0.1)
    skip = dict(update("skip", accepted=False), update_type="fast", action="skip_no_patches", candidate_validation_accuracy=None)
    slow = dict(update("slow", accepted=False), update_type="slow", action="reject", candidate_validation_delta=-0.2)
    run = make_run(tmp_path, epoch_end=True, events=[accepted, tied, worse, skip, slow])
    summary = run_summary(run)
    stats = summary["proposal_outcomes"]
    assert stats["all"]["accepted"] == 1 and stats["all"]["rejected"] == 3
    assert stats["all"]["tied"] == 1 and stats["all"]["worse"] == 2
    assert stats["all"]["skipped"] == 1
    assert stats["all"]["acceptance_rate"] == summary["acceptance_rate"] == 0.25
    assert stats["fast"]["acceptance_rate"] == pytest.approx(1 / 3)
    assert stats["slow"]["acceptance_rate"] == 0
    assert stats["all"]["cached_candidates"] == stats["all"]["repeated_candidates"] == 1
    write_metrics(run)
    with (run / "metrics" / "steps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[2]["candidate_validation_delta"] == "-0.1"
    assert rows[3]["action"] == "skip_no_patches"


def test_same_far_unit_different_protocols_never_pool_or_share_comparison_plots(tmp_path):
    for seed, protocol in enumerate(["harp_skillopt_v2_epoch_end", "harp_skillopt_v3_text_integrity"]):
        run = make_run(tmp_path, seed=seed, epoch_end=True, events=[dict(
            record_type="epoch", event_id="epoch-1", epoch=1, measurement_complete=True,
            accepted=True, validation_accuracy=0.4, test_accuracy=0.3, validation_delta=0.2, test_delta=0)])
        settings = json.loads((run / "config.json").read_text())
        (run / "config.json").write_text(json.dumps({**settings, "protocol": protocol}))
    paths = aggregate_directory(tmp_path)
    aggregate = [json.loads(path.read_text()) for path in paths if path.name == "aggregate.json"]
    assert len(aggregate) == 2
    assert {row["protocol"] for row in aggregate} == {"harp_skillopt_v2_epoch_end", "harp_skillopt_v3_text_integrity"}
    assert all(len(row["fractions"]["0.25"]["runs"]) == 1 for row in aggregate)
    plots = plot_directory(tmp_path)
    comparisons = [path for path in plots if path.name.startswith("gain_gap_by_fraction")]
    assert len(comparisons) == 2 and comparisons[0].parent != comparisons[1].parent


def test_recovery_modes_and_continuation_points_are_separate_experimental_conditions(tmp_path):
    for seed, mode in enumerate(["historical", "from_start", 3, 14]):
        run = make_run(tmp_path, seed=seed, epoch_end=True, events=[dict(
            record_type="epoch", event_id="epoch-1", epoch=1, measurement_complete=True,
            accepted=True, validation_accuracy=0.4, test_accuracy=0.3, validation_delta=0.2, test_delta=0)])
        settings = json.loads((run / "config.json").read_text())
        settings["protocol"] = "harp_skillopt_v3_text_integrity"
        if mode == "from_start":
            settings["optimizer_recovery_version"] = OPTIMIZER_RECOVERY_VERSION
        elif isinstance(mode, int):
            (run / RECOVERY_RECORD).write_text(json.dumps({
                "optimizer_recovery_version": OPTIMIZER_RECOVERY_VERSION, "adopted_after_step": mode}))
        (run / "config.json").write_text(json.dumps(settings))
    aggregate = [json.loads(path.read_text()) for path in aggregate_directory(tmp_path) if path.name == "aggregate.json"]
    assert len(aggregate) == 4
    assert len({row["protocol"] for row in aggregate}) == 4
    assert all(len(row["fractions"]["0.25"]["runs"]) == 1 for row in aggregate)
    plots = [path for path in plot_directory(tmp_path) if path.name.startswith("gain_gap_by_fraction")]
    assert len(plots) == 4 and len({path.parent for path in plots}) == 4


def test_recovery_policy_history_is_preserved_and_separated(tmp_path):
    for seed, first_step in enumerate([14, 20]):
        run = make_run(tmp_path, seed=seed, epoch_end=True)
        settings = json.loads((run / "config.json").read_text())
        settings["protocol"] = "harp_skillopt_v3_text_integrity"
        (run / "config.json").write_text(json.dumps(settings))
        (run / LEGACY_RECOVERY_RECORD).write_text(json.dumps({
            "optimizer_recovery_version": "error_aware_regeneration_v1", "adopted_after_step": first_step}))
        before = run_summary(run)
        assert before["optimizer_recovery_version"] == "error_aware_regeneration_v1"
        (run / RECOVERY_RECORD).write_text(json.dumps({
            "optimizer_recovery_version": OPTIMIZER_RECOVERY_VERSION, "adopted_after_step": 27}))
        summary = run_summary(run)
        assert len(summary["optimizer_recovery_history"]) == 2
        assert summary["protocol"].endswith("continued_after_step_27")
        assert f"continued_after_step_{first_step}" in summary["protocol"]
    summaries = [json.loads(path.read_text()) for path in aggregate_directory(tmp_path) if path.name == "aggregate.json"]
    assert len(summaries) == 2


def test_all_three_recovery_versions_remain_visible(tmp_path):
    run = make_run(tmp_path)
    for name, version, step in [
        (LEGACY_RECOVERY_RECORD, "error_aware_regeneration_v1", 14),
        (PREVIOUS_RECOVERY_RECORD, "error_aware_regeneration_v2_json_diagnostics", 27),
        (RECOVERY_RECORD, OPTIMIZER_RECOVERY_VERSION, 28),
    ]:
        (run / name).write_text(json.dumps({"optimizer_recovery_version": version, "adopted_after_step": step}))
    summary = run_summary(run)
    assert len(summary["optimizer_recovery_history"]) == 3
    assert "continued_after_step_27" in summary["protocol"]
    assert summary["protocol"].endswith("continued_after_step_28")


def test_completion_recovery_continuations_are_distinct_and_visible_in_audit(tmp_path):
    from validation_overfitting.skillopt.audit import audit_path
    from validation_overfitting.skillopt.recovery import COMPLETION_RECOVERY_RECORD, COMPLETION_RECOVERY_VERSION
    protocols = []
    for seed, mode in enumerate(("historical", "from_start", "continued")):
        run = make_run(tmp_path, seed=seed, epoch_end=True)
        settings = json.loads((run / "config.json").read_text())
        if mode == "from_start":
            settings["optimizer_completion_recovery_version"] = COMPLETION_RECOVERY_VERSION
        if mode == "continued":
            (run / COMPLETION_RECOVERY_RECORD).write_text(json.dumps({
                "optimizer_completion_recovery_version": COMPLETION_RECOVERY_VERSION,
                "adopted_after_step": 30, "adopted_after_epoch": 5,
            }))
        (run / "config.json").write_text(json.dumps(settings))
        summary = run_summary(run)
        assert summary["optimizer_completion_recovery_mode"] == (None if mode == "historical" else mode)
        assert audit_path(run)["effective_protocol"] == summary["protocol"]
        protocols.append(summary["protocol"])
    assert len(set(protocols)) == 3
