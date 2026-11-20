"""Audit saved subset-rotation artifacts without model calls or regrading."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from random import Random


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(run: Path) -> dict:
    errors = []
    checked_files = set()
    missing_answers = {}

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    def predictions(relative: str, expected_ids: set[str]) -> list[dict]:
        path = run / relative
        rows = read_rows(path)
        ids = [row['id'] for row in rows]
        check(len(ids) == len(set(ids)), f'{relative}: duplicate IDs')
        check(set(ids) == expected_ids, f'{relative}: unexpected question set')
        check(all(type(row.get('correct')) is bool for row in rows), f'{relative}: invalid correctness')
        check(all(isinstance(row.get('answer'), str) for row in rows), f'{relative}: invalid answer')
        checked_files.add(relative)
        count = sum(row['answer'].rsplit('\n\n[[ final answer ]]\n', 1)[-1].strip() == 'No final answer' for row in rows)
        check(all(not row['correct'] for row in rows if row['answer'].rsplit('\n\n[[ final answer ]]\n', 1)[-1].strip() == 'No final answer'), f'{relative}: missing final answer graded correct')
        if count:
            missing_answers[relative] = count
        return rows

    def accuracy(rows: list[dict]) -> float:
        return sum(row['correct'] for row in rows) / len(rows)

    def equal(actual: float, expected: float, message: str) -> None:
        check(math.isclose(actual, expected, abs_tol=1e-12), message)

    config = json.loads((run / 'config.json').read_text())
    manifest = json.loads((run / 'manifest.json').read_text())
    history = read_rows(run / 'metrics/history.jsonl')
    summary = json.loads((run / 'metrics/run_summary.json').read_text())
    baseline = [row for row in history if row['record_type'] == 'baseline']
    epochs = [row for row in history if row['record_type'] == 'epoch']
    candidates = [row for row in history if row['record_type'] == 'candidate']
    check(len(baseline) == 1, 'Expected one baseline event')
    check([row['epoch'] for row in epochs] == list(range(1, config['epochs'] + 1)), 'Epoch sequence incomplete or duplicated')
    check(config['validation_sampling'] == 'per_epoch', 'Rotation disabled in config')
    pools = {name: set(ids) for name, ids in manifest['split_ids'].items()}
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        check(pools[left].isdisjoint(pools[right]), f'Split overlap: {left}/{right}')
    for name, ids in pools.items():
        check(len(ids) == len(manifest['split_ids'][name]), f'{name}: duplicate IDs in manifest')
    selected_digest = hashlib.sha256(json.dumps(sorted(manifest['selected_validation_ids']), separators=(',', ':')).encode()).hexdigest()
    check(selected_digest == manifest['selected_validation_ids_sha256'], 'Baseline validation ID hash differs')
    previous_test = predictions('baseline/test.jsonl', pools['test'])
    equal(accuracy(previous_test), baseline[0]['test_accuracy'], 'Baseline test score differs')
    base_val = predictions('baseline/validation.jsonl', set(manifest['selected_validation_ids']))
    equal(accuracy(base_val), baseline[0]['validation_accuracy'], 'Baseline validation score differs')
    far = accepted_count = 0
    cumulative = len(base_val)
    previous_sample = None
    seen_validation = set()
    overlaps = []
    epoch_table = []
    subset_ids = None
    for event in epochs:
        epoch = event['epoch']
        sample = sorted(pools['validation'])
        Random(f"validation-sample:{config['seed']}:epoch:{epoch}").shuffle(sample)
        sample = sample[:max(1, math.ceil(len(sample) * config['validation_fraction']))]
        check(sample == event['selected_validation_ids'], f'Epoch {epoch}: sample differs from seeded algorithm')
        if previous_sample is not None:
            overlaps.append(len(set(sample) & previous_sample))
        previous_sample = set(sample)
        seen_validation.update(sample)
        epoch_candidates = [row for row in candidates if row['epoch'] == epoch]
        check([row['candidate_index'] for row in epoch_candidates] == list(range(len(epoch_candidates))), f'Epoch {epoch}: duplicate/missing candidate event')
        check(len(epoch_candidates) == len(event['candidate_validation_accuracies']), f'Epoch {epoch}: candidate count differs')
        subset_records = {}
        for index, candidate in enumerate(epoch_candidates):
            stem = f'epoch_{epoch:03d}_candidate_{index:02d}.jsonl'
            rows = predictions('validation/' + stem, set(sample))
            score = accuracy(rows)
            equal(score, candidate['validation_accuracy'], f'{stem}: candidate event score differs')
            equal(score, event['candidate_validation_accuracies'][index], f'{stem}: epoch score differs')
            metadata = json.loads((run / f'skills/candidates/epoch_{epoch:03d}/candidate_{index:02d}.json').read_text())
            check(metadata == candidate, f'{stem}: candidate metadata differs')
            check(candidate['incumbent_skill_version'] == event['pre_skill_version'], f'{stem}: incumbent version differs')
            path = 'test/' + stem
            raw = read_rows(run / path)
            if subset_ids is None:
                subset_ids = {row['id'] for row in raw}
                check(len(subset_ids) == config['candidate_test_examples'], 'Test subset size differs')
                check(subset_ids <= pools['test'], 'Test subset outside test pool')
            test_rows = predictions(path, subset_ids)
            equal(accuracy(test_rows), candidate['test_subset_accuracy'], f'{stem}: test subset score differs')
            subset_records[index] = {row['id']: row for row in test_rows}
        train_ids = Random(f"train-sample:{config['seed']}:epoch:{epoch}").sample(sorted(pools['train']), config['train_examples'])
        train = predictions(f'train/epoch_{epoch:03d}.jsonl', set(train_ids))
        equal(accuracy(train), event['train_accuracy'], f'Epoch {epoch}: train accuracy differs')
        train_digest = hashlib.sha256(json.dumps(sorted(train_ids), separators=(',', ':')).encode()).hexdigest()
        check(train_digest == event['train_ids_sha256'], f'Epoch {epoch}: training sample hash differs')
        scores = event['candidate_validation_accuracies']
        best = max(range(len(scores)), key=scores.__getitem__)
        should_accept = scores[best] > event['pre_validation_accuracy']
        check(event['selected_candidate'] == best, f'Epoch {epoch}: greedy selection differs')
        check(event['accepted'] == should_accept, f'Epoch {epoch}: greedy acceptance differs')
        expected_validation = scores[best] if should_accept else event['pre_validation_accuracy']
        equal(expected_validation, event['validation_accuracy'], f'Epoch {epoch}: final validation score differs')
        equal(expected_validation - event['pre_validation_accuracy'], event['validation_delta'], f'Epoch {epoch}: validation delta differs')
        if should_accept:
            current_test = predictions(f'test/epoch_{epoch:03d}.jsonl', pools['test'])
            full = {row['id']: row for row in current_test}
            for question, subset in subset_records[best].items():
                check(full[question]['answer'] == subset['answer'], f'Epoch {epoch}: reused answer differs for {question}')
                check(full[question]['correct'] == subset['correct'], f'Epoch {epoch}: reused grade differs for {question}')
            delta = accuracy(current_test) - accuracy(previous_test)
            equal(delta, event['test_delta'], f'Epoch {epoch}: test delta differs')
            accepted_count += 1
            far += int(delta <= 0)
            skill = (run / f"skills/accepted/skill_{event['skill_version']:03d}.md").read_text()
            candidate_skill = (run / epoch_candidates[best]['skill_path']).read_text()
            check(skill == candidate_skill, f'Epoch {epoch}: accepted skill differs')
            previous_test = current_test
        equal(accuracy(previous_test), event['test_accuracy'], f'Epoch {epoch}: final test score differs')
        check(event['skill_version'] == accepted_count, f'Epoch {epoch}: skill version differs')
        check((event['far_numerator'], event['far_denominator']) == (far, accepted_count), f'Epoch {epoch}: FAR differs')
        cumulative += len(sample) * (1 + len(scores))
        check(cumulative == event['cumulative_validation_evaluations'], f'Epoch {epoch}: validation evaluation count differs')
        epoch_table.append({key: event.get(key) for key in ['epoch', 'train_accuracy', 'pre_validation_accuracy', 'validation_accuracy', 'validation_delta', 'test_accuracy', 'test_delta', 'accepted']})
    equal(summary['final_test_accuracy'], accuracy(previous_test), 'Summary final test differs')
    check((summary['far_numerator'], summary['far_denominator']) == (far, accepted_count), 'Summary FAR differs')
    check(summary['completed_epochs'] == len(epochs), 'Summary epoch count differs')
    return {
        'status': 'passed' if not errors else 'failed', 'errors': errors,
        'scope': 'Saved answers and correctness flags; no model calls or independent regrading.',
        'completed_epochs': len(epochs), 'candidate_count': len(candidates),
        'prediction_files_checked': len(checked_files), 'split_sizes': {name: len(ids) for name, ids in pools.items()},
        'validation_subset_size': len(base_val), 'unique_validation_questions_across_epochs': len(seen_validation),
        'adjacent_epoch_overlap_counts': overlaps, 'accepted_epochs': accepted_count,
        'far_numerator': far, 'far_denominator': accepted_count, 'far_rate': far / accepted_count,
        'baseline_test_correct': sum(row['correct'] for row in read_rows(run / 'baseline/test.jsonl')),
        'final_test_correct': sum(row['correct'] for row in previous_test),
        'cumulative_validation_evaluations': cumulative,
        'restart_records': len(read_rows(run / 'metrics/restarts.jsonl')),
        'missing_final_answer_markers_by_file': missing_answers, 'epochs': epoch_table,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir)
    text = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text)
    raise SystemExit(0 if result['status'] == 'passed' else 1)
