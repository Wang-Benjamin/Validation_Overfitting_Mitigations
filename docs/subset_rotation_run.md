# Validation subset rotation experiment record

This record accompanies branch `subset-rotation` and method 3.2, validation subset rotation. It describes the completed HARP run at `results_v6/harp/greedy_subset_rotation/qwen/val_02500/seed_0`. The ten optimization rounds finished at server-log time `2026-11-20 00:15:20`. Server timestamps are retained as recorded.

The model weights stay frozen. Each round solves training questions, tags incorrect answers, proposes targeted skill-document updates, evaluates the incumbent and candidates on a newly sampled validation subset, and accepts the first highest-scoring candidate only when its validation score strictly exceeds the incumbent's score on those same questions. Candidate test scores are recorded for analysis. The acceptance rule receives validation scores only.

The uploaded code and saved run configuration establish the following settings.

| Setting | Value |
|---|---|
| Dataset | HARP, pinned source SHA-256 `f1baeebd14997a9b55f068a2a28ad28230d871d7b540c4ec45fc249886f49614` |
| Split | Stratified 70/15/15 by level and subject |
| Pool sizes | 3,568 train, 765 validation, 765 test |
| Model | Qwen/Qwen3-4B through local vLLM |
| Solver | Chain of thought, temperature 0.7, output limit 4,096 tokens |
| Proposer | Protocol v3, temperature 0.7, output limit 8,192 tokens |
| Launch configuration | Thinking disabled in the chat template, context limit 32,768 tokens |
| Run seed / split seed | 0 / 0 |
| Training per round | 1,000 questions sampled per epoch |
| Validation per round | 192 questions, ceil(0.25 × 765) |
| Candidate budget | Up to four per round, 36 valid candidates in total |
| Candidate test evaluation | The same fixed 300-question subset |
| Accepted-skill test evaluation | All 765 test questions, reusing its 300 candidate-test answers |
| Parallel requests | 16 |
| Compute | ICRN H200 NVL MIG allocation with approximately 16 GiB visible memory |

The server scripts configure vLLM 0.11.0 and model revision `1cfa9a7208912126459214e8b04321603b3df60c`. DSPy 3.4.0 was verified in the server environment. The archive does not include a complete installed-package inventory.

Validation IDs are sorted, shuffled using `validation-sample:0:epoch:E`, and truncated to 192 questions. A resumed epoch therefore uses the same sample. All candidates within an epoch use the exact recorded sample. The baseline validation sample uses the original run-seed sampling rule. The ten rotating samples cover 730 of the 765 validation questions. Adjacent rounds overlap by 43, 43, 46, 53, 45, 50, 44, 47 and 47 questions. Sampling is without replacement within a round, with repeated exposure possible across rounds.

| Round | Incumbent validation % on current sample | Final validation % | Test correct / 765 | Test % | Accepted |
|---|---:|---:|---:|---:|---|
| Baseline | — | 52.60 | 406 | 53.07 | — |
| 1 | 54.69 | 57.29 | 404 | 52.81 | Yes |
| 2 | 52.08 | 53.12 | 410 | 53.59 | Yes |
| 3 | 55.73 | 55.73 | 410 | 53.59 | No |
| 4 | 53.12 | 54.69 | 406 | 53.07 | Yes |
| 5 | 53.12 | 56.25 | 416 | 54.38 | Yes |
| 6 | 58.85 | 59.38 | 396 | 51.76 | Yes |
| 7 | 57.81 | 59.38 | 413 | 53.99 | Yes |
| 8 | 47.92 | 52.60 | 400 | 52.29 | Yes |
| 9 | 53.12 | 53.12 | 400 | 52.29 | No |
| 10 | 54.17 | 56.25 | 399 | 52.16 | Yes |

Eight updates were accepted. The repository defines an observed false acceptance as an accepted update whose full-test accuracy does not rise relative to the preceding incumbent's recorded full-test accuracy. Rounds 1, 4, 6, 8 and 10 meet that definition, giving FAR = 5/8 = 62.5%. This is an empirical diagnostic under stochastic generation. It does not establish statistical significance or identify overfitting as the sole cause.

The final test change is -7/765, or -0.915 percentage points. The best intermediate test score was 416/765 in round 5. The planned terminal result is round 10. The archive contains one seed and validation fraction 0.25. Comparisons against fixed validation or other mitigation methods require matched runs and consistent solver and runtime settings.

The generic summary reports `validation_gain` and `gain_gap` relative to baseline validation accuracy. The baseline and round-10 validation samples differ. Those fields mix sample changes with skill changes, so this report uses each epoch's `validation_delta` for within-sample comparisons and the fixed full-test set for terminal performance. Rounds that retain the skill reuse its earlier test score.

The run was interrupted and resumed repeatedly, with nine checkpoint-resume records in `metrics/restarts.jsonl`. During early execution DSPy resubmitted slow items and left duplicate workers running after an evaluation returned. Late callbacks attempted to write to closed answer logs. One round-1 candidate test checkpoint held 301 rows for 300 questions and a conflicting answer. That checkpoint was backed up on the server and rebuilt from the already-completed 300-row candidate test artifact. The backup and raw runtime logs were outside the uploaded archive.

The solver now records unparsable responses with no answer and empty final answers as `No final answer`, graded incorrect. DSPy evaluation now uses a project-installed executor subclass with `timeout = 0` to disable straggler resubmission while retaining parallel workers. This workaround depends on DSPy's evaluation internals and is pinned to the checked 3.4.0 code. Infrastructure errors still require investigation. Detailed tracebacks and immutable-artifact conflict diagnostics were also enabled. Runtime repairs were introduced during this run, so the completed run is an exploratory result with documented execution changes.

The accumulated runtime log was reported to contain 905 truncation warnings. That count includes restarts and repeated calls. It is not a count of unique questions. The saved prediction artifacts contain 125 occurrences of the explicit missing-final-answer marker across files checked by the audit, with reused answers potentially counted in multiple files. Successful formatting also does not prove that an answer was untruncated. Mathematical comparison timeouts appeared in the logs. The audit below does not independently regrade correctness or determine the effect of those timeouts.

The final server test suite passed 220 tests, with 67 subtests and three DSPy deprecation warnings. A separate artifact audit checked all ten epoch samples against their deterministic sampling rule, disjoint split IDs, training samples and ID hashes, candidate scores recomputed from saved correctness flags, greedy decisions, accepted skill text, reuse of candidate-test answers, final test scores, FAR and validation evaluation totals. It checked 92 prediction files with no duplicate question IDs or inconsistencies found. All 176 JSON/JSONL artifacts in the original formal run parsed successfully. The audit output itself is an additional file.

Incumbent validation answers were transient checkpoints removed after each completed epoch. Their saved aggregate scores support checking acceptance arithmetic, but the archive does not support independently recomputing those incumbent scores. The audit also does not reconstruct upstream source-content hashes or the discarded duplicate-worker outputs. Successful artifact checks establish internal consistency of the retained results.

Run or resume from the repository root using the same configuration and run identifiers.

```bash
bash scripts/server/02_start_vllm.sh
CONFIG=configs/subset_rotation.yaml VO_NUM_THREADS=16 \
  bash scripts/server/03_run.sh harp 0 0.25 --no-plots
```

Review progress using `bash scripts/server/04_status.sh`. Completed outputs reside in the run directory above. `metrics/history.jsonl` holds baseline, candidate and completed-epoch events. `metrics/epochs.csv` and `metrics/run_summary.json` hold the existing summaries. `manifest.json` records split IDs and epoch history records the rotating validation IDs. Candidate proposals and accepted skills are stored under `skills/`. A small two-round smoke run is retained separately under `runs_subset_rotation_smoke/`.

Reproduce the offline consistency audit from the repository root.

```bash
python scripts/analysis/audit_subset_rotation.py \
  results_v6/harp/greedy_subset_rotation/qwen/val_02500/seed_0 \
  --output results_v6/harp/greedy_subset_rotation/qwen/val_02500/seed_0/metrics/artifact_audit.json
```

The original code diff is provided in the uploaded review archive as `changes.diff`. Changes implement `validation_sampling`, deterministic per-epoch resampling and incumbent evaluation, separate result directories, configuration validation, evaluation-budget accounting, and a regression test. Supporting fixes handle malformed solver output, disable duplicate DSPy straggler submission, and improve error diagnostics. Commit the implementation, configurations, this record, the audit script, and the completed run artifacts to `subset-rotation` after running the audit on the server.
