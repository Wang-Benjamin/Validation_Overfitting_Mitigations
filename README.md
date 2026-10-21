# Validation overfitting mitigations

This project studies adaptive reuse of a fixed validation set when optimizing a
skill document for a frozen language model. It records training, validation,
and held-out test accuracy, and the false-acceptance rate (FAR). No model weights
are updated.

The current dataset is **HARP**. Two experiment engines are available:

| Engine | Optimization process | Default output |
| --- | --- | --- |
| `skillopt` | Microsoft's SkillOpt rollout → reflect → aggregate → rank → edit → validate loop, with slow updates and optimizer meta memory. | `results_v6/` |
| Original framework | DSPy solver, training-error tagging, and targeted skill-section proposals (`proposer_protocol: v3`). | `results_v5/` |

The integration uses the [SkillOpt paper](https://arxiv.org/abs/2605.23904) and
[upstream package](https://github.com/microsoft/SkillOpt), pinned to commit
`1a44050fc53aa4938a7a3927b6cca550491bfe51`. Optimizer components remain upstream;
a local trainer copy adds measurements, strict validation gating for slow
updates, and checkpoint repairs. The trainer and MIT license are under
[`src/validation_overfitting/skillopt/_vendor/`](src/validation_overfitting/skillopt/_vendor/).
The pin includes the generic OpenAI-compatible backend required by these models.

## Setup and model serving

Use Python 3.10–3.14. Install the experiment, tests, and pinned SkillOpt source:

```bash
python -m pip install -e '.[test,skillopt]'
```

The experiment connects to existing OpenAI-compatible chat endpoints; it does
not load model weights or start a GPU server. Configure exact served model IDs
in [`configs/skillopt.yaml`](configs/skillopt.yaml):

| Config name | Target and optimizer checkpoint | Endpoint variable |
| --- | --- | --- |
| `llama` | Meta-Llama-3-8B | `LLAMA_API_BASE` |
| `qwen` | Qwen/Qwen3-4B, thinking disabled | `QWEN_API_BASE` |
| `deepseek` | DeepSeek-V2-Lite | `DEEPSEEK_API_BASE` |

Each target also serves as its optimizer. The `openai/` prefix in configuration
is retained for compatibility with the original framework and removed before
SkillOpt sends the model ID. An endpoint variable overrides YAML `api_base`.
Llama and DeepSeek require an explicit endpoint. The Qwen default is
`http://localhost:8000/v1`.

Set credentials through the model's configured `api_key_env`, or
`OPENAI_API_KEY` for the client's default credential path. Do not put secrets
in YAML. For the existing local Qwen server:

```bash
bash scripts/server/02_start_vllm.sh
export QWEN_API_BASE=http://localhost:8000/v1
export OPENAI_API_KEY=local
```

The serving script uses
[`configs/templates/qwen3_no_think.jinja`](configs/templates/qwen3_no_think.jinja).
SkillOpt also disables Qwen thinking in chat-template arguments. Base Llama and
DeepSeek checkpoints need compatible serving chat templates; keep the intended
checkpoint and provide a template rather than substituting an instruct model.
Set `context_window`, tokenizer ID/revision, and completion limits to match the
server. Preflight checks the endpoint and optimizer output before training.
Context checks use server tokenization when available, with the configured
matching tokenizer as fallback.

The [GPU server guide](scripts/server/GUIDE.md) describes the existing Qwen3-4B
environment. Its numbered experiment launch scripts select the original engine;
use the `skillopt` commands below or the new wrapper for new runs:

```bash
bash scripts/server/skillopt.sh run --model qwen --dataset harp \
  --seed 0 --validation-fraction 0.25 --epochs 8
```

The wrapper uses `VO_VENV` (default `~/envs/vo`) or an installed command on
`PATH`, and `CONFIG` defaults to `configs/skillopt.yaml`. Model serving must
already be configured. The separate
[Qwen3-8B thinking guide](scripts/server/QWEN3_8B_THINKING.md) describes additional
legacy conditions, not the three-model SkillOpt default sweep.

## Start, resume, and extend SkillOpt training

Check the planned evaluation work and start one eight-epoch experiment:

```bash
validation-overfitting skillopt estimate --config configs/skillopt.yaml \
  --model qwen --dataset harp --seed 0 --validation-fraction 0.25

validation-overfitting skillopt run --config configs/skillopt.yaml \
  --model qwen --dataset harp --seed 0 --validation-fraction 0.25 --epochs 8
```

`--epochs` sets the initial target for a **new** run; ten is only the YAML
default. `run` also resumes an existing matching run. To resume an interrupted
initial run or extension explicitly:

```bash
validation-overfitting skillopt resume --config configs/skillopt.yaml \
  --model qwen --dataset harp --seed 0 --validation-fraction 0.25
```

Once all eight epochs finish, add eight more:

```bash
validation-overfitting skillopt extend --config configs/skillopt.yaml \
  --model qwen --dataset harp --seed 0 --validation-fraction 0.25 \
  --additional-epochs 8
```

This saves a target of **16 total epochs**, then continues from epoch nine.
After completing sixteen, another `extend --additional-epochs 8` sets a target
of 24. Extensions require completed saved targets; after an interruption, use
`resume` so another eight epochs are not added by accident. Resume always uses
the saved target. Changing YAML `epochs` does not change an existing run's
target. Skills, optimizer memory, epoch numbering, and deterministic training
sampling continue across extensions. The original cosine schedule is preserved;
epochs beyond its original horizon use the minimum edit budget of two.

Inspect saved progress without generating answers:

```bash
validation-overfitting skillopt status --config configs/skillopt.yaml \
  --model qwen --dataset harp --seed 0 --validation-fraction 0.25
```

Filters are repeatable. Omit them to select the configured sweep: three models,
three seeds, and four validation fractions (36 independent runs). Start with a
single model to check serving, generated edits, and runtime. A smaller endpoint
smoke configuration is available:

```bash
validation-overfitting skillopt run --config configs/skillopt_smoke.yaml
```

The smoke configuration reduces training to eight examples and one epoch; it
still evaluates the real selected validation subset and full test split. It is
not a cost-free dry run. `estimate` reports planned calls without training;
runtime depends on answer length, serving throughput, proposed edits requiring
validation, and accepted edits requiring test passes.

### Configuration

| Setting | SkillOpt default | Meaning |
| --- | --- | --- |
| `epochs` | 10 | Initial total, overridable with `run --epochs N`. |
| `train_examples` | **200** | Training examples sampled per epoch. |
| `train_sampling` | `per_epoch` | Deterministic sample per seed and epoch; `fixed` reuses one sample. |
| `seeds` | `[0, 1, 2]` | Independent run seeds. |
| `validation_fractions` | `[0.25, 0.5, 0.75, 1.0]` | Nested fractions of the validation partition. |
| `batch_size`, `accumulation` | 40, 1 | Five fast optimization steps per default epoch. |
| `minibatch_size`, `merge_batch_size` | 8, 8 | Reflection group and patch-merge sizes. |
| `learning_rate`, `min_learning_rate` | 4, 2 | Maximum patch/edit budget and cosine-decay minimum. |
| `lr_scheduler` | `cosine` | `constant` is also supported. |
| `slow_update_samples` | 20 | Training evidence for epoch-boundary slow updates. |
| `use_slow_update`, `use_meta_skill` | `true`, `true` | Slow skill consolidation and optimizer meta memory. |
| `workers`, `analyst_workers` | 16, 16 | Target and optimizer request concurrency. |
| `output_dir` | `results_v6` | Independent result version. |

CLI overrides use hyphenated forms, including `--train-examples`, `--batch-size`,
`--accumulation`, `--minibatch-size`, `--merge-batch-size`, `--workers`,
`--analyst-workers`, `--learning-rate`, `--min-learning-rate`, `--lr-scheduler`,
and `--slow-update-samples`. Use `--no-slow-updates` or `--no-meta-skill` for
explicit ablations. Generation overrides are `--solver-temperature`,
`--optimizer-temperature`, `--solver-max-tokens`, and `--optimizer-max-tokens`.
Model-specific YAML uses `solver_temperature`, `proposer_temperature` for the
optimizer, `max_tokens` for solver output, and `optimizer_max_tokens`.

Experiment-affecting settings must match when resuming. Use a new output root
for a changed experiment; use `extend` to increase only the epoch target.
`--no-plots` suppresses live figure updates without suppressing metrics.

## HARP protocol and metrics

The [HARP loader](src/validation_overfitting/datasets/harp.py) downloads the
source at pinned commit `dac2734ff6443bcaf3bbdcb10f13cf21ae9729c2` and verifies its
SHA-256. It includes expression answers and multiple-choice-only questions with
their choices, drops proof-only records without final answers, deduplicates
identical tasks, and drops conflicting duplicates.

Splits are stratified 70/15/15 by level and subject. `split_seed` fixes test
membership across run seeds; each run seed determines its train/validation
split. Validation fractions select nested subsets of that validation partition,
not fractions of the whole dataset. Training samples do not duplicate examples
within an epoch; examples may recur in later epochs.

The target sees the problem, output-format instruction, and current skill.
Answers are graded with `math-verify` for expressions or the boxed option letter
for multiple choice. Training answers, grades, and training reference solutions
may inform reflection. Validation/test reference solutions never enter
optimizer prompts. Complete responses are preserved even when reflection views
must be packed or shortened to fit context; shortening is recorded.

Slow/meta comparisons also use bounded evidence views. Questions, grading
outcomes, and final answers are retained while duplicated context and answer
middles can be shortened; full raw trajectories remain saved. Mandatory context
can still exceed a small model's window, in which case reduce
`slow_update_samples` for a new experiment. Llama's default optimizer output
budget is 2,048 tokens to leave more room within its 8,192-token context.

Every run begins with an empty skill body (plus SkillOpt's empty protected
slow-update field when enabled), evaluated on its selected validation subset
and full test split. **Fast and slow skill changes both require strictly
higher validation accuracy; ties are rejected.** After each accepted change,
the full test split is measured before training continues. Test outcomes never
affect candidate generation, optimizer memory, or acceptance. Semantic-density
scoring and skill-aware appendix extensions are disabled.

- **Training accuracy:** example-weighted accuracy of actual training rollouts.
  An epoch can use several successive skills, so this is not an extra pass with
  the epoch-end skill.
- **Validation/test accuracy:** accuracy of the retained skill. Rejected
  candidate validation accuracy is recorded separately.
- **FAR:** accepted updates with `test_delta <= 0`, divided by accepted updates
  with completed test measurements. It is undefined before the first measured
  acceptance. Missing or failed evaluations never count as incorrect answers or
  false acceptances.
- **Gain gap:** validation gain from baseline minus test gain from baseline.
  FAR and gain scatter count each accepted fast or slow update individually,
  including multiple acceptances within an epoch.

## Results, recovery, and plotting

SkillOpt runs use:

```text
results_v6/harp/skillopt/<model>/val_<fraction_in_basis_points>/seed_<seed>/
```

Fractions are padded to five digits: 25% validation is `val_02500`, and 100%
is `val_10000`.

| Artifact | Contents |
| --- | --- |
| `config.json`, `manifest.json` | Resolved settings, source pin, split IDs and content hashes. |
| `training_plan.json` | Initial and current epoch targets, plus extension history. |
| `native/selection_eval_baseline/`, `native/steps/` | Baseline validation and per-step training/validation answers and grades. |
| `test/baseline/`, `test/<update_event_id>/` | Full-test answers and grades at baseline and each accepted update. |
| `skills/` | Immutable skill snapshots. |
| `native/` | SkillOpt reflection, patch, memory, and trainer artifacts. |
| `native/checkpoints/` | Atomic trainer generations and their current pointer. |
| `calls/` | Cached valid endpoint responses for resumable operations. |
| `calls/invalid/` | Full invalid optimizer responses and validation errors; excluded from reusable caches. |
| `metrics/events.jsonl` | Chronological baseline, individual update, and epoch events. |
| `metrics/steps.csv`, `metrics/epochs.csv` | Update-level measurements and baseline/epoch summaries. |
| `metrics/run_summary.json` | Gains, FAR counts, progress, and pending measurements. |
| `plots/` | Accuracy by epoch and update, FAR by update, accepted-gain scatter. |

Checkpoints preserve incumbent/best skills, zero-valued scores, rejected-edit
feedback, scheduler state, validation cache, and slow/meta progress. Completed
calls and optimizer stages are reused on resume; unfinished test measurements
finish before subsequent updates. Invalid optimizer responses are retried up to
`api_retries + 1` times with deterministic alternate seeds, then stop the run if
none pass validation. Invalid attempts remain diagnostic artifacts; resuming
retries the operation with a fresh deterministic seed rather than replaying its
failed response. Infrastructure and grading failures also preserve saved state
for diagnosis.

Regenerate metrics and plots without model calls:

```bash
validation-overfitting skillopt plot --runs-dir results_v6
validation-overfitting skillopt aggregate --runs-dir results_v6
```

Comparison plots go under `results_v6/summary/comparison_plots/`. Aggregates go
under `results_v6/summary/harp/skillopt/<model>/`: `aggregate.json` and
`summary.csv` report seed means, sample standard deviations, and pooled FAR per
validation fraction. Partial runs remain visible with completed/target epochs;
compare runs with matched training budgets. Baseline-only and zero-acceptance
runs can also be plotted. Keep checkpoints and raw artifacts when backing up a
resumable run.

## Original framework and historical results

The original engine remains available through the top-level commands and
[`configs/experiment.yaml`](configs/experiment.yaml). Its current defaults use
HARP, 1,000 training examples per epoch, four targeted proposals, and
`results_v5/`. Candidate test-subset measurements are analysis-only.

```bash
validation-overfitting run --config configs/experiment.yaml \
  --model qwen --dataset harp --seed 0 --validation-fraction 0.25
validation-overfitting plot --runs-dir results_v5
validation-overfitting aggregate --runs-dir results_v5
validation-overfitting noise --config configs/experiment.yaml \
  --model qwen --dataset harp --seed 0 --repeats 4 --placebo
```

The legacy `run --extend-epochs N` means **N total extra epochs beyond the YAML
epoch count**, so repeating that value adds nothing. SkillOpt instead uses the
separate, additive `skillopt extend --additional-epochs N` command after a saved
target finishes. Do not interchange the two extension options.

Historical `results_v4/` used a shared full-validation baseline; `results_v3/`
used `error_grounded_v1`. Older MATH, BigCodeBench, and MMLU-Pro pilots are
historical artifacts; current configuration accepts HARP only. Their protocols
and baselines should not be pooled with `results_v5` or `results_v6`.

## Verification and reproducibility

```bash
python -m pytest
```

Integration tests use deterministic fake backends to cover acceptance, resume,
extensions, data isolation, context handling, and reporting without a GPU. A
real endpoint smoke run is a separate check and requires a running model. The
optional HARP reference-checker cross-check uses `pip install -e '.[crosscheck]'`
and [`scripts/analysis/harp_crosscheck.py`](scripts/analysis/harp_crosscheck.py).

Dataset pins, configuration, skills, predictions, and upstream provenance are
saved with each run. Reproducibility also depends on the served checkpoint,
chat template, tokenizer, and inference engine; a stable model alias alone does
not pin remote behavior. New SkillOpt raw results and local logs are ignored by
git. Back them up separately, and avoid switching code branches while training.
