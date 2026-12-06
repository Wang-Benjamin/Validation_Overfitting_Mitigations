# Validation overfitting mitigations

This project studies adaptive reuse of a fixed validation set when optimizing a
skill document for a frozen language model. It records training, validation,
and held-out test accuracy, and the false-acceptance rate (FAR). No model weights
are updated.

The supported datasets are **HARP** and **MATH**. Two experiment engines are available:

| Engine | Optimization process | Default output |
| --- | --- | --- |
| `skillopt` | Microsoft's SkillOpt rollout → reflect → aggregate → rank → edit → validate loop, with slow updates and optimizer meta memory. | `results_v7/` |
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

On the JupyterHub server, the numbered setup script installs the experiment
into `~/envs/vo`. Activate that environment and install the SkillOpt extra
before using the CLI directly:

```bash
source "$HOME/envs/vo/bin/activate"
python -m pip install -e '.[skillopt]'
validation-overfitting skillopt --help
```

If the environment does not exist yet, create it first with
`python3 -m venv "$HOME/envs/vo"`. A `validation-overfitting: command not found`
error usually means the environment is inactive or the project is not installed
in it. The `scripts/server/skillopt.sh` wrapper also locates `~/envs/vo` without
activation.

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
validation, and changed epochs requiring test passes.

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
| `output_dir` | `results_v7` | Independent result version. |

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
Corrected runs use protocol `harp_skillopt_v3_text_integrity`. Historical v1/v2
runs cannot be upgraded in place: start from an empty skill in `results_v7` or
another fresh output root. Existing skills, memory, response caches, and metrics
are not imported. Matching seeds reproduce split membership and epoch samples.
`--no-plots` suppresses live figure updates without suppressing metrics.

## MATH with Qwen3-4B

[`configs/skillopt_math.yaml`](configs/skillopt_math.yaml) runs MATH with
`Qwen/Qwen3-4B`, thinking disabled, and the same SkillOpt settings as the HARP
experiment. The existing HARP configurations and model-serving scripts retain
their defaults. Install or refresh the SkillOpt extra to include the Parquet
reader:

```bash
python -m pip install -e '.[test,skillopt]'
validation-overfitting skillopt estimate --config configs/skillopt_math.yaml \
  --model qwen --dataset math --seed 0 --validation-fraction 0.25
CONFIG=configs/skillopt_math.yaml bash scripts/server/skillopt.sh run \
  --model qwen --dataset math --seed 0 --validation-fraction 0.25 --epochs 10
```

Use the same `CONFIG=configs/skillopt_math.yaml` prefix with the wrapper's
`resume`, `extend`, and `status` commands. For one small training batch, use
`validation-overfitting skillopt run --config configs/skillopt_math_smoke.yaml`.
Both run commands require the Qwen3-4B endpoint to be running. The smoke run
still scores the selected validation subset and full test split.

The [MATH adapter](src/validation_overfitting/datasets/math.py) loads the
12,500-problem [mirror](https://huggingface.co/datasets/qwedsacf/competition_math)
linked by the [authors' repository](https://github.com/hendrycks/math), pinned to
revision `e839825f9ec5c6cfa585c654a59610969ec13993` and verified by SHA-256. That
mirror pools the original train and test partitions. This experiment makes a
new stratified 70/15/15 split by level and subject, following HARP's protocol;
these results are not scores on MATH's original official test split. The two
`Level ?` records retain an explicit unknown-level category. Empty final boxes
are excluded and logged; identical tasks are deduplicated and conflicting
labels are dropped before splitting. The manifest records source details,
exclusions, split IDs, and split hashes.

Final answers are extracted from reference solutions with the existing balanced
box extractor, including nested LaTeX, `\\fbox`, and unbraced `\\boxed` forms.
MATH predictions use the same last-box convention as its reference extraction;
raw solver responses remain saved unchanged. Extracted references are wrapped
in math delimiters so escaped currency symbols also parse correctly.
The shared `math-verify` grader, epoch sampling, training-only references,
reflection, JSON/LaTeX format correction, validation acceptance, test measurement,
resume, and reporting are reused. MATH adds source/answer normalization and
dataset-specific optimizer wording. No additional answer-rewriting model is introduced.
Outputs are under `results_v7/math/skillopt/qwen/`, with protocol
`math_skillopt_v3_text_integrity`, separate from HARP results.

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
higher validation accuracy; ties are rejected.** At the end of each epoch, after
fast, slow, and meta updates finish, the retained best skill is evaluated on the
full test split **once**. If no skill change was accepted in that epoch, its
test accuracy is reused from the previous epoch (or baseline), without any new
test calls. Validation gating still runs for each candidate. Test outcomes never
affect candidate generation, optimizer memory, or acceptance. Semantic-density
scoring and skill-aware appendix extensions are disabled.

- **Training accuracy:** example-weighted accuracy of actual training rollouts.
  An epoch can use several successive skills, so this is not an extra pass with
  the epoch-end skill.
- **Validation/test accuracy:** accuracy of the retained skill. Rejected
  candidate validation accuracy is recorded separately. After an intermediate
  acceptance, test accuracy remains blank until the epoch-end measurement;
  `last_measured_test_accuracy` in the summary preserves the latest measured score.
- **FAR (per changed epoch):** epochs with accepted changes and
  `test_delta <= 0`, divided by changed epochs with completed test measurements.
  Deltas compare the retained epoch-end skill against the previous epoch's
  retained skill (baseline for epoch one). Unchanged epochs do not enter the
  denominator. It is undefined before the first measured changed epoch. Missing
  or failed evaluations never count as incorrect answers or false acceptances.
- **Gain gap:** validation gain from baseline minus test gain from baseline.
  FAR and gain scatter count one retained skill per changed epoch, even when
  several fast or slow updates were accepted. Individual update FAR is no
  longer measured; historical reports retain their original measurement unit.

## Results, recovery, and plotting

SkillOpt runs use:

```text
results_v7/harp/skillopt/<model>/val_<fraction_in_basis_points>/seed_<seed>/
```

Fractions are padded to five digits: 25% validation is `val_02500`, and 100%
is `val_10000`.

| Artifact | Contents |
| --- | --- |
| `config.json`, `manifest.json` | Resolved settings, source pin, split IDs and content hashes. |
| `training_plan.json` | Initial and current epoch targets, plus extension history. |
| `native/selection_eval_baseline/`, `native/steps/` | Baseline validation and per-step training/validation answers and grades. |
| `test/baseline/`, `test/epoch_<NNNN>/` | Full-test answers and grades at baseline and changed epoch boundaries. |
| `skills/` | Immutable skill snapshots. |
| `native/` | SkillOpt reflection, patch, memory, and trainer artifacts. |
| `native/checkpoints/` | Atomic trainer generations and their current pointer. |
| `calls/` | Cached valid endpoint responses for resumable operations. |
| `calls/invalid/` | Full invalid optimizer responses and validation errors; excluded from reusable caches and used as feedback for regeneration. |
| `optimizer_recovery*.json` | Immutable recovery-policy adoption points and source hashes; older records and original settings are preserved. |
| `metrics/events.jsonl` | Chronological baseline, individual update, and epoch events. |
| `metrics/steps.csv`, `metrics/epochs.csv` | Per-update training/validation records; baseline and epoch-end training/validation/test metrics, reuse flags, and FAR. |
| `metrics/run_summary.json` | Gains, FAR counts, progress, and pending measurements. |
| `plots/` | Accuracy by epoch and update, `far_vs_epoch.png`, epoch-gain scatter. |
| `native/steps/*/patches/invalid/` | Invalid cached patches preserved before regeneration. |

Checkpoints preserve incumbent/best skills, zero-valued scores, rejected-edit
feedback, scheduler state, validation cache, and slow/meta progress. Completed
calls and optimizer stages are reused on resume; unfinished test measurements
at epoch boundaries finish before the next epoch starts. No intermediate skill
is tested just because an update was accepted. Invalid optimizer responses are
retried up to `api_retries + 1` times (four responses by default). After an invalid
response, the next request includes its validation error, field/character
locations where available, and an escaped excerpt. The optimizer regenerates
the complete JSON response with correct serialization and the original task
contract. Retries use deterministic alternate seeds; they never locally replace
backspaces, repair mathematical expressions, or change raw solver answers.
Successful corrections pass the same checks before caching; candidate skills
still need a strictly better validation score to be accepted. If all attempts
fail, the run stops with a resumable checkpoint. Infrastructure and grading
failures also preserve saved state for diagnosis.

The current recovery policy is `error_aware_regeneration_v3_constrained_json`,
recorded in new-run settings. Correction attempts now use **constrained JSON
decoding**, rather than relying only on instructions. A context-free grammar
excludes backspace/form-feed/tab/DEL and other forbidden control encodings from
every JSON string, including keys. It also prevents missing quotes and incomplete
JSON from being treated as finished output. Correct LaTeX and LF/CRLF text remain
supported. Non-ASCII mathematics uses JSON Unicode escapes, preserving the
decoded symbols. The grammar permits arbitrary nested metadata and does not
choose mathematical advice, edits, or accepted candidates.

The grammar is sent only for corrective optimizer requests, preserving initial
request/cache identities and solver behavior. A separate, cached preflight
checks server grammar support before training. The project's pinned
[vLLM 0.11.0 supports `structured_outputs.grammar`](https://docs.vllm.ai/en/v0.11.0/features/structured_outputs.html).
An endpoint that rejects this option stops with an explicit compatibility error;
there is no silent unconstrained fallback. Client-side validation and the
four-response default limit remain in force, including for truncated output or
an endpoint that does not honor the constraint.

JSON syntax failures still include the decoder's precise
message, character offset, line/column, and an escaped excerpt around the failure
(even when it occurs beyond the response prefix). Corrective prompts distinguish
escaped line breaks inside strings from ordinary JSON layout and remind the
optimizer to close strings before object braces. Old invalid-response archives
are re-parsed on resume, so a generic v1 error becomes precise feedback without
rewriting the old artifact. Extraction remains strict: malformed strings are
regenerated by the optimizer, never patched heuristically by the parser.

An interrupted, unmodified **v3** run, including a run already using
either older recovery policy, can use the same resume command after updating
the checkout:

```bash
bash scripts/server/skillopt.sh resume \
  --model qwen --dataset harp --seed 0 \
  --validation-fraction 0.25 --output-dir results_v7
```

This narrowly supported continuation verifies the known previous implementation
hash, unchanged trainer, and every other saved setting. It adds an immutable
`optimizer_recovery_v3.json` record with the last completed step/epoch and both
implementation hashes. Earlier `optimizer_recovery.json` / `optimizer_recovery_v2.json` remain intact
and is linked by its checksum. Original settings, completed work, valid response/patch
caches, and checkpoint state remain reusable. Resume immediately uses the latest
archived error as feedback, rather than starting another blind retry. The old
pre-text-integrity training protocols v1/v2, arbitrary source changes, or changed model/training settings remain
incompatible. Do not delete settings or edit source hashes to bypass this check.

Reports distinguish runs with recovery from the start, continued runs (including
all recovery versions/adoption steps), and historical runs without recovery, so aggregation never
silently pools these conditions. Corrective prompts retain the original
evidence and are token-counted exactly. Feedback excerpts shrink when needed;
if a tightly packed prompt still needs room, the completion cap may be reduced
and this is recorded in the call. If neither can fit, training stops before an
oversized request. Each call records its actual request/hash, recovery version,
and the invalid attempt it corrects. The terminal prints `[optimizer recovery]`
when corrective regeneration is attempted.

To check the real grammar compiler on CPU without model calls, run this in the
vLLM environment (or install the optional `.[structured-test]` extra):

```bash
PYTHONPATH=src python -m validation_overfitting.skillopt.structured
```

The native regression tests additionally reject all forbidden C0/C1 controls in
string values and keys, including Unicode-escaped variants, and replay the saved
missing-quote failure. They require `pip install -e '.[test,skillopt,structured-test]'`.

Corrected runs start fresh. Stop an affected process with Ctrl+C, update the
checkout, and launch a new experiment; do not resume corrupted v1/v2 checkpoints:

```bash
validation-overfitting skillopt run \
  --config configs/skillopt.yaml \
  --model qwen --dataset harp --seed 0 \
  --validation-fraction 0.25 --epochs 10 --output-dir results_v7
```

Use the same `skillopt resume` and `skillopt extend --additional-epochs N`
commands above for matching v3 runs. Initial and additional epoch counts remain
configurable. Keep historical `results_v6` outputs for comparison. The smoke
configuration writes to `runs_skillopt_smoke_v7`; even a smoke run evaluates the
real validation and test splits and requires a running endpoint.

### Text integrity and proposal quality

The earlier integration accepted syntactically valid JSON whose decoded text
contained backspaces in place of the LaTeX command `\boxed`. In JSON, write
`"\\boxed{A}"` to preserve the intended `\boxed{A}`. All optimizer stages now
receive a serialized escaping example and evidence-based, dataset-specific proposal guidance.
These instructions are included in token budgets, request cache keys, and actual
requests exactly once. The solver's baseline prompt and grading remain unchanged.

Decoded optimizer keys and values, cached patches, skill snapshots, and optimizer
memory are checked for control characters. LF and CRLF line endings are allowed;
tabs, bare CR, backspaces, form feeds, DEL, and other Unicode controls are rejected.
Corrupted outputs are archived and regenerated with error feedback using the
existing retry budget; exhaustion stops with a checkpoint and diagnostics.
Text is never guessed or silently repaired locally. Valid newlines are inherently ambiguous: a malformed LaTeX
command that decodes into a legal newline cannot always be detected.

Proposals should name a training-observed error or success, applicability
conditions, a reusable mathematical procedure, and the missing existing rule.
The prompts discourage generic checklists, unsupported theorem applications,
problem-specific answers, and repeated formatting reminders. Empty patches are
valid when no supported improvement exists. These are prompt improvements, not
a semantic rejection filter or a guarantee of higher accuracy or acceptance.

Inspect a skill file or a complete run without model calls or modifications:

```bash
validation-overfitting skillopt audit --path /path/to/skill_0001.md
validation-overfitting skillopt audit --path results_v6/harp/skillopt/qwen/val_02500/seed_0
```

The JSON report includes escaped locations, code points, protocol, and available
proposal statistics. Exit codes are 0 for no corruption found, 2 for corruption
findings, and 1 for inspection failure. Archived invalid attempts are reported
separately from active contamination. Raw target answers are preserved and
excluded from optimizer-text checks. Per-question predictions are required to
measure how much historical accuracy loss came from formatting.

`steps.csv` adds native actions, pre-candidate validation scores, candidate deltas,
hashes, cache/repetition flags, and available merged/selected edit counts. Run
summaries separate accepted, tied, worse, and skipped updates by fast/slow type.
Acceptance rate is `accepted / (accepted + rejected)`; skipped updates are
excluded. Cached/repeated candidates are counted as update opportunities and
also identified separately. Unknown historical fields remain unavailable. Step
plots show candidate and retained validation scores together.

Regenerate metrics and plots without model calls:

```bash
validation-overfitting skillopt plot --runs-dir results_v7
validation-overfitting skillopt aggregate --runs-dir results_v7
```

Comparison plots go under `results_v7/summary/comparison_plots/`. Aggregates go
under `results_v7/summary/harp/skillopt/<model>/`: `aggregate.json` and
`summary.csv` report seed means, sample standard deviations, and pooled FAR per
validation fraction. Partial runs remain visible with completed/target epochs;
compare runs with matched training budgets. Mixed protocols and FAR units are
written to separate aggregate and comparison-plot groups. Baseline-only and zero-acceptance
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
historical artifacts; current configurations accept HARP and MATH. Those pilots' protocols
and baselines should not be pooled with `results_v5`, `results_v6`, or `results_v7`.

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
not pin remote behavior. V7 combines text-integrity and guidance changes, so
comparisons with v6 measure their combined effect. Error-aware recovery is an
additional versioned experimental condition, including any continuation point.
New SkillOpt raw results and local logs are ignored by
git. Back them up separately, and avoid switching code branches while training.

## LiveMathematicianBench + Qwen3-4B paired pilot

The experiment reads all eight monthly JSON files in HF revision
`6f53c5ff7227633ea954b2847cd590314d582047` (November 2025 through June 2026).
Each file is SHA-256 validated, including cache hits. Question IDs use month and
row number. Seeded shuffling assigns A–E to the official correct choice and four
distractors. The target receives the official question and choices prompt plus
the retained skill. Hard accuracy divides correct answers by all questions.
The extractor tries the first escaped boxed letter, plain boxed letter, “answer
is”, “Answer”, then a trailing letter, in that order. Every rollout saves the raw
conversation, finish reason, extracted letter and score. Correct, parsed-wrong
and unparsed counts sum to the number of questions. Length truncation is counted
independently, including when a letter can still be extracted. [Dataset snapshot](https://huggingface.co/datasets/LiveMathematicianBench/LiveMathematicianBench/tree/6f53c5ff7227633ea954b2847cd590314d582047)
and [official evaluator](https://github.com/LinyangHe/LiveMathematicianBench/blob/524d8fdc5a987c9d43948ccdbd7d76ba03fbd970/pipeline/scripts/test_qa_accuracy.py).

| Seed 0 partition | Train | Initial active | Reserve | Held-out test |
|---|---:|---:|---:|---:|
| Full questions | 456 | 61 | 30 | 61 |
| Full proportion | 75.00% | 10.03% | 4.93% | 10.03% |
| Pilot pool | 456 | 10 | 5 | 61 |

The splitter keeps each canonical arXiv paper ID together. This revision has
608 questions from 608 distinct papers. Both arms verify the same immutable
manifest in `pilots/livemath/qwen/seed_0/shared_manifest.json`, including paper
IDs, full partitions and pilot IDs. Each starts with an empty skill and runs
six epochs, one fast update per epoch, with the same four training examples
per epoch across arms. Slow/meta updates are disabled for this pilot. The
target and optimizer use frozen Qwen3-4B via the repository's `qwen` entry,
with thinking disabled, 4096 completion tokens each and temperatures 0 and 0.7.

After three complete epochs without an increase in the incumbent's number
correct on the same active set, the refresh arm retires two questions and
draws two previously unused ones. It scores the incumbent on all ten current
questions and resets the gate and selection cache to this incumbent. The
runtime checkpoint includes the set version, IDs, counter and scores. A
five-question reserve supports two complete replacements. After an arm
finishes evolution, offline evaluation scores the initial skill and each
accepted update on the same 61 held-out questions.

### NCSA Terminal commands

From the checkout on the GPU node, launch the repository's non-thinking Qwen
server with its pinned checkpoint and Qwen template. If tmux is unavailable,
the script serves in the foreground. Keep that terminal open and run the client
in a second terminal on the same node. For a fully cached checkpoint, prefix
the launch with `HF_HUB_OFFLINE=1` to use local files.

```bash
cd ~/Validation_Overfitting_Mitigations
QWEN_MODEL=Qwen/Qwen3-4B QWEN_REVISION=1cfa9a7208912126459214e8b04321603b3df60c \
  bash scripts/server/02_start_vllm.sh
```

For a node with vLLM in an activated environment, this equivalent foreground
command can run in a separate terminal.

```bash
cd ~/Validation_Overfitting_Mitigations
vllm serve Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --port 8000 --api-key local --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --chat-template configs/templates/qwen3_no_think.jinja
```

Run the client on the same node using the environment with the pinned SkillOpt
dependency. Preflight scores 20 distinct training questions under the initial
skill. It uses only questions from that sample for a separate one-round optimizer
probe. Its report includes target and optimizer model IDs from actual requests
and responses, accuracy, extraction rate, truncations, representative raw
answers, and whether the patch produced a changed skill. Pilot commands require
a passing preflight with matching settings.

```bash
cd ~/Validation_Overfitting_Mitigations
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export QWEN_API_BASE=http://localhost:8000/v1 OPENAI_API_KEY=local
pilot() { ~/envs/vo/bin/python -m validation_overfitting.livemath_plateau "$@" --model qwen --seed 0; }

pilot prepare
pilot preflight
pilot run --arm fixed
pilot run --arm refresh_on_plateau
pilot compare

# After interruption, resume the affected arm, then regenerate the comparison
pilot resume --arm refresh_on_plateau
pilot resume --arm fixed
pilot compare
```

Inspect `preflight/probe.json`, each arm's `metrics/plateau_summary.json` and
`comparison.json` under `pilots/livemath/qwen/seed_0/`. The comparison reports
initial/final test accuracy, gain, accepted updates, regressions, ties, their
combined count and accepted-update denominator, refresh epochs, and additional
validation predictions. A zero denominator means there were no accepted updates
to compare. A run without a refresh records an empty refresh list. This single
seed checks the procedure.

Local verification covered all 608 official prompts and labels, the paired
fake-endpoint pilot and crashes on both sides of the refresh checkpoint.

On the pinned official questions, the local deterministic fake target scored
13/61 before and after six rounds in each arm. Each arm accepted zero updates
(regressed or tied among accepted updates, 0/0). Fixed incurred zero refresh
predictions. Refresh triggered after rounds 3 and 6, adding 20 incumbent
predictions. The fake comparison is under
`pilots/livemath_fake_official/qwen/seed_0/comparison.json`.

Implementation lives in `datasets/livemath.py` (source, grouping and grading),
`livemath_plateau.py` (CLI, preflight and diagnostics), and `harp_plateau.py`
(shared policy and offline reporting) under `src/validation_overfitting/`.
The trainer hooks, provenance patch, legacy compatibility records, HARP split
support and regression tests reuse the local HARP implementation from
`backup/skillopt-local`. The full pytest run passed 451 tests and skipped
nine optional PyArrow/native decoder tests. The final focused run passed
all six plateau and legacy-checkpoint tests.


### LiveMathematicianBench pilot results (Qwen3-4B, seed 0)

Both arms completed six rounds and evaluated six candidates each. Their split manifests were byte-for-byte identical, and the initial skill produced the same per-question correctness outcomes on all 61 held-out test questions in both arms. In preflight, both the target and the optimizer reported `Qwen/Qwen3-4B` in requests and responses. The model answered 4 of 20 training questions correctly (20%) and missed 16. The answer extraction rate was 100%, with zero unparsed or truncated responses. The optimizer generated a candidate edit that was applied successfully. [Preflight and raw output examples](pilots/livemath/qwen/seed_0/preflight/probe.json)

| Arm | Initial test accuracy | Final test accuracy | Test gain | Accepted / attempted | Test regressions / ties (denominator is accepted updates) | Refresh timing | Extra validation evaluations |
|---|---:|---:|---:|---:|---|---|---:|
| fixed | 14/61 (22.95%) | 14/61 (22.95%) | 0 percentage points | 0/6 | 0 / 0 (denominator 0, rate undefined) | None | 0 |
| refresh_on_plateau | 14/61 (22.95%) | 15/61 (24.59%) | +1.64 percentage points | 1/6 | 0 / 0 (denominator 1) | After round 3 | 10 |

**Why the decisions differed in round 6.** The incumbent scored 3/10 in both arms for the first three rounds. After round 3, the refresh arm removed `202603/77` and `202512/42` and added `202605/36` and `202602/13`. The same incumbent scored 2/10 on the refreshed active set. The candidates in rounds 4 and 5 tied that score. Both arms generated identical candidate skill text in round 6. Relative to their respective incumbents, the candidates went from incorrect to correct on retained question `202606/4` and from correct to incorrect on `202603/64`. The refresh arm also went from incorrect to correct on the newly added question `202605/36`. The fixed arm rejected the candidate because it tied at 3/10. The refresh arm accepted it because it improved from 2/10 to 3/10. [Paired results](pilots/livemath/qwen/seed_0/comparison.json)

**The refresh arm gained one correct answer on the held-out test.** Comparing the initial and final skills question by question, four answers went from incorrect to correct, three went from correct to incorrect, and 54 retained the same outcome. All 61 answers were parsed in both evaluations, with zero truncations. The round 6 update gained 10 percentage points on validation and 1.64 percentage points on test. Each correct answer on the 10-question active set accounts for 10 percentage points. [Initial test results by question](pilots/livemath/qwen/seed_0/refresh_on_plateau/test/skill_0000/rollouts.json) · [Final test results by question](pilots/livemath/qwen/seed_0/refresh_on_plateau/test/skill_0001/rollouts.json)

**Scope of the result.** Before any refresh, the two arms evaluated identical candidate text on the same active set in round 2. The correctness outcome for `202606/4` differed, giving candidate scores of 2/10 and 3/10. Both arms rejected the candidate. The records show variation between the evaluations, and its cause remains unknown. This single-seed pilot recorded one refresh and one accepted update, which is insufficient to infer that refreshing reduces overfitting.

### HARP paired 12-epoch pilot

Use the same Qwen endpoint and frozen non-thinking configuration as the LiveMath pilot.
Each arm draws four training examples per epoch from the HARP training partition.
Seed 0 selects the same ten active questions, ten reserve questions and 61 held-out
test questions for both arms. A refresh replaces two questions after three stagnant
epochs. Test scoring begins after evolution and covers the initial skill and each
accepted skill.

```bash
cd ~/Validation_Overfitting_Mitigations
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
harp() { ~/envs/vo/bin/python -m validation_overfitting.harp_pilot "$@"; }
harp run --arm fixed
harp run --arm refresh_on_plateau
harp compare
```

After an interruption, use `harp resume --arm fixed` or
`harp resume --arm refresh_on_plateau`. Each arm writes its completed epochs
to `pilots/harp_12epoch/qwen/seed_0/<arm>/metrics/epochs.csv`. The file includes
training accuracy, candidate accuracy, the incumbent's validation counts before
and after each decision, refresh IDs, and the incumbent's score on the refreshed
set. Test accuracy is filled in after evolution. Rejected updates carry forward
the last retained skill's test accuracy. The compare command produces a combined
`epochs.csv` and `comparison.json` in the seed directory.
