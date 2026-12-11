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

## Upstream-aligned SkillOpt

[`configs/skillopt_vanilla.yaml`](configs/skillopt_vanilla.yaml) (HARP) and
[`configs/skillopt_math_vanilla.yaml`](configs/skillopt_math_vanilla.yaml) (MATH)
run SkillOpt as close to the pinned upstream defaults
(`configs/_base_/default.yaml` at `1a44050`) as the experiment allows. They
write to `results_v8/`, separate from the v3 protocol in `results_v7/`.

| Setting | v3 protocol (`skillopt.yaml`) | Upstream-aligned (`*_vanilla.yaml`) |
| --- | --- | --- |
| Optimizer model | Qwen3-4B (the target itself) | `gpt-5.5`, reasoning effort `medium` (upstream default) |
| Optimizer request | `max_tokens`, temperature 0.7, seed | Upstream's form: `max_completion_tokens`, `reasoning_effort`, no temperature or seed |
| Optimizer completion cap | 4,096 | 16,384 (upstream stages request 16,384) |
| Solver completion cap | 4,096 | 16,384 (upstream math benchmark) |
| Epochs / training examples | 10 epochs × 200 sampled | 4 epochs × whole training split (`train_examples: all`) |
| Slow update | gated on validation | force-accepted into the training skill (upstream) |
| Optimizer prompts | + HARP/MATH guidance and JSON escaping example | upstream prompts only (`proposal_guidance: none`) |

Unchanged in both: batch 40, minibatch 8, merge 8, edit budget 4 → 2 (cosine),
meta skill, strict validation gate for fast updates (ties rejected), Qwen3-4B
target with thinking off at temperature 0.

**Remaining deviations from upstream**, kept because the study needs them:
the empty initial skill; the HARP/MATH solver prompt and grader; the full
test split measured on the retained best skill at every changed epoch (upstream
evaluates `best_skill.md` once after training, and its end-of-training
validation of the final, possibly slow-updated, skill is skipped); validated,
cached and resumable endpoint calls, with an invalid optimizer response
regenerated using its error message (unconstrained for a hosted optimizer).

**Slow updates.** With `slow_update_gate: false` the guidance enters the
skill used for further training without a validation pass, exactly as upstream.
The retained best skill, which is the one tested and reported, does not change.
Each such update appears in `metrics/events.jsonl` with
`action: force_accept`, `unvalidated_training_change: true` and a snapshot in
`skills/training/`, and is counted as `force_accepted` in `proposal_outcomes`.

**Optimizer endpoint.** Set the key in the environment, or for tmux launches
in `~/.config/validation_overfitting/optimizer_api_key` (or the path in
`OPTIMIZER_API_KEY_FILE`), which the run window reads at start so the key never
appears in commands or logs. `OPTIMIZER_API_BASE` selects another
OpenAI-compatible provider, such as an Azure OpenAI `/openai/v1` endpoint.
`OPENAI_API_KEY` stays the local vLLM key.

```bash
mkdir -p ~/.config/validation_overfitting
printf '%s' "$YOUR_OPENAI_KEY" > ~/.config/validation_overfitting/optimizer_api_key
chmod 600 ~/.config/validation_overfitting/optimizer_api_key

CONFIG=configs/skillopt_vanilla.yaml bash scripts/server/skillopt.sh estimate \
  --model qwen --dataset harp --seed 0 --validation-fraction 0.25
CONFIG=configs/skillopt_vanilla.yaml bash scripts/server/03_run.sh harp 0 0.25
```

**Cost.** A whole-split epoch has many more gate decisions: HARP's 3,568
training problems give 90 steps per epoch, each scoring its candidate on the
selected validation subset (192 problems at 0.25, 765 at 1.0), and about eight
optimizer calls. Four epochs at 0.25 are roughly 14,000 training and 69,000
validation answers plus about 3,000 `gpt-5.5` calls; use `estimate` first.
A smaller `train_examples` reduces cost but departs from the upstream default.

## Disjoint validation partitions

SkillOpt can split the selected HARP or MATH validation pool into balanced,
disjoint partitions, stratified by difficulty and subject. `--validation-fraction`
selects the pool before partitioning. With the entire HARP pool and four
partitions, each has 191 or 192 items.

```bash
# Rotating condition: a fresh partition at each epoch.
validation-overfitting skillopt run --config configs/skillopt_vanilla.yaml \
  --model qwen --dataset harp --seed 0 --epochs 4 --validation-fraction 1.0 \
  --validation-partitions 4 --validation-partition-schedule per_epoch

# Matched fixed condition: reuse the same first partition for all four epochs.
validation-overfitting skillopt run --config configs/skillopt_vanilla.yaml \
  --model qwen --dataset harp --seed 0 --epochs 4 --validation-fraction 1.0 \
  --validation-partitions 4 --validation-partition-schedule fixed
```

The `per_epoch` schedule uses each partition in order. The first epoch shares
its partition with the baseline. At each switch, SkillOpt re-scores the
retained skill on the active partition before gating edits. Ungated slow
guidance can still enter the training skill. The retained, validated skill is
the gate reference and the skill measured on the test split.

After the current target finishes, you can reuse the same partitions in the
same order by extending with `--reuse-validation-partitions`. For example,
after 10 epochs with 10 partitions, `extend --additional-epochs 10
--reuse-validation-partitions` uses partition 1 again in epoch 11 and partition
10 in epoch 20. The extension continues the saved skill, optimizer state, and
epoch numbering. Each visit evaluates the incumbent and any gated candidates
on the same partition, with a separate score cache for the visit. The reuse
choice is saved in the training plan, so an interrupted extension can use
`resume`. Use the same partition count and schedule with `resume`, `extend`,
`estimate`, and `status`.

The run directory includes `partitions_<count>_<schedule>`, and `manifest.json`
records the ordered IDs and hashes. Step and epoch metrics identify the active
partition and count incumbent re-evaluations. Validation deltas compare skills
on the same partition, while the final test score evaluates the final retained
skill. `estimate` lists the extra incumbent answers for the planned switches.

## LiveMathematicianBench with Qwen3.5-4B

[`configs/skillopt_livemath.yaml`](configs/skillopt_livemath.yaml) measures
adaptive validation overfitting on the benchmark where the SkillOpt paper
reports its largest small-model gain (Qwen3.5-4B, 22.4 → 52.0). Everything on
the benchmark side is upstream's: SkillOpt's own `livemathematicianbench`
environment class (rollout prompt, per-seed answer-choice shuffling, answer
parser, analyst prompts, initial skill) and its published ID split, vendored
unchanged in `datasets/livemath_split.json` (train 35, validation 17, test
125; dataset revision `b72450f`). Seeds share the split and change choice
shuffling, epoch order and sampling. Target requests use upstream's form
(`model`, `messages`, `max_tokens`), so Qwen3.5's own defaults apply: thinking
on and its recommended sampling. The optimizer is `gpt-5.5`, as in the
upstream-aligned configs above, reached through OpenRouter
(`openai/gpt-5.5`; the OpenRouter key goes in the optimizer key file).
Results go to `results_v9/`.

```bash
bash scripts/server/qwen35_livemath.sh setup   # once: conda env with vLLM >= 0.17
bash scripts/server/qwen35_livemath.sh start   # Qwen3.5-4B, --reasoning-parser qwen3
bash scripts/server/qwen35_livemath.sh data    # download and check the split (HF_TOKEN if needed)
bash scripts/server/qwen35_livemath.sh run 0   # seed 0; run again to resume
bash scripts/server/qwen35_livemath.sh status 0
```

**Measuring overfitting.** With `candidate_test_evaluation: true` every
candidate the gate scores is also scored on the 125-item test split; the
result is recorded only (`candidate_test_accuracy`, `candidate_test_delta` in
`metrics/events.csv`) and never reaches the optimizer or the gate.
`summary.json` → `candidate_selection` compares the validation and test change
of accepted and rejected candidates: for accepted ones,
`mean_gap` = mean(validation delta − test delta) is the optimism added by
selecting on 17 validation items (one item is 5.9 points).

**Re-measurement.** One evaluation of a skill is noisy here (thinking is
sampled, and many answers sit near the 16,384-token limit: the same skill
scored 56.0 and 63.2 on two test passes). `qwen35_livemath.sh remeasure <seed>`
evaluates every skill of a finished run again (accepted versions and every
gated candidate; default 5 validation and 3 test passes, fresh samples, the
run's own choice order and limits) without touching the run or calling the
optimizer. `<run>/remeasure/summary.json` reports, per gate decision, the
gate's single validation change, the re-measured validation and test changes
against the retained skill (test with an item-level standard error),
*selection luck* (gate score minus re-measured validation mean) and the
*validation-to-test gap*. Passes run round-robin over skills, so a stopped
re-measurement is balanced and `--report` summarizes it; rerunning resumes.

**Differences from upstream**, besides those listed above:

- *Backported fix (upstream #309).* At the pinned commit the rollout writes
  each item under `predictions/_mapped-<sha256>` (`202602:12` is not a portable
  path segment) while the analyst still reads `predictions/<id>`, finds no
  trajectory and ends every step with "no usable patches". Upstream main
  resolves the mapped directory in the reader; here a relative link from the
  raw ID gives the pinned reader the same files.
- *Failed calls are not scored.* Upstream scores a target call that raised as
  wrong and keeps that row on resume. Here the run stops instead, the row is
  removed, and resuming asks again. Wall-clock timeouts stay scored wrong, as
  upstream.
- *Time limit and concurrency.* Upstream allows 300 s per call with 64
  workers on its deployment. On one 16 GB GPU the config uses 16 workers and
  `livemath_exec_timeout: 1800`, so a slow GPU does not turn into wrong answers.
- The test split is measured at baseline, at every changed epoch and for
  every candidate, as described above for the other configs.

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

If a local Qwen analyst hits its output limit, the corrective request asks for
concise JSON, omits the previous response's text excerpt, and uses vLLM's
repetition penalty of 1.15. The completion cap remains the same and the
result must pass the existing JSON and edit checks. Normal requests keep
their original sampling settings. Matching runs saved before this change can
use `skillopt resume` with their existing configuration and caches. The
run records its adoption in `optimizer_analyst_length_retry.json`.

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
