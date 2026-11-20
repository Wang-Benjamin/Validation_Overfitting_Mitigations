# Validation overfitting mitigations

Qwen3-8B thinking has separate BF16 (`qwen3_8b_thinking`) and GPU-only FP8
(`qwen3_8b_fp8_thinking`) conditions. Use the FP8 launcher for the 16 GiB H200
MIG allocation. See the [8B launcher guide](scripts/server/QWEN3_8B_THINKING.md)
for commands, memory settings and distinct result paths.

This project measures whether repeatedly selecting skill-document updates on the
same validation examples improves validation accuracy without improving held-out
test accuracy. Model weights are fixed. A training epoch is one inference pass
over one dataset's training split, followed by feedback-driven skill proposals.
Llama, DeepSeek, and Qwen are run independently, and no examples or skills are
shared between MATH, BigCodeBench, and MMLU-Pro.

## Protocol

Each run starts with an empty skill document and a fixed output-format wrapper.
The solver sees the task, returns one answer, and receives no grading tests before
that answer. The grader evaluates it; only training answers and their grading
feedback reach the skill proposer. The same model proposes a configurable number
of complete replacement skill documents. Every candidate is evaluated on the
same fixed validation subset. A candidate replaces the incumbent only when its
validation accuracy is strictly higher. The test set is evaluated at baseline
and after accepted changes; its results never enter proposal or selection prompts.
Each run's empty-skill baseline scores only that run's selected validation
subset, plus the full test set.

The current error-grounded proposer summarizes training failures as an evidence
ledger with counts and record IDs, then gives each candidate a different failed
training example to inspect. Candidates are asked for a transferable
trigger/action/check rule. Prior candidate texts are used to regenerate exact
repeats and minor rewrites before validation scoring; prior validation and test
scores are not supplied to the proposer. The writer's training-only dossier is
saved in `train/epoch_NNN_error_evidence.jsonl`. This protocol is tagged
`error_grounded_v1` and uses `results_v3` to keep older runs separate.

The default design uses 10 epochs, seeds 0–2, four candidates per epoch, and
nested 25%, 50%, and 100% validation subsets. Accuracy is the fraction of
examples graded correct. FAR is the fraction of accepted skill changes whose
test accuracy stays the same or falls; it is undefined until a change is accepted.
Each epoch's training accuracy measures the skill used for that training pass;
its validation and test accuracy measure the skill retained after selection.

The solver and feedback-to-skill proposer are DSPy modules built from explicit
signatures and `dspy.Predict` calls. MATH and MMLU-Pro use `dspy.Example` and
`dspy.Evaluate` with deterministic grading metrics; BigCodeBench uses its
batched Docker evaluator. The outer epoch loop records every candidate and
applies the fixed acceptance rule. It does not call a DSPy optimizer or
fine-tune model weights: the experimental intervention is the skill document.

| Dataset | Task and split policy | Grader |
| --- | --- | --- |
| [MATH](https://huggingface.co/datasets/baber/hendrycks_math) | Keep its 5,000 published test examples; drop repeated training problems and training copies of test problems, then take 15% of the remaining published training examples for validation. | Extract the final boxed answer and use `math-verify` equivalence. |
| [BigCodeBench](https://huggingface.co/datasets/bigcode/bigcodebench) | Use the Instruct prompt from one configured version and seeded 70/15/15 splits. | Run the official evaluator in an isolated Docker container; all tests stay hidden until grading. |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | Repartition its labeled validation and test records 70/15/15, stratified by category. These scores are not leaderboard-comparable. | Exact answer-option letter. |

The loader resolves and records the Hugging Face commit SHA, split IDs, and
content hashes. Each model–dataset–seed–validation-size combination has its own
directory containing skill versions, candidate scores, predictions, epoch history,
and plots. Interrupted epochs can be retried without overwriting earlier
candidate artifacts; completed epochs are the durable checkpoints.

## Setup

Use Python 3.10–3.14 and install the package:

```bash
python -m pip install -e '.[test]'
```

Copy [`configs/experiment.example.yaml`](configs/experiment.example.yaml), replace
the model IDs, and set the listed endpoint environment variables. All three
endpoints must offer an OpenAI-compatible chat API. For BigCodeBench, supply a
reviewed, digest-pinned evaluator Docker image. The evaluator runs without
network access against the pinned task data and does not execute generated code
in the Python process.

Begin with one model and dataset to check cost and grading:

```bash
validation-overfitting estimate --config configs/experiment.yaml \
  --model llama --dataset math --seed 0 --validation-fraction 1.0
validation-overfitting run --config configs/experiment.yaml \
  --model llama --dataset math --seed 0 --validation-fraction 1.0
```

Omit filters to run the configured sweep. The command resumes matching run
directories. Plot existing results again with:

```bash
validation-overfitting plot --runs-dir runs
```

Output includes per-run accuracy, accepted-gain scatter, and FAR plots; an
epoch-by-validation-size gain-gap heatmap; and a `summary.csv` grouped by model,
dataset, and validation size. Run tests with `python -m unittest discover -s tests`
or `python -m pytest` when pytest is installed.

## Reproducibility boundaries

Model IDs, endpoint settings, dataset revision hashes, prompts, decoding
temperatures, skills, and predictions are saved with each run. Hosted or remote
models can still change behavior behind the same endpoint; use versioned model
IDs and record the served checkpoint separately. The MMLU-Pro repartition and
BigCodeBench internal splits are designed for this adaptive-selection study,
not benchmark leaderboard comparison.

## Validation subset rotation (3.2)

After starting Qwen3-4B with `bash scripts/server/02_start_vllm.sh`, create a
rotation config from the experiment config and launch it from the repository
root:

```bash
cp configs/experiment.yaml configs/subset_rotation.yaml
echo 'validation_sampling: per_epoch' >> configs/subset_rotation.yaml
CONFIG=configs/subset_rotation.yaml bash scripts/server/03_run.sh harp 0 0.25
```

This runs 10 epochs. Each epoch draws 25% of the validation pool without
replacement using the run seed and epoch number. A question can appear in
multiple epochs. The incumbent and all candidates are scored on the same
sample, and the history records the sample IDs and incumbent score.
Results use the `greedy_subset_rotation` method directory. Use the same
seed and fraction for the fixed-validation comparison.

Compare test accuracy at epoch 0 and epoch 10 for both methods. Within an
epoch, the validation delta compares scores on the same questions. Across
epochs, validation scores reflect both skill performance and sample changes.
