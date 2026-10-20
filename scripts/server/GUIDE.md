# Running the experiments on the JupyterHub GPU server

For **Qwen3-8B thinking**, use the [dedicated launcher guide](QWEN3_8B_THINKING.md).
The 16 GiB H200 MIG allocation uses `qwen3_8b_fp8_thinking` and
`bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25`.
The BF16 condition remains `qwen3_8b_thinking`; the commands below retain the
existing Qwen3-4B setup.

This folder contains the full procedure for running the experiments on the university JupyterHub GPU server. The server **resets about every 24 hours** and wipes the system folders, including `/opt/conda`. Everything these scripts install lives under `$HOME`, so after a reset one command brings the model and every run back. Each script is safe to run again.

| File | Purpose |
|---|---|
| `00_resume.sh` | **After a reset:** checks the environments, starts vLLM in tmux session `vllm`, then restarts the runs in `runs.txt`. Supply `harp 0 0.25` to select that run directly. Does nothing for runs already up; `DRY_RUN=1` only prints what it would do |
| `runs.txt` | The runs `00_resume.sh` restarts, one per line: `<model> <dataset> <seed> <fraction> [extra run arguments]` |
| `01_setup.sh` | First-time install under `$HOME`: Miniforge with tmux (`~/miniforge3`), vLLM 0.11.0 (existing Conda prefix or `~/.conda/envs/vllm128`), the experiment code (`~/envs/vo`); then runs the tests |
| `02_start_vllm.sh` | Starts Qwen3-4B with thinking disabled in tmux, waits until it is ready, and checks that thinking really is off |
| `03_run.sh` | Starts or resumes one experiment in its own window of tmux session `exp` (16 concurrent requests by default) |
| `04_status.sh` | Shows whether vLLM and the runs are up, plus the accuracy of every epoch so far |
| `05_backup.sh` | Packs the results folder into `backups/` for download |
| `06_restore.sh` | Puts a backup back after a reset so the experiment can resume |
| `common.sh` | Settings shared by the scripts (model, versions, port, …) |

Run every script from the **repository root**, e.g. `bash scripts/server/01_setup.sh`.

---

## 1. The server

| Item | Details | Consequence |
|---|---|---|
| GPU | MIG slice `1g.18gb` of an NVIDIA H200 NVL: 16 GB memory, 16 SMs (about 1/8 of the card) | Fits a ~8 GB model such as Qwen3-4B. Llama 3 8B in full precision does not fit |
| Driver | Supports up to CUDA 12.8 | The latest vLLM (needs CUDA 13) does not work; use `vllm==0.11.0` |
| Resets | About every 24 hours; system folders such as `/opt/conda` are wiped | Install under `$HOME` (01_setup.sh) and restart with `00_resume.sh`; back results up off the server |

How the pieces fit:

```
experiment code (~/envs/vo, tmux session exp)
   │  OpenAI-style HTTP requests to localhost:8000 with key "local"
   ▼
vLLM (resolved Conda environment, tmux session vllm) ── runs Qwen/Qwen3-4B on the GPU
```

The experiment code does not load the model itself; it only sends requests. Start vLLM first, then the experiment.

---

## 2. First time, and after every server reset

```bash
# First time only: get the code and install everything under $HOME
# (~10–15 minutes; vLLM is several GB)
git clone https://github.com/Wang-Benjamin/Validation_Overfitting_Mitigations.git
cd Validation_Overfitting_Mitigations
bash scripts/server/01_setup.sh

# List the runs to keep going in scripts/server/runs.txt, e.g. `qwen harp 0 0.25`.

# After every reset (and the first time): start vLLM and every listed run.
# The first start downloads the ~8 GB model into ~/.cache/huggingface.
bash scripts/server/00_resume.sh

# Or select one run directly, overriding runs.txt:
bash scripts/server/00_resume.sh harp 0 0.25

# Watch the runs: tmux attach -t exp   (detach with Ctrl+B, then D)
# One extra run without listing it: bash scripts/server/03_run.sh harp 0 1.0

# 5. Check progress at any time
bash scripts/server/04_status.sh

# 6. Back up every one or two epochs, then right-click the file in backups/ and download it
bash scripts/server/05_backup.sh
```

- **`git clone` asks you to log in**: the repo is private. Sign in with your GitHub account, using a personal access token as the password.
- **Running Qwen does not need a Hugging Face login**; the model downloads directly. To switch to Llama later, request access on Hugging Face first, then run `hf auth login`.
- **vLLM and the runs live in tmux**, so closing the terminal does not stop them. `~/miniforge3/bin/tmux attach -t vllm` or `-t exp` shows them; logs are in `logs/`.
- **If `00_resume.sh` reports missing environments**, the reset also wiped `$HOME`; run `01_setup.sh` again.
- **Keep the JupyterHub browser tab open**: an idle server may be shut down early.

---

## 3. Current experiment settings (`configs/experiment.yaml`)

```yaml
  - name: qwen
    model: openai/Qwen/Qwen3-4B          # must match the model name vLLM serves exactly
    api_base: http://localhost:8000/v1   # the local vLLM server
    api_base_env: QWEN_API_BASE          # this env var wins over api_base; 00_resume.sh and 03_run.sh pin it to the local server

epochs: 10
validation_fractions: [0.25, 0.5, 0.75, 1.0]
proposer_protocol: v3      # per-error tagging + targeted sections
output_dir: results_v6     # chain-of-thought solver; v5 (direct answers, temperature 0) remains in results_v5
summary_mode: error_tagging
max_feedback_chars: 24000
train_examples: 1000        # 1,000 training problems per epoch
train_sampling: per_epoch   # a new sample each epoch (fixed = the same sample every epoch)
```

**Notes:**
- **Qwen runs with thinking disabled.** This is plain `Qwen/Qwen3-4B` with thinking turned off by the `configs/templates/qwen3_no_think.jinja` template. The group config originally named `Qwen3-4B-Thinking-2507`; results from the two are not comparable.
- **Training-set sampling.** Each epoch draws 1,000 HARP training problems, seeded by the run seed and epoch number. Validation and test membership stay fixed for the run.
- **Proposer protocol v3.** Every wrong training answer is tagged with one type from `configs/error_types.yaml` and a one-sentence cause; the proposer sees the training problem, the end of the answer, the gold answer and the HARP reference solution (training problems only; the solver never sees solutions). Code counts the tags into `train/epoch_NNN_error_table.json` (also rendered as `epoch_NNN_summary.md`). Candidate k writes only the section for the k-th most frequent error type; code splices it into the current skill, so the rest of the skill is kept. Sections that mention reference answers, specific examples or answer letters, tell the solver to refuse, or copy training text are regenerated. Candidate events record `target_error_type`. The previous protocol (`proposer_protocol: error_grounded_v1`, `summary_mode: map_reduce`) remains selectable; its runs are in `results_v3`.
- **Interrupted v3 epochs.** Tags are saved one by one in `checkpoints/epoch_EEE/error_tags.jsonl`; after `00_resume.sh` only the untagged answers are sent again (the log says `reusing N saved tags`).
- **These settings are recorded** in each run's `config.json` and `manifest.json` and cannot change mid-run. After changing `epochs`, `train_examples` or `max_feedback_chars`, use a new `output_dir`; otherwise the program stops with `Existing artifact differs`.

---

## 4. Timing (on this 1g.18gb slice)

| Setting | Speed |
|---|---|
| `VO_NUM_THREADS=1` | ~56 tokens/s, one problem every 9–10 seconds |
| `VO_NUM_THREADS=16` (default) | ~700 tokens/s, ~150 problems per minute |

| Stage | Approximate time (1,000 training problems per epoch) |
|---|---|
| Baseline (selected validation subset + full test; once per run) | Varies with validation fraction |
| Solve 1,000 training problems | ~7 minutes |
| Summarize training feedback (~95 chunks, **strictly one after another**) | ~30–50 minutes (estimate) |
| Write 4 candidate skills | a few minutes |
| Score the 4 candidates on the validation set | ~30 minutes |
| Re-run the test set when a new skill is accepted | ~33 minutes |
| **Total per epoch** | **~1.2–2 hours; ~25–40 hours for 20 epochs** |

Each feedback-summary step needs the previous step's result, so it cannot run in parallel and `VO_NUM_THREADS` does not speed it up. During this stage the vLLM log shows `Running: 1 reqs`; that is expected.

---

## Aggregating results and measuring noise

```bash
# Mean ± std over seeds per validation fraction, plus summary.csv, per dataset/method/model:
#   results_v6/summary/<dataset>/<method>/<model>/aggregate.json
validation-overfitting aggregate --runs-dir results_v6

# Evaluation noise of the empty skill (repeat 0 is the shared baseline) and, with
# --placebo, the placebo selection control; results in results_v6/<dataset>/noise/<model>/seed_<seed>/
validation-overfitting noise --config configs/experiment.yaml --dataset harp --model qwen --seed 0 --repeats 4 --placebo
```

- `aggregate.json` also holds, per fraction: test accuracy per level and subject, an exact McNemar test of every accepted skill against the previous one, the FAR reference values (observed FAR, `far_if_real`, `far_if_placebo`, with bootstrap 95% intervals), and the Spearman correlation between candidates' validation and test-subset scores with the test rank of the selected candidate.
- `acceptance` in `experiment.yaml` chooses the rule (`greedy`, or `threshold` with `min_gain`); the rule names the `<method>` folder (`greedy`, `threshold_0p01`).
- `candidate_test_examples` (default 300) scores every candidate on a fixed test subset for analysis; it never affects which candidate is accepted.
- The noise and placebo measurements never change a run; at solver temperature 0 the noise repeats measure only serving nondeterminism.

---

## vLLM throughput check (report only)

`bash scripts/server/bench_vllm.sh` restarts vLLM four times and sends the same 200 HARP validation prompts (empty skill, the experiment's own solver path) to each variant: (a) the current flags, (b) `--enable-prefix-caching`, (c) `--kv-cache-dtype fp8`, (d) the `Qwen/Qwen3-4B-FP8` weights, served under the name `Qwen/Qwen3-4B`. Each variant appends one line to `logs/vllm_throughput.jsonl` with output tokens/s and accuracy. At the end vLLM is restarted with the current flags. It refuses to run while runs are active (`FORCE=1` overrides). Nothing in the experiment config changes; switching the model or dtype for real runs changes results and needs a decision first.

---
## 5. Saving results and resuming

Each new run's results are in `results_v6/<dataset>/<method>/<model>/val_<fraction>/seed_<seed>/`, e.g. `results_v6/harp/greedy/qwen/val_10000/seed_0/` (the fraction is in basis points; `greedy` is the current selection method):

| File | Contents |
|---|---|
| `config.json`, `manifest.json` | The run's settings, the dataset source, and which problems are in each split |
| `baseline/` and `metrics/baseline.json` | Empty-skill answers on this run's selected validation subset and the full test set; baseline accuracy, path, and SHA-256 |
| `metrics/history.jsonl` | One record per epoch and per candidate skill |
| `skills/accepted/` | The accepted skills (`skill_000.md` is the empty starting skill) |
| `skills/candidates/epoch_NNN/` | Every candidate skill of an epoch and its validation score |
| `train/epoch_NNN_error_evidence.jsonl` | error_grounded_v1 only: counts and sampled failed training examples shown to the candidate writer |
| `train/epoch_NNN_error_table.json`, `train/epoch_NNN_error_tags.jsonl` | v3 only: the code-counted error table and the per-answer tags (type and cause) it was built from |
| `train/epoch_NNN_proposals.json` | Every candidate slot's attempts and rejection reasons (v3: target error type and lint issues) |
| `train/`, `validation/`, `test/` | Every answer and whether it was correct, per epoch (and per candidate on validation) |
| `plots/` | Figures, updated after each epoch |
| `checkpoints/<stage>/` | Resumable state of an unfinished epoch (answers so far, summary state, candidates); deleted when the epoch completes |
| `metrics/restarts.jsonl` | One line per stage that resumed from a checkpoint |

Each training run scores the empty skill on its selected validation subset and the full test set in its own `baseline/` folder. For example, a 0.25 run with 765 validation problems scores 192 validation problems at baseline. The separate `noise` command still uses a full-split baseline in `results_v6/<dataset>/<method>/<model>/baseline/seed_<seed>/` so its repeat measurements cover every validation problem.

`results_v6/<dataset>/dataset_info.json` records the dataset source and its SHA-256, the split sizes per level and subject, and the deduplication log; every seed shares it. Cross-run plots and `summary.csv` go to `results_v6/summary/`. Earlier output remains in `results_v5/` (direct-answer solver at temperature 0), `results_v4/` (v3 with a shared full-validation baseline), `results_v3/` (error_grounded_v1), and `results_v2/`.

**Resuming:** every answer, summary step and candidate is checkpointed as soon as it exists. Running `00_resume.sh` (or the same `03_run.sh` command) again continues an unfinished epoch where it stopped: only unanswered questions are sent to the model, and saved candidates are reused rather than regenerated. The history is the same as for an uninterrupted run.

**Selecting the validation fraction on resume:** `bash scripts/server/00_resume.sh harp 0 0.25` resumes only the Qwen/HARP/seed-0/25% run. With no arguments, `00_resume.sh` reads `scripts/server/runs.txt`, whose default entry is `qwen harp 0 0.25`. The YAML `validation_fractions` list specifies the available fractions; `runs.txt` selects which of those runs to restart. Starting a run with `03_run.sh` does not update `runs.txt`. Each selection is printed before launch, including its validation fraction.

**Running longer:** `validation-overfitting run ... --extend-epochs N` lets finished runs continue to the configured epochs plus N. N is the total extension, so repeating the command (for example after a reset) adds nothing; `config.json` is unchanged and the extension is recorded in `metrics/history.jsonl`.

**Back up before the server resets:** run `05_backup.sh` and download the file. After a reset, put it back with `06_restore.sh` before starting the experiment.

### What belongs in git

| Commit | Do not commit |
|---|---|
| Code, `configs/` (including `configs/templates/`), `scripts/` | `logs/` (`vllm.log`, `run_*.log`): they grow and change on every run |
| | `*.tgz` backups: binary files, and git keeps every version forever |
| | Run folders under `results/` (ignored except `summary/` and `dataset_info.json`): ~10–20 MB more per epoch |

`.gitignore` excludes `logs/` and new `*.tgz` backups. The archived MATH pilot in `runs_train1000/` is still committed; agree with the team before removing it from git (`git rm -r --cached runs_train1000`; the files stay on disk). The backup `runs_backup_20261009_0410.tgz` is no longer tracked but stays on disk.

To keep more results in git, commit only the summaries (`metrics/`, `config.json`, `manifest.json`, `plots/`), ideally on a separate branch or in a separate repo.

**While an experiment is running, do not switch branches on the server (`git checkout`) and do not use `git add .`.** Switching branches replaces code files that are in use; `git add .` stages every log and result.

---

## 6. Environment variables

| Variable | Set by | Purpose |
|---|---|---|
| `OPENAI_API_KEY=local` | `03_run.sh` | The qwen entry has no `api_key_env`, so the client uses this variable as the key. It must match `vllm serve --api-key local` |
| `QWEN_API_BASE=http://localhost:8000/v1` | `03_run.sh` | Wins over the config's `api_base`. Pinned to the local server so a leftover placeholder address cannot override it |
| `VO_NUM_THREADS=16` | `03_run.sh` (can override) | Number of requests sent to vLLM at once. While KV cache usage is low, try 24 or 32 |
| `MAX_MODEL_LEN=32768` | `02_start_vllm.sh` (can override) | vLLM's maximum request length. Use 24576 if 32768 does not fit in GPU memory |
| `CONFIG`, `MODEL_NAME` | all scripts (can override) | Default to `configs/experiment.yaml` and `qwen` |

Example: `VO_NUM_THREADS=32 bash scripts/server/03_run.sh harp 0 1.0`

---

## 7. Reading the logs

- **`Average Metric: N / N (100.0%)` in the run log (`logs/run_*.log`) is not the accuracy.** The DSPy step only collects answers; grading happens afterwards on the main thread, because math-verify only works there. For real accuracy, use `04_status.sh` or `baseline.json`.
- **`LM response was truncated`** means a response hit its output-token limit. Solvers use the configured limit (4,096 by default); the Qwen proposer uses at least 8,192. A truncated solver answer is usually graded wrong. If solver truncations exceed 1–2% of answers, consider raising the configured `max_tokens` for a new run.
- **`parsed_skill='harp'` with raw output containing input fields** means the model echoed DSPy's field scaffold instead of writing a skill. Candidate writing uses a custom DSPy adapter (`candidate writer format: markdown_chat_v1`) that sends one JSON context and reads Markdown directly. Responses containing DSPy field markers or a `length` finish reason are rejected. After updating the code and letting the failed process exit, `00_resume.sh` reuses saved training answers and summaries and retries candidate writing. The adapter change does not require a vLLM restart. Check the new candidate format line in the log to confirm the updated writer is running.
- **A candidate repeatedly duplicates an earlier skill.** Duplicate retries switch to another sampled training error when available. After three attempts, that slot is skipped and surviving candidates are scored. If none survive, the epoch records `proposal_status: no_valid_candidates`, keeps the skill and its validation/test scores, and advances without validation or test calls. Partial epochs record requested, valid, and skipped counts in `metrics/history.jsonl`; all proposal-slot attempts and the mapping to scored candidate indices are saved in `train/epoch_EEE_proposals.json`. `checkpoints/epoch_EEE/proposal.json` preserves generation progress during restarts. Endpoint, checkpoint, and grader exceptions still stop the process for diagnosis.
- **The vLLM log scrolls constantly.** It prints one `POST /v1/chat/completions ... 200 OK` line per problem and a throughput line every 10 seconds. That is normal.

---

## 8. Problems encountered and their fixes

| Error or symptom | Cause | Fix |
|---|---|---|
| `fatal: detected dubious ownership in repository` | The repo folder's owner differs from the current user | `01_setup.sh` adds it to git's `safe.directory` |
| `nvidia-smi: command not found` | The server was started without a GPU | In JupyterHub, stop the server and start it again with a GPU option |
| `CondaError: Run 'conda init' before 'conda activate'` | conda is not set up in this shell yet | `conda init bash && source ~/.bashrc` (`01_setup.sh` does this) |
| `The NVIDIA driver on your system is too old (found version 12080)` | The PyTorch bundled with the latest vLLM needs CUDA 13 | Use `vllm==0.11.0` (PyTorch 2.8 + CUDA 12.8) |
| `unrecognized arguments: --default-chat-template-kwargs` | vLLM 0.11.0 does not have this option | Disable thinking with `--chat-template configs/templates/qwen3_no_think.jinja` |
| `Qwen2Tokenizer has no attribute all_special_tokens_extended` | transformers 5.x is incompatible with vLLM 0.11.0 | `pip install "transformers>=4.56,<5"` |
| `validation-overfitting: No such file or directory` | The experiment code is not installed after a reset | In the base env, run `pip install -e '.[test]'` |
| `empty credential` / `no API key found for provider 'openai-chat'` | The client cannot find an API key | `export OPENAI_API_KEY=local` |
| Requests go to `your-endpoint.example` or `api.openai.com` | A placeholder address was exported earlier, and env vars win over the config | `03_run.sh` pins `QWEN_API_BASE`; when running by hand, `unset QWEN_API_BASE` first |
| 404 / model does not exist | The model name in the config differs from the name vLLM serves | Check the real name with `curl localhost:8000/v1/models -H "Authorization: Bearer local"` |
| `Math-Verify 'parse' function doesn't support threaded environment` | math-verify's timeout only works on the main thread | Fixed: in `dspy_evaluation.py`, worker threads only collect answers and grading runs on the main thread |
| `task text appears in both train and validation` | The MATH training set contains duplicate problems | Fixed: `data.py` deduplicates before splitting |
| `Existing artifact differs` | Resuming an old run with changed settings | Use a new `output_dir` |
| `model response has no nonempty 'skill_document' field` | A candidate response was empty or truncated before DSPy parsed its output field | The proposer retries twice. If all attempts fail, inspect `logs/run_*.log` for truncation warnings; the saved training answers and summary checkpoint remain reusable. |
| A `Terminated` message appears long after the fact | bash reports a stopped background job only when it next shows a prompt | Check the real state with `04_status.sh` or `ps` |

---

## 9. Steps from the first attempt that can be skipped

- `pip install torch torchvision --index-url .../cu118`: the experiment code does not use PyTorch, and vLLM has its own environment.
- `pip install vllm` (latest version): it needs CUDA 13, which this server does not support.
- Placeholder variables such as `export LLAMA_API_BASE=...` or `export LOCAL_KEY=...`: not needed for Qwen.
- Hand-editing `dspy_evaluation.py` or hand-generating the template: both are already in the repo.
