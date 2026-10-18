# Qwen3-8B with thinking enabled

This is a separate research condition using the official
[Qwen/Qwen3-8B checkpoint](https://huggingface.co/Qwen/Qwen3-8B), pinned to
`b968826d9c46dd6066d109eabc6255188de91218`. The experiment and smoke configs
include it under `qwen3_8b_thinking`. Its solver, error tagger and candidate
writer all use thinking mode. Model weights stay fixed.

| Setting | Existing Qwen3-4B | Added Qwen3-8B |
|---|---|---|
| Experiment model name | `qwen` | `qwen3_8b_thinking` |
| Checkpoint | `Qwen/Qwen3-4B` | `Qwen/Qwen3-8B` |
| Thinking | Disabled | Enabled |
| Local endpoint | `http://localhost:8000/v1` | `http://localhost:8001/v1` |
| Endpoint override | `QWEN_API_BASE` | `QWEN3_8B_API_BASE` |
| Solver / proposer temperature | 0.0 / 0.7 | 0.6 / 0.6 |
| Solver / proposer output budget | 4,096 / 8,192 tokens | 32,768 / 32,768 tokens |
| Server context budget | 32,768 tokens | 40,960 tokens |
| vLLM tmux session | `vllm` | `vllm_qwen3_8b_thinking` |
| vLLM log | `logs/vllm.log` | `logs/vllm_qwen3_8b_thinking.log` |
| Resume list | `scripts/server/runs.txt` | `scripts/server/runs_qwen3_8b_thinking.txt` |
| Results under the default output root | `results_v5/harp/greedy/qwen/...` | `results_v5/harp/greedy/qwen3_8b_thinking/...` |

The new launcher uses Qwen's thinking settings: temperature 0.6, the pinned
checkpoint's generation defaults (`top_p=0.95`, `top_k=20`), and a 32,768-token
output budget. Thinking and the final answer share that budget. The server's
40,960-token context leaves 8,192 tokens for prompts when the full output budget
is requested. These choices follow the [model card's recommendations](https://huggingface.co/Qwen/Qwen3-8B#best-practices).

vLLM 0.11.0 uses `--reasoning-parser qwen3` to expose reasoning in
`reasoning_content` and the final answer in `content`. This keeps the existing
DSPy solver and proposer interfaces working without training-loop changes.
The launcher verifies both fields before launching experiments, including when
reusing an already running server. See the [vLLM reasoning documentation](https://docs.vllm.ai/en/v0.11.0/features/reasoning_outputs.html).

## Hardware

Use a larger GPU allocation than the 16 GB MIG slice described in the main
server guide. The official BF16 weights alone are about 16.4 GB, and vLLM also
needs memory for the KV cache and runtime. The launcher uses the original BF16
checkpoint and defaults to four concurrent experiment requests. Select the
GPU with `CUDA_VISIBLE_DEVICES` when needed. Running both servers requires
enough memory for both, or separate GPUs; the new launcher starts its own session.

## Start or resume a 25% run

Run the existing environment setup first if needed:

```bash
bash scripts/server/01_setup.sh
```

Start the thinking server and resume/start the 8B run in one command:

```bash
bash scripts/server/qwen3_8b_thinking.sh resume harp 0 0.25
```

To start only the server or verify its reasoning output:

```bash
bash scripts/server/qwen3_8b_thinking.sh start
bash scripts/server/qwen3_8b_thinking.sh check
```

With no run arguments, `resume` reads its dedicated list (initially
`qwen3_8b_thinking harp 0 0.25`):

```bash
bash scripts/server/qwen3_8b_thinking.sh resume
```

Extensions retain the existing total-extension semantics:

```bash
# 30 total epochs with the default epochs: 10 configuration.
bash scripts/server/qwen3_8b_thinking.sh resume harp 0 0.25 --extend-epochs 20
```

For the smoke config:

```bash
CONFIG=configs/smoke.yaml bash scripts/server/qwen3_8b_thinking.sh resume harp 0 0.25
```

Run logs are `logs/run_qwen3_8b_thinking_harp_seed0_val0.25.log`. Attach to the
experiment using the usual `tmux attach -t exp`; the window name also contains
`qwen3_8b_thinking`. The main status script lists the new model's result folders
alongside the existing Qwen results.

To inspect launch commands without starting either process:

```bash
DRY_RUN=1 bash scripts/server/qwen3_8b_thinking.sh resume harp 0 0.25
```

The launcher pins `QWEN3_8B_API_BASE` for experiment processes. For a directly
invoked CLI with a separately hosted 8B thinking endpoint, set that variable
and use `--model qwen3_8b_thinking` with the normal run command.

The 8B condition changes both model size and decoding mode relative to the
existing 4B condition. Interpret results as a comparison of these complete
conditions. Dataset splits, proposal rules, validation selection, acceptance,
baseline behavior, and checkpoint logic use the same training implementation.
