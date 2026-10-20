# Qwen3-8B with thinking enabled

For the **16 GiB H200 MIG allocation**, start the GPU-only FP8 condition:

```bash
bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25
```

This uses `qwen3_8b_fp8_thinking` and its own baselines, checkpoints and results.
It starts a new research condition; it does not continue a BF16 checkpoint.

The original BF16 research condition uses the official
[Qwen/Qwen3-8B checkpoint](https://huggingface.co/Qwen/Qwen3-8B), pinned to
`b968826d9c46dd6066d109eabc6255188de91218`. The experiment and smoke configs
include it under `qwen3_8b_thinking`. Its solver, error tagger and candidate
writer all use thinking mode. Model weights stay fixed.

The FP8 condition uses the official
[Qwen/Qwen3-8B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen3-8B-FP8), pinned to
`220b46e3b2180893580a4454f21f22d3ebb187d3`. It keeps the same thinking template,
sampling settings, output budget and training implementation. It runs on GPU
with prequantized FP8 weights and an FP8 E4M3 context cache with calculated
scales. CPU weight offloading and CPU swap are both disabled. Quantization can
change answers, so evaluate it as a separate research condition.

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

The FP8 condition has these distinct settings:

| Setting | Qwen3-8B-FP8 thinking |
|---|---|
| Experiment model name | `qwen3_8b_fp8_thinking` |
| Checkpoint | `Qwen/Qwen3-8B-FP8` |
| Endpoint / override | `http://localhost:8002/v1` / `QWEN3_8B_FP8_API_BASE` |
| vLLM tmux session | `vllm_qwen3_8b_fp8_thinking` |
| Server log | `logs/vllm_qwen3_8b_fp8_thinking.log` |
| Resume list | `scripts/server/runs_qwen3_8b_fp8_thinking.txt` |
| Results | `results_v5/harp/greedy/qwen3_8b_fp8_thinking/val_02500/seed_0/` |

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

The BF16 checkpoint loaded 15.2683 GiB of weights in the supplied startup log.
It cannot fit its weights and 40,960-token BF16 cache in a 16 GiB allocation.
The subsequent sampler-warm-up failure was an NVML assertion in PyTorch's
out-of-memory reporting path, after the weights had already filled the slice.

The official FP8 weight index lists 9,438,648,320 bytes (about 8.79 GiB). The
40,960-token FP8 cache needs about 2.81 GiB for one full sequence. Together these
leave room for runtime memory within the default 14.4 GiB executor budget on
the 16 GiB slice. Actual startup still depends on free memory and vLLM's runtime
profiling; this configuration must be verified on the GPU server.

Both 8B launchers use conservative serving limits: one active sequence,
1,024 prefill tokens per step with chunked prefill, and eager execution without
CUDA graph capture. Experiment requests still use four client threads by
default; vLLM queues them. The 32,768-token output limit is unchanged.
These controls follow [vLLM's memory guidance](https://docs.vllm.ai/en/v0.11.0/configuration/conserving_memory.html).
The FP8 cache and scale calculation follow the
[vLLM cache documentation](https://docs.vllm.ai/en/v0.11.0/features/quantization/quantized_kvcache.html).

### vLLM 0.11.0 FP8 compatibility

The FP8 startup log showed successful weight loading (8.8011 GiB), followed by
`AttributeError: 'NoneType' object has no attribute 'enable_kv_scales_calculation'`
during the dummy profiling pass. This matches
[upstream issue #21640 and its fix](https://github.com/vllm-project/vllm/pull/25513).
Simply skipping the `None` case is insufficient: real V1 batches use per-layer
metadata dictionaries, which also lack that legacy attribute.

The FP8 launcher selects `qwen3_8b_fp8_worker.Qwen3FP8Worker` through vLLM's
`--worker-cls` option and explicitly supplies its import path to the spawned
GPU worker. The compatibility code skips scale calculation for dummy passes
and calculates Q/K/V scales once on the first real prefill, before delegating
attention to vLLM. It keeps `--calculate-kv-scales` enabled, instead of silently
using uncalibrated scales of 1.0.

The guard is scoped to this model, vLLM 0.11.0, FP8 E4M3 cache and eager mode.
It changes the FP8 worker process only; the installed vLLM package, BF16 worker,
4B model and training implementation are unchanged. Recheck the upstream fix
before upgrading vLLM. After updating the checkout, rerun the same FP8 launcher;
no package reinstall is required for this compatibility fix.

The preflight reads CUDA's visible allocation, including MIG limits, before
loading weights. It rejects an occupied slice or a budget below the weight/cache
lower bound. FP8 is selected explicitly through its own launcher, never as an
automatic fallback for a BF16 run. A failed startup prints recent log output.

Stop the existing 4B server before using this slice for FP8 (this interrupts any
4B training still using it):

```bash
"$HOME/miniforge3/bin/tmux" send-keys -t '=vllm:' C-c
nvidia-smi
```

If the session no longer exists but GPU memory remains occupied, inspect the
current process IDs in `nvidia-smi` and stop the owning process. The launcher
does not kill other models. Select an allocated device with
`CUDA_VISIBLE_DEVICES` when needed; the launcher forwards it into tmux.

Serving overrides are scoped to the 8B launchers:

| Environment variable | Default |
|---|---|
| `QWEN3_8B_MAX_MODEL_LEN` | `40960` |
| `QWEN3_8B_GPU_MEMORY_UTILIZATION` | `0.90` |
| `QWEN3_8B_MAX_NUM_SEQS` | `1` |
| `QWEN3_8B_MAX_BATCHED_TOKENS` | `1024` |
| `QWEN3_8B_FP8_PORT` | `8002` |

The FP8 launcher loads prequantized weights directly. Online quantization of
the original BF16 checkpoint would first need enough memory to load BF16.

## FP8 start, check and resume on 16 GiB

```bash
bash scripts/server/qwen3_8b_fp8_thinking.sh start
bash scripts/server/qwen3_8b_fp8_thinking.sh check
bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25
```

With no run arguments, `resume` reads the separate FP8 list (initially seed 0,
fraction 0.25). Fraction and epoch-extension arguments have the same meaning:

```bash
# 30 total epochs with the default epochs: 10 configuration.
bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25 --extend-epochs 20
CONFIG=configs/smoke.yaml bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25
DRY_RUN=1 bash scripts/server/qwen3_8b_fp8_thinking.sh resume harp 0 0.25
```

The run log is `logs/run_qwen3_8b_fp8_thinking_harp_seed0_val0.25.log`.
First startup downloads the separate FP8 checkpoint. The existing setup script
provides vLLM 0.11.0; no quantization tool installation is needed to serve it.

## BF16 start or resume (requires a larger allocation)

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
