#!/usr/bin/env bash
# Example: serve Qwen/Qwen3.5-9B with vLLM for the NeSyPROM run configs
# (configs/runs/*_qwen35_9b.json expect http://localhost:8000/v1 and the model name below).
#
# Usage:  bash scripts/serve_vllm_qwen.sh
# Env:    HOST (127.0.0.1)  PORT (8000)  GPU_UTIL (0.30)  MAX_LEN (32768)
#         MODEL_PATH (Qwen/Qwen3.5-9B; may be a local directory)  EXTRA_ARGS (extra vLLM flags)
#
# Notes
# - Keep --served-model-name: it must equal "llm.model" in the run config.
# - --max-logprobs 20 is required: the reader uses answer-token log-probabilities.
# - Thinking is switched off by the run config (extra_body.chat_template_kwargs.enable_thinking=false),
#   not by a server flag.
# - No --dtype flag: vLLM uses the checkpoint's own dtype (bf16 expected for this model).
# - GPU_UTIL is only the GPU memory share given to vLLM. The default 0.30 is small (it leaves room for
#   other jobs on a shared GPU); raise it, e.g. GPU_UTIL=0.85, if the weights and KV cache do not fit.
# - On some recent GPU architectures vLLM JIT-compiles kernels (FlashInfer) and needs ninja and nvcc on PATH;
#   set CUDA_HOME in your own environment if vLLM asks for it.
# - Serve one model at a time on a given port. Never expose this server to a network you do not control:
#   the prompts contain licensed interview text.
set -euo pipefail

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
GPU_UTIL=${GPU_UTIL:-0.30}
MAX_LEN=${MAX_LEN:-32768}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.5-9B}

# shellcheck disable=SC2086
exec vllm serve "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  --served-model-name Qwen/Qwen3.5-9B \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-num-seqs 8 \
  --max-logprobs 20 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --generation-config vllm \
  --seed 0 \
  ${EXTRA_ARGS:-}
