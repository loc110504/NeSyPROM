#!/usr/bin/env bash
# Example: serve nvidia/Llama-3.1-8B-Instruct-FP8 with vLLM for the NeSyPROM run configs
# (configs/runs/*_llama31_8b.json expect http://localhost:8000/v1 and the model name below).
#
# Usage:  bash scripts/serve_vllm_llama.sh
# Env:    HOST (127.0.0.1)  PORT (8000)  GPU_UTIL (0.30)  MAX_LEN (32768)
#         MODEL_PATH (nvidia/Llama-3.1-8B-Instruct-FP8; may be a local directory)  EXTRA_ARGS (extra vLLM flags)
#
# Notes
# - Keep --served-model-name: it must equal "llm.model" in the run config.
# - --max-logprobs 20 is required: the reader uses answer-token log-probabilities.
# - The checkpoint is an FP8 quantisation: it needs a GPU and a vLLM build with FP8 support, and the model
#   licence on the model hub may have to be accepted before the download.
# - Text-only model: no multimodal limits. Same other flags as scripts/serve_vllm_qwen.sh.
# - GPU_UTIL: the default 0.30 is small; raise it (e.g. GPU_UTIL=0.85) if the weights and KV cache do not fit.
# - Same port as the Qwen server: stop that server first, or set PORT here and pass
#   --set llm.base_url=http://localhost:<PORT>/v1 to the CLIs.
# - Never expose this server to a network you do not control: the prompts contain licensed interview text.
set -euo pipefail

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
GPU_UTIL=${GPU_UTIL:-0.30}
MAX_LEN=${MAX_LEN:-32768}
MODEL_PATH=${MODEL_PATH:-nvidia/Llama-3.1-8B-Instruct-FP8}

# shellcheck disable=SC2086
exec vllm serve "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" \
  --served-model-name nvidia/Llama-3.1-8B-Instruct-FP8 \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-num-seqs 8 \
  --max-logprobs 20 \
  --generation-config vllm \
  --seed 0 \
  ${EXTRA_ARGS:-}
