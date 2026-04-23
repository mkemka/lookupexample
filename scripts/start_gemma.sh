#!/usr/bin/env bash
# Launches llama-server hosting Gemma 4 E2B for answer generation.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  set -o allexport; source .env; set +o allexport
fi

: "${LLAMA_SERVER_BIN:=/usr/local/bin/llama-server}"
: "${GEMMA_MODEL_PATH:?set GEMMA_MODEL_PATH in .env}"
: "${GEMMA_HOST:=127.0.0.1}"
: "${GEMMA_PORT:=8091}"
: "${GEMMA_CTX_SIZE:=8192}"
: "${GEMMA_N_GPU_LAYERS:=999}"
: "${GEMMA_PARALLEL:=2}"
: "${GEMMA_EXTRA_FLAGS:=}"

echo "[gemma] launching $GEMMA_MODEL_PATH on $GEMMA_HOST:$GEMMA_PORT"
exec "$LLAMA_SERVER_BIN" \
  --model "$GEMMA_MODEL_PATH" \
  --host "$GEMMA_HOST" \
  --port "$GEMMA_PORT" \
  --ctx-size "$GEMMA_CTX_SIZE" \
  --n-gpu-layers "$GEMMA_N_GPU_LAYERS" \
  --parallel "$GEMMA_PARALLEL" \
  --flash-attn on \
  --alias gemma-4-e2b \
  $GEMMA_EXTRA_FLAGS
