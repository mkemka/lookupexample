#!/usr/bin/env bash
# Launches llama-server in embedding mode for Qwen3-Embedding.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  set -o allexport; source .env; set +o allexport
fi

: "${LLAMA_SERVER_BIN:=/usr/local/bin/llama-server}"
: "${QWEN_EMBED_MODEL_PATH:?set QWEN_EMBED_MODEL_PATH in .env}"
: "${QWEN_EMBED_HOST:=127.0.0.1}"
: "${QWEN_EMBED_PORT:=8092}"
: "${QWEN_EMBED_CTX_SIZE:=8192}"
: "${QWEN_EMBED_N_GPU_LAYERS:=999}"
: "${QWEN_EMBED_POOLING:=last}"
: "${QWEN_EMBED_BATCH:=512}"

echo "[embed] launching $QWEN_EMBED_MODEL_PATH on $QWEN_EMBED_HOST:$QWEN_EMBED_PORT"
exec "$LLAMA_SERVER_BIN" \
  --model "$QWEN_EMBED_MODEL_PATH" \
  --host "$QWEN_EMBED_HOST" \
  --port "$QWEN_EMBED_PORT" \
  --ctx-size "$QWEN_EMBED_CTX_SIZE" \
  --n-gpu-layers "$QWEN_EMBED_N_GPU_LAYERS" \
  --embeddings \
  --pooling "$QWEN_EMBED_POOLING" \
  --batch-size "$QWEN_EMBED_BATCH" \
  --ubatch-size "$QWEN_EMBED_BATCH" \
  --alias qwen3-embed
