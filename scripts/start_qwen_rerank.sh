#!/usr/bin/env bash
# Stretch-goal: run a Qwen3 reranker GGUF via llama-server --reranking.
# If this fails or the GGUF is not validated, fall back to the Transformers
# backend by setting RERANK_BACKEND=transformers in .env.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  set -o allexport; source .env; set +o allexport
fi

: "${LLAMA_SERVER_BIN:=/usr/local/bin/llama-server}"
: "${RERANK_MODEL_PATH:?set RERANK_MODEL_PATH in .env (GGUF file) for llama backend}"
: "${RERANK_HOST:=127.0.0.1}"
: "${RERANK_PORT:=8093}"

echo "[rerank] launching $RERANK_MODEL_PATH on $RERANK_HOST:$RERANK_PORT"
exec "$LLAMA_SERVER_BIN" \
  --model "$RERANK_MODEL_PATH" \
  --host "$RERANK_HOST" \
  --port "$RERANK_PORT" \
  --reranking \
  --alias qwen3-rerank
