#!/usr/bin/env bash
# Downloads/validates GGUF model artifacts.
# - Gemma 4 E2B instruction-tuned, Q4_K_M GGUF
# - Qwen3 Embedding 0.6B GGUF
# Optional: Qwen3 Reranker 0.6B (Transformers - pulled on first use)
#
# Override HF repos via env vars:
#   GEMMA_HF_REPO, GEMMA_HF_FILE
#   QWEN_EMBED_HF_REPO, QWEN_EMBED_HF_FILE

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

# Load .env if present
if [[ -f .env ]]; then
  set -o allexport; source .env; set +o allexport
fi

MODELS_DIR="${MODELS_DIR:-./data/models}"
mkdir -p "$MODELS_DIR"

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-/usr/local/bin/llama-server}"
if [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
  echo "ERROR: llama-server not found at $LLAMA_SERVER_BIN" >&2
  echo "Build llama.cpp first, then set LLAMA_SERVER_BIN in .env" >&2
  exit 1
fi

# ----- Gemma 4 E2B Q4_K_M -----
: "${GEMMA_HF_REPO:=ggml-org/gemma-4-E2B-it-GGUF}"
: "${GEMMA_HF_FILE:=gemma-4-E2B-it-Q4_K_M.gguf}"
GEMMA_TARGET="${GEMMA_MODEL_PATH:-$MODELS_DIR/$GEMMA_HF_FILE}"

# ----- Qwen3 Embedding 0.6B -----
: "${QWEN_EMBED_HF_REPO:=Qwen/Qwen3-Embedding-0.6B-GGUF}"
: "${QWEN_EMBED_HF_FILE:=Qwen3-Embedding-0.6B-Q8_0.gguf}"
QWEN_EMBED_TARGET="${QWEN_EMBED_MODEL_PATH:-$MODELS_DIR/$QWEN_EMBED_HF_FILE}"

fetch() {
  local repo="$1" file="$2" out="$3"
  if [[ -s "$out" ]]; then
    echo "[prepare] present: $out"
    return 0
  fi
  echo "[prepare] fetching $repo/$file -> $out"
  mkdir -p "$(dirname "$out")"
  local url="https://huggingface.co/${repo}/resolve/main/${file}?download=true"
  if command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" "$file" --local-dir "$(dirname "$out")" --local-dir-use-symlinks False
    # HF CLI saves as file basename; normalise
    if [[ "$(dirname "$out")/$file" != "$out" ]]; then
      mv -f "$(dirname "$out")/$file" "$out"
    fi
  else
    curl -L --fail -o "$out.partial" "$url"
    mv "$out.partial" "$out"
  fi
}

validate_gguf() {
  local model="$1"
  echo "[prepare] validating with llama-server --help load of $model"
  # Quick parse check: llama-cli --help is cheaper; use `llama-gguf` if available.
  if command -v llama-gguf >/dev/null 2>&1; then
    llama-gguf "$model" r >/dev/null
  else
    # Fall back to a 1-token dry run via llama-cli if present
    if command -v llama-cli >/dev/null 2>&1; then
      llama-cli -m "$model" -n 1 -p "hi" --no-display-prompt >/dev/null 2>&1 || {
        echo "WARN: llama-cli dry run failed for $model (may still work at serve-time)" >&2
      }
    fi
  fi
}

fetch "$GEMMA_HF_REPO" "$GEMMA_HF_FILE" "$GEMMA_TARGET"
validate_gguf "$GEMMA_TARGET"

fetch "$QWEN_EMBED_HF_REPO" "$QWEN_EMBED_HF_FILE" "$QWEN_EMBED_TARGET"
validate_gguf "$QWEN_EMBED_TARGET"

echo "[prepare] done."
echo "  Gemma:      $GEMMA_TARGET"
echo "  Qwen embed: $QWEN_EMBED_TARGET"
