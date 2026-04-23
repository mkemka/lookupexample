#!/usr/bin/env bash
# End-to-end smoke test: healthcheck -> ingest sample corpus -> search -> chat.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  set -o allexport; source .env; set +o allexport
fi
: "${API_PORT:=8000}"
BASE="http://127.0.0.1:${API_PORT}"

SAMPLE="./data/sample_corpus"
mkdir -p "$SAMPLE"
if [[ -z "$(ls -A "$SAMPLE" 2>/dev/null)" ]]; then
  cat > "$SAMPLE/about_rag10k.md" <<'MD'
# About rag10k

rag10k is a fully local retrieval-augmented generation system. It uses
Qwen3 embeddings for retrieval and Gemma 4 E2B for answer generation.
Vectors are stored in Qdrant. The system runs offline after models are prepared.
MD
  cat > "$SAMPLE/acceptance.txt" <<'TXT'
The system must return grounded answers with source citations and must say
"insufficient evidence" when retrieval does not cover the question.
TXT
fi

echo "[smoke] health"
curl -sf "$BASE/health" | head -c 400 && echo

echo "[smoke] ingest"
curl -sf -X POST "$BASE/ingest" -H 'content-type: application/json' \
  -d "{\"paths\":[\"$SAMPLE\"]}" | head -c 400 && echo

echo "[smoke] search"
curl -sf -X POST "$BASE/search" -H 'content-type: application/json' \
  -d '{"query":"what is rag10k","top_k":5}' | head -c 800 && echo

echo "[smoke] chat"
curl -sf -X POST "$BASE/chat" -H 'content-type: application/json' \
  -d '{"query":"what is rag10k and which models does it use?","stream":false}' \
  | head -c 1200 && echo

echo "[smoke] OK"
