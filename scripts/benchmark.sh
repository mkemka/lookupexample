#!/usr/bin/env bash
# Minimal benchmark: indexing throughput + query latency.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then
  set -o allexport; source .env; set +o allexport
fi
: "${API_PORT:=8000}"
BASE="http://127.0.0.1:${API_PORT}"

DIR="${1:-./data/sample_corpus}"
echo "[bench] ingesting $DIR"
t0=$(date +%s)
curl -sf -X POST "$BASE/ingest" -H 'content-type: application/json' \
  -d "{\"paths\":[\"$DIR\"]}" >/dev/null
t1=$(date +%s)
echo "[bench] ingest elapsed: $((t1 - t0))s"

echo "[bench] 5 queries"
for q in "summary" "what is the purpose" "list any numbers" "who" "acceptance criteria"; do
  t0=$(python3 -c 'import time; print(time.time())')
  curl -sf -X POST "$BASE/search" -H 'content-type: application/json' \
    -d "{\"query\":\"$q\",\"top_k\":10}" >/dev/null
  t1=$(python3 -c 'import time; print(time.time())')
  python3 -c "print(f'[bench] search \"$q\" {float('$t1') - float('$t0'):.3f}s')"
done
