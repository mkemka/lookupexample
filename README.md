# rag10k

Fully local RAG over 10,000+ documents. Retrieval via Qwen embeddings, generation via Gemma 4 E2B in 4-bit GGUF, orchestration via LangChain, vectors in Qdrant.

## Quickstart

```bash
# 1. Prep models (downloads GGUF artifacts into ./data/models)
./scripts/prepare_models.sh

# 2. Start infrastructure (Qdrant + API)
docker compose up -d

# 3. Start llama.cpp model services (Gemma + Qwen embed)
./scripts/start_qwen_embed.sh &
./scripts/start_gemma.sh &

# 4. Python env
uv sync

# 5. Ingest a folder
uv run rag10k ingest ./data/sample_corpus

# 6. Ask a question
uv run rag10k query "what does X do?"
```

## Architecture

Five services:
- **Gemma generation** (`llama-server`, port 8091) — answer synthesis only
- **Qwen embedding** (`llama-server`, port 8092) — doc + query embeddings
- **Qwen reranker** (optional, Transformers runtime or `llama-server --reranking`, port 8093)
- **Qdrant** (docker, port 6333) — vector store with payload metadata
- **API** (FastAPI, port 8000) — ingestion, orchestration, chat/search endpoints

All model paths, ports, and flags are `.env`-driven. See `.env.example`.

## File types (MVP)
PDF (text), DOCX, TXT, MD, HTML.

## Endpoints
- `POST /ingest` — index directories
- `POST /reindex` — incremental reindex
- `POST /search` — raw retrieval (no generation)
- `POST /chat` — grounded generation with citations (streams)
- `GET /health` — per-service health
- `GET /config` — resolved config

## CLI
`rag10k ingest | reindex | query | benchmark | healthcheck`

## Config
See `.env.example`. All behaviour flags (reranker on/off, chunk size, top_k, token budget, temperature, prompt template path) are configurable.

## Offline
After `prepare_models.sh` succeeds, the system does not contact the network for inference.

## Testing
```bash
uv run pytest tests/unit          # fast
uv run pytest tests/integration   # needs services up
./scripts/smoke_test.sh           # full end-to-end
./scripts/benchmark.sh            # indexing/query throughput
```

## Notes for spark-north
The default `.env.example` assumes llama.cpp is built at `/usr/local/bin/llama-server` (true on spark-north). GPU offload flags assume CUDA; edit `start_*.sh` for different hardware.
