# Technology Overview

What each component does, why it was chosen, and how data flows through the system.

## At a glance

```
              ┌─────────────────────────────────────────────────────────────┐
              │                        FastAPI (8000)                      │
              │   /ingest   /reindex   /search   /chat   /health   /config │
              └──────┬───────────────────┬──────────────────┬──────────────┘
                     │                   │                  │
              ingest pipeline      retrieval chain    RagChain (LC)
                     │                   │                  │
        ┌────────────┴─────┐   ┌─────────┴──────┐   ┌───────┴────────┐
        │  loader / splitter│   │ Qwen embedder   │   │ Gemma generate │
        │  (LangChain)      │   │ (llama-server   │   │ (llama-server  │
        │                   │   │  8092)          │   │  8091)         │
        └────────────┬──────┘   └─────────┬──────┘   └────────────────┘
                     │                    │
                     └──────── Qdrant (6333) ────────┐
                               vectors + payloads    │
                                                     ▼
                                            SQLite ingest state
                                            (checksums, doc ids)
```

## The stack

### Generation: Gemma 4 E2B (4-bit GGUF, `llama-server`)

- **What**: Google's Gemma 4 E2B instruction-tuned model, quantised to 4-bit (`Q4_K_M`) in GGUF format. Runs on `llama.cpp`'s HTTP server.
- **Why**: E2B has an effective activated size of ~2B parameters via MoE-style routing, so it's fast on a single consumer GPU while producing production-quality answers. 4-bit quant cuts VRAM to ~3 GB without meaningful quality loss on this workload. Gemma's 131k-token training context lets us stuff long retrieval contexts without truncation.
- **Served by**: `llama-server` on port 8091, OpenAI-compatible `/v1/chat/completions`.
- **Source**: [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF).

### Retrieval: Qwen3-Embedding-0.6B (8-bit GGUF, `llama-server`)

- **What**: Alibaba's Qwen3 embedding model, 0.6B params, quantised to 8-bit, producing 1024-dim vectors.
- **Why**: Top-tier MTEB scores at 0.6B size, runs in <1 GB VRAM, and uses the same `llama-server` runtime as generation — one binary, two models, no extra Python dependency for inference. Supports a prompt-template-style "query instruction" that improves retrieval accuracy on question-style queries.
- **Served by**: `llama-server --embeddings` on port 8092, OpenAI-compatible `/v1/embeddings`.

### Reranker: Qwen3-Reranker-0.6B (optional)

- **What**: Qwen's cross-encoder reranker. Rescoring top-K retrieved chunks against the query.
- **Why**: Retrieval returns roughly-relevant chunks; a cross-encoder sees the query and chunk together and produces sharper ordering. Turn on with `RERANK_ENABLED=true` when retrieval_rank is noisy.
- **Runtime**: Transformers (PyTorch) or `llama-server --reranking`.

### Vector store: Qdrant (Docker)

- **What**: Rust-native vector database with filterable payload metadata.
- **Why**: Fast, self-hosted, stable API, good filter performance. One collection (`rag10k`) stores vectors + rich payloads (`document_id`, `filename`, `file_type`, `chunk_id`, `text`, and any custom metadata from the loader).
- **Port**: 6333. Started via `docker compose up -d qdrant`.

### Orchestration: LangChain

- **What**: Framework for document loading, text splitting, and the chat chain.
- **Used for**:
  - Loaders for PDF / DOCX / HTML (parses to plain text with metadata).
  - `RecursiveCharacterTextSplitter` with token-aware 800/120 chunks.
  - Prompt templating and the `RagChain` (retrieve → rerank → generate → cite).
- **Why LangChain** and not a bare-metal impl: the loader and splitter primitives save a lot of MIME-handling code, and the chain abstraction makes it trivial to plug in a reranker or swap the LLM.

### API: FastAPI

- **What**: ASGI HTTP server exposing ingest/search/chat/health endpoints.
- **Why**: Type-safe Pydantic models, first-class async (the chat endpoint streams SSE from Gemma), simple deployment with `uvicorn`.
- **Port**: 8000.

### Config: pydantic-settings + `.env`

- **What**: `app/config/settings.py` defines a typed `Settings` class; values come from `.env` at the project root.
- **Why**: Every operational knob (chunk size, top_k, token budget, temperature, reranker on/off, model paths, ports) is a single edit away without touching code. `resolve_paths()` normalises relative paths against `PROJECT_ROOT` so services work regardless of CWD.

### Ingest state: SQLite

- **What**: Single-file DB at `data/ingest_state.sqlite` tracking `{path → checksum, size, mtime, document_id, chunk_count}`.
- **Why**: Ingest is **incremental** — SHA256 of each file is compared against the DB. Unchanged files are skipped, modified files have their old chunks deleted from Qdrant before re-embed, deleted files get swept on `reindex`. No duplicate work, no stale vectors.

### CLI: Typer

- **What**: `rag10k {ingest, reindex, query, benchmark, healthcheck}` — thin wrapper over the HTTP API.
- **Why**: Typer generates help text from function signatures; feels native alongside the FastAPI style.

### Process management: `scripts/services.sh`

- **What**: One shell script to start/stop/status/restart/logs all four services (Qdrant, Gemma, embedder, API). PID files in `.run/`, logs in `logs/`.
- **Why**: Running four services by hand is tedious and error-prone. Health-gated startup (Qdrant → Gemma → embedder → API) means `make up` never claims success on a partial bring-up.

### Package/env manager: `uv`

- **What**: Astral's ultra-fast Python package manager. Replaces `pip` + `venv` + `pip-tools`.
- **Why**: 10–100× faster installs, lockfile by default, no activation dance (`uv run <cmd>`).

## Data flow

### Ingest (`POST /ingest` or `rag10k ingest`)

1. **Discover** files under the requested paths, filtered by `INGEST_INCLUDE_GLOBS`/`INGEST_EXCLUDE_GLOBS`.
2. **Hash** each file (SHA256). Compare against `ingest_state.sqlite`:
   - new → proceed
   - unchanged → skip
   - changed → delete old chunks from Qdrant, proceed
3. **Load** via the appropriate LangChain loader → `(text, metadata)`.
4. **Split** into ~800-token chunks with 120-token overlap.
5. **Embed** all chunks in a batch against the Qwen embedder.
6. **Upsert** `(id, vector, payload)` into Qdrant.
7. **Record** the file's checksum + document_id in SQLite.

### Query (`POST /chat` or `rag10k query`)

1. **Embed** the query (with the query-instruction prefix for better recall).
2. **Retrieve** top-`RETRIEVAL_TOP_K` chunks from Qdrant by cosine similarity.
3. **(Optional) Rerank** with the Qwen cross-encoder, keep top `RERANK_FINAL_K`.
4. **Budget context** to fit `CONTEXT_TOKEN_BUDGET` — drop lowest-ranked chunks first.
5. **Prompt Gemma** with the system prompt + context block + user query.
6. **Stream** the answer back over SSE, emit citations keyed by `filename`/`document_id`.

## Key design decisions

| Decision | Trade-off |
|---|---|
| Use `llama-server` for both generation and embeddings | One runtime, one binary. Downside: slightly slower than a dedicated ONNX/TF embedding server for very high QPS. |
| Qdrant over pgvector/FAISS | Easier deployment (one container), better filter performance, no Postgres dependency. |
| SQLite for ingest state | Single-file, atomic, no extra service. Wouldn't scale to multiple writers — fine for this workload. |
| `.env`-driven config + `lru_cache`'d settings | Cheap, typed, and restart-to-reload. Avoids a live config service. |
| Chunk size 800 / overlap 120 (tokens) | Empirically best recall on financial-QA; smaller chunks hurt citation_hit, larger hurt retrieval_rank. |
| Gemma 4 E2B over Llama-3.1-8B | Much faster, competitive quality at this size, fits alongside the embedder on a single 24 GB GPU. |

## Tuning knobs (`.env`)

| Var | Default | Effect |
|---|---|---|
| `INGEST_CHUNK_SIZE` / `INGEST_CHUNK_OVERLAP` | 800 / 120 | Chunk granularity; affects recall and latency. |
| `RETRIEVAL_TOP_K` | 20 | How many chunks Qdrant returns before reranking/trimming. |
| `FINAL_CONTEXT_K` | 5 | How many chunks make it into the Gemma prompt. |
| `CONTEXT_TOKEN_BUDGET` | 6000 | Hard token cap on retrieved context. Must fit inside `GEMMA_CTX_SIZE`. |
| `GEMMA_CTX_SIZE` | 32768 | Gemma per-slot context length. Bigger = longer retrievals, more VRAM. |
| `GEMMA_PARALLEL` | 1 | Number of concurrent generation slots. `ctx / parallel` = per-request budget. |
| `ANSWER_TEMPERATURE` | 0.1 | Lower for extractive QA, higher for abstractive. |
| `RERANK_ENABLED` | false | Turn on the cross-encoder when retrieval_rank is noisy. |

## Offline operation

After `scripts/prepare_models.sh` completes, nothing in the request path calls out to the internet:

- Gemma + embedder run locally via `llama-server`.
- Qdrant runs locally in Docker.
- LangChain only uses loaders/splitters from the installed package — no network calls unless you wire them in.

The one time the system touches the network outside model download is if you ask the benchmark script to pull a HuggingFace dataset — that's clearly scoped to `scripts/eval_financial_qa.py`.
