# rag10k architecture

## Services
```
                     ┌────────────────────┐
                     │  Qdrant (docker)   │
                     │   :6333            │
                     └──────────▲─────────┘
                                │ upsert/search
┌──────────┐  embed  ┌──────────┴─────────┐  chat   ┌──────────────┐
│  Qwen3   │◄───────►│   rag10k API       │◄───────►│   Gemma 4    │
│  embed   │         │   (FastAPI)  :8000 │         │   E2B Q4     │
│ :8092    │         │                    │         │   :8091      │
└──────────┘         │  ingest pipeline   │         └──────────────┘
                     │  retriever+rerank  │
                     │  LangChain chain   │
                     └──────────┬─────────┘
                                │ optional
                                ▼
                     ┌────────────────────┐
                     │  Qwen3 Reranker    │
                     │  HF Transformers   │
                     │  (or llama server) │
                     └────────────────────┘
```

## Ingestion flow
1. Discover files (glob include/exclude).
2. For each file: sha256 → compare to SQLite state → skip/reindex/delete.
3. Load (pypdf, python-docx, bs4) → text + metadata (page, etc.).
4. Split with token-aware RecursiveCharacterTextSplitter (800/120 default).
5. Batch embed → Qdrant upsert with full payload (document_id, chunk_id, filename, page, checksum, mtime, chunk_index).
6. Sweep: for reindex=True, delete state rows whose files no longer exist and remove their chunks.

## Query flow
1. `POST /search` or `POST /chat` → embed query (with Qwen3 instruction prefix).
2. Qdrant top-K retrieval (20 default), optional metadata filter.
3. Optional reranker reduces 20 → 5.
4. Evidence block assembly under token budget. Each chunk tagged [1], [2], …
5. Prompt = system (grounding rules) + user (question + tagged evidence).
6. Gemma streams tokens. API streams SSE events: `meta` (evidence+citations), `token`, `done`.

## Module boundaries
- `app/ingest`    — loaders, splitter, state, pipeline. No knowledge of Qdrant internals beyond the `VectorStore` interface.
- `app/retrieval` — embedder, vector_store, reranker, retriever. Pure retrieval concerns.
- `app/generation`— LLM client, prompt glue, citation formatting.
- `app/api`       — FastAPI + schemas + singleton wiring (`deps.py`).
- `app/config`    — pydantic Settings, single source of truth for knobs.
- `app/cli.py`    — thin CLI over the HTTP API.

## Swappability
- Embedder: swap `QwenEmbedder` base URL or implementation (e.g. Qwen3-4B).
- Vector store: `VectorStore` is the boundary; a pgvector implementation could replace it with no changes above.
- Reranker: on/off + backend (transformers/llama) via `.env`.
- Prompt: path-configurable, externalised.

## Offline guarantee
After `prepare_models.sh`, nothing at runtime talks to the internet:
- models are local GGUF,
- embeddings/generation hit localhost llama-server,
- Qdrant is a local docker container.
