# lookupexample

Fully local retrieval-augmented question answering over your own documents. No API keys, no external calls after setup. Qwen embeddings + Gemma 4 E2B generation, served via `llama-server`, orchestrated with LangChain, vectors in Qdrant, HTTP API in FastAPI.

See [`tech.md`](./tech.md) for an end-to-end overview of what each piece does and why.

## Benchmark (50 financial QA questions)

| metric | value |
|---|---|
| retrieval_hit_rate | 0.94 |
| citation_hit_rate | 0.90 |
| substring_match_rate | 0.50 |
| mean_retrieval_rank | 2.21 |
| mean_latency_s | 1.17 |

Full reports under `data/bench_reports/<timestamp>/`.

## Requirements

- Linux or macOS with Docker
- NVIDIA GPU recommended (CUDA flags assumed in `start_*.sh` — edit for CPU/Metal)
- `llama.cpp` built at `/usr/local/bin/llama-server`
- Python 3.12, [`uv`](https://github.com/astral-sh/uv)
- ~5 GB free disk for model weights

## Setup

```bash
# 1. Clone
git clone https://github.com/mkemka/lookupexample.git
cd lookupexample

# 2. Config
cp .env.example .env
# edit .env if your hardware/paths differ (ports, model dir, GPU layers)

# 3. Python deps
make install            # wraps: uv sync --extra dev --extra eval

# 4. Download model weights (Gemma 4 E2B Q4_K_M + Qwen3-Embedding-0.6B Q8_0)
make prep               # wraps: ./scripts/prepare_models.sh

# 5. Start everything (Qdrant + Gemma + Qwen-embed + API)
make up
make status             # expect all four services green
```

## Use

```bash
# Index a directory
make ingest DIR=./data/sample_corpus

# Ask a question
make query Q="what does the report say about Q3 revenue?"

# Stop everything
make down

# Tail logs
make logs SVC=api       # api | gemma | embed
```

Manual equivalents:

```bash
./scripts/services.sh {up|down|status|restart|logs [gemma|embed|api]}
uv run rag10k {ingest|reindex|query|benchmark|healthcheck}
```

## HTTP API

Runs on `http://127.0.0.1:${API_PORT:-8000}`.

| endpoint | purpose |
|---|---|
| `POST /ingest` | index one or more directories |
| `POST /reindex` | incremental reindex with deletion sweep |
| `POST /search` | raw vector retrieval (no generation) |
| `POST /chat` | grounded generation with citations (streams) |
| `GET /health` | per-service health |
| `GET /config` | resolved config |

## Supported file types

PDF (text), DOCX, TXT, MD, HTML.

## Benchmark against a public dataset

```bash
uv run rag10k benchmark --n 50
# writes: data/bench_reports/<timestamp>/{summary.json, results.jsonl, report.md}
```

Uses [`adityarane/financial-qa-dataset`](https://huggingface.co/datasets/adityarane/financial-qa-dataset) by default. See `scripts/eval_financial_qa.py`.

## Testing

```bash
uv run pytest tests/unit          # fast, no services needed
uv run pytest tests/integration   # requires `make up`
```

## Offline guarantee

After `scripts/prepare_models.sh` succeeds, inference contacts only localhost. Qdrant, Gemma, and the embedder all run in-process; there is no outbound call in the request path.

## License

MIT. Model weights have their own licenses (Gemma: Gemma Terms of Use; Qwen3-Embedding: Apache-2.0).
