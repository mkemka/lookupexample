.PHONY: help install prep up down api gemma embed rerank ingest query health smoke test bench fmt lint clean

help:
	@echo "Targets:"
	@echo "  install      uv sync (Python deps)"
	@echo "  prep         Download/verify GGUF models"
	@echo "  up           Start Qdrant + API (docker compose)"
	@echo "  down         Stop docker services"
	@echo "  gemma        Start Gemma llama-server (foreground)"
	@echo "  embed        Start Qwen embedding llama-server (foreground)"
	@echo "  rerank       Start Qwen reranker (foreground)"
	@echo "  api          Run API locally (no docker)"
	@echo "  ingest DIR=  Index a directory"
	@echo "  query Q=     One-shot query"
	@echo "  health       Check all services"
	@echo "  smoke        End-to-end smoke test"
	@echo "  test         Run unit tests"
	@echo "  bench        Run benchmarks"

install:
	uv sync

prep:
	./scripts/prepare_models.sh

up:
	docker compose up -d qdrant
	@echo "Qdrant up. Run 'make gemma' and 'make embed' in separate terminals, then 'make api'."

down:
	docker compose down

gemma:
	./scripts/start_gemma.sh

embed:
	./scripts/start_qwen_embed.sh

rerank:
	./scripts/start_qwen_rerank.sh

api:
	uv run uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload

ingest:
	@test -n "$(DIR)" || (echo "Usage: make ingest DIR=path/to/docs" && exit 1)
	uv run rag10k ingest "$(DIR)"

query:
	@test -n "$(Q)" || (echo 'Usage: make query Q="your question"' && exit 1)
	uv run rag10k query "$(Q)"

health:
	uv run rag10k healthcheck

smoke:
	./scripts/smoke_test.sh

test:
	uv run pytest tests/unit -q

bench:
	./scripts/benchmark.sh

fmt:
	uv run ruff format .

lint:
	uv run ruff check .

clean:
	rm -rf .venv .pytest_cache .ruff_cache data/qdrant data/ingest_state.sqlite*
