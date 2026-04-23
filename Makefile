.PHONY: help install prep up down status restart logs api-logs gemma-logs embed-logs ingest query health smoke test bench fmt lint clean

help:
	@echo "Targets:"
	@echo "  install      uv sync (Python deps)"
	@echo "  prep         Download/verify GGUF models"
	@echo "  up           Start ALL services: Qdrant + Gemma + Qwen-embed + API"
	@echo "  down         Stop all services"
	@echo "  restart      down + up"
	@echo "  status       Show per-service status"
	@echo "  logs SVC=    Tail logs (SVC=gemma|embed|api, default api)"
	@echo "  ingest DIR=  Index a directory"
	@echo "  query Q=     One-shot query"
	@echo "  health       Check all services via API /health"
	@echo "  smoke        End-to-end smoke test"
	@echo "  test         Run unit tests"
	@echo "  bench        Run benchmarks (adityarane/financial-qa-dataset)"

install:
	uv sync --extra dev --extra eval

prep:
	./scripts/prepare_models.sh

up:
	./scripts/services.sh up

down:
	./scripts/services.sh down

restart:
	./scripts/services.sh restart

status:
	./scripts/services.sh status

logs:
	./scripts/services.sh logs $(SVC)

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
