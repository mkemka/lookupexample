"""Integration test hitting a running API. Skipped unless RAG10K_INTEGRATION=1."""
from __future__ import annotations

import os

import httpx
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RAG10K_INTEGRATION") != "1",
    reason="set RAG10K_INTEGRATION=1 to run against a live API",
)

BASE = f"http://127.0.0.1:{os.environ.get('API_PORT', '8000')}"


def test_health():
    r = httpx.get(f"{BASE}/health", timeout=30.0)
    assert r.status_code == 200
    body = r.json()
    assert "qdrant" in body and "gemma" in body


def test_search_requires_corpus(tmp_path):
    # ensure an ingest has happened before this, otherwise hits may be empty (not a failure)
    r = httpx.post(
        f"{BASE}/search",
        json={"query": "anything", "top_k": 3},
        timeout=60.0,
    )
    assert r.status_code == 200
    assert "hits" in r.json()
