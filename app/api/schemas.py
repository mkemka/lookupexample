from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    paths: list[str] = Field(..., description="Directory or file paths to index")
    reindex: bool = False


class IngestResponse(BaseModel):
    scanned: int
    loaded: int
    skipped_unchanged: int
    reindexed: int
    removed: int
    chunks_written: int
    errors: list[str] = []


class SearchRequest(BaseModel):
    query: str
    top_k: int | None = None
    final_k: int | None = None
    filters: dict[str, Any] | None = None


class SearchHit(BaseModel):
    text: str
    score: float
    rerank_score: float | None = None
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    hits: list[SearchHit]


class ChatRequest(BaseModel):
    query: str
    top_k: int | None = None
    final_k: int | None = None
    filters: dict[str, Any] | None = None
    stream: bool = True


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    evidence: list[SearchHit]
