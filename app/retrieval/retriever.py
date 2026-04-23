"""Composes embedder + vector store + reranker into a single retrieve() call."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .embedder import QwenEmbedder
from .reranker import Reranker
from .vector_store import VectorStore


@dataclass
class RetrievedChunk:
    text: str
    score: float
    rerank_score: float | None
    metadata: dict[str, Any]


class Retriever:
    def __init__(
        self,
        *,
        embedder: QwenEmbedder,
        store: VectorStore,
        reranker: Reranker,
        top_k: int,
        final_k: int,
    ):
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self.top_k = top_k
        self.final_k = final_k

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        final_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.top_k
        final_k = final_k or self.final_k

        qvec = self.embedder.embed_query(query)
        hits = self.store.search(qvec, top_k=top_k, filters=filters)
        candidates = [{"score": h.score, "payload": h.payload} for h in hits]
        if not candidates:
            return []

        from .reranker import NullReranker

        reranked = self.reranker.rerank(query, candidates, final_k=final_k)
        is_null = isinstance(self.reranker, NullReranker)
        return [
            RetrievedChunk(
                text=r.text,
                score=float(r.score) if is_null else float(c["score"]),
                rerank_score=None if is_null else float(r.score),
                metadata=r.payload,
            )
            for r, c in zip(reranked, candidates[: len(reranked)], strict=False)
        ]
