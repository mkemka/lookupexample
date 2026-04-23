"""FastAPI application."""
from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from sse_starlette.sse import EventSourceResponse

from app.api.deps import services
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    IngestRequest,
    IngestResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from app.config import get_settings
from app.utils.logging import configure_logging, get_logger


settings = get_settings()
configure_logging(settings.api_log_level, as_json=settings.log_json)
log = get_logger("api")

app = FastAPI(title="rag10k", version="0.1.0")


@app.get("/health")
def health() -> dict:
    svc = services()
    store = svc["store"]
    llm = svc["llm"]
    try:
        _ = store.client.get_collections()
        qdrant_ok = True
    except Exception as e:
        qdrant_ok = False
        log.warning("health.qdrant_error", err=str(e))

    gemma = llm.health()

    # embedder health via a tiny embed
    embed_ok = True
    embed_err = None
    try:
        svc["embedder"].embed_query("ping")
    except Exception as e:
        embed_ok = False
        embed_err = str(e)

    ok = qdrant_ok and gemma.get("ok", False) and embed_ok
    return {
        "ok": ok,
        "qdrant": {"ok": qdrant_ok, "collection_count": store.count() if qdrant_ok else None},
        "gemma": gemma,
        "embedder": {"ok": embed_ok, "error": embed_err},
        "rerank_enabled": settings.rerank_enabled,
    }


@app.get("/config")
def config() -> dict:
    return settings.model_dump()


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    pipeline = services()["pipeline"]
    report = pipeline.ingest(req.paths, reindex=req.reindex)
    return IngestResponse(
        scanned=report.scanned,
        loaded=report.loaded,
        skipped_unchanged=report.skipped_unchanged,
        reindexed=report.reindexed,
        removed=report.removed,
        chunks_written=report.chunks_written,
        errors=report.errors,
    )


@app.post("/reindex", response_model=IngestResponse)
def reindex(req: IngestRequest) -> IngestResponse:
    pipeline = services()["pipeline"]
    report = pipeline.ingest(req.paths, reindex=True)
    return IngestResponse(
        scanned=report.scanned,
        loaded=report.loaded,
        skipped_unchanged=report.skipped_unchanged,
        reindexed=report.reindexed,
        removed=report.removed,
        chunks_written=report.chunks_written,
        errors=report.errors,
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    retr = services()["retriever"]
    chunks = retr.retrieve(
        req.query,
        top_k=req.top_k,
        final_k=req.final_k or req.top_k,
        filters=req.filters,
    )
    return SearchResponse(
        hits=[
            SearchHit(
                text=c.text,
                score=c.score,
                rerank_score=c.rerank_score,
                metadata=c.metadata,
            )
            for c in chunks
        ]
    )


@app.post("/chat")
async def chat(req: ChatRequest):
    chain = services()["chain"]
    if not req.stream:
        ans = chain.answer(
            req.query, top_k=req.top_k, final_k=req.final_k, filters=req.filters
        )
        return ChatResponse(
            answer=ans.answer,
            citations=[c.__dict__ for c in ans.citations],
            evidence=[
                SearchHit(
                    text=e.text,
                    score=e.score,
                    rerank_score=e.rerank_score,
                    metadata=e.metadata,
                )
                for e in ans.evidence
            ],
        )

    async def gen():
        try:
            async for ev in chain.stream(
                req.query, top_k=req.top_k, final_k=req.final_k, filters=req.filters
            ):
                yield {"event": ev["type"], "data": json.dumps({k: v for k, v in ev.items() if k != "type"})}
        except Exception as e:  # noqa: BLE001
            yield {"event": "error", "data": json.dumps({"error": str(e)})}
            raise HTTPException(500, str(e)) from e

    return EventSourceResponse(gen())
