"""Singleton wiring of services for FastAPI."""
from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.generation import GemmaClient, RagChain
from app.ingest import IngestPipeline
from app.retrieval import QwenEmbedder, Retriever, VectorStore, build_reranker


@lru_cache(maxsize=1)
def services() -> dict:
    s: Settings = get_settings()
    embedder = QwenEmbedder(
        s.qwen_embed_base_url,
        query_instruction=s.qwen_embed_query_instruction,
        batch_size=s.ingest_batch_size,
    )
    store = VectorStore(
        s.qdrant_url,
        collection=s.qdrant_collection,
        vector_size=s.qdrant_vector_size,
        distance=s.qdrant_distance,
    )
    reranker = build_reranker(
        enabled=s.rerank_enabled,
        backend=s.rerank_backend,
        model=s.rerank_model,
        base_url=s.rerank_base_url,
    )
    retriever = Retriever(
        embedder=embedder,
        store=store,
        reranker=reranker,
        top_k=s.retrieval_top_k,
        final_k=s.final_context_k,
    )
    llm = GemmaClient(s.gemma_base_url)
    chain = RagChain(
        retriever=retriever,
        llm=llm,
        system_prompt_path=s.prompt_system_path,
        user_prompt_path=s.prompt_user_path,
        max_tokens=s.answer_max_tokens,
        temperature=s.answer_temperature,
        context_token_budget=s.context_token_budget,
    )
    pipeline = IngestPipeline(s, embedder, store)
    return {
        "settings": s,
        "embedder": embedder,
        "store": store,
        "reranker": reranker,
        "retriever": retriever,
        "llm": llm,
        "chain": chain,
        "pipeline": pipeline,
    }
