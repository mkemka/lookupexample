"""Glue between Retriever, prompt, and GemmaClient. LangChain-style RAG chain.

Kept transparent (no opaque LCEL) so the retrieval and prompt can be inspected/tested.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

from app.generation.citations import Citation, build_citations, format_citation_line, format_evidence
from app.generation.llm import GemmaClient
from app.retrieval.retriever import RetrievedChunk, Retriever


@dataclass
class RagAnswer:
    answer: str
    citations: list[Citation]
    evidence: list[RetrievedChunk]


def _read(p: str) -> str:
    return Path(p).read_text(encoding="utf-8")


class RagChain:
    def __init__(
        self,
        *,
        retriever: Retriever,
        llm: GemmaClient,
        system_prompt_path: str,
        user_prompt_path: str,
        max_tokens: int,
        temperature: float,
        context_token_budget: int,
    ):
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = _read(system_prompt_path)
        self.user_template = _read(user_prompt_path)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.context_token_budget = context_token_budget

    def _prepare(self, question: str, *, top_k=None, final_k=None, filters=None):
        chunks = self.retriever.retrieve(
            question, top_k=top_k, final_k=final_k, filters=filters
        )
        evidence_text, kept = format_evidence(chunks, token_budget=self.context_token_budget)
        user_prompt = self.user_template.format(question=question, evidence=evidence_text)
        citations = build_citations(kept)
        return user_prompt, citations, kept

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        final_k: int | None = None,
        filters: dict | None = None,
    ) -> RagAnswer:
        user_prompt, citations, kept = self._prepare(
            question, top_k=top_k, final_k=final_k, filters=filters
        )
        if not kept:
            return RagAnswer(
                answer="I don't have enough evidence to answer that.",
                citations=[],
                evidence=[],
            )
        out = self.llm.complete(
            system=self.system_prompt,
            user=user_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return RagAnswer(answer=out, citations=citations, evidence=kept)

    async def stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        final_k: int | None = None,
        filters: dict | None = None,
    ) -> AsyncIterator[dict]:
        """Yields dict events: {'type':'meta'|'token'|'done', ...}."""
        user_prompt, citations, kept = self._prepare(
            question, top_k=top_k, final_k=final_k, filters=filters
        )
        yield {
            "type": "meta",
            "evidence": [
                {"text": c.text, "metadata": c.metadata, "score": c.score, "rerank_score": c.rerank_score}
                for c in kept
            ],
            "citations": [c.__dict__ for c in citations],
        }
        if not kept:
            yield {"type": "token", "text": "I don't have enough evidence to answer that."}
            yield {"type": "done"}
            return
        async for delta in self.llm.stream(
            system=self.system_prompt,
            user=user_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        ):
            yield {"type": "token", "text": delta}
        yield {"type": "done"}


def format_citations(citations: list[Citation]) -> str:
    return "\n".join(format_citation_line(c) for c in citations)
