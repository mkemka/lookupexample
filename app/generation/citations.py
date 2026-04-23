"""Citation formatting: builds the [#] index map and renders evidence/citations sections."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Citation:
    index: int
    filename: str
    page: int | None
    chunk_id: str
    source_path: str
    score: float
    rerank_score: float | None


def build_citations(chunks) -> list[Citation]:
    out: list[Citation] = []
    for i, c in enumerate(chunks, start=1):
        md = c.metadata
        out.append(
            Citation(
                index=i,
                filename=md.get("filename", "unknown"),
                page=md.get("page"),
                chunk_id=md.get("chunk_id", ""),
                source_path=md.get("source_path", ""),
                score=float(c.score),
                rerank_score=c.rerank_score,
            )
        )
    return out


def format_evidence(chunks, *, token_budget: int) -> tuple[str, list]:
    """Build the [#]-tagged evidence string under a token budget. Returns (text, kept_chunks)."""
    from app.utils.tokens import count_tokens

    blocks: list[str] = []
    kept: list = []
    used = 0
    overhead_per_block = 16  # rough per-block tag overhead
    for i, c in enumerate(chunks, start=1):
        header = (
            f"[{i}] {c.metadata.get('filename', 'unknown')}"
            + (f" p.{c.metadata.get('page')}" if c.metadata.get("page") else "")
        )
        block = f"{header}\n{c.text.strip()}\n"
        cost = count_tokens(block) + overhead_per_block
        if used + cost > token_budget and kept:
            break
        blocks.append(block)
        kept.append(c)
        used += cost
    return "\n".join(blocks), kept


def format_citation_line(c: Citation) -> str:
    page = f" p.{c.page}" if c.page else ""
    return f"[{c.index}] {c.filename}{page} (chunk={c.chunk_id[:8]})"
