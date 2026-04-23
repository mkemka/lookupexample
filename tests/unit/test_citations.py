from types import SimpleNamespace

from app.generation.citations import build_citations, format_citation_line, format_evidence


def _chunk(text: str, filename: str, page=None, score=0.9, rerank=None, chunk_id="abcdef01"):
    return SimpleNamespace(
        text=text,
        score=score,
        rerank_score=rerank,
        metadata={
            "filename": filename,
            "page": page,
            "chunk_id": chunk_id,
            "source_path": f"/x/{filename}",
        },
    )


def test_build_citations_numbers_are_1_indexed():
    chunks = [_chunk("a", "a.txt"), _chunk("b", "b.txt", page=3)]
    cites = build_citations(chunks)
    assert [c.index for c in cites] == [1, 2]
    assert cites[1].page == 3


def test_format_evidence_respects_budget():
    chunks = [_chunk("x " * 200, f"f{i}.txt") for i in range(5)]
    text, kept = format_evidence(chunks, token_budget=60)
    assert kept, "should keep at least one block"
    assert len(kept) < len(chunks)
    assert "[1]" in text


def test_format_citation_line():
    cites = build_citations([_chunk("a", "doc.pdf", page=7)])
    line = format_citation_line(cites[0])
    assert "doc.pdf" in line and "p.7" in line
