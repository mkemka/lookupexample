from app.ingest.splitter import Splitter


def test_split_returns_chunks_with_metadata():
    splitter = Splitter(chunk_size_tokens=20, chunk_overlap_tokens=5)
    text = ("Hello world. " * 200).strip()
    chunks = splitter.split(text, base_metadata={"source_path": "/tmp/a.txt"})
    assert chunks, "splitter produced no chunks"
    assert all(c.metadata["source_path"] == "/tmp/a.txt" for c in chunks)
    assert all("chunk_index" in c.metadata for c in chunks)
    assert all(c.metadata["token_len"] > 0 for c in chunks)


def test_split_empty_returns_nothing():
    s = Splitter(chunk_size_tokens=100, chunk_overlap_tokens=10)
    assert s.split("", {}) == []
    assert s.split("   \n\n  ", {}) == []
