from pathlib import Path

from app.ingest.state import IngestState


def test_upsert_get_delete(tmp_path: Path):
    db = tmp_path / "state.sqlite"
    s = IngestState(str(db))
    assert s.get("/does/not/exist") is None

    s.upsert(
        path="/x/a.txt", checksum="c1", size=10, mtime=1.0, document_id="d1", chunk_count=3
    )
    row = s.get("/x/a.txt")
    assert row and row["checksum"] == "c1" and row["chunk_count"] == 3

    s.upsert(
        path="/x/a.txt", checksum="c2", size=11, mtime=2.0, document_id="d1", chunk_count=4
    )
    row = s.get("/x/a.txt")
    assert row["checksum"] == "c2" and row["chunk_count"] == 4

    did = s.delete("/x/a.txt")
    assert did == "d1"
    assert s.get("/x/a.txt") is None
