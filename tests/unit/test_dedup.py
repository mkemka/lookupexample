from pathlib import Path

from app.ingest.dedup import document_id_for, sha256_file, sha256_text


def test_sha256_text_deterministic():
    assert sha256_text("hello") == sha256_text("hello")
    assert sha256_text("hello") != sha256_text("world")


def test_sha256_file(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("abcdef" * 1024)
    h1 = sha256_file(p)
    h2 = sha256_file(p)
    assert h1 == h2 and len(h1) == 64


def test_document_id_depends_on_path_and_checksum(tmp_path: Path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("same")
    b.write_text("same")
    ha = sha256_file(a)
    hb = sha256_file(b)
    assert ha == hb
    assert document_id_for(a, ha) != document_id_for(b, hb)
