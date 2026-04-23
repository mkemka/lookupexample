from pathlib import Path

from app.ingest.loader import load_file, supported_extensions


def test_supported_extensions():
    ext = supported_extensions()
    assert {".pdf", ".docx", ".txt", ".md", ".html", ".htm"} <= ext


def test_load_txt(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text("hello\nworld")
    docs = load_file(p)
    assert len(docs) == 1 and "hello" in docs[0].text


def test_load_html(tmp_path: Path):
    p = tmp_path / "a.html"
    p.write_text("<html><body><p>hi</p><script>ignored()</script></body></html>")
    docs = load_file(p)
    assert len(docs) == 1
    assert "hi" in docs[0].text
    assert "ignored" not in docs[0].text


def test_load_unsupported(tmp_path: Path):
    p = tmp_path / "a.zip"
    p.write_bytes(b"not really a zip")
    assert load_file(p) == []
