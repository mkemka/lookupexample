"""File loaders. Returns a list of Documents (one per page for PDFs, one per file otherwise)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LoadedDoc:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _load_pdf(path: Path) -> list[LoadedDoc]:
    from pypdf import PdfReader

    out: list[LoadedDoc] = []
    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            out.append(LoadedDoc(text=text, metadata={"page": i + 1}))
    return out


def _load_docx(path: Path) -> list[LoadedDoc]:
    import docx  # python-docx

    d = docx.Document(str(path))
    text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    return [LoadedDoc(text=text)] if text.strip() else []


def _load_txt(path: Path) -> list[LoadedDoc]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [LoadedDoc(text=text)] if text.strip() else []


def _load_html(path: Path) -> list[LoadedDoc]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return [LoadedDoc(text=text)] if text.strip() else []


LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".md": _load_txt,
    ".html": _load_html,
    ".htm": _load_html,
}


def load_file(path: Path) -> list[LoadedDoc]:
    ext = path.suffix.lower()
    loader = LOADERS.get(ext)
    if not loader:
        return []
    return loader(path)


def supported_extensions() -> set[str]:
    return set(LOADERS.keys())
