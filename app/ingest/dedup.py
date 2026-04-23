"""SHA256 checksum helpers."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(buf)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_id_for(path: Path, checksum: str) -> str:
    """Stable document_id = sha256(abs_path + checksum)[:32]."""
    key = f"{path.resolve()}::{checksum}".encode()
    return hashlib.sha256(key).hexdigest()[:32]
