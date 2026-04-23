"""Thin wrapper over LangChain's RecursiveCharacterTextSplitter with token-aware sizing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.utils.tokens import count_tokens


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any]


class Splitter:
    """Token-size-aware splitter; approximates ~4 chars/token for sizing but reports token counts."""

    def __init__(self, chunk_size_tokens: int = 800, chunk_overlap_tokens: int = 120):
        # RecursiveCharacterTextSplitter works on characters; use the length_function hook
        # to operate in tokens directly.
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            length_function=count_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=False,
        )

    def split(self, text: str, base_metadata: dict[str, Any]) -> list[Chunk]:
        if not text or not text.strip():
            return []
        pieces = self._splitter.split_text(text)
        out: list[Chunk] = []
        for idx, piece in enumerate(pieces):
            if not piece.strip():
                continue
            md = dict(base_metadata)
            md["chunk_index"] = idx
            md["char_len"] = len(piece)
            md["token_len"] = count_tokens(piece)
            out.append(Chunk(text=piece, metadata=md))
        return out
