"""Token counting with graceful fallback."""
from __future__ import annotations

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text or ""))
except Exception:  # pragma: no cover
    def count_tokens(text: str) -> int:
        return max(1, len((text or "").split()) * 4 // 3)
