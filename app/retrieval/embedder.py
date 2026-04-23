"""Qwen3 embedding client talking to llama-server's OpenAI-compatible /v1/embeddings."""
from __future__ import annotations

from typing import Sequence

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential


class QwenEmbedder:
    def __init__(
        self,
        base_url: str,
        *,
        query_instruction: str,
        timeout: float = 120.0,
        batch_size: int = 64,
    ):
        self.base_url = base_url.rstrip("/")
        self.query_instruction = query_instruction
        self.timeout = timeout
        self.batch_size = batch_size
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def _post_batch(self, inputs: list[str]) -> list[list[float]]:
        r = self._client.post("/v1/embeddings", json={"input": inputs, "model": "qwen3-embed"})
        r.raise_for_status()
        data = r.json()["data"]
        # keep order by "index"
        data.sort(key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._post_batch(list(texts[i : i + self.batch_size])))
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        # Qwen3 embedding convention: prepend an instruction for queries, not for docs.
        prompt = f"Instruct: {self.query_instruction}\nQuery: {text}"
        return self._embed([prompt])[0]

    def dim(self) -> int:
        # Cheap probe: embed a single token and report length.
        return len(self.embed_query("ping"))

    def close(self) -> None:
        self._client.close()
