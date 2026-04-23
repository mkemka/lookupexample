"""Thin async client for Gemma running on llama-server. OpenAI-compatible /v1/chat/completions."""
from __future__ import annotations

import json
from typing import AsyncIterator, Iterable

import httpx


class GemmaClient:
    def __init__(self, base_url: str, *, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 512,
        temperature: float = 0.1,
        stop: list[str] | None = None,
    ) -> str:
        payload = {
            "model": "gemma-4-e2b",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if stop:
            payload["stop"] = stop
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as c:
            r = c.post("/v1/chat/completions", json=payload)
            r.raise_for_status()
            data = r.json()
        return data["choices"][0]["message"]["content"]

    async def stream(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 512,
        temperature: float = 0.1,
        stop: Iterable[str] | None = None,
    ) -> AsyncIterator[str]:
        payload = {
            "model": "gemma-4-e2b",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if stop:
            payload["stop"] = list(stop)
        async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as c:
            async with c.stream("POST", "/v1/chat/completions", json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    chunk = line[5:].strip()
                    if chunk == "[DONE]":
                        break
                    try:
                        obj = json.loads(chunk)
                        delta = obj["choices"][0]["delta"].get("content") or ""
                        if delta:
                            yield delta
                    except Exception:
                        continue

    def health(self) -> dict:
        try:
            with httpx.Client(base_url=self.base_url, timeout=5.0) as c:
                r = c.get("/health")
            return {"ok": r.status_code == 200, "status": r.status_code}
        except Exception as e:
            return {"ok": False, "error": str(e)}
