"""Pluggable reranker. Two backends: Transformers (default) and llama-server --reranking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import httpx


@dataclass
class RerankItem:
    text: str
    score: float
    payload: dict


class Reranker(Protocol):
    def rerank(self, query: str, candidates: Sequence[dict], *, final_k: int) -> list[RerankItem]: ...


class NullReranker:
    """No-op; keeps the top-K by retrieval score."""

    def rerank(self, query: str, candidates: Sequence[dict], *, final_k: int) -> list[RerankItem]:
        items = [
            RerankItem(text=c["payload"].get("text", ""), score=float(c["score"]), payload=c["payload"])
            for c in candidates
        ]
        items.sort(key=lambda i: i.score, reverse=True)
        return items[:final_k]


class TransformersReranker:
    """Qwen3-Reranker via HuggingFace transformers. Lazy-loaded to avoid import at app start."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self._model = None
        self._tok = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        if torch.cuda.is_available():
            self._model = self._model.to("cuda")
        # set inference mode (torch nn.Module method)
        getattr(self._model, "eval")()

    def rerank(self, query: str, candidates: Sequence[dict], *, final_k: int) -> list[RerankItem]:
        import torch

        self._load()
        assert self._model is not None and self._tok is not None
        scores: list[float] = []
        with torch.no_grad():
            for c in candidates:
                doc = c["payload"].get("text", "")
                prompt = (
                    "Judge whether the Document is relevant to the Query. "
                    'Answer "yes" or "no".\n'
                    f"Query: {query}\nDocument: {doc}\nAnswer:"
                )
                inputs = self._tok(prompt, return_tensors="pt", truncation=True, max_length=4096)
                if torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}
                out = self._model(**inputs).logits[0, -1]
                yes_id = self._tok.encode(" yes", add_special_tokens=False)[0]
                no_id = self._tok.encode(" no", add_special_tokens=False)[0]
                p_yes = float(torch.softmax(out[[yes_id, no_id]], dim=-1)[0].item())
                scores.append(p_yes)
        ranked = sorted(
            (
                RerankItem(text=c["payload"].get("text", ""), score=s, payload=c["payload"])
                for c, s in zip(candidates, scores, strict=True)
            ),
            key=lambda i: i.score,
            reverse=True,
        )
        return ranked[:final_k]


class LlamaServerReranker:
    """Uses llama-server's --reranking endpoint: POST /rerank {query, documents:[...]}. """

    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def rerank(self, query: str, candidates: Sequence[dict], *, final_k: int) -> list[RerankItem]:
        docs = [c["payload"].get("text", "") for c in candidates]
        r = self._client.post("/rerank", json={"query": query, "documents": docs})
        r.raise_for_status()
        results = r.json().get("results", [])
        out: list[RerankItem] = []
        for item in results:
            idx = int(item["index"])
            score = float(item.get("relevance_score", item.get("score", 0.0)))
            c = candidates[idx]
            out.append(RerankItem(text=c["payload"].get("text", ""), score=score, payload=c["payload"]))
        out.sort(key=lambda i: i.score, reverse=True)
        return out[:final_k]


def build_reranker(*, enabled: bool, backend: str, model: str, base_url: str) -> Reranker:
    if not enabled:
        return NullReranker()
    if backend == "transformers":
        return TransformersReranker(model)
    if backend == "llama":
        return LlamaServerReranker(base_url)
    raise ValueError(f"Unknown rerank backend: {backend}")
