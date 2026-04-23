"""Qdrant wrapper."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


@dataclass
class Hit:
    id: str
    score: float
    payload: dict[str, Any]


class VectorStore:
    def __init__(
        self,
        url: str,
        *,
        collection: str,
        vector_size: int,
        distance: str = "Cosine",
    ):
        self.client = QdrantClient(url=url, prefer_grpc=False)
        self.collection = collection
        self.vector_size = vector_size
        self.distance = distance

    def ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=qm.VectorParams(
                size=self.vector_size,
                distance=qm.Distance[self.distance.upper()],
            ),
        )
        # payload indexes useful for metadata filtering
        for field, schema in (
            ("document_id", qm.PayloadSchemaType.KEYWORD),
            ("file_type", qm.PayloadSchemaType.KEYWORD),
            ("source_path", qm.PayloadSchemaType.KEYWORD),
        ):
            try:
                self.client.create_payload_index(self.collection, field, field_schema=schema)
            except Exception:
                pass

    def upsert(self, *, ids: Sequence[str], vectors: Sequence[Sequence[float]], payloads: Sequence[dict]) -> None:
        points = [
            qm.PointStruct(id=i, vector=list(v), payload=p)
            for i, v, p in zip(ids, vectors, payloads, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def search(
        self,
        vector: Sequence[float],
        *,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[Hit]:
        qfilter = self._build_filter(filters) if filters else None
        results = self.client.query_points(
            collection_name=self.collection,
            query=list(vector),
            limit=top_k,
            query_filter=qfilter,
            with_payload=True,
        ).points
        return [Hit(id=str(r.id), score=float(r.score), payload=r.payload or {}) for r in results]

    def delete_by_document_id(self, document_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=document_id))]
                )
            ),
            wait=True,
        )

    def count(self) -> int:
        try:
            return int(self.client.count(self.collection, exact=True).count)
        except Exception:
            return 0

    def _build_filter(self, filters: dict[str, Any]) -> qm.Filter:
        must: list[qm.FieldCondition] = []
        for k, v in filters.items():
            if isinstance(v, list):
                must.append(qm.FieldCondition(key=k, match=qm.MatchAny(any=v)))
            else:
                must.append(qm.FieldCondition(key=k, match=qm.MatchValue(value=v)))
        return qm.Filter(must=must)
