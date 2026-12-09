"""Qdrant (cloud or embedded) + fastembed (local ONNX embeddings, no API key needed)."""
from __future__ import annotations

import uuid

from ..config import Settings
from ..models import Chunk

_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


class VectorStore:
    def __init__(self, s: Settings):
        from fastembed import TextEmbedding
        from qdrant_client import QdrantClient

        self.s = s
        self.embedder = TextEmbedding(model_name=s.embed_model)
        self.dim = len(next(iter(self.embedder.embed(["dimension probe"]))))
        if s.qdrant_url:
            self.client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None)
        else:
            (s.data_dir / "qdrant").mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(s.data_dir / "qdrant"))
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        if not self.client.collection_exists(self.s.collection):
            self.client.create_collection(
                self.s.collection, vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE)
            )
        try:
            self.client.create_payload_index(self.s.collection, field_name="doc_id", field_schema="keyword")
        except Exception:  # noqa: BLE001 - local mode ignores indexes; cloud may already have it
            pass

    def upsert(self, chunks: list[Chunk], batch: int = 64) -> None:
        from qdrant_client.models import PointStruct

        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            vecs = list(self.embedder.embed([c.text for c in part]))
            points = [
                PointStruct(id=point_id(c.id), vector=v.tolist(), payload=c.to_payload())
                for c, v in zip(part, vecs)
            ]
            self.client.upsert(self.s.collection, points=points, wait=True)

    def search(self, query: str, k: int = 20, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        qv = next(iter(self.embedder.query_embed(query))).tolist()
        flt = Filter(must=[FieldCondition(key="doc_id", match=MatchAny(any=doc_ids))]) if doc_ids else None
        res = self.client.query_points(
            self.s.collection, query=qv, limit=k, query_filter=flt, with_payload=True
        ).points
        return [(Chunk.from_payload(p.payload), float(p.score)) for p in res]

    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        pts = self.client.retrieve(self.s.collection, ids=[point_id(c) for c in chunk_ids], with_payload=True)
        return [Chunk.from_payload(p.payload) for p in pts]
