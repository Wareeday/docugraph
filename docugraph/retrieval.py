"""Hybrid retrieval: dense vector search + knowledge-graph expansion, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .models import Chunk


def rrf(rank_lists: dict[str, list[str]], weights: dict[str, float] | None = None, k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for name, ids in rank_lists.items():
        w = (weights or {}).get(name, 1.0)
        for rank, cid in enumerate(ids, start=1):
            scores[cid] += w / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    sources: list[str] = field(default_factory=list)  # which retrievers found it


def hybrid_retrieve(question, vs, gs, llm, top_k=6, doc_ids=None, use_graph=True,
                    vec_k=20, graph_k=20, hops=2, query_entity_llm=True) -> list[Retrieved]:
    vec = vs.search(question, vec_k, doc_ids)
    by_id = {c.id: c for c, _ in vec}
    lists: dict[str, list[str]] = {"vector": [c.id for c, _ in vec]}
    if use_graph and gs is not None and gs.size() > 0:
        seeds = gs.link_entities(question, llm, query_entity_llm) | gs.entities_of_chunks(lists["vector"][:3])
        hits = [cid for cid, _ in gs.expand(seeds, hops=hops)]
        if doc_ids:
            hits = [c for c in hits if c.split(":")[0] in doc_ids]
        hits = hits[:graph_k]
        for c in vs.get_chunks([c for c in hits if c not in by_id]):
            by_id[c.id] = c
        lists["graph"] = [c for c in hits if c in by_id]
    fused = rrf(lists, weights={"vector": 1.0, "graph": 0.8})[:top_k]
    return [
        Retrieved(by_id[cid], score, [n for n, ids in lists.items() if cid in ids])
        for cid, score in fused
        if cid in by_id
    ]
