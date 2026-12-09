"""Grounded answer generation with numbered citations that resolve to page + bounding boxes."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .retrieval import Retrieved, hybrid_retrieve

NOT_FOUND = "I couldn't find this in the provided documents."
ANSWER_SYSTEM = (
    "You answer questions about enterprise documents using ONLY the numbered context passages. "
    "Cite every factual statement with the passage numbers in square brackets, e.g. [2] or [1][3]. "
    "Combine facts from several passages when the question needs it. Tables are given as markdown. "
    f'If the passages do not contain the answer, reply exactly: "{NOT_FOUND}" Never use outside knowledge.'
)


@dataclass
class Citation:
    marker: int
    chunk_id: str
    doc_id: str
    page: int
    kind: str
    boxes: list[list[float]]
    snippet: str
    sources: list[str]


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    retrieved: list[Retrieved] = field(default_factory=list)
    latency_ms: float = 0.0
    mode: str = "hybrid"

    def to_dict(self) -> dict:
        return {
            "answer": self.text,
            "mode": self.mode,
            "latency_ms": round(self.latency_ms, 1),
            "citations": [c.__dict__ for c in self.citations],
            "retrieved": [
                {"chunk_id": r.chunk.id, "page": r.chunk.page, "kind": r.chunk.kind,
                 "score": round(r.score, 5), "sources": r.sources}
                for r in self.retrieved
            ],
        }


def build_context(retrieved: list[Retrieved]) -> str:
    parts = []
    for i, r in enumerate(retrieved, start=1):
        c = r.chunk
        parts.append(f"[{i}] (document {c.doc_id}, page {c.page}, {c.kind})\n{c.text}")
    return "\n\n".join(parts)


def parse_citations(text: str, retrieved: list[Retrieved]) -> list[Citation]:
    seen: list[int] = []
    for m in re.finditer(r"\[(\d+)\]", text):
        n = int(m.group(1))
        if 1 <= n <= len(retrieved) and n not in seen:
            seen.append(n)
    out = []
    for n in seen:
        r = retrieved[n - 1]
        c = r.chunk
        out.append(Citation(n, c.id, c.doc_id, c.page, c.kind, c.boxes, c.text[:240], r.sources))
    return out


def answer_question(question, vs, gs, llm, settings, doc_ids=None, use_graph=True, top_k=6) -> Answer:
    t0 = time.perf_counter()
    retrieved = hybrid_retrieve(
        question, vs, gs, llm, top_k=top_k, doc_ids=doc_ids, use_graph=use_graph,
        hops=settings.graph_hops, query_entity_llm=settings.query_entity_llm,
    )
    if not retrieved:
        return Answer(NOT_FOUND, [], [], (time.perf_counter() - t0) * 1000, "hybrid" if use_graph else "vector")
    user = f"Context passages:\n\n{build_context(retrieved)}\n\nQuestion: {question}"
    text = llm.complete(ANSWER_SYSTEM, user, max_tokens=700)
    return Answer(
        text=text,
        citations=parse_citations(text, retrieved),
        retrieved=retrieved,
        latency_ms=(time.perf_counter() - t0) * 1000,
        mode="hybrid" if use_graph else "vector",
    )
