"""Lightweight knowledge graph (NetworkX) built from LLM-extracted entities and relations.

Each node remembers which chunks mention it, so graph traversal returns *chunks*, not just entities.
Swap this class for a Neo4j-backed one later; retrieval only uses size/link_entities/entities_of_chunks/expand.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import networkx as nx

EXTRACT_SYSTEM = (
    "You extract a knowledge graph from a passage of a business document (contracts, reports, invoices). "
    'Return JSON: {"entities":[{"name":str,"type":str}],"relations":[{"head":str,"relation":str,"tail":str}]}. '
    "Entities: organisations, people, products, documents/schedules/clauses, amounts, dates, locations. "
    "Use the exact surface form from the text, resolve pronouns and defined terms to the full name "
    '(e.g. "Halcyon" -> "Halcyon Cloud Ltd"), use short verb-phrase relations (e.g. "subsidiary_of", '
    '"guarantees", "defined_in"), and include only facts stated in the passage. Max 15 entities.'
)
QUERY_ENTITY_SYSTEM = (
    "List the named entities (organisations, people, documents, schedules, clauses, products) mentioned in "
    'the user question. Return JSON: {"entities":[str]}.'
)


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).lower()).strip(" .,;:\"'()[]")


class GraphStore:
    def __init__(self, path: str | Path | None = None):
        self.g = nx.Graph()
        self.path = Path(path) if path else None
        self._chunk_nodes: dict[str, set[str]] = {}

    def size(self) -> int:
        return self.g.number_of_nodes()

    def _touch(self, n: str, name: str, etype: str, cid: str) -> None:
        if n not in self.g:
            self.g.add_node(n, name=name, type=etype or "", chunks=[])
        chunks = self.g.nodes[n]["chunks"]
        if cid not in chunks:
            chunks.append(cid)
        self._chunk_nodes.setdefault(cid, set()).add(n)

    def add_extraction(self, cid: str, data) -> None:
        if not isinstance(data, dict):
            return
        for e in data.get("entities") or []:
            if isinstance(e, dict) and e.get("name"):
                n = norm(e["name"])
                if len(n) >= 2:
                    self._touch(n, str(e["name"]).strip(), str(e.get("type", "")), cid)
        for r in data.get("relations") or []:
            if not isinstance(r, dict):
                continue
            h, t = norm(r.get("head", "")), norm(r.get("tail", ""))
            if len(h) < 2 or len(t) < 2 or h == t:
                continue
            self._touch(h, str(r["head"]).strip(), "", cid)
            self._touch(t, str(r["tail"]).strip(), "", cid)
            if not self.g.has_edge(h, t):
                self.g.add_edge(h, t, relations=[])
            rel = {"rel": str(r.get("relation", "related_to"))[:80], "chunk": cid}
            if rel not in self.g[h][t]["relations"]:
                self.g[h][t]["relations"].append(rel)

    def entities_of_chunks(self, chunk_ids: list[str]) -> set[str]:
        out: set[str] = set()
        for c in chunk_ids:
            out |= self._chunk_nodes.get(c, set())
        return out

    def link_entities(self, question: str, llm=None, use_llm: bool = True) -> set[str]:
        q = question.lower()
        seeds = {
            n for n in self.g.nodes
            if len(n) >= 3 and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", q)
        }
        if llm is not None and use_llm and self.g.number_of_nodes():
            try:
                data = llm.complete_json(QUERY_ENTITY_SYSTEM, question)
                names = list(self.g.nodes)
                ents = data.get("entities", []) if isinstance(data, dict) else []
                for e in ents:
                    m = difflib.get_close_matches(norm(e), names, n=1, cutoff=0.85)
                    if m:
                        seeds.add(m[0])
            except Exception:  # noqa: BLE001 - entity linking is best-effort; substring match remains
                pass
        return seeds

    def expand(self, seeds: set[str], hops: int = 2, hub_degree: int = 40) -> list[tuple[str, float]]:
        """Breadth-first walk from seed entities; returns (chunk_id, score) with score = 1/(1+distance)."""
        dist = {s: 0 for s in seeds if s in self.g}
        frontier = list(dist)
        for d in range(1, hops + 1):
            nxt = []
            for n in frontier:
                if dist[n] > 0 and self.g.degree(n) > hub_degree:
                    continue  # don't fan out through generic hub nodes
                for m in self.g.neighbors(n):
                    if m not in dist:
                        dist[m] = d
                        nxt.append(m)
            frontier = nxt
        scores: dict[str, float] = {}
        for n, d in dist.items():
            for cid in self.g.nodes[n].get("chunks", []):
                scores[cid] = max(scores.get(cid, 0.0), 1.0 / (1 + d))
        return sorted(scores.items(), key=lambda kv: -kv[1])

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "nodes": [{"id": n, **a} for n, a in self.g.nodes(data=True)],
            "edges": [{"source": u, "target": v, **a} for u, v, a in self.g.edges(data=True)],
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self.path)

    @classmethod
    def load(cls, path: str | Path) -> "GraphStore":
        gs = cls(path)
        p = Path(path)
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for n in data["nodes"]:
                nid = n.pop("id")
                gs.g.add_node(nid, **n)
                for cid in n.get("chunks", []):
                    gs._chunk_nodes.setdefault(cid, set()).add(nid)
            for e in data["edges"]:
                s, t = e.pop("source"), e.pop("target")
                gs.g.add_edge(s, t, **e)
        return gs
