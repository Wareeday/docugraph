"""Plain data classes shared across the pipeline. Pages are 1-based; boxes are PDF points."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Block:
    doc_id: str
    page: int
    bbox: tuple[float, float, float, float]
    text: str
    kind: str = "text"  # text | table | figure


@dataclass
class ParsedDoc:
    blocks: list[Block]
    n_pages: int
    scanned_pages: list[int] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    doc_id: str
    page: int
    text: str
    kind: str
    boxes: list[list[float]]

    def to_payload(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_payload(d: dict) -> "Chunk":
        return Chunk(
            id=d["id"], doc_id=d["doc_id"], page=int(d["page"]),
            text=d["text"], kind=d.get("kind", "text"), boxes=d.get("boxes", []),
        )
