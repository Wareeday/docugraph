"""Layout-aware chunking: tables/figures stay whole, text blocks are packed per page."""
from __future__ import annotations

from ..models import Block, Chunk

MAX_TABLE_CHARS = 6000


def _make(doc_id: str, page: int, idx: int, blocks: list[Block]) -> Chunk:
    kind = blocks[0].kind if len(blocks) == 1 else "text"
    text = "\n".join(b.text for b in blocks)
    return Chunk(
        id=f"{doc_id}:p{page}:c{idx}", doc_id=doc_id, page=page, text=text, kind=kind,
        boxes=[[round(v, 2) for v in b.bbox] for b in blocks],
    )


def chunk_blocks(blocks: list[Block], max_chars: int = 900) -> list[Chunk]:
    pages: dict[tuple[str, int], list[Block]] = {}
    for b in blocks:
        if b.text.strip():
            pages.setdefault((b.doc_id, b.page), []).append(b)
    chunks: list[Chunk] = []
    for (doc_id, page), page_blocks in sorted(pages.items()):
        buf: list[Block] = []
        size = 0
        idx = 0

        def flush() -> None:
            nonlocal buf, size, idx
            if buf:
                chunks.append(_make(doc_id, page, idx, buf))
                idx += 1
                buf, size = [], 0

        for b in page_blocks:
            if b.kind in ("table", "figure"):
                flush()
                chunks.append(_make(doc_id, page, idx, [Block(b.doc_id, b.page, b.bbox, b.text[:MAX_TABLE_CHARS], b.kind)]))
                idx += 1
                continue
            if buf and size + len(b.text) > max_chars:
                flush()
            buf.append(b)
            size += len(b.text)
        flush()
    return chunks
