"""Render a PDF page to PNG with cited regions highlighted (visual citations)."""
from __future__ import annotations

from pathlib import Path


def render_page(pdf_path: str | Path, page: int, boxes: list[list[float]], zoom: float = 1.5) -> bytes:
    import fitz

    doc = fitz.open(str(pdf_path))
    try:
        pg = doc[page - 1]
        for b in boxes:
            pg.draw_rect(fitz.Rect(*b), color=(0.8, 0.1, 0.1), fill=(1, 0.85, 0.1), fill_opacity=0.3, width=1.2)
        return pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
    finally:
        doc.close()
