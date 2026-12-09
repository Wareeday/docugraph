"""Layout-aware PDF parsing: native text blocks + ruled tables + OCR for scans + vision for figures.

Every Block keeps its page number and bounding box so answers can cite exact regions.
PyMuPDF (fitz) is imported lazily so the pure helpers stay importable/testable without it.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..config import Settings
from ..models import Block, ParsedDoc

VISION_PROMPT = (
    "You are reading a figure cropped from a business document. If it is a table, transcribe it as a "
    "markdown table. If it is a chart or diagram, state its title, axes/labels and the key numbers or "
    "relationships. Return only the transcription or description."
)


def rows_to_md(rows: list[list]) -> str:
    rows = [[("" if c is None else str(c).replace("\n", " ").strip()) for c in r] for r in rows if r]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    head = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([head, sep, *body])


def overlap_ratio(inner, outer) -> float:
    """Fraction of `inner`'s area that lies inside `outer`."""
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / area if area else 0.0


def _tables(page) -> list[tuple[tuple, str]]:
    out = []
    try:
        for t in page.find_tables().tables:
            md = rows_to_md(t.extract())
            if md.strip():
                out.append((tuple(t.bbox), md))
    except Exception:  # noqa: BLE001 - find_tables is best-effort
        pass
    return out


def _ocr_tesseract(page, s: Settings) -> list[tuple]:
    tp = page.get_textpage_ocr(language=s.ocr_lang, dpi=s.ocr_dpi, full=True)
    return [b[:5] for b in page.get_text("blocks", textpage=tp, sort=True) if b[6] == 0]


@lru_cache(maxsize=1)
def _paddle(lang: str):
    from paddleocr import PaddleOCR

    return PaddleOCR(lang=lang[:2] if lang else "en")


def _ocr_paddle(page, s: Settings) -> list[tuple]:
    import numpy as np

    pix = page.get_pixmap(dpi=s.ocr_dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    scale = 72.0 / s.ocr_dpi
    ocr = _paddle(s.ocr_lang)
    res = ocr.predict(img) if hasattr(ocr, "predict") else ocr.ocr(img)
    lines: list[tuple] = []  # (poly, text)
    for pr in res or []:
        if hasattr(pr, "get") and pr.get("rec_texts") is not None:  # PaddleOCR 3.x
            lines += list(zip(pr["rec_polys"], pr["rec_texts"]))
        else:  # PaddleOCR 2.x
            lines += [(ln[0], ln[1][0]) for ln in (pr or [])]
    out = []
    for poly, text in lines:
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        out.append((min(xs) * scale, min(ys) * scale, max(xs) * scale, max(ys) * scale, text))
    out.sort(key=lambda b: (round(b[1] / 6), b[0]))
    return out


def parse_pdf(path: str | Path, doc_id: str, s: Settings, llm=None) -> ParsedDoc:
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    blocks: list[Block] = []
    scanned: list[int] = []
    for pno, page in enumerate(doc, start=1):
        raw = page.get_text("blocks", sort=True)
        text_blocks = [b[:5] for b in raw if b[6] == 0 and b[4].strip()]
        tables = _tables(page)
        if sum(len(b[4].strip()) for b in text_blocks) < s.min_native_chars:
            scanned.append(pno)
            tables = []
            if s.ocr_engine == "tesseract":
                text_blocks = _ocr_tesseract(page, s)
            elif s.ocr_engine == "paddle":
                text_blocks = _ocr_paddle(page, s)
        for tb, md in tables:
            blocks.append(Block(doc_id, pno, tb, f"Table (page {pno}):\n{md}", "table"))
        for x0, y0, x1, y1, txt in text_blocks:
            if any(overlap_ratio((x0, y0, x1, y1), tb) > 0.5 for tb, _ in tables):
                continue  # already covered by the table block
            if txt.strip():
                blocks.append(Block(doc_id, pno, (x0, y0, x1, y1), " ".join(txt.split()), "text"))
        if s.enable_vision and llm is not None:
            page_area = page.rect.width * page.rect.height
            for b in raw:
                if b[6] != 1:
                    continue
                bbox = tuple(b[:4])
                if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) < 0.05 * page_area:
                    continue  # skip logos / icons
                try:
                    png = page.get_pixmap(dpi=150, clip=fitz.Rect(*bbox)).tobytes("png")
                    desc = llm.vision(VISION_PROMPT, png).strip()
                except Exception:  # noqa: BLE001 - one bad figure must not abort ingestion
                    continue
                if desc:
                    blocks.append(Block(doc_id, pno, bbox, f"Figure (page {pno}):\n{desc}", "figure"))
    n_pages = len(doc)
    doc.close()
    return ParsedDoc(blocks=blocks, n_pages=n_pages, scanned_pages=scanned)
