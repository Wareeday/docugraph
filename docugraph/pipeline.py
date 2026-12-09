"""DocuGraph facade: ingest PDFs, ask questions, render visual citations."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .answer import Answer, answer_question
from .config import Settings, get_settings
from .index.graph import EXTRACT_SYSTEM, GraphStore
from .index.vector import VectorStore
from .ingest.chunker import chunk_blocks
from .ingest.parser import parse_pdf
from .llm import LLM
from .viewer import render_page


class DocuGraph:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.pdf_dir = self.s.data_dir / "pdfs"
        self.pdf_dir.mkdir(exist_ok=True)
        self.llm = LLM(self.s)
        self.vs = VectorStore(self.s)
        self.gs = GraphStore.load(self.s.data_dir / "graph.json")
        self._reg_path = self.s.data_dir / "documents.json"
        self.registry: dict[str, dict] = (
            json.loads(self._reg_path.read_text("utf-8")) if self._reg_path.exists() else {}
        )
        self._lock = threading.Lock()

    def documents(self) -> dict[str, dict]:
        return self.registry

    def pdf_path(self, doc_id: str) -> Path:
        return self.pdf_dir / f"{doc_id}.pdf"

    def ingest(self, pdf_path: str | Path, name: str | None = None, progress=None) -> dict:
        cb = progress or (lambda stage, done, total: None)
        pdf_path = Path(pdf_path)
        data = pdf_path.read_bytes()
        doc_id = hashlib.sha256(data).hexdigest()[:12]
        if doc_id in self.registry:
            return {"doc_id": doc_id, "status": "already_ingested", **self.registry[doc_id]}
        self.pdf_path(doc_id).write_bytes(data)

        cb("parsing", 0, 1)
        parsed = parse_pdf(self.pdf_path(doc_id), doc_id, self.s, self.llm)
        chunks = chunk_blocks(parsed.blocks, self.s.chunk_chars)
        if not chunks:
            self.pdf_path(doc_id).unlink(missing_ok=True)
            raise ValueError("No text could be extracted. For scans install Tesseract or set OCR_ENGINE=paddle.")
        cb("embedding", 0, len(chunks))
        self.vs.upsert(chunks)
        cb("embedding", len(chunks), len(chunks))

        failures = self._extract_graph(chunks, cb) if self.s.graph_extraction else 0
        info = {
            "name": name or pdf_path.name,
            "pages": parsed.n_pages,
            "scanned_pages": parsed.scanned_pages,
            "chunks": len(chunks),
            "tables": sum(c.kind == "table" for c in chunks),
            "figures": sum(c.kind == "figure" for c in chunks),
            "graph_failures": failures,
            "ingested_at": int(time.time()),
        }
        self.registry[doc_id] = info
        self._reg_path.write_text(json.dumps(self.registry, indent=2), "utf-8")
        return {"doc_id": doc_id, "status": "ingested", **info}

    def _extract_graph(self, chunks, cb) -> int:
        failures = 0
        errors: list[str] = []

        def work(c):
            return c.id, self.llm.complete_json(EXTRACT_SYSTEM, c.text[:2500], max_tokens=900)

        with ThreadPoolExecutor(max_workers=self.s.graph_workers) as ex:
            futs = [ex.submit(work, c) for c in chunks]
            for i, f in enumerate(as_completed(futs), start=1):
                try:
                    cid, data = f.result()
                    with self._lock:
                        self.gs.add_extraction(cid, data)
                except Exception as e:  # noqa: BLE001
                    failures += 1
                    errors.append(str(e)[:120])
                cb("graph", i, len(chunks))
        if failures == len(chunks):
            raise RuntimeError(f"Graph extraction failed for every chunk (check GROQ_API_KEY / model): {errors[:1]}")
        self.gs.save()
        return failures

    def ask(self, question: str, doc_ids: list[str] | None = None, mode: str = "hybrid") -> Answer:
        return answer_question(
            question, self.vs, self.gs, self.llm, self.s, doc_ids=doc_ids or None, use_graph=(mode == "hybrid")
        )

    def page_image(self, doc_id: str, page: int, boxes: list[list[float]], zoom: float = 1.5) -> bytes:
        return render_page(self.pdf_path(doc_id), page, boxes, zoom)
