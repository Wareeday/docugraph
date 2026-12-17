"""REST API:  uvicorn docugraph.api:app --port 8000"""
from __future__ import annotations

import hmac
import re
import tempfile
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .config import get_settings
from .pipeline import DocuGraph

app = FastAPI(title="DocuGraph", version="1.0.0")
DOC_ID = re.compile(r"^[0-9a-f]{12}$")


@lru_cache(maxsize=1)
def engine() -> DocuGraph:
    return DocuGraph()


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    # Constant-time comparison: a plain != leaks how many leading
    # characters matched through its timing.
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(401, "Invalid or missing X-API-Key")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    doc_ids: list[str] | None = None
    mode: str = Field(default="hybrid", pattern="^(hybrid|vector)$")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents", dependencies=[Depends(require_key)])
def upload(file: UploadFile):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    data = file.file.read()
    if len(data) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "File too large")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a valid PDF")
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(data)
        f.flush()
        try:
            return engine().ingest(f.name, name=file.filename)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e


@app.get("/documents", dependencies=[Depends(require_key)])
def documents():
    return engine().documents()


@app.post("/ask", dependencies=[Depends(require_key)])
def ask(req: AskRequest):
    for d in req.doc_ids or []:
        if not DOC_ID.match(d):
            raise HTTPException(400, f"Bad doc id: {d}")
    return engine().ask(req.question, req.doc_ids, req.mode).to_dict()


@app.get("/documents/{doc_id}/pages/{page}/image", dependencies=[Depends(require_key)])
def page_image(doc_id: str, page: int, box: list[str] = Query(default=[]), zoom: float = 1.5):
    if not DOC_ID.match(doc_id) or doc_id not in engine().documents():
        raise HTTPException(404, "Unknown document")
    try:
        boxes = [[float(v) for v in b.split(",")] for b in box]
        if any(len(b) != 4 for b in boxes):
            raise ValueError
    except ValueError as e:
        raise HTTPException(400, "box must be x0,y0,x1,y1") from e
    n = engine().documents()[doc_id]["pages"]
    if not 1 <= page <= n:
        raise HTTPException(404, "Page out of range")
    return Response(engine().page_image(doc_id, page, boxes, min(max(zoom, 0.5), 3.0)), media_type="image/png")
