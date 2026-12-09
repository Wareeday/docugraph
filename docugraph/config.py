"""Central settings, read once from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _flag(name: str, default: bool) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = ""
    text_model: str = "llama-3.3-70b-versatile"
    vision_model: str = "qwen/qwen3.8-27b"  # check console.groq.com/docs/vision for current IDs
    enable_vision: bool = False
    ocr_engine: str = "tesseract"  # tesseract | paddle | none
    ocr_lang: str = "eng"  # e.g. "eng+ara" for Arabic documents
    ocr_dpi: int = 200
    min_native_chars: int = 40  # below this a page is treated as scanned
    data_dir: Path = Path("data")
    qdrant_url: str = ""  # empty -> embedded local Qdrant in data/qdrant
    qdrant_api_key: str = ""
    collection: str = "docugraph"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    chunk_chars: int = 900
    graph_extraction: bool = True
    graph_workers: int = 3
    graph_hops: int = 2
    query_entity_llm: bool = True
    api_key: str = ""  # if set, the REST API requires X-API-Key
    max_upload_mb: int = 25


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    e = os.getenv
    return Settings(
        groq_api_key=e("GROQ_API_KEY", ""),
        text_model=e("GROQ_TEXT_MODEL", Settings.text_model),
        vision_model=e("GROQ_VISION_MODEL", Settings.vision_model),
        enable_vision=_flag("ENABLE_VISION", False),
        ocr_engine=e("OCR_ENGINE", "tesseract").lower(),
        ocr_lang=e("OCR_LANG", "eng"),
        ocr_dpi=int(e("OCR_DPI", "200")),
        min_native_chars=int(e("MIN_NATIVE_CHARS", "40")),
        data_dir=Path(e("DATA_DIR", "data")),
        qdrant_url=e("QDRANT_URL", ""),
        qdrant_api_key=e("QDRANT_API_KEY", ""),
        collection=e("QDRANT_COLLECTION", "docugraph"),
        embed_model=e("EMBED_MODEL", Settings.embed_model),
        chunk_chars=int(e("CHUNK_CHARS", "900")),
        graph_extraction=_flag("GRAPH_EXTRACTION", True),
        graph_workers=int(e("GRAPH_WORKERS", "3")),
        graph_hops=int(e("GRAPH_HOPS", "2")),
        query_entity_llm=_flag("QUERY_ENTITY_LLM", True),
        api_key=e("API_KEY", ""),
        max_upload_mb=int(e("MAX_UPLOAD_MB", "25")),
    )
