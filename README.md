# DocuGraph: Multimodal Document Intelligence (OCR + Layout-Aware Tables + Hybrid GraphRAG)

Ask questions about messy PDFs (scans, tables, multi-document contracts) and get answers that cite the
**exact page and region** of the source, shown as a highlighted overlay on the page.

```
PDF ─► parse (native text │ OCR for scans │ ruled-table extraction │ optional vision for figures)
        │  every block keeps page + bounding box
        ▼
   layout-aware chunks ──► embeddings (fastembed) ──► Qdrant (vector)
        └──► LLM entity/relation extraction ──► NetworkX knowledge graph (entity → chunks)

question ─► vector top-k ─┐
            graph hops   ─┴► Reciprocal Rank Fusion ─► Groq LLM (answer with [n] citations)
                                                   └► page image with highlighted boxes
```

## Why it is built this way
| Problem in real enterprise PDFs | What DocuGraph does |
|---|---|
| Scanned pages have no text layer | Detects pages with almost no native text and OCRs them (Tesseract by default, PaddleOCR optional, `OCR_LANG=eng+ara` for Arabic) |
| Tables get flattened into word soup | Detects ruled tables, stores each as one markdown chunk with its own bounding box, removes the duplicate text blocks |
| Answers need facts from different clauses/schedules | Entities and relations are extracted per chunk; at query time the graph is walked 1-2 hops from the question's entities (and from the top vector hits) to pull in the bridging chunks |
| "Trust me" answers | Numbered citations resolve to page + box; the UI draws the box on the page |
| Silent pipeline failures | Auth errors fail fast; ingestion aborts if graph extraction fails for every chunk; failures are counted per document |

## Quick start (local, free tier)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
sudo apt install tesseract-ocr                          # or: brew install tesseract; Windows: UB-Mannheim installer
cp .env.example .env                                    # add your free Groq key
python scripts/make_sample_pdf.py                       # creates data/samples/sample_contract.pdf
streamlit run app/streamlit_app.py
```
Upload the sample PDF, then ask: *"How many days of notice does Northwind need to give to terminate, and which
company guarantees Halcyon's obligations?"* The answer needs page 3 (table) **and** page 2 (guarantee).

REST API: `uvicorn docugraph.api:app --port 8000` → `/docs` for Swagger. Endpoints: `POST /documents`,
`GET /documents`, `POST /ask`, `GET /documents/{id}/pages/{n}/image?box=x0,y0,x1,y1`. Set `API_KEY` to require
an `X-API-Key` header.

## Tests and evaluation
```bash
python -m unittest discover -s tests -v                              # offline unit tests, no keys needed
python -m docugraph.eval.run_eval --doc-id <doc_id from the UI/API>  # vector vs hybrid report in eval/report.md
```
The report compares **vector-only vs hybrid** on answer correctness, **faithfulness** (share of answer claims
supported by retrieved context; same definition as Ragas), citation page recall and latency. Add your own
questions to `eval/qa_set.jsonl`, and **publish the real numbers, including where hybrid does not help.**

## Deploy for free
- **Qdrant Cloud** free cluster: set `QDRANT_URL`, `QDRANT_API_KEY`.
- **Hugging Face Spaces (Docker SDK)**: push this repo, add `app_port: 8501` in the Space README header, add `GROQ_API_KEY` as a secret.
  Spaces storage is ephemeral, so use Qdrant Cloud and re-ingest after restarts (or attach persistent storage).
- **Render / Railway** for the API: start command `uvicorn docugraph.api:app --host 0.0.0.0 --port $PORT`.
- `docker compose up --build` runs UI + API + Qdrant locally.

## Known limitations (be upfront about these in interviews)
- Table detection relies on ruled lines; borderless tables on digital PDFs and tables on scanned pages are
  not structurally recovered (OCR text only). Docling or a vision-model table pass is the natural upgrade.
- Reading order uses PyMuPDF's sort; complex multi-column layouts can interleave.
- Graph quality depends on the extraction LLM; entity resolution is string-normalisation + fuzzy match only.
- NetworkX lives in memory and a JSON file: fine for thousands of chunks, not millions (see Roadmap).
- Free-tier Groq rate limits slow graph extraction for large documents (`GRAPH_WORKERS`).

## Roadmap
Neo4j AuraDB backend behind `GraphStore`; cross-encoder reranker; Docling layout model; per-user auth and
document-level RBAC; Ragas cross-check of the built-in faithfulness metric; streaming answers.
# docgraph
