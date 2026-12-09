import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docugraph.pipeline import DocuGraph  # noqa: E402

st.set_page_config(page_title="DocuGraph", layout="wide")


@st.cache_resource
def engine() -> DocuGraph:
    return DocuGraph()


app = engine()
ss = st.session_state
ss.setdefault("result", None)
ss.setdefault("sel", 0)

with st.sidebar:
    st.title("DocuGraph")
    st.caption("Ask questions about scanned PDFs, tables and contracts. Every answer points to the exact page region.")
    up = st.file_uploader("Add a PDF", type=["pdf"])
    if up and st.button("Ingest document", type="primary"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(up.getvalue())
        bar = st.progress(0.0, text="Starting")

        def cb(stage, done, total):
            bar.progress(min(done / max(total, 1), 1.0), text=f"{stage}: {done}/{total}")

        try:
            info = app.ingest(f.name, name=up.name, progress=cb)
            st.success(f"{info['status']}: {info['pages']} pages, {info['chunks']} chunks, {info['tables']} tables")
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
    docs = app.documents()
    ids = list(docs)
    chosen = st.multiselect("Search in", ids, default=ids, format_func=lambda d: docs[d]["name"])
    mode = st.radio("Retrieval", ["hybrid", "vector"], help="hybrid = vector search + knowledge graph; vector = baseline")

st.header("Ask your documents")
q = st.chat_input("e.g. How many days' notice are required to terminate, and who guarantees the supplier?")
if q:
    if not ids:
        st.warning("Add a PDF in the sidebar first.")
    else:
        with st.spinner("Retrieving and answering"):
            try:
                ss.result = (q, app.ask(q, chosen or None, mode))
                ss.sel = 0
            except Exception as e:  # noqa: BLE001
                st.error(str(e))

if ss.result:
    question, ans = ss.result
    left, right = st.columns([1, 1])
    with left:
        st.subheader(question)
        st.write(ans.text)
        st.caption(f"{ans.mode} retrieval · {ans.latency_ms / 1000:.1f}s")
        if ans.citations:
            st.markdown("**Evidence**")
            for i, c in enumerate(ans.citations):
                label = f"[{c.marker}] {docs.get(c.doc_id, {}).get('name', c.doc_id)} · page {c.page} · {c.kind} · via {'+'.join(c.sources)}"
                st.button(label, key=f"cit{i}", on_click=lambda i=i: ss.update(sel=i))
        with st.expander("Everything that was retrieved"):
            for r in ans.retrieved:
                st.markdown(f"**p.{r.chunk.page} · {r.chunk.kind} · {'+'.join(r.sources)}** (score {r.score:.4f})")
                st.text(r.chunk.text[:400])
    with right:
        if ans.citations:
            c = ans.citations[min(ss.sel, len(ans.citations) - 1)]
            st.image(app.page_image(c.doc_id, c.page, c.boxes), caption=f"Highlighted evidence for [{c.marker}], page {c.page}")
