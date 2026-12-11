"""
Personal AI Knowledge Assistant (RAG) - Streamlit app.

Ties the pipeline together:
  upload documents -> load -> chunk -> embed + index (FAISS)
  -> chat: retrieve -> prompt -> LLM answer with source references.

Standout features:
  - Live metrics per answer (latency, top score, chunks, tokens)
  - Confidence guard (refuses to answer on weak retrieval)
  - Retrieval transparency (shows the chunks behind each answer)

Run:  streamlit run app.py
"""

import os
import tempfile

import streamlit as st

from utils.document_loader import inspect_document, SUPPORTED_EXTENSIONS
from utils.text_processor import chunk_records, chunk_stats
from utils.uploads import store_uploads
from utils.vector_store import VectorStore
from utils.rag_pipeline import RAGPipeline
from utils.reranker import get_reranker


# ---------- Page setup ----------
REPO_URL = "https://github.com/mukundnaramesh2605/Personal-AI-Knowledge-Assistant-using-Retrieval-Augmented-Generation-RAG-"
st.set_page_config(page_title="AI Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 Personal AI Knowledge Assistant")
st.caption("Upload your documents and ask questions. Answers come only from what you upload.")
st.link_button("🔗 View project on GitHub", REPO_URL)
st.divider()

CHAT_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]


# ---------- Session state ----------

if "messages" not in st.session_state:
    st.session_state.messages = []      # [{role, content, sources, hits, metrics, grounded}]
if "store" not in st.session_state:
    st.session_state.store = None
if "stats" not in st.session_state:
    st.session_state.stats = None
if "upload_notes" not in st.session_state:
    st.session_state.upload_notes = []  # REPLACED / DUPLICATE notes from the last upload
if "file_results" not in st.session_state:
    st.session_state.file_results = {}  # {path: health result incl. records}


# ---------- Helpers ----------

STATUS_ICONS = {"LOADED": "✅", "LOCKED": "🔒", "PARTIAL": "⚠️",
                "FAILED": "❌", "SCANNED": "🖨️", "EMPTY": "📭",
                "DUPLICATE": "♻️", "REPLACED": "🔁"}


def index_results():
    """Chunk + embed + index every usable file in session_state.file_results."""
    results = st.session_state.file_results.values()
    records = [r for res in results for r in res["records"]]
    if not records:
        st.error("No readable text found in the uploaded files. See the status table.")
        return

    with st.spinner("Splitting into chunks..."):
        chunks = chunk_records(records)

    with st.spinner("Building the knowledge base (embeddings + FAISS)..."):
        store = VectorStore().build(chunks)

    st.session_state.store = store
    st.session_state.stats = chunk_stats(chunks)
    st.session_state.messages = []

    st.success(f"Ready. Indexed {st.session_state.stats['chunks']} chunks "
               f"from {st.session_state.stats['sources']} file(s).")


def build_knowledge_base(files):
    """Full ingest: load (with health check) -> chunk -> embed -> index."""
    paths, notes = store_uploads(files)
    st.session_state.upload_notes = notes
    with st.spinner("Reading documents..."):
        st.session_state.file_results = {p: inspect_document(p) for p in paths}
    index_results()


def unlock_files(passwords):
    """Retry locked files with the passwords given, keep the others as they are."""
    with st.spinner("Unlocking..."):
        for path, pw in passwords.items():
            if pw:
                st.session_state.file_results[path] = inspect_document(path, password=pw)
    index_results()


def render_status_table():
    """Sidebar table: one row per uploaded file with its health status."""
    results = st.session_state.file_results
    if not results and not st.session_state.upload_notes:
        return
    st.subheader("File status")
    lines = ["| | File | Status | Note |", "|---|---|---|---|"]
    for res in results.values():
        note = res["reason"]
        if res["status"] == "LOADED" and not res["warnings"] and note == "Read fine.":
            note = ""
        cells = [res["source"], res["status"], note]
        cells = [c.replace("|", "\\|") for c in cells]
        lines.append(f"| {STATUS_ICONS[res['status']]} | " + " | ".join(cells) + " |")
    for n in st.session_state.upload_notes:
        lines.append(f"| {STATUS_ICONS[n['status']]} | {n['source'].replace('|', chr(92) + '|')} | {n['status']} | {n['reason']} |")
    st.markdown("\n".join(lines))

    locked = {p: r for p, r in results.items() if r["status"] == "LOCKED"}
    if locked:
        # A form clears the typed passwords on submit; they are never stored.
        with st.form("unlock_form", clear_on_submit=True):
            st.caption("Enter the password for each locked file. Passwords are "
                       "used in memory only and never saved.")
            entered = {p: st.text_input(r["source"], type="password", key=f"pw_{r['source']}")
                       for p, r in locked.items()}
            if st.form_submit_button("Unlock"):
                unlock_files(entered)
                st.rerun()


def render_extras(msg):
    """Metrics row, sources, and retrieved chunks for one assistant message."""
    m = msg.get("metrics")
    if m:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Latency", f"{m['total_time']}s")
        c2.metric("Top score", m["top_score"])
        c3.metric("Chunks", m["chunks_retrieved"])
        c4.metric("Tokens", m["total_tokens"])
        if m.get("reranked"):
            st.caption(f"Re-ranking on. It added {m['rerank_time']}s.")

    if msg.get("sources"):
        with st.expander("Sources"):
            for src in msg["sources"]:
                st.markdown(f"- {src}")

    if msg.get("hits"):
        with st.expander("Retrieved chunks (what the answer is based on)"):
            for i, h in enumerate(msg["hits"], start=1):
                label = h.get("metadata", {}).get("source", "unknown")
                score = round(float(h["score"]), 3)
                snippet = h["text"][:400] + ("..." if len(h["text"]) > 400 else "")
                if "rerank_score" in h:
                    st.markdown(f"**[{i}] {label}** — vector score {score}, "
                                f"rerank score {round(h['rerank_score'], 2)}")
                else:
                    st.markdown(f"**[{i}] {label}** — vector score {score}")
                st.caption(snippet)


# ---------- Sidebar ----------

with st.sidebar:
    st.header("1. Add documents")

    allowed = sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS)
    uploaded = st.file_uploader("Upload one or more files", type=allowed,
                                accept_multiple_files=True)
    st.caption("Supported: " + ", ".join(allowed))

    if st.button("Build knowledge base", type="primary", disabled=not uploaded):
        build_knowledge_base(uploaded)

    render_status_table()

    st.divider()
    st.header("2. Settings")
    model = st.selectbox("Model", CHAT_MODELS, index=0)
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)
    rerank = st.toggle("Re-rank results", value=False,
                       help="Fetch the top 10 chunks, re-score them with a cross-encoder, "
                            "and keep the best top-k. The confidence guard still uses "
                            "the original vector score.")
    if rerank:
        with st.spinner("Loading the re-ranker (first time only)..."):
            get_reranker()
    min_score = st.slider("Confidence threshold", 0.0, 0.6, 0.2, 0.05,
                          help="If the best match scores below this, the app "
                               "refuses to answer instead of guessing.")

    if st.session_state.stats:
        st.divider()
        s = st.session_state.stats
        st.metric("Indexed chunks", s["chunks"])
        st.metric("Sources", s["sources"])
        st.metric("Avg chunk size", f"{s['avg_chars']} chars")

    if st.button("Clear chat"):
        st.session_state.messages = []

    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY not set. Add it to .env (local) or Secrets (cloud).")


# ---------- Chat ----------

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("error"):
            st.error(msg["content"])
        else:
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("grounded") is False:
                st.warning("Low confidence: not grounded in your documents.")
            render_extras(msg)

# Input
if st.session_state.store is None:
    st.info("Upload documents and build the knowledge base to start chatting.")
else:
    query = st.chat_input("Ask a question about your documents...")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        history = [{"role": m["role"], "content": m["content"]}
                   for m in st.session_state.messages[:-1] if not m.get("error")]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                rag = RAGPipeline(st.session_state.store, model=model)
                result = rag.answer(query, chat_history=history,
                                    k=top_k, min_score=min_score, rerank=rerank)

            if result.get("error"):
                st.error(result["answer"])
            else:
                st.markdown(result["answer"])
            if not result["grounded"]:
                st.warning("Low confidence: not grounded in your documents.")
            render_extras(result)

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "hits": result["hits"],
            "metrics": result["metrics"],
            "grounded": result["grounded"],
            "error": result.get("error"),
        })
