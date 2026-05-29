import asyncio
import os
import sys
from pathlib import Path
from typing import List

import streamlit as st
from pypdf import PdfReader
import pandas as pd


from src.retrieval.incremental_raptor.Incremental_raptor import IncrementalRAPTOR
from src.llm.client import get_openai_client


st.set_page_config(page_title="Incremental RAPTOR PDF Chat", page_icon="R", layout="wide")


def _run_async(value):
    if not asyncio.iscoroutine(value):
        return value

    try:
        return asyncio.run(value)
    except RuntimeError:
        # Streamlit sometimes has a running loop depending on environment.
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(value)
        finally:
            loop.close()


def _extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def _chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def _get_ingester(collection: str, persist_dir: str, model_name: str, temperature: float, embed_type: str):
    return IncrementalRAPTOR(
        embed_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        persist_dir=persist_dir,
        llm_model={"model": {"model_name": model_name, "kwargs": {"temperature": temperature}}},
        embedd_model_type=embed_type,
    )


def _answer_question(question: str, context_chunks: List[str], model_name: str, temperature: float) -> str:
    llm = get_openai_client({"model": {"model_name": model_name, "kwargs": {"temperature": temperature}}})
    context = "\n\n".join(context_chunks[:5]) if context_chunks else ""
    prompt = (
        "You are a QA assistant grounded on PDF documents ingested into Incremental RAPTOR. "
        "Answer concisely and accurately. If context is insufficient, state that clearly.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )
    out = llm.invoke(prompt)
    return getattr(out, "content", str(out))


if "messages" not in st.session_state:
    st.session_state.messages = []

if "ingester" not in st.session_state:
    st.session_state.ingester = None

st.title("Incremental RAPTOR PDF Chat")

with st.sidebar:
    st.subheader("Configuration")
    collection = st.text_input("Collection", value="pdf_collection")
    persist_dir = st.text_input("Persist dir", value="./faiss_store")
    model_name = st.text_input("Chat model", value="openai/gpt-4o-mini")
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
    embed_type = st.selectbox("Embedding backend", options=["st", "ollama", "openai"], index=0)
    chunk_size = st.slider("Chunk size", min_value=100, max_value=3000, value=600, step=100)
    overlap = st.slider("Chunk overlap", min_value=0, max_value=500, value=140, step=20)

    uploaded_files = st.file_uploader("Import PDF files", type=["pdf"], accept_multiple_files=True)

    if st.button("Ingest PDFs", type="primary"):
        if not uploaded_files:
            st.warning("Please select at least one PDF file.")
        else:
            ingester = _get_ingester(collection, persist_dir, model_name, temperature, embed_type)
            chunks: List[str] = []
            file_stats = []
            for f in uploaded_files:
                txt = _extract_pdf_text(f)
                file_chunks = _chunk_text(txt, chunk_size=chunk_size, overlap=overlap)
                if file_chunks:
                    chunks.extend(file_chunks)
                file_stats.append((f.name, len(file_chunks)))

            if not chunks:
                st.error("Could not extract content from the uploaded PDF files.")
            else:
                with st.spinner("Ingesting into Incremental RAPTOR..."):
                    result = _run_async(ingester.ingest(chunks))
                
                # Save reports silently (no UI output)
                ingester.save_overlap_report(persist_dir)
                ingester.save_retrieval_logs(persist_dir)
                
                st.session_state.ingester = ingester
                st.success(f"Ingest completed: {result.get('total_docs', 0)} nodes.")
                for name, n in file_stats:
                    st.caption(f"{name}: {n} chunks")

col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("Chat")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_q = st.chat_input("Ask about your PDF content...")
    if user_q:
        st.session_state.messages.append({"role": "user", "content": user_q})

        if st.session_state.ingester is None:
            st.session_state.ingester = _get_ingester(collection, persist_dir, model_name, temperature, embed_type)

        with st.spinner("Retrieving context and generating answer..."):
            contexts = st.session_state.ingester.search_docs(user_q, k=5)
            # Save retrieval logs silently (no UI output)
            st.session_state.ingester.save_retrieval_logs(persist_dir)
            answer = _answer_question(user_q, contexts, model_name, temperature)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
