"""Streamlit UI for the local RAG application."""

from __future__ import annotations

import os

import streamlit as st
from sentence_transformers import SentenceTransformer

from utils import (
    Config,
    IngestionError,
    LLMError,
    RetrievalError,
    ensure_directories,
    save_uploaded_pdf,
)
from ingest import DocumentIngester
from llm import OllamaClient
from retrieve import Retriever


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Load the Sentence Transformer model once and reuse it across reruns."""
    return SentenceTransformer(model_name)


@st.cache_resource
def load_ingester(model_name: str, chunk_size: int, chunk_overlap: int) -> DocumentIngester:
    """Create and cache the document ingester."""
    model = load_embedding_model(model_name)
    return DocumentIngester(
        embedding_model=model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


@st.cache_resource
def load_retriever(model_name: str, top_k: int, _cache_version: str = "v3") -> Retriever:
    """Create and cache the retriever."""
    model = load_embedding_model(model_name)
    return Retriever(embedding_model=model, top_k=top_k)


def create_ollama_client(base_url: str, model: str) -> OllamaClient:
    """Create an Ollama client. Not cached to avoid stale class instances during hot reload."""
    return OllamaClient(
        Config(
            ollama_base_url=base_url,
            ollama_model=model,
        )
    )


def render_retrieved_chunks(chunks) -> None:
    """Display retrieved chunks in expandable sections."""
    st.subheader("Retrieved Chunks")
    for chunk in chunks:
        with st.expander(
            f"{chunk.source_file} | chunk {chunk.chunk_index} | score {chunk.score:.4f}"
        ):
            st.write(chunk.text)


def init_session_state() -> None:
    """Initialize Streamlit session keys used to persist Q&A results."""
    if "rag_question" not in st.session_state:
        st.session_state.rag_question = ""
    if "rag_answer" not in st.session_state:
        st.session_state.rag_answer = ""
    if "rag_chunks" not in st.session_state:
        st.session_state.rag_chunks = []


def clear_chat_state() -> None:
    """Clear stored question, answer, and retrieved chunks."""
    st.session_state.rag_question = ""
    st.session_state.rag_answer = ""
    st.session_state.rag_chunks = []


def main() -> None:
    """Run the Streamlit RAG application."""
    st.set_page_config(
        page_title="RAG POC Application",
        page_icon="📄",
        layout="wide",
    )

    ensure_directories()
    init_session_state()
    config = Config.from_env()
    ingester = load_ingester(config.embedding_model_name, config.chunk_size, config.chunk_overlap)
    retriever = load_retriever(config.embedding_model_name, config.top_k)
    ollama_client = create_ollama_client(config.ollama_base_url, config.ollama_model)

    st.title("RAG POC Application")
    st.caption(
        "PDF upload, FAISS retrieval, and Ollama-powered answers. "
        "No LangChain. No LlamaIndex."
    )

    stats = ingester.get_index_stats()
    st.sidebar.header("Document Ingestion")
    uploaded_file = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        st.sidebar.write(f"Selected file: `{uploaded_file.name}`")

    ingest_clicked = st.sidebar.button("Ingest Document", type="primary", use_container_width=True)

    st.sidebar.divider()
    st.sidebar.metric("Stored chunks", stats["chunk_count"])
    st.sidebar.metric("FAISS vectors", stats["vector_count"])

    st.sidebar.divider()
    st.sidebar.caption(f"Ollama model: `{config.ollama_model}`")
    st.sidebar.caption(f"Max answer tokens: `{os.getenv('OLLAMA_NUM_PREDICT', '256')}`")
    with st.sidebar.expander("Speed tips"):
        st.markdown(
            "- Use a smaller model: `ollama pull llama3.2:1b`\n"
            "- Set `OLLAMA_MODEL=llama3.2:1b` in `.env`\n"
            "- Lower `OLLAMA_NUM_PREDICT` for shorter answers\n"
            "- First question is slower while Ollama loads the model"
        )

    if ingest_clicked:
        if uploaded_file is None:
            st.sidebar.error("Please upload a PDF before ingesting.")
        else:
            with st.spinner("Ingesting document..."):
                try:
                    saved_path = save_uploaded_pdf(uploaded_file.getvalue(), uploaded_file.name)
                    result = ingester.ingest_pdf(saved_path)
                    load_retriever.clear()
                    load_ingester.clear()
                    clear_chat_state()
                    st.sidebar.success(
                        f"Ingested `{result['source_file']}` "
                        f"({result['chunks_added']} chunks added)."
                    )
                    st.rerun()
                except IngestionError as exc:
                    st.sidebar.error(str(exc))
                except Exception as exc:
                    st.sidebar.error(f"Unexpected ingestion error: {exc}")

    st.header("Ask a Question")
    question = st.text_area(
        "Enter your question",
        placeholder="What does the uploaded document say about ...?",
        height=120,
    )
    ask_clicked = st.button("Ask Ollama", type="primary")

    if ask_clicked:
        if not question.strip():
            st.error("Please enter a question.")
        elif not retriever.is_ready():
            st.error("No ingested documents found. Upload and ingest a PDF first.")
        else:
            try:
                with st.spinner(
                    "Retrieving context and generating answer... "
                    "This may take up to a minute on CPU."
                ):
                    retrieved_chunks = retriever.retrieve(question)
                    answer = ollama_client.generate_answer(question, retrieved_chunks)

                st.session_state.rag_question = question.strip()
                st.session_state.rag_answer = answer
                st.session_state.rag_chunks = retrieved_chunks
            except RetrievalError as exc:
                st.error(str(exc))
            except LLMError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")

    if st.session_state.rag_answer:
        st.subheader("Answer")
        st.markdown(st.session_state.rag_answer)
        if st.session_state.rag_chunks:
            render_retrieved_chunks(st.session_state.rag_chunks)


if __name__ == "__main__":
    main()
