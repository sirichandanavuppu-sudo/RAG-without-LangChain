"""Shared utilities for the RAG application."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
from dotenv import load_dotenv
from pypdf import PdfReader

# Load environment variables from .env when present.
load_dotenv()


# ---------------------------------------------------------------------------
# Configuration and paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
FAISS_DIR = PROJECT_ROOT / "faiss_index"
METADATA_DIR = PROJECT_ROOT / "metadata"

FAISS_INDEX_PATH = FAISS_DIR / "index.faiss"
METADATA_PATH = METADATA_DIR / "chunks.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5


class RAGError(Exception):
    """Base exception for RAG application errors."""


class IngestionError(RAGError):
    """Raised when document ingestion fails."""


class RetrievalError(RAGError):
    """Raised when retrieval from the vector index fails."""


class LLMError(RAGError):
    """Raised when the Ollama API call fails."""


def _env_int(name: str, default: int) -> int:
    """Read a positive integer from the environment."""
    import os

    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got: {raw_value!r}") from exc

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero, got: {value}")

    return value


@dataclass(frozen=True)
class Config:
    """Application configuration loaded from environment variables."""

    ollama_base_url: str
    ollama_model: str
    ollama_num_predict: int = 256
    ollama_num_ctx: int = 2048
    embedding_model_name: str = EMBEDDING_MODEL_NAME
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    top_k: int = TOP_K

    @classmethod
    def from_env(cls) -> Config:
        """Build configuration from environment variables."""
        import os

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        model = os.getenv("OLLAMA_MODEL", "llama3.2").strip() or "llama3.2"
        return cls(
            ollama_base_url=base_url or "http://localhost:11434",
            ollama_model=model,
            ollama_num_predict=_env_int("OLLAMA_NUM_PREDICT", 256),
            ollama_num_ctx=_env_int("OLLAMA_NUM_CTX", 2048),
        )


def ensure_directories() -> None:
    """Create required local storage directories if they do not exist."""
    for directory in (DATA_DIR, FAISS_DIR, METADATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe version of an uploaded filename."""
    name = Path(filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return safe_name or "uploaded_document.pdf"


def save_uploaded_pdf(uploaded_bytes: bytes, original_filename: str) -> Path:
    """Persist uploaded PDF bytes to the local data directory."""
    ensure_directories()
    destination = DATA_DIR / sanitize_filename(original_filename)
    destination.write_bytes(uploaded_bytes)
    return destination


def load_metadata() -> list[dict[str, Any]]:
    """Load chunk metadata from disk, returning an empty list when missing."""
    if not METADATA_PATH.exists():
        return []

    try:
        with METADATA_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise IngestionError(f"Invalid metadata file at {METADATA_PATH}") from exc

    if not isinstance(data, list):
        raise IngestionError("Metadata file must contain a JSON list of chunk records.")

    return data


def save_metadata(metadata: list[dict[str, Any]]) -> None:
    """Atomically persist chunk metadata to disk."""
    ensure_directories()
    temp_path = METADATA_PATH.with_suffix(".json.tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    temp_path.replace(METADATA_PATH)


# ---------------------------------------------------------------------------
# FAISS and metadata cache
# ---------------------------------------------------------------------------

_INDEX_CACHE: Any = None
_METADATA_CACHE: list[dict[str, Any]] | None = None
_INDEX_MTIME: float | None = None
_METADATA_MTIME: float | None = None


def invalidate_retrieval_cache() -> None:
    """Clear cached FAISS index and metadata after ingestion."""
    global _INDEX_CACHE, _METADATA_CACHE, _INDEX_MTIME, _METADATA_MTIME
    _INDEX_CACHE = None
    _METADATA_CACHE = None
    _INDEX_MTIME = None
    _METADATA_MTIME = None


def get_cached_faiss_index() -> faiss.IndexFlatIP:
    """Load the FAISS index once and reuse it until the file changes."""
    global _INDEX_CACHE, _INDEX_MTIME

    if not FAISS_INDEX_PATH.exists():
        raise RetrievalError(
            "No FAISS index found. Upload a PDF and ingest it before asking questions."
        )

    file_mtime = FAISS_INDEX_PATH.stat().st_mtime
    if _INDEX_CACHE is not None and _INDEX_MTIME == file_mtime:
        return _INDEX_CACHE

    try:
        _INDEX_CACHE = faiss.read_index(str(FAISS_INDEX_PATH))
        _INDEX_MTIME = file_mtime
    except Exception as exc:
        raise RetrievalError(f"Failed to load FAISS index: {exc}") from exc

    return _INDEX_CACHE


def get_cached_metadata() -> list[dict[str, Any]]:
    """Load chunk metadata once and reuse it until the file changes."""
    global _METADATA_CACHE, _METADATA_MTIME

    if not METADATA_PATH.exists():
        raise RetrievalError(
            "No chunk metadata found. Upload a PDF and ingest it before asking questions."
        )

    file_mtime = METADATA_PATH.stat().st_mtime
    if _METADATA_CACHE is not None and _METADATA_MTIME == file_mtime:
        return _METADATA_CACHE

    metadata = load_metadata()
    if not metadata:
        raise RetrievalError(
            "No chunk metadata found. Upload a PDF and ingest it before asking questions."
        )

    _METADATA_CACHE = metadata
    _METADATA_MTIME = file_mtime
    return metadata


# ---------------------------------------------------------------------------
# PDF processing
# ---------------------------------------------------------------------------

class PDFProcessor:
    """Extract plain text from PDF documents."""

    @staticmethod
    def extract_text(pdf_path: Path) -> str:
        """
        Extract text from a PDF file page by page.

        Empty pages are skipped. Raises IngestionError when no text is found.
        """
        if not pdf_path.exists():
            raise IngestionError(f"PDF file not found: {pdf_path}")

        if pdf_path.suffix.lower() != ".pdf":
            raise IngestionError(f"Expected a PDF file, got: {pdf_path.name}")

        try:
            reader = PdfReader(str(pdf_path))
        except Exception as exc:
            raise IngestionError(f"Unable to read PDF '{pdf_path.name}': {exc}") from exc

        page_texts: list[str] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception as exc:
                raise IngestionError(
                    f"Failed to extract text from page {page_number} of '{pdf_path.name}': {exc}"
                ) from exc

            cleaned = page_text.strip()
            if cleaned:
                page_texts.append(cleaned)

        if not page_texts:
            raise IngestionError(
                f"No extractable text found in '{pdf_path.name}'. "
                "The PDF may be scanned or image-only."
            )

        return "\n\n".join(page_texts)


# ---------------------------------------------------------------------------
# Text chunking
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TextChunk:
    """Represents a single chunk of source text."""

    chunk_index: int
    text: str
    char_start: int
    char_end: int


class TextChunker:
    """Split long text into overlapping character-based chunks."""

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> list[TextChunk]:
        """
        Create fixed-size chunks with overlap using a sliding window.

        Chunks are character-based (not token-based) per project requirements.
        """
        normalized = text.strip()
        if not normalized:
            raise IngestionError("Cannot chunk empty text.")

        if len(normalized) <= self.chunk_size:
            return [
                TextChunk(
                    chunk_index=0,
                    text=normalized,
                    char_start=0,
                    char_end=len(normalized),
                )
            ]

        chunks: list[TextChunk] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0
        chunk_index = 0

        while start < len(normalized):
            end = min(start + self.chunk_size, len(normalized))
            chunk_text = normalized[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_index,
                        text=chunk_text,
                        char_start=start,
                        char_end=end,
                    )
                )
                chunk_index += 1

            if end >= len(normalized):
                break

            start += step

        if not chunks:
            raise IngestionError("Chunking produced no usable text segments.")

        return chunks
