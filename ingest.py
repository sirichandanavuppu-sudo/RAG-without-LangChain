"""Document ingestion pipeline: PDF -> chunks -> embeddings -> FAISS."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from utils import (
    EMBEDDING_DIMENSION,
    FAISS_INDEX_PATH,
    IngestionError,
    PDFProcessor,
    TextChunker,
    ensure_directories,
    invalidate_retrieval_cache,
    load_metadata,
    save_metadata,
)


class DocumentIngester:
    """Ingest PDF documents into a local FAISS vector index."""

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        self.embedding_model = embedding_model
        self.pdf_processor = PDFProcessor()
        self.text_chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def ingest_pdf(self, pdf_path: Path) -> dict[str, Any]:
        """
        Run the full ingestion pipeline for a single PDF.

        Steps:
        1. Extract text from the PDF.
        2. Split text into overlapping chunks.
        3. Generate embeddings for each chunk.
        4. Append embeddings to the FAISS index.
        5. Persist chunk metadata to JSON.
        """
        ensure_directories()
        pdf_path = Path(pdf_path)

        # Step 1: Extract text from the uploaded PDF.
        document_text = self.pdf_processor.extract_text(pdf_path)

        # Step 2: Chunk the extracted text.
        text_chunks = self.text_chunker.chunk_text(document_text)
        chunk_texts = [chunk.text for chunk in text_chunks]

        # Step 3: Generate normalized embeddings for all chunks.
        try:
            embeddings = self.embedding_model.encode(
                chunk_texts,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise IngestionError(f"Failed to generate embeddings: {exc}") from exc

        embedding_matrix = np.asarray(embeddings, dtype=np.float32)
        if embedding_matrix.ndim != 2 or embedding_matrix.shape[1] != EMBEDDING_DIMENSION:
            raise IngestionError("Unexpected embedding shape returned by the model.")

        # Step 4: Load or create the FAISS index and append new vectors.
        index = self._load_or_create_index()
        index.add(embedding_matrix)
        self._save_index(index)

        # Step 5: Append chunk metadata aligned with FAISS row indices.
        metadata = load_metadata()
        start_index = len(metadata)
        document_id = str(uuid4())

        for offset, chunk in enumerate(text_chunks):
            metadata.append(
                {
                    "chunk_id": f"{document_id}_{chunk.chunk_index}",
                    "document_id": document_id,
                    "source_file": pdf_path.name,
                    "chunk_index": chunk.chunk_index,
                    "faiss_index": start_index + offset,
                    "text": chunk.text,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                }
            )

        save_metadata(metadata)
        invalidate_retrieval_cache()

        return {
            "source_file": pdf_path.name,
            "document_id": document_id,
            "chunks_added": len(text_chunks),
            "total_chunks": len(metadata),
            "total_vectors": index.ntotal,
        }

    def _load_or_create_index(self) -> faiss.IndexFlatIP:
        """Load an existing FAISS index or create a new inner-product index."""
        if FAISS_INDEX_PATH.exists():
            try:
                index = faiss.read_index(str(FAISS_INDEX_PATH))
            except Exception as exc:
                raise IngestionError(f"Failed to load FAISS index: {exc}") from exc

            if index.d != EMBEDDING_DIMENSION:
                raise IngestionError(
                    f"Existing FAISS index dimension ({index.d}) does not match "
                    f"the embedding model dimension ({EMBEDDING_DIMENSION})."
                )
            return index

        return faiss.IndexFlatIP(EMBEDDING_DIMENSION)

    @staticmethod
    def _save_index(index: faiss.IndexFlatIP) -> None:
        """Persist the FAISS index to local disk."""
        ensure_directories()
        try:
            faiss.write_index(index, str(FAISS_INDEX_PATH))
        except Exception as exc:
            raise IngestionError(f"Failed to save FAISS index: {exc}") from exc

    @staticmethod
    def get_index_stats() -> dict[str, int]:
        """Return basic statistics without reloading the full FAISS index."""
        metadata = load_metadata()
        chunk_count = len(metadata)
        return {
            "vector_count": chunk_count,
            "chunk_count": chunk_count,
        }
