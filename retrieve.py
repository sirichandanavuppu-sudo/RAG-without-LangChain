"""Retrieval pipeline: query embedding -> FAISS search -> chunk metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from utils import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    RetrievalError,
    TOP_K,
    get_cached_faiss_index,
    get_cached_metadata,
    load_metadata,
)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with its similarity score and metadata."""

    chunk_id: str
    source_file: str
    chunk_index: int
    text: str
    score: float
    faiss_index: int


class Retriever:
    """Retrieve the most relevant chunks for a user question."""

    def __init__(
        self,
        embedding_model: SentenceTransformer,
        top_k: int = TOP_K,
    ) -> None:
        self.embedding_model = embedding_model
        self.top_k = top_k

    def is_ready(self) -> bool:
        """Return True when both the FAISS index and metadata are available."""
        return FAISS_INDEX_PATH.exists() and METADATA_PATH.exists() and bool(load_metadata())

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """
        Retrieve the top-k most relevant chunks for a question.

        Steps:
        1. Validate that the index and metadata exist.
        2. Convert the question into an embedding.
        3. Search FAISS for nearest neighbors.
        4. Map FAISS indices back to chunk metadata.
        """
        if not question.strip():
            raise RetrievalError("Question cannot be empty.")

        index = get_cached_faiss_index()
        metadata = get_cached_metadata()

        if index.ntotal == 0:
            raise RetrievalError("The FAISS index is empty. Upload and ingest a PDF first.")

        # Step 2: Embed the user question using the same model as ingestion.
        try:
            query_embedding = self.embedding_model.encode(
                [question.strip()],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RetrievalError(f"Failed to embed question: {exc}") from exc

        query_vector = np.asarray(query_embedding, dtype=np.float32)

        # Step 3: Search FAISS for the top-k most similar chunks.
        search_k = min(self.top_k, index.ntotal)
        try:
            scores, indices = index.search(query_vector, search_k)
        except Exception as exc:
            raise RetrievalError(f"FAISS search failed: {exc}") from exc

        # Step 4: Build structured results from metadata aligned to FAISS rows.
        results: list[RetrievedChunk] = []
        for score, faiss_index in zip(scores[0], indices[0], strict=True):
            if faiss_index < 0 or faiss_index >= len(metadata):
                continue

            record = metadata[faiss_index]
            results.append(
                RetrievedChunk(
                    chunk_id=str(record.get("chunk_id", faiss_index)),
                    source_file=str(record.get("source_file", "unknown")),
                    chunk_index=int(record.get("chunk_index", 0)),
                    text=str(record.get("text", "")),
                    score=float(score),
                    faiss_index=int(faiss_index),
                )
            )

        if not results:
            raise RetrievalError("No relevant chunks were found for the question.")

        return results
