"""Ollama LLM integration for RAG answer generation."""

from __future__ import annotations

from collections.abc import Iterator
import os

import ollama

from retrieve import RetrievedChunk
from utils import Config, LLMError


SYSTEM_PROMPT = (
    "Answer using only the provided context. "
    "If the answer is missing, say you do not have enough information. "
    "Keep the answer concise."
)


class OllamaClient:
    """Send RAG prompts to a local Ollama server."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._client = ollama.Client(host=config.ollama_base_url)

    @staticmethod
    def build_context_prompt(chunks: list[RetrievedChunk]) -> str:
        """Build a compact context block from retrieved chunks."""
        return "\n\n".join(
            f"[{index}] {chunk.text}"
            for index, chunk in enumerate(chunks, start=1)
        )

    def _build_messages(self, question: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
        """Build chat messages for Ollama."""
        context = self.build_context_prompt(chunks)
        user_prompt = (
            "Context:\n"
            f"{context}\n\n"
            f"Question: {question.strip()}\n"
            "Answer briefly:"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    def _ollama_options(self) -> dict[str, float | int]:
        """Return generation options tuned for faster local inference."""

        def read_env_int(name: str, default: int) -> int:
            try:
                return max(1, int(os.getenv(name, str(default)).strip()))
            except ValueError:
                return default

        return {
            "temperature": 0.2,
            "num_predict": read_env_int("OLLAMA_NUM_PREDICT", 256),
            "num_ctx": read_env_int("OLLAMA_NUM_CTX", 2048),
        }

    def stream_answer(self, question: str, chunks: list[RetrievedChunk]) -> Iterator[str]:
        """
        Stream the answer token-by-token for faster perceived response time.

        Yields text fragments as Ollama generates them.
        """
        if not question.strip():
            raise LLMError("Question cannot be empty.")

        if not chunks:
            raise LLMError("At least one retrieved chunk is required to generate an answer.")

        try:
            stream = self._client.chat(
                model=self.config.ollama_model,
                messages=self._build_messages(question, chunks),
                stream=True,
                options=self._ollama_options(),
            )
        except Exception as exc:
            raise LLMError(
                f"Ollama request failed: {exc}. "
                f"Ensure Ollama is running and the model '{self.config.ollama_model}' is pulled."
            ) from exc

        emitted = False
        for chunk in stream:
            content = self._extract_stream_content(chunk)
            if content:
                emitted = True
                yield content

        if not emitted:
            raise LLMError("Ollama returned an empty response.")

    @staticmethod
    def _extract_stream_content(chunk: object) -> str:
        """Extract text content from an Ollama streaming chunk."""
        message = getattr(chunk, "message", None)
        if message is not None:
            return str(getattr(message, "content", "") or "")

        if isinstance(chunk, dict):
            return str(chunk.get("message", {}).get("content", "") or "")

        return ""

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        """Generate a complete answer (non-streaming fallback)."""
        return "".join(self.stream_answer(question, chunks)).strip()
