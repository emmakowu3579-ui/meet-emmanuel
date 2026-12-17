"""Gemini embedding client built directly on the official google-genai SDK.

Uses asymmetric task types supported by `gemini-embedding-001`:
- `RETRIEVAL_DOCUMENT` when indexing chunks from your CV / LinkedIn / profile
- `RETRIEVAL_QUERY` when embedding a visitor's incoming question

Asymmetric embeddings align short questions with longer informative passages.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from google import genai
from google.genai import types


class EmbeddingProvider(Protocol):
    """Minimal protocol so tests can swap in a deterministic local embedder."""

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class GeminiEmbedder:
    """Thin wrapper around `client.models.embed_content` for RAG."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        batch_size: int = 64,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file or environment variables."
            )
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=30_000,
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        )
        self.model = model
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed document chunks in batches and return a (N, D) float32 matrix."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embed_content returned no embeddings.")
            all_vectors.extend(emb.values for emb in response.embeddings)

        return np.asarray(all_vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single user query and return a 1D (D,) float32 vector."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")

        response = self.client.models.embed_content(
            model=self.model,
            contents=cleaned,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        if not response.embeddings:
            raise RuntimeError("Gemini embed_content returned no query embedding.")

        return np.asarray(response.embeddings[0].values, dtype=np.float32)
