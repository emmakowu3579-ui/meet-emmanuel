"""Pure Python + NumPy Vector Store with exact cosine similarity search.

Why build this from scratch instead of using a black-box vector database?
For a personal digital twin (dozens to a few thousand chunks), exact cosine
similarity with NumPy takes < 1 millisecond and lets you inspect every step:

    cosine_similarity(q, d) = (q · d) / (||q||_2 * ||d||_2)

By L2-normalizing all stored vectors once, similarity search reduces to a single
matrix-vector dot product: `scores = normalized_matrix @ normalized_query`.

On disk, the store is saved as two transparent files:
- `embeddings.npz`: compressed NumPy float32 matrix of shape (num_chunks, dim)
- `chunks.json`: human-readable list of chunk texts and metadata
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from digital_twin.chunker import Chunk


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk paired with its cosine similarity score in [-1, 1]."""

    chunk: Chunk
    score: float


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalize each row vector to unit L2 norm (safe against zero vectors)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms


def _l2_normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Normalize a 1D vector to unit L2 norm (safe against zero vector)."""
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


class NumpyVectorStore:
    """Minimal persistent vector store backed by NumPy and JSON."""

    EMBEDDINGS_FILENAME = "embeddings.npz"
    METADATA_FILENAME = "chunks.json"

    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        embeddings: np.ndarray | None = None,
        embedding_model: str = "",
    ) -> None:
        self.chunks: list[Chunk] = list(chunks) if chunks else []
        self.embedding_model: str = embedding_model

        if embeddings is not None and len(self.chunks) > 0:
            matrix = np.asarray(embeddings, dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] != len(self.chunks):
                raise ValueError(
                    f"Embeddings shape {matrix.shape} does not match {len(self.chunks)} chunks."
                )
            self.embeddings: np.ndarray = matrix
            self._normalized_embeddings: np.ndarray = _l2_normalize_rows(matrix)
        else:
            self.embeddings = np.empty((0, 0), dtype=np.float32)
            self._normalized_embeddings = np.empty((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def dimension(self) -> int:
        return int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 and self.embeddings.size else 0

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 4,
        min_similarity: float = 0.0,
    ) -> list[SearchResult]:
        """Return up to top_k most similar chunks ranked by cosine similarity."""
        if not self.chunks or self._normalized_embeddings.size == 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"Query embedding dimension ({query.shape[0]}) does not match "
                f"vector store dimension ({self.dimension}). "
                "Re-run ingestion if you switched embedding models."
            )

        normalized_query = _l2_normalize_vector(query)

        # Exact cosine similarity via matrix-vector dot product
        scores: np.ndarray = self._normalized_embeddings @ normalized_query

        # Rank indices from highest similarity to lowest
        k = min(max(top_k, 1), len(self.chunks))
        ranked_indices = np.argsort(scores)[::-1][:k]

        results: list[SearchResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score >= min_similarity:
                results.append(SearchResult(chunk=self.chunks[int(idx)], score=score))

        return results

    def save(self, store_dir: Path) -> None:
        """Persist embeddings (.npz) and chunk metadata (.json) to disk."""
        store_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            store_dir / self.EMBEDDINGS_FILENAME,
            embeddings=self.embeddings,
        )
        payload = {
            "embedding_model": self.embedding_model,
            "num_chunks": len(self.chunks),
            "dimension": self.dimension,
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        (store_dir / self.METADATA_FILENAME).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def exists(cls, store_dir: Path) -> bool:
        """Check whether a saved vector store is present in store_dir."""
        return (
            (store_dir / cls.EMBEDDINGS_FILENAME).is_file()
            and (store_dir / cls.METADATA_FILENAME).is_file()
        )

    @classmethod
    def load(cls, store_dir: Path) -> NumpyVectorStore:
        """Load a persisted vector store from disk."""
        if not cls.exists(store_dir):
            raise FileNotFoundError(
                f"No vector store found in {store_dir}. "
                "Run `uv run python -m digital_twin.ingest` first."
            )

        with np.load(store_dir / cls.EMBEDDINGS_FILENAME) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)

        metadata = json.loads(
            (store_dir / cls.METADATA_FILENAME).read_text(encoding="utf-8")
        )
        chunks = [Chunk(**item) for item in metadata["chunks"]]

        return cls(
            chunks=chunks,
            embeddings=embeddings,
            embedding_model=metadata.get("embedding_model", ""),
        )
