"""Ingestion pipeline: Load raw documents -> Chunk -> Embed -> Save NumPy vector store.

Run from the project root:
    uv run python -m digital_twin.ingest
"""

from __future__ import annotations

from digital_twin.chunker import chunk_documents
from digital_twin.config import Settings, load_settings
from digital_twin.embeddings import GeminiEmbedder
from digital_twin.loader import load_documents
from digital_twin.vector_store import NumpyVectorStore


def build_vector_store(settings: Settings | None = None, verbose: bool = True) -> NumpyVectorStore:
    """Execute the full pure-Python ingestion pipeline and save the vector store."""
    cfg = settings or load_settings()

    if verbose:
        print(f"1/4 Loading documents from: {cfg.raw_data_dir}")
    documents = load_documents(cfg.raw_data_dir)
    if verbose:
        names = ", ".join(doc.source for doc in documents)
        print(f"    Loaded {len(documents)} document(s): {names}")

    if verbose:
        print(
            f"2/4 Chunking documents (chunk_size={cfg.chunk_size}, "
            f"chunk_overlap={cfg.chunk_overlap})..."
        )
    chunks = chunk_documents(
        documents,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if verbose:
        print(f"    Created {len(chunks)} chunks.")

    if verbose:
        print(f"3/4 Computing embeddings with '{cfg.embedding_model}'...")
    embedder = GeminiEmbedder(api_key=cfg.gemini_api_key, model=cfg.embedding_model)
    embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
    if verbose:
        print(f"    Embedding matrix shape: {embeddings.shape} (dtype={embeddings.dtype})")

    if verbose:
        print(f"4/4 Saving NumPy vector store to: {cfg.vector_store_dir}")
    store = NumpyVectorStore(
        chunks=chunks,
        embeddings=embeddings,
        embedding_model=cfg.embedding_model,
    )
    store.save(cfg.vector_store_dir)
    if verbose:
        print("Done! Vector store is ready for RAG queries.")

    return store


if __name__ == "__main__":
    build_vector_store()
