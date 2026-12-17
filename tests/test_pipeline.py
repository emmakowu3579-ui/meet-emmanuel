"""Unit tests for the pure-Python Digital Twin RAG pipeline.

Runs completely offline (no GEMINI_API_KEY required) using deterministic
synthetic embeddings and a mock chat generator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from digital_twin.chunker import Chunk, chunk_document, chunk_documents
from digital_twin.config import PROJECT_ROOT, Settings
from digital_twin.loader import Document, load_documents, load_file
from digital_twin.rag import DigitalTwinRAG
from digital_twin.vector_store import NumpyVectorStore


# ---------------------------------------------------------------------------
# Helpers for deterministic offline RAG testing
# ---------------------------------------------------------------------------


class KeywordEmbedder:
    """Tiny 4D bag-of-topics embedder for deterministic offline testing.

    Dimensions represent: [experience, education, skills, hobbies].
    """

    KEYWORDS = (
        ("experience", "work", "savanna", "volta", "fintech", "ishango", "job", "role"),
        ("education", "university", "degree", "bsc", "biomedical", "capstone", "ecg"),
        ("skills", "python", "sql", "numpy", "gradio", "rag", "pytorch", "docker"),
        ("hobbies", "running", "jollof", "fiction", "speaking", "pydata", "mentor"),
    )

    def _encode_one(self, text: str) -> np.ndarray:
        lowered = text.lower()
        vec = np.array(
            [sum(1.0 for kw in group if kw in lowered) for group in self.KEYWORDS],
            dtype=np.float32,
        )
        # Small non-zero floor to avoid degenerate zero vectors on unrelated text
        return vec + 0.01

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class RecordingGenerator:
    """Captures the system instruction and prompt passed by DigitalTwinRAG."""

    def __init__(self, canned_reply: str = "Mock Digital Twin reply.") -> None:
        self.canned_reply = canned_reply
        self.last_system_instruction: str = ""
        self.last_prompt: str = ""

    def generate(self, system_instruction: str, prompt: str) -> str:
        self.last_system_instruction = system_instruction
        self.last_prompt = prompt
        return self.canned_reply


# ---------------------------------------------------------------------------
# Loader tests
# ---------------------------------------------------------------------------


def test_load_raw_data_directory_has_readable_docs() -> None:
    docs = load_documents(PROJECT_ROOT / "data" / "raw")
    assert len(docs) >= 1
    assert all(doc.content.strip() for doc in docs)


def test_load_documents_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b_notes.txt").write_text("Second doc\r\n\r\n\r\nParagraph.", encoding="utf-8")
    (tmp_path / "a_bio.md").write_text("# Bio\nFirst doc.", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("col1,col2\n1,2", encoding="utf-8")

    docs = load_documents(tmp_path)
    assert [d.source for d in docs] == ["a_bio.md", "b_notes.txt"]
    assert "\r" not in docs[1].content
    assert "\n\n\n" not in docs[1].content


def test_load_file_rejects_unsupported_extension(tmp_path: Path) -> None:
    bad_file = tmp_path / "resume.docx"
    bad_file.write_text("placeholder", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(bad_file)


# ---------------------------------------------------------------------------
# Chunker tests
# ---------------------------------------------------------------------------


def test_chunk_document_preserves_markdown_breadcrumbs() -> None:
    doc = Document(
        source="cv.md",
        content=(
            "# Alex Mensah\n\n"
            "## Work Experience\n\n"
            "### Senior Data Scientist\n"
            "Built a pure-Python RAG assistant.\n\n"
            "## Education\n\n"
            "BSc in Biomedical Engineering.\n"
        ),
    )
    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=50)
    sections = [c.section for c in chunks]
    assert "Alex Mensah > Work Experience > Senior Data Scientist" in sections
    assert "Alex Mensah > Education" in sections
    assert all(c.text.startswith(f"[{c.section}]\n") for c in chunks)


def test_chunk_document_splits_long_text_with_overlap() -> None:
    long_body = " ".join(f"Sentence number {i} describes a project milestone." for i in range(40))
    doc = Document(source="long.txt", content=long_body)

    chunks = chunk_document(doc, chunk_size=220, chunk_overlap=40)
    assert len(chunks) > 3
    # Verify consecutive chunks share overlapping content and never start mid-word
    first_tail_word = chunks[0].text.split()[-1]
    assert first_tail_word in chunks[1].text
    second_body = chunks[1].text.split("\n", 1)[1]
    first_word_of_second = second_body.split()[0]
    assert first_word_of_second in long_body.split()


def test_chunk_document_validates_parameters() -> None:
    doc = Document(source="a.txt", content="hello world")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=0, chunk_overlap=0)


# ---------------------------------------------------------------------------
# NumPy Vector Store tests
# ---------------------------------------------------------------------------


def test_vector_store_cosine_similarity_and_ranking() -> None:
    chunks = [
        Chunk(chunk_id="c0", source="cv.md", section="A", text="Aligned"),
        Chunk(chunk_id="c1", source="cv.md", section="B", text="Orthogonal"),
        Chunk(chunk_id="c2", source="cv.md", section="C", text="Opposite"),
    ]
    # Note: deliberately unnormalized magnitudes to verify L2 normalization works
    embeddings = np.array(
        [
            [10.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [-3.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store = NumpyVectorStore(chunks=chunks, embeddings=embeddings, embedding_model="test")

    results = store.search(np.array([2.0, 0.0, 0.0], dtype=np.float32), top_k=3, min_similarity=-1.0)
    assert [r.chunk.chunk_id for r in results] == ["c0", "c1", "c2"]
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[1].score == pytest.approx(0.0, abs=1e-5)
    assert results[2].score == pytest.approx(-1.0, abs=1e-5)

    filtered = store.search(np.array([2.0, 0.0, 0.0], dtype=np.float32), top_k=3, min_similarity=0.5)
    assert [r.chunk.chunk_id for r in filtered] == ["c0"]


def test_vector_store_save_and_load_roundtrip(tmp_path: Path) -> None:
    chunks = [
        Chunk(chunk_id="c0", source="cv.md", section="Skills", text="Python and NumPy"),
        Chunk(chunk_id="c1", source="cv.md", section="Edu", text="University of Ghana"),
    ]
    embeddings = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    store = NumpyVectorStore(chunks=chunks, embeddings=embeddings, embedding_model="gemini-embedding-001")
    store.save(tmp_path)

    assert NumpyVectorStore.exists(tmp_path)
    loaded = NumpyVectorStore.load(tmp_path)
    assert len(loaded) == 2
    assert loaded.dimension == 3
    assert loaded.embedding_model == "gemini-embedding-001"
    assert loaded.chunks == chunks
    np.testing.assert_allclose(loaded.embeddings, embeddings)


def test_vector_store_dimension_mismatch_raises() -> None:
    chunks = [Chunk(chunk_id="c0", source="cv.md", section="S", text="Hello")]
    store = NumpyVectorStore(chunks=chunks, embeddings=np.ones((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="dimension"):
        store.search(np.ones((3,), dtype=np.float32))


# ---------------------------------------------------------------------------
# End-to-end RAG pipeline tests (offline)
# ---------------------------------------------------------------------------


def test_end_to_end_rag_retrieves_and_builds_grounded_prompt(tmp_path: Path) -> None:
    sample_profile = (
        "# Sample Profile\n\n"
        "## Work Experience\n\n"
        "Senior Data Scientist at Savanna Health Analytics building ML pipelines.\n\n"
        "## Education\n\n"
        "BSc in Biomedical Engineering from University of Ghana with an ECG capstone.\n\n"
        "## Technical Skills\n\n"
        "Python, SQL, NumPy, Gradio, RAG, PyTorch, Docker.\n\n"
        "## Speaking & Hobbies\n\n"
        "PyData speaker, mentor, running, science fiction, cooking jollof rice.\n"
    )
    docs = [Document(source="sample_profile.md", content=sample_profile)]
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=80)
    embedder = KeywordEmbedder()
    embeddings = embedder.embed_documents([c.text for c in chunks])
    store = NumpyVectorStore(chunks=chunks, embeddings=embeddings, embedding_model="keyword-4d")

    settings = Settings(
        owner_name="Alex Mensah",
        gemini_api_key="test-key",
        chat_model="gemini-3.8-flash",
        embedding_model="keyword-4d",
        raw_data_dir=tmp_path,
        vector_store_dir=tmp_path,
        chunk_size=500,
        chunk_overlap=80,
        top_k=2,
        min_similarity=0.1,
        temperature=0.3,
    )
    generator = RecordingGenerator(canned_reply="I studied Biomedical Engineering at the University of Ghana.")
    rag = DigitalTwinRAG(settings=settings, embedder=embedder, vector_store=store, generator=generator)

    history = [
        {"role": "user", "content": "Hi Alex!"},
        {"role": "assistant", "content": "Hi! Feel free to ask about my background."},
    ]
    response = rag.answer("Where did you go to university and what was your degree?", history=history)

    assert response.answer == "I studied Biomedical Engineering at the University of Ghana."
    assert len(response.sources) >= 1
    assert "University of Ghana" in response.sources[0].chunk.text
    assert "Alex Mensah" in generator.last_system_instruction
    assert "RETRIEVED BACKGROUND CONTEXT:" in generator.last_prompt
    assert "RECENT CONVERSATION:" in generator.last_prompt
    assert "University of Ghana" in generator.last_prompt
