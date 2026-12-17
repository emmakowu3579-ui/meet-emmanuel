"""Pure-Python section-aware text chunker with character overlap.

Why chunk documents?
Embedding models capture meaning best on focused passages (a few sentences to a
couple of paragraphs). If chunks are too large, specific facts get diluted; if
they are too small, context is lost. Overlap prevents facts near a split
boundary from being severed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from digital_twin.loader import Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Matches numbered CV/document headings like "1 Education", "3 Relevant Projects"
_NUMBERED_HEADING_RE = re.compile(r"^(\d{1,2})\s+([A-Z][A-Za-z0-9 &,\-/]{2,60})$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """A single retrievable text chunk with provenance metadata."""

    chunk_id: str
    source: str
    section: str
    text: str


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split text into (section_breadcrumb, body) pairs using Markdown headings.

    Plain-text or PDF documents without Markdown headings return a single
    section named 'General'.
    """
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            breadcrumb = " > ".join(title for _, title in heading_stack) or "General"
            sections.append((breadcrumb, body))
        current_lines.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        match = _HEADING_RE.match(stripped)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            # Keep only parent headings strictly shallower than the new heading
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
            continue

        num_match = _NUMBERED_HEADING_RE.match(stripped)
        if num_match and not stripped.endswith("."):
            flush()
            title = num_match.group(2).strip()
            heading_stack = [(1, title)]
            continue

        current_lines.append(line)

    flush()
    return sections


def _word_safe_tail(text: str, overlap: int) -> str:
    """Return up to `overlap` trailing characters starting on a whole word."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text.strip()

    start = len(text) - overlap
    # If the raw slice lands inside a word, advance to the next whitespace boundary
    if not text[start - 1].isspace() and not text[start].isspace():
        while start < len(text) and not text[start].isspace():
            start += 1
    return text[start:].strip()


def _split_long_unit(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split a single overly long paragraph by sentences, then by words."""
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    if len(sentences) == 1:
        # Fallback: split on whitespace so we never slice mid-word unless unavoidable
        words = text.split()
        pieces: list[str] = []
        current: list[str] = []
        current_len = 0
        for word in words:
            added_len = len(word) + (1 if current else 0)
            if current and current_len + added_len > max_chars:
                pieces.append(" ".join(current))
                # Carry trailing words as overlap
                overlap_words: list[str] = []
                overlap_len = 0
                for prev_word in reversed(current):
                    if overlap_len + len(prev_word) + 1 > overlap:
                        break
                    overlap_words.insert(0, prev_word)
                    overlap_len += len(prev_word) + 1
                current = overlap_words + [word]
                current_len = len(" ".join(current))
            else:
                current.append(word)
                current_len += added_len
        if current:
            pieces.append(" ".join(current))
        return pieces

    pieces = []
    buffer = ""
    for sentence in sentences:
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                pieces.append(buffer)
                tail = _word_safe_tail(buffer, overlap)
                buffer = f"{tail} {sentence}".strip() if tail else sentence
            else:
                # Single sentence longer than max_chars
                pieces.extend(_split_long_unit(sentence, max_chars, overlap))
                buffer = ""
    if buffer:
        pieces.append(buffer)
    return pieces


def _chunk_section_body(body: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack paragraphs into chunks up to chunk_size with character overlap."""
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_split_long_unit(para, chunk_size, chunk_overlap))
            continue

        candidate = f"{buffer}\n\n{para}" if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            chunks.append(buffer)
            tail = _word_safe_tail(buffer, chunk_overlap)
            buffer = f"{tail}\n\n{para}".strip() if tail else para

    if buffer:
        chunks.append(buffer)

    return chunks


def chunk_document(
    document: Document,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Split a Document into section-labeled, overlapping Chunk objects."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    chunks: list[Chunk] = []
    sections = _split_markdown_sections(document.content)

    chunk_index = 0
    for section_name, body in sections:
        pieces = _chunk_section_body(body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            # Prepending the section breadcrumb gives both the embedder and LLM clear context
            contextualized_text = f"[{section_name}]\n{piece}"
            chunks.append(
                Chunk(
                    chunk_id=f"{document.source}::chunk_{chunk_index:04d}",
                    source=document.source,
                    section=section_name,
                    text=contextualized_text,
                )
            )
            chunk_index += 1

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """Chunk a list of Documents into a flat list of Chunks."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )
    return all_chunks
