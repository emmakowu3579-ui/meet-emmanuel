"""Pure-Python document loader for Markdown, plain text, and PDF files.

Reads personal/professional source files (e.g., overview Markdown, LinkedIn export,
or CV PDF) from a directory and normalizes them into Document objects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Document:
    """A single loaded source document."""

    source: str
    content: str
    metadata: dict[str, str] = field(default_factory=dict)


def _clean_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ consecutive newlines into a clean paragraph break
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(path: Path) -> str:
    """Extract text page-by-page from a PDF file using pypdf.

    Uses a tighter `space_width` (150 vs pypdf's 200 default) so justified
    PDFs (such as LaTeX CVs) preserve word spaces accurately.
    """
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text(space_width=150.0) or "").strip()
        if extracted:
            pages.append(f"[Page {page_num}]\n{extracted}")
    return _clean_text("\n\n".join(pages))


def load_file(path: Path) -> Document:
    """Load a single supported file (.md, .txt, or .pdf) into a Document."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}' for {path.name}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".pdf":
        content = _read_pdf(path)
    else:
        content = _clean_text(path.read_text(encoding="utf-8"))

    return Document(
        source=path.name,
        content=content,
        metadata={"file_type": suffix.lstrip("."), "path": str(path)},
    )


def load_documents(raw_dir: Path) -> list[Document]:
    """Load all supported documents from a directory in deterministic order."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    files = sorted(
        p for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    documents: list[Document] = []
    for file_path in files:
        doc = load_file(file_path)
        if doc.content:
            documents.append(doc)

    if not documents:
        raise ValueError(
            f"No readable .md, .txt, or .pdf documents found in {raw_dir}."
        )

    return documents
