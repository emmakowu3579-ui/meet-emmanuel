"""Centralized configuration loaded from environment variables / .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root is two levels above src/digital_twin/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load local .env if present (does not override already-set env vars, e.g., HF Spaces Secrets)
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the Digital Twin RAG pipeline."""

    owner_name: str
    gemini_api_key: str
    chat_model: str
    embedding_model: str
    raw_data_dir: Path
    vector_store_dir: Path
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity: float
    temperature: float
    dev_mode: bool = False


def load_settings() -> Settings:
    """Build Settings from environment variables with sensible defaults."""
    return Settings(
        owner_name=os.getenv("OWNER_NAME", "Alex Mensah"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        chat_model=os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        raw_data_dir=Path(os.getenv("RAW_DATA_DIR", str(PROJECT_ROOT / "data" / "raw"))),
        vector_store_dir=Path(
            os.getenv("VECTOR_STORE_DIR", str(PROJECT_ROOT / "data" / "vector_store"))
        ),
        chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        top_k=int(os.getenv("TOP_K", "8")),
        min_similarity=float(os.getenv("MIN_SIMILARITY", "0.25")),
        temperature=float(os.getenv("TEMPERATURE", "0.55")),
        dev_mode=os.getenv("DEV_MODE", "false").strip().lower() in {"1", "true", "yes"},
    )
