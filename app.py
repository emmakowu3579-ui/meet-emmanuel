"""Gradio web interface for the interactive Digital Twin.

Works both locally (`uv run python app.py`) and as the entry point on
Hugging Face Spaces (Gradio SDK).

Set `DEV_MODE=true` in `.env` locally if you want a collapsible developer
accordion showing cosine similarity scores and retrieved snippets. In default
visitor mode (`DEV_MODE=false`), none of the RAG internals are shown.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Ensure `src/` is importable when running `python app.py` directly (e.g., on HF Spaces)
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import gradio as gr  # noqa: E402

from digital_twin.config import Settings, load_settings  # noqa: E402
from digital_twin.embeddings import GeminiEmbedder  # noqa: E402
from digital_twin.ingest import build_vector_store  # noqa: E402
from digital_twin.rag import DigitalTwinRAG, GeminiChatGenerator  # noqa: E402
from digital_twin.vector_store import NumpyVectorStore, SearchResult  # noqa: E402

logger = logging.getLogger(__name__)


class AppState:
    """Lazily initializes and caches the RAG pipeline under the hood."""

    def __init__(self) -> None:
        self.settings: Settings = load_settings()
        self.rag: DigitalTwinRAG | None = None

    def get_rag(self) -> DigitalTwinRAG:
        """Load (or build on first run) the vector store and return the RAG pipeline."""
        if self.rag is not None:
            return self.rag

        self.settings = load_settings()
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        if not NumpyVectorStore.exists(self.settings.vector_store_dir):
            store = build_vector_store(self.settings, verbose=False)
        else:
            store = NumpyVectorStore.load(self.settings.vector_store_dir)

        embedder = GeminiEmbedder(
            api_key=self.settings.gemini_api_key,
            model=self.settings.embedding_model,
        )
        generator = GeminiChatGenerator(
            api_key=self.settings.gemini_api_key,
            model=self.settings.chat_model,
            temperature=self.settings.temperature,
        )
        self.rag = DigitalTwinRAG(
            settings=self.settings,
            embedder=embedder,
            vector_store=store,
            generator=generator,
        )
        return self.rag


def _format_dev_sources(sources: list[SearchResult]) -> str:
    """Render clean cosine similarity scores and matched snippets (dev mode only)."""
    if not sources:
        return "_No matching snippets above the similarity threshold._"

    blocks: list[str] = []
    for item in sources:
        cleaned_lines = [
            line for line in item.chunk.text.splitlines()
            if not (line.startswith("[") and line.endswith("]"))
        ]
        body = "\n".join(cleaned_lines).strip() or item.chunk.text.strip()
        blocks.append(f"**Cosine Similarity: `{item.score:.4f}`**\n\n{body}")
    return "\n\n---\n\n".join(blocks)


def create_app() -> gr.Blocks:
    """Construct the Gradio chat interface."""
    state = AppState()
    owner = state.settings.owner_name
    dev_mode = state.settings.dev_mode

    def run_turn(
        user_message: str,
        history: list[dict[str, str]],
    ) -> tuple[str, list[dict[str, str]], str]:
        cleaned = (user_message or "").strip()
        if not cleaned:
            return "", list(history or []), "_Ask a question to inspect retrieval._"

        updated_history = list(history or [])
        dev_md = "_No matching snippets above the similarity threshold._"
        try:
            rag = state.get_rag()
            result = rag.answer(cleaned, history=updated_history)
            reply = result.answer
            if dev_mode:
                dev_md = _format_dev_sources(result.sources)
        except Exception:
            logger.exception("Failed to generate a response")
            reply = (
                "Sorry, I ran into a temporary issue answering that. "
                "Please try again in a moment."
            )

        updated_history.append({"role": "user", "content": cleaned})
        updated_history.append({"role": "assistant", "content": reply})
        return "", updated_history, dev_md

    first_name = owner.split()[0] if owner.strip() else "Me"
    with gr.Blocks(title=f"Meet {first_name}") as demo:
        gr.Markdown(
            f"# Meet {first_name}\n"
            "Welcome! Ask me anything about my background, research, projects, or experience."
        )

        chatbot = gr.Chatbot(
            show_label=False,
            height=480,
            placeholder=f"Hi! I'm {owner}'s digital twin. What would you like to know?",
        )

        with gr.Row():
            msg_box = gr.Textbox(
                placeholder=f"Ask {owner} a question...",
                show_label=False,
                scale=8,
            )
            send_btn = gr.Button("Send", variant="primary", scale=1)
            clear_btn = gr.Button("Clear", variant="secondary", scale=1)

        gr.Examples(
            examples=[
                ["Give me a quick overview of your background."],
                ["Tell me about your recent work experience and impact."],
                ["What are your core technical skills?"],
                ["What projects have you built recently?"],
                ["What kinds of roles or collaborations are you open to?"],
            ],
            inputs=msg_box,
            label="Suggested questions",
        )

        if dev_mode:
            with gr.Accordion("Developer Mode — Retrieval", open=False):
                dev_view = gr.Markdown("_Ask a question to inspect retrieval._")

            send_btn.click(
                fn=run_turn,
                inputs=[msg_box, chatbot],
                outputs=[msg_box, chatbot, dev_view],
            )
            msg_box.submit(
                fn=run_turn,
                inputs=[msg_box, chatbot],
                outputs=[msg_box, chatbot, dev_view],
            )
            clear_btn.click(
                fn=lambda: ([], "_Ask a question to inspect retrieval._"),
                outputs=[chatbot, dev_view],
            )
        else:
            def respond_public(
                user_message: str,
                history: list[dict[str, str]],
            ) -> tuple[str, list[dict[str, str]]]:
                cleared, updated_history, _ = run_turn(user_message, history)
                return cleared, updated_history

            send_btn.click(
                fn=respond_public,
                inputs=[msg_box, chatbot],
                outputs=[msg_box, chatbot],
            )
            msg_box.submit(
                fn=respond_public,
                inputs=[msg_box, chatbot],
                outputs=[msg_box, chatbot],
            )
            clear_btn.click(
                fn=lambda: [],
                outputs=[chatbot],
            )

    return demo


demo = create_app()

if __name__ == "__main__":
    port_env = os.getenv("PORT")
    demo.launch(
        server_name="0.0.0.0" if port_env else "127.0.0.1",
        server_port=int(port_env) if port_env else 7860,
        theme=gr.themes.Soft(),
    )
