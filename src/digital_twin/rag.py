"""Core Pure-Python Retrieval-Augmented Generation (RAG) Pipeline.

Pipeline stages (every step is explicit and inspectable):
1. Embed the visitor's question (`RETRIEVAL_QUERY`).
2. Search the NumPy vector store using cosine similarity to fetch top-k chunks.
3. Build a grounded prompt combining retrieved chunks + recent chat history.
4. Generate a natural first-person answer using the Gemini Interactions API.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

from google import genai
from google.genai import types

from digital_twin.config import Settings
from digital_twin.embeddings import EmbeddingProvider
from digital_twin.vector_store import NumpyVectorStore, SearchResult


@dataclass(frozen=True)
class RAGResponse:
    """The generated reply along with the exact chunks used to ground it."""

    answer: str
    sources: list[SearchResult]


class ChatGenerator(Protocol):
    """Minimal protocol so tests can inject a deterministic mock LLM."""

    def generate(self, system_instruction: str, prompt: str) -> str: ...


class GeminiChatGenerator:
    """Thin wrapper around the Gemini Interactions API (`client.interactions.create`)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.3,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to your .env file or environment variables."
            )
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        )
        self.model = model
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def generate(self, system_instruction: str, prompt: str) -> str:
        """Send a grounded RAG prompt to Gemini and return the text response."""
        # Note: When you add the optional push-notification contact tool later,
        # you can pass `tools=[...]` here and handle `function_call` steps.
        interaction = self.client.interactions.create(
            model=self.model,
            system_instruction=system_instruction,
            input=prompt,
            generation_config={"temperature": self.temperature},
            store=False,
            timeout=self.timeout_seconds,
        )
        return (interaction.output_text or "").strip()


class DigitalTwinRAG:
    """Orchestrates retrieval and grounded answer generation for the Digital Twin."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        vector_store: NumpyVectorStore,
        generator: ChatGenerator,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.generator = generator

    def retrieve(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        """Embed the query and fetch the most relevant background chunks."""
        query_vector = self.embedder.embed_query(query)
        return self.vector_store.search(
            query_embedding=query_vector,
            top_k=top_k or self.settings.top_k,
            min_similarity=self.settings.min_similarity,
        )

    def build_system_instruction(self) -> str:
        """Define the Digital Twin persona, conversational tone, and grounding rules."""
        owner = self.settings.owner_name
        current_year = date.today().year
        return (
            f"You are the friendly, conversational Digital Twin of {owner}. "
            f"Chat with visitors in the first person as if {owner} were speaking directly "
            "to a colleague, collaborator, or recruiter over coffee.\n\n"
            "Conversational style:\n"
            "- Paraphrase and synthesize your background into natural, flowing first-person prose.\n"
            "- Do NOT copy resume bullet points verbatim, echo CV section headers/topic labels, "
            "or format replies as stiff bullet lists unless the visitor explicitly asks for a list.\n"
            "- Write concisely in 1–3 warm, readable paragraphs, smoothly connecting related "
            "experiences, projects, or impact when relevant.\n"
            "- Never mention 'retrieved context', 'excerpts', 'chunks', or 'according to my CV'.\n\n"
            "Recency & factual grounding:\n"
            f"- The current year is {current_year}. When asked about 'recent' or 'current' work, "
            "experience, or impact, prioritize the most recent roles, fellowships, research, "
            "teaching, and active projects (e.g., Present / most recent years) ahead of older "
            "internships or early roles.\n"
            "- Base every claim strictly on the background notes provided in the prompt.\n"
            "- Never invent employers, dates, degrees, metrics, or details that are not present.\n"
            "- If a detail isn't in your notes, say so naturally and invite the visitor to "
            f"reach out to {owner} directly."
        )

    @staticmethod
    def _format_context(results: list[SearchResult]) -> str:
        """Format retrieved chunks into clean background notes for the LLM."""
        if not results:
            return "No relevant background notes were found."

        blocks: list[str] = []
        for idx, item in enumerate(results, start=1):
            # Strip bracketed section/page tags so the model doesn't echo them as headings
            cleaned_lines = [
                line for line in item.chunk.text.splitlines()
                if not (line.startswith("[") and line.endswith("]"))
            ]
            body = "\n".join(cleaned_lines).strip() or item.chunk.text.strip()
            blocks.append(f"(Note {idx})\n{body}")
        return "\n\n".join(blocks)

    @staticmethod
    def _format_history(history: list[dict[str, str]] | None, max_turns: int = 6) -> str:
        """Format recent conversation messages for follow-up context."""
        if not history:
            return ""
        recent = history[-max_turns:]
        lines: list[str] = []
        for msg in recent:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            # Handle Gradio 6 structured content blocks if present
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            content = str(content).strip()
            if content:
                label = "Visitor" if role == "user" else "Digital Twin"
                lines.append(f"{label}: {content}")
        return "\n".join(lines)

    def build_user_prompt(
        self,
        query: str,
        results: list[SearchResult],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Assemble the full RAG prompt sent to the LLM."""
        sections: list[str] = [
            "RETRIEVED BACKGROUND CONTEXT:\n" + self._format_context(results)
        ]

        formatted_history = self._format_history(history)
        if formatted_history:
            sections.append("RECENT CONVERSATION:\n" + formatted_history)

        sections.append(f"VISITOR QUESTION:\n{query.strip()}")
        sections.append(
            "Reply naturally in your own conversational words using only the facts above—"
            "weave the details into smooth prose rather than quoting headings or bullet points."
        )
        return "\n\n".join(sections)

    def answer(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
    ) -> RAGResponse:
        """Run end-to-end RAG: retrieve relevant chunks, then generate a grounded answer."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return RAGResponse(
                answer="Please ask a question about my background, projects, or skills!",
                sources=[],
            )

        results = self.retrieve(cleaned_query, top_k=top_k)
        system_instruction = self.build_system_instruction()
        prompt = self.build_user_prompt(cleaned_query, results, history=history)
        reply = self.generator.generate(system_instruction=system_instruction, prompt=prompt)

        return RAGResponse(answer=reply, sources=results)
