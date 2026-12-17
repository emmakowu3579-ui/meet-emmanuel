# Meet Emmanuel

An interactive conversational **Digital Twin** built from scratch in **pure Python**—using Google Gemini embeddings, a NumPy cosine-similarity vector store, and a Gradio chat interface (no LangChain, no LangGraph, no external vector DB).

---

## 1. Want to Chat with Meet Emmanuel?

If you're a recruiter, collaborator, researcher, or just curious about **Emmanuel Owusu's** background, you don't need to install anything—just open the live app:

- **Live App:** `https://meet-emmanuel.onrender.com` *(first load may take ~30s if the free instance is waking up)*

You can ask naturally about Emmanuel's:
- **Research & AI Projects** (Healthcare AI, Multilingual LLM Safety, Clinical RAG, Graph Neural Networks, VoxScholar)
- **Education & Teaching** (KNUST, Biomedical & Computer Engineering)
- **Technical Skills & Engineering Experience** (Python, PyTorch, FastAPI, Docker, MLOps)
- **Collaborations & Opportunities**

---

## 2. Want to Build Your Own `Meet {Your Name}`?

Everything in this repository is modular and easy to adapt into your own personal digital twin (e.g., **Meet Sarah**, **Meet Kofi**, etc.)—and serves as a transparent, framework-free RAG reference.

### How It Works Under the Hood

```text
data/raw/ (.md, .txt, .pdf)
        │
        ▼
  1. loader.py        → Reads your CV, LinkedIn export, or bio files
        │
        ▼
  2. chunker.py       → Splits by headings & paragraphs with word-safe overlap
        │
        ▼
  3. embeddings.py    → Embeds chunks via Gemini (`gemini-embedding-001`, RETRIEVAL_DOCUMENT)
        │
        ▼
  4. vector_store.py  → L2-normalizes vectors, persists `embeddings.npz` + `chunks.json`,
                        and runs exact cosine similarity (`normalized_matrix @ q`)
        │
        ▼
  5. rag.py           → Embeds visitor question (`RETRIEVAL_QUERY`), retrieves top-k chunks,
                        and generates a grounded first-person reply (`gemini-3.5-flash-lite`)
        │
        ▼
  6. app.py           → Clean Gradio chat UI (optional `DEV_MODE=true` for retrieval inspection)
```

### Quick Start (Local)

#### 1. Clone & install dependencies
```bash
git clone https://github.com/emmakowu3579-ui/meet-emmanuel.git
cd meet-emmanuel
uv sync
```

#### 2. Configure your identity & API key
Copy `.env.example` to `.env` and add your key from [Google AI Studio](https://aistudio.google.com/apikey):
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_key_here
OWNER_NAME="Your Full Name"
CHAT_MODEL="gemini-3.5-flash-lite"
```
*(The app automatically names the page `Meet <First Name>` based on `OWNER_NAME`.)*

#### 3. Replace the background data with your own
Remove the existing files in `data/raw/` and add your own CV (`.pdf`), LinkedIn PDF export, or structured bio (`.md` / `.txt`).

#### 4. Build your vector index & run the app
```bash
uv run python -m digital_twin.ingest
uv run python app.py
```
Open `http://127.0.0.1:7860` in your browser. Set `DEV_MODE="true"` in `.env` if you want a collapsible local panel showing cosine similarity scores and retrieved chunks.

### Deploy Your Own Instance Free on Render

1. Push your customized repo to **GitHub** (keep it Private if you prefer not to expose your raw CV file publicly; `.env` and `data/vector_store/` are already gitignored).
2. In [dashboard.render.com](https://dashboard.render.com), click **New + → Web Service** and connect your repo.
3. Configure:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
   - **Instance Type:** `Free`
4. Add Environment Variables:
   - `GEMINI_API_KEY`
   - `OWNER_NAME`
   - `CHAT_MODEL` = `gemini-3.5-flash-lite`
   - `PYTHON_VERSION` = `3.12.7`
5. Deploy! On the first visitor question, `app.py` automatically builds the NumPy vector store from `data/raw/`.

---

## Development: Linting & Tests

Run code quality checks with **Ruff** and the offline **pytest** suite (no API key required):

```bash
uv run ruff check .
uv run pytest -v
```

---

## Project Structure

```text
.
├── app.py                     # Gradio chat UI (local & Render entry point)
├── data/
│   ├── raw/                   # Your source CV / LinkedIn / bio (.pdf, .md, .txt)
│   └── vector_store/          # Generated index: embeddings.npz + chunks.json (gitignored)
├── src/digital_twin/
│   ├── config.py              # Environment-driven configuration
│   ├── loader.py              # Pure-Python .md / .txt / .pdf loader
│   ├── chunker.py             # Section-aware, word-safe overlapping chunker
│   ├── embeddings.py          # Gemini embedding client (asymmetric document/query)
│   ├── vector_store.py        # Pure-Python + NumPy cosine similarity vector store
│   ├── rag.py                 # Retrieval + grounded conversational prompt + Gemini API
│   └── ingest.py              # CLI pipeline to build the vector store
├── tests/
│   └── test_pipeline.py       # Offline unit tests
├── .env.example               # Environment variable template
├── pyproject.toml             # uv, Ruff, and pytest configuration
└── requirements.txt           # Runtime dependencies for Render / pip
```
