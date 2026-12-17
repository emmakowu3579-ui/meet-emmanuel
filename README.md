# Meet Emmanuel

An interactive conversational **Digital Twin** built from scratch in **pure Python**—no LangChain, no LangGraph, no LlamaIndex, and no black-box vector database—so you can read and understand every stage of Retrieval-Augmented Generation (RAG).

---

## How the RAG Pipeline Works (Under the Hood)

```text
data/raw/ (.md, .txt, .pdf)
        │
        ▼
  1. loader.py        → Reads your CV, LinkedIn export, and overview Markdown
        │
        ▼
  2. chunker.py       → Splits by Markdown headings + paragraphs with overlap
        │
        ▼
  3. embeddings.py    → Calls Gemini `gemini-embedding-001` (`RETRIEVAL_DOCUMENT`)
        │
        ▼
  4. vector_store.py  → L2-normalizes vectors, saves `embeddings.npz` + `chunks.json`
                        and computes exact cosine similarity (`normalized_matrix @ q`)
        │
        ▼
  5. rag.py           → Embeds visitor query (`RETRIEVAL_QUERY`), retrieves top-k chunks,
                        assembles a grounded prompt, and calls Gemini `gemini-3.5-flash-lite`
                        via the Interactions API (`client.interactions.create`)
        │
        ▼
  6. app.py           → Clean Gradio chat UI (all retrieval happens silently under the hood)
```

---

## Project Structure

```text
Ishango_Digitwin_proj/
├── app.py                        # Gradio web app (also Hugging Face Spaces entry point)
├── data/
│   ├── raw/
│   │   └── profile_template.md   # Replace/add your own CV (.pdf), LinkedIn, and bio (.md/.txt)
│   └── vector_store/             # Generated on ingest: embeddings.npz + chunks.json
├── src/digital_twin/
│   ├── config.py                 # Env-driven configuration
│   ├── loader.py                 # Pure-Python .md / .txt / .pdf loader
│   ├── chunker.py                # Section-aware overlapping chunker
│   ├── embeddings.py             # Gemini embedding wrapper (asymmetric document/query tasks)
│   ├── vector_store.py           # Pure-Python + NumPy cosine similarity vector store
│   ├── rag.py                    # Retrieval + grounded prompt + Gemini Interactions API
│   └── ingest.py                 # CLI script to build the vector store
├── tests/
│   └── test_pipeline.py          # Offline unit tests (no API key required)
├── .env.example                  # Environment variable template
├── pyproject.toml                # uv project config
└── requirements.txt              # Runtime dependencies for Hugging Face Spaces
```

---

## Quick Start (Local)

### 1. Install dependencies
```powershell
uv sync
```

### 2. Configure your Gemini API key & name
Copy `.env.example` to `.env` and fill in your key from [Google AI Studio](https://aistudio.google.com/apikey):
```powershell
Copy-Item .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_key_here
OWNER_NAME="Your Name"
```

### 3. Add your personal background data
- Edit `data/raw/profile_template.md` with your real bio, work experience, projects, education, skills, and FAQ.
- Optionally drop your **CV PDF** or **LinkedIn PDF export** directly into `data/raw/`.

### 4. Build the vector store
```powershell
uv run python -m digital_twin.ingest
```
Inspect `data/vector_store/chunks.json` afterwards to see the exact chunks that were created!

### 5. Launch the Gradio app
```powershell
uv run python app.py
```
Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`).

### 6. Run the offline unit tests
```powershell
uv run pytest
```

---

## Deploying Free on Render (via GitHub)

1. Push this repository to **GitHub** (remember `.env` and `data/vector_store/` are gitignored).
2. Go to [dashboard.render.com](https://dashboard.render.com) → **New + → Web Service** → connect your GitHub repo.
3. Use these settings:
   - **Name:** `meet-emmanuel`
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
   - **Instance Type:** `Free`
4. Under **Environment Variables**, add:
   - `GEMINI_API_KEY` = *(your Gemini API key)*
   - `OWNER_NAME` = `Emmanuel Owusu`
   - `CHAT_MODEL` = `gemini-3.5-flash-lite`
   - `PYTHON_VERSION` = `3.12.7`
5. Click **Create Web Service**. On the first visitor question, `app.py` automatically builds the NumPy vector store from `data/raw/` under the hood. Share your `https://meet-emmanuel.onrender.com` link on LinkedIn or Slack!

---

## Planned Next Enhancement: Push Notification Contact Tool

When you are ready to add the optional push notification enhancement (skipped for now so you can master core RAG first):

1. Create `src/digital_twin/tools.py` with a function `send_contact_notification(visitor_name, contact_info, message)` that posts an HTTP request to **Pushover** (`https://api.pushover.net/1/messages.json`) or **ntfy.sh** (`https://ntfy.sh/<your-topic>`).
2. Define its JSON tool schema and pass `tools=[...]` into `client.interactions.create(...)` in `src/digital_twin/rag.py`.
3. When Gemini returns a `function_call` step, execute `send_contact_notification(...)` in Python and send the `function_result` back to Gemini so your Digital Twin can confirm to the visitor that you were notified!
