# Agentic Research Assistant

Upload documents — contracts, technical docs, papers, anything — and ask
questions in plain English. The agent decides for itself whether to search
your documents, search the web, or do a calculation, and can chain more than
one of those together to answer a question.

**Stack:** Python · Streamlit · Gemini API (`google-genai`) · Gemini embeddings · PostgreSQL + pgvector · Docker · GitHub Actions · ddgs (web search)

![CI](https://github.com/aryanmahalle78924/agentic_research_assistant/actions/workflows/ci.yml/badge.svg)

## Screenshot

![Example session: routing between document search and web search](screenshots/example-session.png)

## How it works

1. **Upload & index** — PDFs are split into overlapping chunks and embedded
   with Gemini's embedding model (768 dimensions). Vectors go into a pluggable
   store: **PostgreSQL + pgvector** with an HNSW cosine index when
   `DATABASE_URL` is set, or an in-memory numpy store otherwise.
2. **Ask a question** — the question goes to Gemini along with three tools:
   `search_documents`, `web_search`, and `calculate`.
3. **Agent decides** — Gemini's function calling picks which tool(s) to call
   based on the question, not a fixed pipeline. A question about your license
   agreement triggers `search_documents`; "what's the latest Python version"
   triggers `web_search`; "what's that annual fee per month" triggers
   `calculate` on the number `search_documents` just returned.
4. **Answer** — Gemini writes a plain-English answer using whatever the
   tool(s) returned.

## Setup

**1. Get a free API key**
[aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) — no card required.

**2. Configure it**
```bash
cp .env.example .env
# edit .env, paste your key in place of "your_key_here"
```

**3. Install and run**
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run with Docker (pgvector)

```bash
cp .env.example .env        # add your GEMINI_API_KEY
docker compose up --build   # Postgres + pgvector and the app
```

Open http://localhost:8501. The sidebar shows `Vector store: PgVectorStore`.
Indexed documents now survive app restarts, and re-uploading a file replaces
its old chunks instead of duplicating them.

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest -v                   # pgvector test runs when DATABASE_URL is set
```

GitHub Actions runs lint (ruff) and the full test suite against a real
`pgvector/pgvector:pg16` service container on every push, then builds the
Docker image.

## Try it

Two sample PDFs are included in `sample_docs/` (a mock software license and
mock API docs) so there's something to query immediately:

```bash
cd sample_docs
python3 generate_sample_docs.py   # only needed if the PDFs aren't already there
```

Upload both from the sidebar, then try:
- *"What's the annual fee in the license agreement, and what's that per quarter?"*
  (chains `search_documents` → `calculate`)
- *"What happens if the API rate limit is exceeded?"* (`search_documents`)
- *"What's the latest version of Python?"* (`web_search`, since it's not in either doc)

## Known limitations

- Tool routing isn't perfect. A vaguely-worded question can get routed to
  `web_search` even when the answer is actually in an uploaded document —
  the model is deciding based on the question text alone, not checking
  document relevance first. Rephrasing the question to reference the
  document more directly ("what does the license say about data ownership")
  generally fixes it.

## Files

```
agentic-research-assistant/
├── app.py             # Streamlit UI
├── vector_store.py     # PDF chunking + Gemini embeddings
├── stores.py           # InMemoryStore and PgVectorStore (same interface)
├── tools.py            # the three agent tools (search_documents, web_search, calculate)
├── tests/              # chunking, safe calculator, both stores
├── Dockerfile
├── docker-compose.yml  # app + pgvector/pgvector:pg16
├── .github/workflows/ci.yml
├── sample_docs/        # demo PDFs + the script that generates them
├── screenshots/
├── .env.example
├── .gitignore
└── requirements.txt
```

## Notes on the tools

- `search_documents` and `web_search` are kept separate on purpose — the
  system prompt tells the model when each applies, so it's not just always
  calling one. This is the actual point of the project: routing based on the
  question, not hardcoding which source to use.
- `calculate` uses Python's `ast` module to evaluate expressions, restricted
  to a small allow-list of arithmetic operators. It cannot execute arbitrary
  code, unlike a raw `eval()`.
- **Why two stores:** in-memory keeps the zero-setup demo; pgvector is what
  you'd run for real — persistent, shared between users, and the similarity
  search (`ORDER BY embedding <=> query`) runs inside Postgres on an HNSW
  index instead of scoring every chunk in Python.
- Embeddings are requested at 768 dimensions: smaller storage and within
  pgvector's 2,000-dimension limit for HNSW indexes.
