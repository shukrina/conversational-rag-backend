# RAG Backend

FastAPI service with document ingestion and a hand-written conversational RAG
(no chains, no FAISS/Chroma). Qdrant holds vectors, Redis holds chat memory,
SQLite or PostgreSQL holds document metadata and interview bookings.

## Run

Tested setup: Groq for chat, Ollama for embeddings, API run with `uv`,
SQLite for metadata. Needs Docker, [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com).

```bash
ollama pull nomic-embed-text
cp .env.example .env    # then edit as below
docker compose up -d qdrant
docker run -d --name rag-redis -p 127.0.0.1:6379:6379 redis:8-alpine
```

```dotenv
OPENAI_API_KEY=gsk_your_groq_key
OPENAI_BASE_URL=https://api.groq.com/openai/v1
CHAT_MODEL=openai/gpt-oss-20b
REASONING_EFFORT=low
EMBEDDING_BASE_URL=http://localhost:11434/v1
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=nomic-embed-text
```

```bash
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -r requirements-dev.txt
uvicorn app.main:app --reload    # docs at http://localhost:8000/docs
```

**OpenAI instead:** keep the `.env.example` defaults and set `OPENAI_API_KEY`.

**Full Docker Compose** (`docker compose up --build`, adds PostgreSQL) has not
been verified, and the `localhost` Ollama address above does not work from
inside the API container.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/documents` | Upload `.pdf`/`.txt` (multipart) |
| GET | `/api/v1/documents/{id}` | Document metadata |
| POST | `/api/v1/chat` | Ask questions or book an interview |
| DELETE | `/api/v1/chat/{session_id}` | Clear chat memory |
| GET | `/api/v1/bookings` | List bookings |

```bash
curl -F file=@handbook.pdf -F chunking_strategy=sentence \
     -F chunk_size=1000 -F chunk_overlap=150 localhost:8000/api/v1/documents

curl localhost:8000/api/v1/chat -H 'Content-Type: application/json' \
     -d '{"message": "What is the leave policy?"}'

# Reuse the returned session_id for follow-ups
curl localhost:8000/api/v1/chat -H 'Content-Type: application/json' \
     -d '{"session_id": "<id>", "message": "Book an interview. I am Asha, asha@example.com, next Monday 2pm"}'
```

## Design

```
app/
  api/        HTTP routes and dependency wiring
  services/   extraction, chunking, llm, vector_store, memory, ingestion, rag, booking
  schemas/    Pydantic request/response models
  db/         SQLAlchemy models and sessions
  core/       settings and errors
```

**Chunking** (`chunking_strategy`):
`fixed` is a sliding character window. `sentence` packs whole sentences and
hard-splits only oversized ones.

**Chat turn:** lock session → load Redis history → rewrite follow-up into a
standalone query → embed and search Qdrant → prompt the LLM with context and the
`book_interview` tool → validate and store any booking → save the turn.

**Booking safeguards:** fields are validated server-side, past slots are
rejected, the email must have been typed by the user in the retained history,
and repeat calls do not create duplicate rows.

**Providers:** `LLM` and `Embedder` are protocols in `services/llm.py`. Set
`OPENAI_BASE_URL` for any compatible API, and `EMBEDDING_BASE_URL` /
`EMBEDDING_API_KEY` if embeddings come from a different provider. If you change embedding model, use a
new `QDRANT_COLLECTION`.

## Checks

```bash
pip install -r requirements-dev.txt
pytest && mypy app tests && ruff check .
```

## Before production

- Set `API_KEY`, change the Postgres password, add per-user document isolation
  and rate limiting. All documents are currently searchable by every caller.
- Add Alembic migrations (tables are created at startup).
- Move large-file ingestion to a background worker.
- Add OCR for scanned PDFs.
