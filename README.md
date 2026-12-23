# RAG Backend

FastAPI service with document ingestion and a hand-written conversational RAG
(no chains, no FAISS/Chroma). Qdrant holds vectors, Redis holds chat memory,
SQLite or PostgreSQL holds document metadata and interview bookings.

## Run

```bash
cp .env.example .env          # add OPENAI_API_KEY
docker compose up --build     # docs at http://localhost:8000/docs
```

Without Docker for the API (SQLite; needs Redis and Qdrant running):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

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
`OPENAI_BASE_URL` for any compatible API. If you change embedding model, use a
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
