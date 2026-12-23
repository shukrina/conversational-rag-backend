"""API tests with in-memory infrastructure and a scripted LLM (no network)."""

import datetime as dt
import io
import json
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest
import pytest_asyncio
from fakeredis import FakeAsyncRedis
from httpx import ASGITransport, AsyncClient
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from pydantic import SecretStr
from qdrant_client import AsyncQdrantClient
from reportlab.pdfgen import canvas

from app.core.config import Settings
from app.db.session import create_engine, create_session_factory, init_db
from app.main import build_container, create_app
from app.schemas.documents import ChunkingStrategy
from app.services.chunking import get_chunker
from app.services.llm import ChatReply, ToolCall
from app.services.vector_store import QdrantVectorStore

FUTURE = (dt.date.today() + dt.timedelta(days=30)).isoformat()


class FakeEmbedder:
    model = "fake"

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, float(len(text) % 7), 0.5] for text in texts]


class ScriptedChat:
    def __init__(self) -> None:
        self.replies: list[ChatReply] = []
        self.calls: list[list[ChatCompletionMessageParam]] = []

    async def complete(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        tools: Sequence[ChatCompletionFunctionToolParam] = (),
    ) -> ChatReply:
        self.calls.append(list(messages))
        return self.replies.pop(0)


def booking_call(**overrides: str) -> ChatReply:
    args = {"name": "Asha", "email": "asha@example.com", "date": FUTURE, "time": "14:30"}
    return ChatReply("", [ToolCall("call_1", "book_interview", json.dumps(args | overrides))])


@pytest_asyncio.fixture
async def setup(tmp_path: Path) -> AsyncIterator[tuple[AsyncClient, ScriptedChat]]:
    engine = create_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    await init_db(engine)
    qdrant = AsyncQdrantClient(location=":memory:")
    llm = ScriptedChat()
    app = create_app()
    app.state.container = build_container(
        Settings(api_key=None, max_upload_mb=1),
        create_session_factory(engine),
        FakeAsyncRedis(decode_responses=True),
        QdrantVectorStore(qdrant, "test"),
        FakeEmbedder(),
        llm,
    )
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test/api/v1") as client:
        yield client, llm
    await qdrant.close()
    await engine.dispose()


def make_pdf(text: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 720, text)
    pdf.save()
    return buffer.getvalue()


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
def test_chunkers_respect_size_and_keep_content(strategy: ChunkingStrategy) -> None:
    text = " ".join(f"Sentence number {i}." for i in range(100)) + " " + "x" * 500
    chunks = get_chunker(strategy, 200, 50).split(text)
    assert all(0 < len(chunk) <= 200 for chunk in chunks)
    assert all(any(f"number {i}." in chunk for chunk in chunks) for i in range(100))


@pytest.mark.parametrize("strategy", list(ChunkingStrategy))
async def test_ingest_pdf_and_txt(
    setup: tuple[AsyncClient, ScriptedChat], strategy: ChunkingStrategy
) -> None:
    client, _ = setup
    for name, data in (("a.pdf", make_pdf("Hello from a PDF.")), ("b.txt", b"Hello text.")):
        response = await client.post(
            "/documents", files={"file": (name, data)}, data={"chunking_strategy": strategy}
        )
        assert response.status_code == 201, response.text
        assert response.json()["status"] == "completed"
        assert response.json()["chunk_count"] == 1
        fetched = await client.get(f"/documents/{response.json()['id']}")
        assert fetched.json()["filename"] == name


async def test_rejects_bad_uploads(setup: tuple[AsyncClient, ScriptedChat]) -> None:
    client, _ = setup
    cases = [
        ("a.docx", b"x", 415),
        ("a.txt", b"   ", 422),
        ("a.pdf", b"not a pdf", 422),
        ("a.txt", b"x" * (1024 * 1024 + 1), 413),
    ]
    for name, data, status in cases:
        response = await client.post("/documents", files={"file": (name, data)})
        assert response.status_code == status, (name, response.text)


async def test_multi_turn_rag(setup: tuple[AsyncClient, ScriptedChat]) -> None:
    client, llm = setup
    await client.post("/documents", files={"file": ("p.txt", b"Leave is 20 days.")})
    llm.replies = [ChatReply("20 days.")]
    first = (await client.post("/chat", json={"message": "How much leave?"})).json()
    assert first["sources"][0]["filename"] == "p.txt"
    assert "Leave is 20 days." in str(llm.calls[0][0])

    llm.replies = [ChatReply("Does leave carry over?"), ChatReply("I don't know.")]
    second = (
        await client.post(
            "/chat", json={"message": "Does it carry over?", "session_id": first["session_id"]}
        )
    ).json()
    assert second["standalone_query"] == "Does leave carry over?"
    assert any(m.get("content") == "20 days." for m in llm.calls[-1])


async def test_booking_across_turns(setup: tuple[AsyncClient, ScriptedChat]) -> None:
    client, llm = setup
    session = "session-abc123"
    llm.replies = [ChatReply("What date and time?")]
    await client.post(
        "/chat", json={"message": "I'm Asha, asha@example.com", "session_id": session}
    )
    llm.replies = [ChatReply("query"), booking_call(), ChatReply("Booked.")]
    response = await client.post(
        "/chat", json={"message": f"{FUTURE} at 2:30pm", "session_id": session}
    )
    assert response.json()["booking"]["time"] == "14:30:00"
    assert len((await client.get("/bookings")).json()) == 1

    # A repeated tool call must not create a duplicate row.
    llm.replies = [ChatReply("query"), booking_call(), ChatReply("Already booked.")]
    await client.post("/chat", json={"message": "confirm", "session_id": session})
    assert len((await client.get("/bookings")).json()) == 1


@pytest.mark.parametrize(
    "overrides",
    [{"date": "2020-01-01"}, {"email": "invented@example.com"}, {"time": "later"}, {"name": " "}],
)
async def test_invalid_booking_is_not_stored(
    setup: tuple[AsyncClient, ScriptedChat], overrides: dict[str, str]
) -> None:
    client, llm = setup
    llm.replies = [booking_call(**overrides), ChatReply("Please correct that.")]
    response = await client.post("/chat", json={"message": "Book me: asha@example.com"})
    assert response.json()["booking"] is None
    assert (await client.get("/bookings")).json() == []
    assert '"error"' in str(llm.calls[-1][-1])


async def test_api_key(setup: tuple[AsyncClient, ScriptedChat]) -> None:
    client, _ = setup
    app = client._transport.app  # type: ignore[attr-defined]
    app.state.container.settings.api_key = SecretStr("secret")
    assert (await client.get("/bookings")).status_code == 401
    assert (await client.get("/bookings", headers={"X-API-Key": "secret"})).status_code == 200
