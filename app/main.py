"""Application factory and lifecycle."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI, OpenAIError
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.api import chat, documents
from app.api.deps import Container, require_api_key
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.db.session import SessionFactory, create_engine, create_session_factory, init_db
from app.services.booking import BookingService
from app.services.ingestion import IngestionService
from app.services.llm import ChatModel, Embedder, OpenAIChatModel, OpenAIEmbedder
from app.services.memory import RedisChatMemory
from app.services.rag import RagService
from app.services.vector_store import QdrantVectorStore, VectorStore

logger = logging.getLogger(__name__)


def build_container(
    settings: Settings,
    sessions: SessionFactory,
    redis: Redis,
    store: VectorStore,
    embedder: Embedder,
    chat_model: ChatModel,
) -> Container:
    memory = RedisChatMemory(redis, settings.memory_max_messages, settings.memory_ttl_seconds)
    bookings = BookingService(sessions, settings.booking_timezone)
    return Container(
        settings=settings,
        ingestion=IngestionService(sessions, embedder, store),
        bookings=bookings,
        memory=memory,
        rag=RagService(
            chat_model,
            embedder,
            store,
            memory,
            bookings,
            settings.retrieval_top_k,
            settings.retrieval_score_threshold,
        ),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    engine = create_engine(settings.database_url)
    await init_db(engine)
    redis: Redis = Redis.from_url(settings.redis_url, decode_responses=True)
    qdrant = AsyncQdrantClient(
        location=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
    )
    default_url = "https://api.openai.com/v1"
    openai = AsyncOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url or default_url,
        timeout=60,
    )
    embedding_client = AsyncOpenAI(
        api_key=(settings.embedding_api_key or settings.openai_api_key).get_secret_value(),
        base_url=settings.embedding_base_url or settings.openai_base_url or default_url,
        timeout=60,
    )
    app.state.container = build_container(
        settings,
        create_session_factory(engine),
        redis,
        QdrantVectorStore(qdrant, settings.qdrant_collection),
        OpenAIEmbedder(embedding_client, settings.embedding_model, settings.embedding_batch_size),
        OpenAIChatModel(openai, settings.chat_model, settings.reasoning_effort),
    )
    try:
        yield
    finally:
        await openai.close()
        await embedding_client.close()
        await qdrant.close()
        await redis.aclose()
        await engine.dispose()


async def _handle_app_error(_: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, AppError)
    return JSONResponse({"detail": error.detail}, status_code=error.status_code)


async def _handle_upstream_error(_: Request, error: Exception) -> JSONResponse:
    logger.error("Upstream service failed", exc_info=error)
    return JSONResponse({"detail": "An upstream service is unavailable."}, status_code=503)


def create_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = FastAPI(title="RAG Backend", version="1.0.0", lifespan=lifespan)
    for router in (documents.router, chat.router):
        app.include_router(router, prefix="/api/v1", dependencies=[Depends(require_api_key)])
    app.add_exception_handler(AppError, _handle_app_error)
    for error_type in (OpenAIError, RedisError, ResponseHandlingException, UnexpectedResponse):
        app.add_exception_handler(error_type, _handle_upstream_error)

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
