"""Application settings, loaded from environment variables or a `.env` file."""

from functools import lru_cache
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM and embeddings (any OpenAI-compatible endpoint)
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str | None = None
    chat_model: str = "gpt-5.6-luna"
    embedding_model: str = "text-embedding-3-small"
    # Set these when embeddings come from a different provider than chat.
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    # GPT-5.6 needs "none" to use tools on Chat Completions. Leave empty to omit.
    reasoning_effort: str | None = "none"
    embedding_batch_size: int = Field(64, ge=1, le=2048)

    # Infrastructure
    database_url: str = "sqlite+aiosqlite:///./rag.db"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "documents"

    # Behaviour
    max_upload_mb: int = Field(10, ge=1)
    retrieval_top_k: int = Field(5, ge=1, le=20)
    retrieval_score_threshold: float | None = None
    memory_max_messages: int = Field(20, ge=2)
    memory_ttl_seconds: int = Field(86_400, ge=60)
    booking_timezone: str = "UTC"

    # When set, every API route requires the `X-API-Key` header.
    api_key: SecretStr | None = None

    @field_validator(
        "openai_base_url",
        "reasoning_effort",
        "retrieval_score_threshold",
        "qdrant_api_key",
        "api_key",
        "embedding_base_url",
        "embedding_api_key",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("booking_timezone")
    @classmethod
    def _known_timezone(cls, value: str) -> str:
        ZoneInfo(value)
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
