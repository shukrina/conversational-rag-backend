"""Dependency wiring. Long-lived clients live in a container on `app.state`."""

import secrets
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from app.core.config import Settings
from app.services.booking import BookingService
from app.services.ingestion import IngestionService
from app.services.memory import RedisChatMemory
from app.services.rag import RagService


@dataclass(slots=True)
class Container:
    settings: Settings
    ingestion: IngestionService
    bookings: BookingService
    memory: RedisChatMemory
    rag: RagService


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    container: ContainerDep,
    provided: Annotated[str | None, Security(_api_key_header)] = None,
) -> None:
    expected = container.settings.api_key
    if expected is None:
        return
    if provided is None or not secrets.compare_digest(
        provided.encode(), expected.get_secret_value().encode()
    ):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")
