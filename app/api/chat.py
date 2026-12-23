"""Conversational RAG API and booking listing."""

from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import ContainerDep
from app.db.models import Booking
from app.schemas.chat import BookingRead, ChatRequest, ChatResponse, SessionId

router = APIRouter()


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(container: ContainerDep, request: ChatRequest) -> ChatResponse:
    return await container.rag.chat(request.message, request.session_id)


@router.delete("/chat/{session_id}", status_code=204, tags=["chat"])
async def clear_session(container: ContainerDep, session_id: SessionId) -> None:
    await container.memory.clear(session_id)


@router.get("/bookings", response_model=list[BookingRead], tags=["bookings"])
async def list_bookings(
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Sequence[Booking]:
    return await container.bookings.list(limit, offset)
