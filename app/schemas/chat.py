"""Request and response models for chat and bookings."""

import datetime as dt
from typing import Annotated

from pydantic import BaseModel, ConfigDict, EmailStr, Field, StringConstraints

SessionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{8,64}$")]


class ChatRequest(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    session_id: SessionId | None = Field(
        None, description="Omit to start a new conversation; reuse for follow-ups."
    )


class BookingRequest(BaseModel):
    """Arguments the LLM must supply to book an interview."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    email: EmailStr
    date: dt.date
    time: dt.time


class BookingRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    session_id: str
    name: str
    email: str
    date: dt.date
    time: dt.time
    created_at: dt.datetime


class Source(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    standalone_query: str
    sources: list[Source]
    booking: BookingRead | None = None
