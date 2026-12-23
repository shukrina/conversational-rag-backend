"""Interview booking: the LLM tool definition, validation and persistence."""

import datetime as dt
from collections.abc import Sequence
from zoneinfo import ZoneInfo

from openai.types.chat import ChatCompletionFunctionToolParam
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.db.models import Booking
from app.db.session import SessionFactory
from app.schemas.chat import BookingRequest

BOOKING_TOOL_NAME = "book_interview"

BOOKING_TOOL: ChatCompletionFunctionToolParam = {
    "type": "function",
    "function": {
        "name": BOOKING_TOOL_NAME,
        "description": (
            "Save an interview booking. Call only once the user has personally given "
            "their name, email, date and time. Never guess or invent a value."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string", "format": "email"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "time": {"type": "string", "description": "24-hour HH:MM"},
            },
            "required": ["name", "email", "date", "time"],
            "additionalProperties": False,
        },
    },
}


class BookingError(Exception):
    """A rejected booking. The message is fed back to the LLM."""


class BookingService:
    def __init__(self, sessions: SessionFactory, timezone: str) -> None:
        self._sessions = sessions
        self.timezone = ZoneInfo(timezone)

    def now(self) -> dt.datetime:
        return dt.datetime.now(self.timezone)

    async def book(self, session_id: str, arguments: str, user_messages: Sequence[str]) -> Booking:
        """Validate the model's arguments and store the booking (idempotently)."""
        request = self._parse(arguments)
        email = request.email.lower()
        # Guards against invented addresses or ones planted in retrieved documents.
        if not any(email in message.lower() for message in user_messages):
            raise BookingError("The user has not typed that email address. Ask for it.")
        slot = dt.datetime.combine(request.date, request.time, self.timezone)
        if slot <= self.now():
            raise BookingError("That date and time is in the past. Ask for a future slot.")

        booking = Booking(
            session_id=session_id,
            name=request.name,
            email=email,
            date=request.date,
            time=request.time,
        )
        async with self._sessions() as session:
            session.add(booking)
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                existing = await session.scalar(
                    select(Booking).filter_by(email=email, date=request.date, time=request.time)
                )
                # Only replay a booking made in this conversation.
                if existing is None or existing.session_id != session_id:
                    raise BookingError("That email already has a booking at this time.") from None
                return existing
        return booking

    async def list(self, limit: int, offset: int) -> Sequence[Booking]:
        async with self._sessions() as session:
            query = select(Booking).order_by(Booking.created_at.desc())
            return (await session.scalars(query.limit(limit).offset(offset))).all()

    @staticmethod
    def _parse(arguments: str) -> BookingRequest:
        try:
            request = BookingRequest.model_validate_json(arguments)
        except ValidationError as error:
            fields = ", ".join(str(part) for item in error.errors() for part in item["loc"])
            raise BookingError(f"Invalid or missing fields: {fields or 'arguments'}.") from error
        # Times are interpreted in the booking timezone.
        return request.model_copy(update={"time": request.time.replace(tzinfo=None)})
