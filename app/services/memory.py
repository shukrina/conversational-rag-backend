"""Redis-backed conversation memory."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Literal

from redis.asyncio import Redis
from redis.exceptions import LockError

from app.core.exceptions import SessionBusyError


@dataclass(frozen=True, slots=True)
class Turn:
    role: Literal["user", "assistant"]
    content: str


class RedisChatMemory:
    def __init__(self, redis: Redis, max_messages: int, ttl_seconds: int) -> None:
        self._redis = redis
        self._max_messages = max_messages
        self._ttl = ttl_seconds

    async def history(self, session_id: str) -> list[Turn]:
        items = await self._redis.lrange(self._key(session_id), 0, -1)
        return [Turn(**json.loads(item)) for item in items]

    async def append(self, session_id: str, *turns: Turn) -> None:
        key = self._key(session_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *(json.dumps(asdict(turn)) for turn in turns))
            pipe.ltrim(key, -self._max_messages, -1)
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def clear(self, session_id: str) -> None:
        await self._redis.delete(self._key(session_id))

    @asynccontextmanager
    async def lock(self, session_id: str) -> AsyncIterator[None]:
        """Serialise turns so concurrent messages cannot interleave history."""
        try:
            async with self._redis.lock(
                f"chat:lock:{session_id}", timeout=300, blocking_timeout=10
            ):
                yield
        except LockError as error:
            raise SessionBusyError("This session is still handling a message.") from error

    @staticmethod
    def _key(session_id: str) -> str:
        return f"chat:history:{session_id}"
