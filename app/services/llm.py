"""Chat and embedding clients behind small interfaces."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast

from openai import AsyncOpenAI, omit
from openai.types.chat import ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from openai.types.shared_params import ReasoningEffort


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class ChatReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatModel(Protocol):
    async def complete(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        tools: Sequence[ChatCompletionFunctionToolParam] = (),
    ) -> ChatReply: ...


class Embedder(Protocol):
    model: str

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAIChatModel:
    def __init__(self, client: AsyncOpenAI, model: str, reasoning_effort: str | None) -> None:
        self._client = client
        self._model = model
        self._effort = cast("ReasoningEffort", reasoning_effort)

    async def complete(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        tools: Sequence[ChatCompletionFunctionToolParam] = (),
    ) -> ChatReply:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=list(tools) if tools else omit,
            reasoning_effort=self._effort if self._effort else omit,
        )
        message = response.choices[0].message
        calls = [
            ToolCall(call.id, call.function.name, call.function.arguments)
            for call in message.tool_calls or []
            if call.type == "function"
        ]
        return ChatReply(content=message.content or "", tool_calls=calls)


class OpenAIEmbedder:
    def __init__(self, client: AsyncOpenAI, model: str, batch_size: int) -> None:
        self._client = client
        self.model = model
        self._batch_size = batch_size

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            response = await self._client.embeddings.create(model=self.model, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
        return vectors
