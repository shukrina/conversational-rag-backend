"""Two selectable chunking strategies. Sizes are measured in characters."""

import re
from typing import Protocol

from app.schemas.documents import ChunkingStrategy

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।])\s+|\n\s*\n")


class Chunker(Protocol):
    def split(self, text: str) -> list[str]: ...


class FixedSizeChunker:
    """Sliding window of `size` characters that advances by `size - overlap`."""

    def __init__(self, size: int, overlap: int) -> None:
        self.size = size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        chunks: list[str] = []
        for start in range(0, len(text), self.size - self.overlap):
            chunk = text[start : start + self.size].strip()
            if chunk:
                chunks.append(chunk)
            if start + self.size >= len(text):
                break
        return chunks


class SentenceChunker:
    """Pack whole sentences up to `size`, repeating trailing sentences as overlap."""

    def __init__(self, size: int, overlap: int) -> None:
        self.size = size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        chunks: list[str] = []
        window: list[str] = []
        for sentence in self._sentences(text):
            if window and len(" ".join([*window, sentence])) > self.size:
                chunks.append(" ".join(window))
                window = self._tail(window)
                # Drop overlap that would push the next chunk over the limit.
                while window and len(" ".join([*window, sentence])) > self.size:
                    window.pop(0)
            window.append(sentence)
        if window:
            chunks.append(" ".join(window))
        return chunks

    def _sentences(self, text: str) -> list[str]:
        """Split into sentences, hard-splitting any that exceed `size`."""
        return [
            part[start : start + self.size]
            for raw in _SENTENCE_BOUNDARY.split(text)
            if (part := raw.strip())
            for start in range(0, len(part), self.size)
        ]

    def _tail(self, window: list[str]) -> list[str]:
        tail: list[str] = []
        for sentence in reversed(window):
            if len(" ".join([sentence, *tail])) > self.overlap:
                break
            tail.insert(0, sentence)
        return tail


def get_chunker(strategy: ChunkingStrategy, size: int, overlap: int) -> Chunker:
    match strategy:
        case ChunkingStrategy.FIXED:
            return FixedSizeChunker(size, overlap)
        case ChunkingStrategy.SENTENCE:
            return SentenceChunker(size, overlap)
