"""Qdrant-backed vector store."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import AsyncQdrantClient, models


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: ChunkRecord
    score: float


class VectorStore(Protocol):
    async def upsert(
        self, chunks: Sequence[ChunkRecord], vectors: Sequence[list[float]]
    ) -> None: ...

    async def search(
        self, vector: list[float], limit: int, score_threshold: float | None
    ) -> list[SearchHit]: ...

    async def delete_document(self, document_id: str) -> None: ...


class QdrantVectorStore:
    def __init__(self, client: AsyncQdrantClient, collection: str, batch_size: int = 128) -> None:
        self._client = client
        self._collection = collection
        self._batch_size = batch_size

    async def upsert(self, chunks: Sequence[ChunkRecord], vectors: Sequence[list[float]]) -> None:
        await self._ensure_collection(len(vectors[0]))
        points = [
            models.PointStruct(
                id=chunk.id,
                vector=vector,
                payload={
                    "document_id": chunk.document_id,
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), self._batch_size):
            await self._client.upsert(self._collection, points[start : start + self._batch_size])

    async def search(
        self, vector: list[float], limit: int, score_threshold: float | None
    ) -> list[SearchHit]:
        if not await self._client.collection_exists(self._collection):
            return []
        response = await self._client.query_points(
            self._collection,
            query=vector,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            chunk = ChunkRecord(
                id=str(point.id),
                document_id=payload["document_id"],
                filename=payload["filename"],
                chunk_index=payload["chunk_index"],
                text=payload["text"],
            )
            hits.append(SearchHit(chunk=chunk, score=point.score))
        return hits

    async def delete_document(self, document_id: str) -> None:
        if not await self._client.collection_exists(self._collection):
            return
        match = models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
        await self._client.delete(
            self._collection,
            points_selector=models.FilterSelector(filter=models.Filter(must=[match])),
        )

    async def _ensure_collection(self, dimensions: int) -> None:
        if await self._client.collection_exists(self._collection):
            return
        try:
            await self._client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=dimensions, distance=models.Distance.COSINE
                ),
            )
        except Exception:
            # Another request may have created it between the check and the call.
            if not await self._client.collection_exists(self._collection):
                raise
