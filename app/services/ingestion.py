"""Ingestion pipeline: extract, chunk, embed, store."""

import asyncio
import hashlib
import logging
import uuid
from pathlib import PurePath

from app.core.exceptions import NotFoundError, UnprocessableDocumentError
from app.db.models import Chunk, Document, DocumentStatus
from app.db.session import SessionFactory
from app.schemas.documents import ChunkingStrategy
from app.services.chunking import get_chunker
from app.services.extraction import CONTENT_TYPES, extract_text, file_extension
from app.services.llm import Embedder
from app.services.vector_store import ChunkRecord, VectorStore

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self, sessions: SessionFactory, embedder: Embedder, store: VectorStore) -> None:
        self._sessions = sessions
        self._embedder = embedder
        self._store = store

    async def ingest(
        self,
        filename: str,
        data: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int,
        chunk_overlap: int,
    ) -> Document:
        if chunk_overlap >= chunk_size:
            raise UnprocessableDocumentError("chunk_overlap must be smaller than chunk_size.")
        name = PurePath(filename).name[-255:]
        extension = file_extension(name)
        text = await asyncio.to_thread(extract_text, data, extension)
        pieces = get_chunker(strategy, chunk_size, chunk_overlap).split(text)

        document = Document(
            id=str(uuid.uuid4()),
            filename=name,
            content_type=CONTENT_TYPES[extension],
            size_bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            chunking_strategy=strategy.value,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=self._embedder.model,
        )
        async with self._sessions() as session:
            session.add(document)
            await session.commit()

        records = [
            ChunkRecord(str(uuid.uuid4()), document.id, name, index, piece)
            for index, piece in enumerate(pieces)
        ]
        try:
            vectors = await self._embedder.embed(pieces)
            await self._store.upsert(records, vectors)
            async with self._sessions() as session:
                document = await session.merge(document)
                document.status = DocumentStatus.COMPLETED
                document.chunk_count = len(records)
                session.add_all(
                    Chunk(
                        id=record.id,
                        document_id=document.id,
                        chunk_index=record.chunk_index,
                        char_count=len(record.text),
                    )
                    for record in records
                )
                await session.commit()
        except Exception:
            await self._mark_failed(document.id)
            raise
        return document

    async def get(self, document_id: str) -> Document:
        async with self._sessions() as session:
            document = await session.get(Document, document_id)
        if document is None:
            raise NotFoundError("Document not found.")
        return document

    async def _mark_failed(self, document_id: str) -> None:
        """Best-effort cleanup that never hides the original error."""
        try:
            await self._store.delete_document(document_id)
        except Exception:
            logger.exception("Could not remove vectors for document %s", document_id)
        try:
            async with self._sessions() as session:
                if document := await session.get(Document, document_id):
                    document.status = DocumentStatus.FAILED
                    await session.commit()
        except Exception:
            logger.exception("Could not mark document %s as failed", document_id)
