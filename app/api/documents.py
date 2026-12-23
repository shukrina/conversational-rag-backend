"""Document ingestion API."""

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile

from app.api.deps import ContainerDep
from app.core.exceptions import FileTooLargeError
from app.db.models import Document
from app.schemas.documents import ChunkingStrategy, DocumentRead

router = APIRouter(prefix="/documents", tags=["ingestion"])


@router.post("", response_model=DocumentRead, status_code=201)
async def upload_document(
    container: ContainerDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunking_strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.SENTENCE,
    chunk_size: Annotated[int, Form(ge=100, le=4000)] = 1000,
    chunk_overlap: Annotated[int, Form(ge=0, le=1000)] = 150,
) -> Document:
    limit = container.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLargeError(f"File exceeds {container.settings.max_upload_mb} MB.")
    return await container.ingestion.ingest(
        file.filename or "", data, chunking_strategy, chunk_size, chunk_overlap
    )


@router.get("/{document_id}", response_model=DocumentRead)
async def get_document(container: ContainerDep, document_id: str) -> Document:
    return await container.ingestion.get(document_id)
