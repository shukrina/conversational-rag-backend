"""Plain-text extraction from uploaded files."""

import io
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.exceptions import UnprocessableDocumentError, UnsupportedFileTypeError

CONTENT_TYPES: dict[str, str] = {".pdf": "application/pdf", ".txt": "text/plain"}


def file_extension(filename: str) -> str:
    extension = PurePath(filename).suffix.lower()
    if extension not in CONTENT_TYPES:
        raise UnsupportedFileTypeError("Only .pdf and .txt files are supported.")
    return extension


def extract_text(data: bytes, extension: str) -> str:
    """Return the document's text. CPU-bound: call it from a worker thread."""
    text = _from_pdf(data) if extension == ".pdf" else _from_txt(data)
    text = text.replace("\x00", "").strip()
    if not text:
        raise UnprocessableDocumentError("No extractable text (scanned PDFs need OCR).")
    return text


def _from_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except (PyPdfError, ValueError, KeyError) as error:
        raise UnprocessableDocumentError("The PDF is corrupt or encrypted.") from error


def _from_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise UnprocessableDocumentError("Text files must be UTF-8 encoded.") from error
