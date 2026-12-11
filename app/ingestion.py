from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from app.config import settings

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {suffix}")


def _normalise(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\x00", "").splitlines()]
    return "\n".join(line for line in lines if line).strip()


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """Character-window chunking baseline. Replace only as a controlled experiment."""
    size = chunk_size or settings.chunk_size
    stride_overlap = settings.chunk_overlap if overlap is None else overlap
    if size <= 0 or stride_overlap < 0 or stride_overlap >= size:
        raise ValueError("Require chunk_size > overlap >= 0")
    text = _normalise(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        # Prefer a nearby word boundary without creating tiny chunks.
        if end < len(text):
            boundary = text.rfind(" ", start + int(size * 0.7), end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - stride_overlap)
    return chunks


def _stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def load_documents(paths: Iterable[Path]) -> list[dict]:
    """Extract and chunk files into records ready for the vector store."""
    records: list[dict] = []
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        raw = _normalise(_read_file(path))
        if not raw:
            continue
        document_id = _stable_id(f"{path.name}:{raw}")
        for index, chunk in enumerate(chunk_text(raw)):
            chunk_id = f"{document_id[:10]}_{index:04d}"
            records.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "text": chunk,
                "metadata": {
                    "source_file": path.name,
                    "source_path": str(path),
                    "chunk_index": index,
                    "document_id": document_id,
                },
            })
    return records
