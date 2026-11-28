from __future__ import annotations

from pathlib import Path
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


@lru_cache(maxsize=1)
def get_collection():
    Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=settings.chroma_path)
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def add_records(records: list[dict]) -> int:
    if not records:
        return 0
    collection = get_collection()
    embedder = get_embedder()
    # Chroma IDs are deterministic; upsert makes re-ingestion idempotent.
    texts = [r["text"] for r in records]
    embeddings = embedder.encode(texts, normalize_embeddings=True).tolist()
    collection.upsert(
        ids=[r["chunk_id"] for r in records],
        documents=texts,
        metadatas=[r["metadata"] for r in records],
        embeddings=embeddings,
    )
    return len(records)


def search(query: str, top_k: int) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    vector = get_embedder().encode([query], normalize_embeddings=True).tolist()[0]
    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    rows = []
    ids = (result.get("ids") or [[]])[0]
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    for chunk_id, doc, meta, distance in zip(ids, docs, metas, distances):
        rows.append({
            "chunk_id": chunk_id,
            "document_id": (meta or {}).get("document_id", ""),
            "text": doc or "",
            # Chroma cosine distance: lower is closer. Keep the raw distance explicit.
            "score": float(distance) if distance is not None else None,
            "metadata": meta or {},
        })
    return rows
