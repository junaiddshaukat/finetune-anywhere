from app.auditqwen import generate_answer
from app.config import settings
from app.vector_store import search


def ask(question: str, top_k: int | None = None) -> dict:
    k = top_k or settings.top_k
    chunks = search(question, k)
    answer = generate_answer(question, chunks)
    chunks = [{**chunk, "context_id": f"C{i}"} for i, chunk in enumerate(chunks, start=1)]
    return {
        "answer": answer.model_dump(),
        "retrieved_chunks": chunks,
        "model": settings.auditqwen_model,
        "retrieval_k": k,
    }
