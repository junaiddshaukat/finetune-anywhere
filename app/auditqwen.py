from __future__ import annotations

import json
import re
import requests

from app.config import settings
from app.prompting import SYSTEM_PROMPT, build_user_prompt
from app.schemas import AuditAnswer


def _extract_json(text: str) -> dict:
    """Accept a JSON object optionally preceded by a <think>...</think> block."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Be tolerant of surrounding whitespace, but not of multiple/ambiguous objects.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Model response did not contain a JSON object")
    return json.loads(cleaned[start:end + 1])


def generate_answer(question: str, chunks: list[dict]) -> AuditAnswer:
    # Context IDs are local to this query and match the compact [C1] training format.
    chunks = [{**chunk, "context_id": f"C{i}"} for i, chunk in enumerate(chunks, start=1)]
    user_prompt = build_user_prompt(question, chunks, settings.max_context_chars)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    provider = getattr(settings, "auditqwen_provider", "ollama").lower()

    if provider == "huggingface":
        headers = {"Content-Type": "application/json"}
        huggingface_token = getattr(settings, "huggingface_token", "")
        huggingface_model = getattr(settings, "huggingface_model", "abwahab07/auditqwen-4b-grpo-full-audit")
        huggingface_api_base = getattr(settings, "huggingface_api_base", "https://router.huggingface.co/v1")
        if huggingface_token:
            headers["Authorization"] = f"Bearer {huggingface_token}"
        response = requests.post(
            f"{huggingface_api_base.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": huggingface_model,
                "messages": messages,
                "stream": False,
                "temperature": 0.0,
            },
            timeout=settings.request_timeout_seconds,
        )
        response.raise_for_status()
        choices = response.json().get("choices") or []
        if not choices:
            raise ValueError("Hugging Face response did not contain a chat completion")
        raw = choices[0].get("message", {}).get("content", "")
    else:
        response = requests.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": settings.auditqwen_model,
                "stream": False,
                "messages": messages,
                "options": {"temperature": 0.0},
            },
            timeout=settings.request_timeout_seconds,
        )
        response.raise_for_status()
        raw = response.json().get("message", {}).get("content", "")
    data = _extract_json(raw)
    answer = AuditAnswer.model_validate(data)

    allowed_ids = {chunk["context_id"] for chunk in chunks}
    for claim in answer.claims:
        unknown = set(claim.citations) - allowed_ids
        if unknown:
            raise ValueError(f"Model cited chunks not present in retrieved context: {sorted(unknown)}")
        if not claim.citations:
            raise ValueError("Every generated claim must cite at least one retrieved chunk")
    return answer
