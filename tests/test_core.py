import pytest
from app.ingestion import chunk_text
from app.metrics import retrieval_metrics, classification_metrics
from app.schemas import AuditAnswer


def test_chunking_overlap_and_coverage():
    text = " ".join(f"word{i}" for i in range(250))
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert len(chunks) > 1
    assert chunks[0].split()[0] == "word0"
    assert "word249" in chunks[-1]


def test_answer_schema():
    parsed = AuditAnswer.model_validate({"status": "ANSWER", "claims": [{"text": "Policy allows 5 days.", "citations": ["abc_0000"]}], "missing_info": None})
    assert parsed.status == "ANSWER"


def test_conflict_requires_two_claims():
    with pytest.raises(Exception):
        AuditAnswer.model_validate({"status": "CONFLICT", "claims": [{"text": "A", "citations": ["C1"]}], "missing_info": "Two values"})


def test_retrieval_metrics():
    result = retrieval_metrics(["x", "b", "a"], ["a", "b"], 3)
    assert result["recall@3"] == 1.0
    assert result["precision@3"] == pytest.approx(2 / 3)
    assert result["mrr"] == 0.5


def test_classification_metrics():
    result = classification_metrics(["ANSWER", "ABSTAIN", "CONFLICT"], ["ANSWER", "ANSWER", "CONFLICT"])
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert "status_macro_f1" in result


def test_settings_expose_model_provider_defaults():
    from app.config import Settings

    configured = Settings()
    assert configured.auditqwen_provider == "ollama"
    assert configured.auditqwen_model == "auditqwen:latest"
