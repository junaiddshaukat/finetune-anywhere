from typing import Literal
from pydantic import BaseModel, Field, model_validator


class Claim(BaseModel):
    text: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)


class AuditAnswer(BaseModel):
    status: Literal["ANSWER", "ABSTAIN", "CONFLICT"]
    claims: list[Claim] = Field(default_factory=list)
    missing_info: str | None = None

    @model_validator(mode="after")
    def validate_status_shape(self):
        if self.status == "ANSWER":
            if not self.claims:
                raise ValueError("ANSWER requires at least one claim")
            if self.missing_info is not None:
                raise ValueError("ANSWER requires missing_info=null")
        elif self.status == "ABSTAIN":
            if self.claims:
                raise ValueError("ABSTAIN requires claims=[]")
            if not self.missing_info:
                raise ValueError("ABSTAIN requires an explanation in missing_info")
        elif self.status == "CONFLICT":
            if len(self.claims) < 2:
                raise ValueError("CONFLICT requires at least two opposing claims")
            if not self.missing_info:
                raise ValueError("CONFLICT requires an explanation in missing_info")
        return self


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int | None = Field(default=None, ge=1, le=20)


class RetrievedChunk(BaseModel):
    context_id: str
    chunk_id: str
    document_id: str
    text: str
    score: float | None = None
    metadata: dict = Field(default_factory=dict)


class QueryResponse(BaseModel):
    answer: AuditAnswer
    retrieved_chunks: list[RetrievedChunk]
    model: str
    retrieval_k: int


class IngestResponse(BaseModel):
    files_processed: int
    chunks_added: int
    document_ids: list[str]

