"""Pydantic schemas for Medical RAG evidence and retrieval."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class MedicalEvidence(BaseModel):
    """Immutable evidence chunk returned by the Medical RAG retriever."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str
    source_title: str
    organization: str
    modality: str
    section: str
    content: str
    url: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    tags: tuple[str, ...] = ()


class RAGQuery(BaseModel):
    query: str
    modality: str | None = None
    top_k: int = Field(default=3, ge=1, le=10)


class RAGResponse(BaseModel):
    query: str
    expanded_query: str
    evidence: list[MedicalEvidence] = Field(default_factory=list)
    total_chunks_indexed: int = 0
