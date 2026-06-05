"""Pydantic models for the Medical RAG Assistant."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None)


class SourceDoc(BaseModel):
    content: str
    source: str
    relevance: float = 0.0


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceDoc] = Field(default_factory=list)
    intent: str = ""
    strategy: str = ""
    is_grounded: bool = True
    sub_queries: list[str] = Field(default_factory=list)
    time_ms: float = 0.0


class IngestResponse(BaseModel):
    message: str
    docs_processed: int
    chunks_created: int


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    llm: str = ""
    documents_indexed: int = 0
