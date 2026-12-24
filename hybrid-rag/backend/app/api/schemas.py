from typing import Literal
from pydantic import BaseModel, Field

from backend.app.generation.generator import Citation

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class DocumentUploadResponse(BaseModel):
    """Response returned after ingesting and indexing an uploaded document."""
    document_id: str
    filename: str
    total_pages: int
    total_chunks: int
    collection: str


class QueryRequest(BaseModel):
    """Request payload for POST /query."""
    query: str = Field(..., min_length=1, description="User question about the indexed documents.")
    mode: RetrievalMode = Field(
        default="hybrid_rerank",
        description="Which retrieval pipeline to run.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of final chunks to return/use.")
    candidate_k: int = Field(
        default=20,
        ge=5,
        le=50,
        description="Number of candidates pulled per retriever before fusion/reranking.",
    )
    abstention_threshold: float = Field(
        default=-2.0,
        description="Minimum top score required before attempting generation (used in hybrid_rerank).",
    )


class RetrievedChunkResponse(BaseModel):
    """Lightweight chunk view returned for inspection and debugging."""
    chunk_id: str
    filename: str
    page_number: int
    score: float
    rank: int
    text_preview: str


class QueryResponse(BaseModel):
    """Structured answer returned by POST /query."""
    query: str
    mode: RetrievalMode
    answer: str
    abstained: bool
    used_llm: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunkResponse] = Field(default_factory=list)
    retrieval_ms: float
    total_ms: float