from typing import Literal

from pydantic import BaseModel, Field


class PolicyDocumentOut(BaseModel):
    doc_id: str
    title: str
    category: str
    version: str
    effective_date: str
    status: str
    owner: str
    applies_to: str
    keywords: list[str]
    source: str
    file_type: str
    chunks: int
    indexed: bool
    size_bytes: int


class PolicyDocumentDetail(BaseModel):
    doc_id: str
    title: str
    category: str
    version: str
    effective_date: str
    status: str
    owner: str
    applies_to: str
    keywords: list[str]
    source: str
    file_type: str
    content: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=8, ge=1, le=20)
    include_superseded: bool = False
    category: str | None = None


class SearchResult(BaseModel):
    chunk_id: str
    text: str
    metadata: dict
    vector_rank: int | None
    vector_score: float | None
    bm25_rank: int | None
    bm25_score: float | None
    rrf_score: float
    rerank_score: float | None
    matched_queries: list[str]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class Citation(BaseModel):
    id: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    section_path: str
    version: str
    effective_date: str
    source: str
    page: int | None
    snippet: str


class AskResponse(BaseModel):
    question: str
    standalone_question: str
    answer: str
    found: bool
    grounded: bool | None
    citations: list[Citation]
    attempts: int
    trace: list[dict]
    latency_ms: int


class IndexStatus(BaseModel):
    documents: int
    chunks: int
    collection: str
    embedding_model: str
    reranker: str | None
    llm_model: str
    llm_step_models: dict[str, str] = {}
    llm_configured: bool
    last_ingested_at: str | None


class ReindexRequest(BaseModel):
    force: bool = False


class IngestReportOut(BaseModel):
    collection: str
    embedding_model: str
    added: list[str]
    updated: list[str]
    removed: list[str]
    unchanged: list[str]
    chunks_written: int
    total_chunks: int
    total_documents: int
    finished_at: str
