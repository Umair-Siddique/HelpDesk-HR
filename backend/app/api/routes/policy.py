"""Policy knowledge base: documents, hybrid search, Agentic RAG Q&A, re-indexing."""

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.core.errors import NotFoundError
from app.rag import service
from app.schemas.policy import (
    AskRequest,
    AskResponse,
    IndexStatus,
    IngestReportOut,
    PolicyDocumentDetail,
    PolicyDocumentOut,
    ReindexRequest,
    SearchRequest,
    SearchResult,
)

router = APIRouter(prefix="/policies", tags=["policies"])


@router.get("/status", response_model=IndexStatus)
def index_status():
    return service.status()


@router.get("", response_model=list[PolicyDocumentOut])
def list_documents():
    return service.list_documents()


@router.get("/{doc_id}", response_model=PolicyDocumentDetail)
def get_document(doc_id: str):
    return service.get_document(doc_id)


@router.get("/{doc_id}/file")
def download_document(doc_id: str):
    doc = service.get_document(doc_id)
    path = get_settings().policies_dir / doc["source"]
    if not path.is_file():
        raise NotFoundError(f"File for '{doc_id}' not found")
    return FileResponse(path, filename=doc["source"])


@router.post("/search", response_model=list[SearchResult])
async def search(payload: SearchRequest):
    return await run_in_threadpool(
        service.search,
        payload.query,
        k=payload.k,
        include_superseded=payload.include_superseded,
        category=payload.category,
    )


@router.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest):
    history = [t.model_dump() for t in payload.history]
    return await run_in_threadpool(service.ask, payload.question, history)


@router.post("/reindex", response_model=IngestReportOut)
async def reindex(payload: ReindexRequest):
    report = await run_in_threadpool(service.reindex, payload.force)
    return report.to_dict()
