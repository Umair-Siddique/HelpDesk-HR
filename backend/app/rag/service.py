"""Process-wide RAG components (built once, lazily) and the public functions the
API and, from Phase 3, the main agent graph call."""

import logging
import threading
import time

from app.core.concurrency import thread_safe_singleton
from app.core.config import get_settings
from app.core.errors import NotFoundError
from app.rag.agent import build_citations, build_rag_graph
from app.rag.documents import load_policy_documents
from app.rag.index import IngestReport, PolicyIndex
from app.rag.llm import ModelRouter
from app.rag.retriever import HybridRetriever, Reranker

log = logging.getLogger(__name__)
_lock = threading.Lock()


@thread_safe_singleton
def get_index() -> PolicyIndex:
    return PolicyIndex(get_settings())


@thread_safe_singleton
def get_reranker() -> Reranker | None:
    settings = get_settings()
    if settings.reranker == "none":
        return None
    try:
        return Reranker(settings)
    except Exception:  # model download failure etc. -> degrade to RRF order
        log.exception("Reranker unavailable; continuing with RRF ranking only")
        return None


@thread_safe_singleton
def get_retriever() -> HybridRetriever:
    index = get_index()
    if index.count() == 0:
        log.info("Vector index is empty; ingesting policy documents")
        index.ingest()
    return HybridRetriever(index, get_settings(), reranker=get_reranker())


@thread_safe_singleton
def get_models() -> ModelRouter:
    settings = get_settings()
    if not settings.openai_api_key:
        from app.rag.llm import LLMNotConfiguredError

        raise LLMNotConfiguredError("OPENAI_API_KEY is not set. Add it to .env and restart the backend.")
    return ModelRouter(settings)


@thread_safe_singleton
def get_rag_graph():
    settings = get_settings()
    return build_rag_graph(get_models(), get_retriever(), settings)


def reindex(force: bool = False) -> IngestReport:
    with _lock:
        report = get_index().ingest(force=force)
        get_retriever().refresh()
        return report


def search(query: str, *, k: int = 8, include_superseded: bool = False, category: str | None = None) -> list[dict]:
    results = get_retriever().search(query, k=k, include_superseded=include_superseded, category=category)
    return [r.to_dict() for r in results]


def ask(question: str, history: list[dict] | None = None) -> dict:
    started = time.perf_counter()
    state = get_rag_graph().invoke({"question": question, "history": history or [], "trace": []})
    return {
        "question": question,
        "standalone_question": state.get("standalone_question", question),
        "answer": state["answer"],
        "found": state.get("found", False),
        "grounded": state.get("grounded"),
        "citations": build_citations(state),
        "attempts": state.get("attempts", 0),
        "trace": state.get("trace", []),
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


def list_documents() -> list[dict]:
    settings = get_settings()
    manifest = get_index().manifest().get("documents", {})
    docs = []
    for d in load_policy_documents(settings.policies_dir):
        entry = manifest.get(d.doc_id)
        docs.append({
            **d.metadata(),
            "keywords": d.keywords,
            "chunks": len(entry["chunk_ids"]) if entry else 0,
            "indexed": bool(entry and entry["sha256"] == d.sha256),
            "size_bytes": len(d.text.encode("utf-8")),
        })
    return sorted(docs, key=lambda x: (x["status"] != "active", x["category"], x["title"]))


def get_document(doc_id: str) -> dict:
    settings = get_settings()
    for d in load_policy_documents(settings.policies_dir):
        if d.doc_id == doc_id:
            return {**d.metadata(), "keywords": d.keywords, "content": d.text}
    raise NotFoundError(f"Policy document '{doc_id}' not found")


def status() -> dict:
    settings = get_settings()
    index = get_index()
    manifest = index.manifest()
    reranker = get_reranker()
    return {
        "documents": len(manifest.get("documents", {})),
        "chunks": index.count(),
        "collection": index.collection,
        "embedding_model": index.model_label,
        "reranker": reranker.model_name if reranker else None,
        "llm_model": settings.llm_model,
        "llm_step_models": settings.llm_step_models,
        "llm_configured": bool(settings.openai_api_key),
        "last_ingested_at": manifest.get("last_ingested_at"),
    }
