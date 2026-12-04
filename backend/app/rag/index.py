"""Persistent vector index (Chroma) with incremental ingestion.

Only new or changed documents are re-embedded: each document's SHA-256 is stored
in a manifest next to the index. Changed or deleted documents have their old
chunks removed first, so the index never serves stale policy text.

The collection name includes the embedding model, so switching models (e.g.
local fastembed -> OpenAI) builds a separate index instead of mixing vectors
from two different embedding spaces.
"""

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.rag.chunking import Chunk, chunk_document
from app.rag.documents import load_policy_documents

log = logging.getLogger(__name__)


def build_embeddings(settings: Settings) -> tuple[Embeddings, str]:
    """Returns (embeddings, model_label)."""
    provider = settings.resolved_embedding_provider
    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY")
        from langchain_openai import OpenAIEmbeddings

        return (
            OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key),
            f"openai/{settings.openai_embedding_model}",
        )
    if provider == "fastembed":
        from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

        settings.models_cache_dir.mkdir(parents=True, exist_ok=True)
        return (
            FastEmbedEmbeddings(model_name=settings.fastembed_model, cache_dir=str(settings.models_cache_dir)),
            f"fastembed/{settings.fastembed_model}",
        )
    raise ValueError(f"Unknown embedding provider '{provider}'")


def collection_name(model_label: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", model_label).strip("-").lower()
    return f"policies-{slug}"[:60]


@dataclass
class IngestReport:
    collection: str
    embedding_model: str
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    chunks_written: int = 0
    total_chunks: int = 0
    total_documents: int = 0
    finished_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class PolicyIndex:
    def __init__(self, settings: Settings, embeddings: Embeddings | None = None, model_label: str | None = None):
        self.settings = settings
        if embeddings is None:
            embeddings, model_label = build_embeddings(settings)
        self.embeddings = embeddings
        self.model_label = model_label or "custom"
        self.collection = collection_name(self.model_label)
        settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.store = Chroma(
            collection_name=self.collection,
            embedding_function=embeddings,
            persist_directory=str(settings.vectorstore_dir),
            collection_metadata={"hnsw:space": "cosine", "embedding_model": self.model_label},
        )
        self.manifest_path: Path = settings.vectorstore_dir / f"{self.collection}.manifest.json"

    # ---- manifest ----
    def _read_manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"documents": {}}

    def _write_manifest(self, manifest: dict) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2))

    def manifest(self) -> dict:
        return self._read_manifest()

    # ---- ingestion ----
    def ingest(self, *, force: bool = False) -> IngestReport:
        docs = load_policy_documents(self.settings.policies_dir)
        manifest = self._read_manifest()
        known: dict = manifest.get("documents", {})
        report = IngestReport(collection=self.collection, embedding_model=self.model_label)

        current_ids = {d.doc_id for d in docs}
        for doc_id in sorted(set(known) - current_ids):
            self.store.delete(ids=known[doc_id]["chunk_ids"])
            del known[doc_id]
            report.removed.append(doc_id)

        for doc in docs:
            entry = known.get(doc.doc_id)
            if entry and entry["sha256"] == doc.sha256 and not force:
                report.unchanged.append(doc.doc_id)
                continue
            if entry:
                self.store.delete(ids=entry["chunk_ids"])
            chunks = chunk_document(doc, chunk_size=self.settings.chunk_size, chunk_overlap=self.settings.chunk_overlap)
            self._add_chunks(chunks)
            known[doc.doc_id] = {
                "sha256": doc.sha256,
                "source": doc.source,
                "title": doc.title,
                "chunk_ids": [c.chunk_id for c in chunks],
                "ingested_at": datetime.now().isoformat(timespec="seconds"),
            }
            (report.updated if entry else report.added).append(doc.doc_id)
            report.chunks_written += len(chunks)

        manifest["documents"] = known
        manifest["embedding_model"] = self.model_label
        manifest["last_ingested_at"] = datetime.now().isoformat(timespec="seconds")
        self._write_manifest(manifest)

        report.total_documents = len(known)
        report.total_chunks = sum(len(v["chunk_ids"]) for v in known.values())
        report.finished_at = manifest["last_ingested_at"]
        return report

    def _add_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.store.add_documents(
                [Document(page_content=c.text, metadata={**c.metadata, "body": c.body}) for c in batch],
                ids=[c.chunk_id for c in batch],
            )

    # ---- reads ----
    def all_chunks(self) -> list[Document]:
        """Every stored chunk (used to build the BM25 keyword index)."""
        data = self.store.get(include=["documents", "metadatas"])
        return [
            Document(id=chunk_id, page_content=text, metadata=meta or {})
            for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    def count(self) -> int:
        return self.store._collection.count()
