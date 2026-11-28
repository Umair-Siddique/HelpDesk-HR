"""Hybrid retrieval: vector search + BM25 keyword search, fused with
Reciprocal Rank Fusion (RRF), then re-scored by a cross-encoder reranker.

Why both? Vector search finds paraphrases ("time off when unwell" ~ sick leave);
BM25 finds exact terms embeddings blur together (numbers, "PF", "POSH", "INR 7,000").
RRF combines the two rankings without having to calibrate their different scores.
The reranker then reads query and chunk *together*, which is more accurate than
comparing two independently computed embeddings.
"""

import logging
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.core.config import Settings
from app.rag.index import PolicyIndex

log = logging.getLogger(__name__)

STOPWORDS = set(
    """a an the and or of to in on for is are was were be been being do does did i my me we our you your
    it its at by from with as that this these those what which who whom how when where why can could
    should would will shall may might must have has had not no any all if than then so such per""".split()
)
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN.findall(text.lower()):
        tok = tok.replace(",", "")
        if tok in STOPWORDS:
            continue
        # light plural stemming so "leaves" matches "leave", "shifts" matches "shift"
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    vector_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    matched_queries: list[str] = field(default_factory=list)

    @property
    def body(self) -> str:
        return self.metadata.get("body") or self.text

    def to_dict(self) -> dict:
        meta = {k: v for k, v in self.metadata.items() if k != "body"}
        return {
            "chunk_id": self.chunk_id,
            "text": self.body,
            "metadata": meta,
            "vector_rank": self.vector_rank,
            "vector_score": self.vector_score,
            "bm25_rank": self.bm25_rank,
            "bm25_score": self.bm25_score,
            "rrf_score": round(self.rrf_score, 5),
            "rerank_score": self.rerank_score,
            "matched_queries": self.matched_queries,
        }


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> dict[str, float]:
    """score(d) = sum over rankings of weight / (k + rank(d)), ranks starting at 1."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
    return scores


class Reranker:
    """Local cross-encoder via FlashRank (ONNX runtime, no GPU/torch needed)."""

    def __init__(self, settings: Settings):
        from flashrank import Ranker

        settings.models_cache_dir.mkdir(parents=True, exist_ok=True)
        self.ranker = Ranker(model_name=settings.reranker_model, cache_dir=str(settings.models_cache_dir))
        self.model_name = settings.reranker_model

    def score(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        from flashrank import RerankRequest

        passages = [{"id": i, "text": c.text} for i, c in enumerate(chunks)]
        results = self.ranker.rerank(RerankRequest(query=query, passages=passages))
        by_id = {r["id"]: float(r["score"]) for r in results}
        return [by_id.get(i, 0.0) for i in range(len(chunks))]


def _matches(meta: dict, filters: dict) -> bool:
    return all(meta.get(k) == v for k, v in filters.items())


class HybridRetriever:
    def __init__(self, index: PolicyIndex, settings: Settings, reranker: Reranker | None = None):
        self.index = index
        self.settings = settings
        self.reranker = reranker
        self.refresh()

    def refresh(self) -> None:
        """(Re)build the in-memory BM25 index from the chunks stored in Chroma."""
        self.chunks: list[Document] = self.index.all_chunks()
        self.by_id = {d.id: d for d in self.chunks}
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.chunks]) if self.chunks else None

    # ---- individual retrievers ----
    def vector_search(self, query: str, k: int, filters: dict) -> list[tuple[str, float]]:
        where = None
        if filters:
            clauses = [{key: value} for key, value in filters.items()]
            where = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        # Collection uses cosine distance; similarity = 1 - distance.
        results = self.index.store.similarity_search_with_score(query, k=k, filter=where)
        return [(doc.id, 1.0 - float(distance)) for doc, distance in results]

    def keyword_search(self, query: str, k: int, filters: dict) -> list[tuple[str, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            if scores[i] <= 0:
                break
            doc = self.chunks[i]
            if _matches(doc.metadata, filters):
                out.append((doc.id, float(scores[i])))
            if len(out) >= k:
                break
        return out

    # ---- hybrid ----
    def search(
        self,
        queries: str | list[str],
        *,
        rerank_query: str | None = None,
        k: int | None = None,
        include_superseded: bool = False,
        category: str | None = None,
    ) -> list[RetrievedChunk]:
        """Hybrid search for one or more queries (e.g. sub-questions), fused into one ranked list."""
        queries = [queries] if isinstance(queries, str) else [q for q in queries if q.strip()]
        k = k or self.settings.final_k
        filters: dict = {} if include_superseded else {"status": "active"}
        if category:
            filters["category"] = category

        rankings: list[list[str]] = []
        weights: list[float] = []
        found: dict[str, RetrievedChunk] = {}

        def hit(chunk_id: str, query: str) -> RetrievedChunk:
            if chunk_id not in found:
                doc = self.by_id.get(chunk_id)
                if doc is None:  # index changed underneath us
                    self.refresh()
                    doc = self.by_id[chunk_id]
                found[chunk_id] = RetrievedChunk(chunk_id=chunk_id, text=doc.page_content, metadata=dict(doc.metadata))
            item = found[chunk_id]
            if query not in item.matched_queries:
                item.matched_queries.append(query)
            return item

        for query in queries:
            vec = self.vector_search(query, self.settings.vector_k, filters)
            kw = self.keyword_search(query, self.settings.bm25_k, filters)
            for rank, (cid, score) in enumerate(vec, start=1):
                item = hit(cid, query)
                if item.vector_rank is None or rank < item.vector_rank:
                    item.vector_rank, item.vector_score = rank, round(score, 4)
            for rank, (cid, score) in enumerate(kw, start=1):
                item = hit(cid, query)
                if item.bm25_rank is None or rank < item.bm25_rank:
                    item.bm25_rank, item.bm25_score = rank, round(score, 4)
            rankings += [[cid for cid, _ in vec], [cid for cid, _ in kw]]
            weights += [self.settings.rrf_vector_weight, self.settings.rrf_bm25_weight]

        for cid, score in reciprocal_rank_fusion(rankings, k=self.settings.rrf_k, weights=weights).items():
            found[cid].rrf_score = score
        candidates = sorted(found.values(), key=lambda c: c.rrf_score, reverse=True)
        candidates = candidates[: self.settings.rerank_candidates]

        if self.reranker and candidates:
            scores = self.reranker.score(rerank_query or " ".join(queries), candidates)
            for c, s in zip(candidates, scores):
                c.rerank_score = round(s, 4)
            candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return candidates[:k]
