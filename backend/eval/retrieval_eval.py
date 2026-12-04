"""Retrieval evaluation: does the right policy section come back, and how high?

    python -m eval.retrieval_eval            # run from backend/

Compares five retrieval strategies on a labelled question set
(eval/retrieval_questions.jsonl: question -> expected doc + acceptable sections):

  vector          semantic search only (what the legacy app did, with k=1/2)
  bm25            keyword search only
  hybrid          vector + BM25 fused with Reciprocal Rank Fusion
  vector+rerank   vector only, then reranking (shows what BM25 itself adds)
  hybrid+rerank   hybrid, then cross-encoder reranking (the production setting)

Metrics (section-level unless stated):
  hit@1 / hit@3 / hit@5  correct section in the top 1 / 3 / 5
  mrr@10                 mean reciprocal rank of the correct section
  doc_hit@3              correct *document* in the top 3
No LLM is involved, so this runs without an OpenAI key.
"""

import json
import time
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from app.rag.retriever import HybridRetriever, RetrievedChunk
from app.rag.service import get_index, get_reranker

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "retrieval_questions.jsonl"
RESULTS = HERE / "results"
ACTIVE = {"status": "active"}


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def ranked_ids(strategy: str, retriever: HybridRetriever, question: str, k: int = 10) -> list[str]:
    if strategy == "vector":
        return [cid for cid, _ in retriever.vector_search(question, k, ACTIVE)]
    if strategy == "bm25":
        return [cid for cid, _ in retriever.keyword_search(question, k, ACTIVE)]
    if strategy == "hybrid":
        reranker, retriever.reranker = retriever.reranker, None
        try:
            return [r.chunk_id for r in retriever.search(question, k=k)]
        finally:
            retriever.reranker = reranker
    if strategy == "vector+rerank":
        ids = [cid for cid, _ in retriever.vector_search(question, retriever.settings.rerank_candidates, ACTIVE)]
        chunks = [RetrievedChunk(chunk_id=i, text=retriever.by_id[i].page_content,
                                 metadata=dict(retriever.by_id[i].metadata)) for i in ids]
        scores = retriever.reranker.score(question, chunks)
        return [c.chunk_id for c, _ in sorted(zip(chunks, scores), key=lambda x: -x[1])][:k]
    if strategy == "hybrid+rerank":
        return [r.chunk_id for r in retriever.search(question, k=k)]
    raise ValueError(strategy)


def evaluate(strategy: str, retriever: HybridRetriever, questions: list[dict]) -> dict:
    hits = {1: 0, 3: 0, 5: 0}
    doc_hit3 = 0
    rr_total = 0.0
    misses = []
    started = time.perf_counter()
    for item in questions:
        ids = ranked_ids(strategy, retriever, item["q"])
        metas = [retriever.by_id[i].metadata for i in ids if i in retriever.by_id]
        rank = next(
            (n for n, m in enumerate(metas, start=1)
             if m["doc_id"] == item["doc"] and m["section"] in item["sections"]),
            None,
        )
        if any(m["doc_id"] == item["doc"] for m in metas[:3]):
            doc_hit3 += 1
        if rank:
            rr_total += 1.0 / rank
            for k in hits:
                hits[k] += rank <= k
        if not rank or rank > 3:
            top = metas[0] if metas else {}
            misses.append({"q": item["q"], "expected": f"{item['doc']} > {item['sections'][0]}", "rank": rank,
                           "got": f"{top.get('doc_id')} > {top.get('section')}"})
    n = len(questions)
    return {
        "strategy": strategy,
        "hit@1": round(hits[1] / n, 3),
        "hit@3": round(hits[3] / n, 3),
        "hit@5": round(hits[5] / n, 3),
        "mrr@10": round(rr_total / n, 3),
        "doc_hit@3": round(doc_hit3 / n, 3),
        "avg_ms": round((time.perf_counter() - started) * 1000 / n, 1),
        "misses": misses,
    }


def main() -> None:
    settings = get_settings()
    index = get_index()
    if index.count() == 0:
        index.ingest()
    retriever = HybridRetriever(index, settings, reranker=get_reranker())
    questions = load_questions()

    results = [evaluate(s, retriever, questions) for s in ("vector", "bm25", "hybrid", "vector+rerank", "hybrid+rerank")]

    print(f"\nRetrieval eval · {len(questions)} questions · {index.model_label} · reranker={settings.reranker_model}\n")
    print(f"{'strategy':<15}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'mrr@10':>8}{'doc@3':>8}{'ms/q':>8}")
    for r in results:
        print(f"{r['strategy']:<15}{r['hit@1']:>8.1%}{r['hit@3']:>8.1%}{r['hit@5']:>8.1%}{r['mrr@10']:>8.3f}"
              f"{r['doc_hit@3']:>8.1%}{r['avg_ms']:>8.0f}")
    best = results[-1]
    if best["misses"]:
        print(f"\nhybrid+rerank misses outside top 3 ({len(best['misses'])}):")
        for m in best["misses"]:
            print(f"  - {m['q']}\n      expected {m['expected']} (rank {m['rank']}), top was {m['got']}")

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"embedding_model": index.model_label, "reranker": settings.reranker_model,
                               "questions": len(questions), "results": results}, indent=2))
    print(f"\nSaved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
