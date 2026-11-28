"""RAG pipeline tests. No API key needed: fake embeddings + a scripted fake LLM."""

from pathlib import Path


from app.rag.agent import NOT_FOUND_ANSWER, Answer, Grade, Groundedness, QueryPlan, build_citations, build_rag_graph
from app.rag.chunking import chunk_document
from app.rag.documents import load_markdown, load_policy_documents
from app.rag.retriever import HybridRetriever, reciprocal_rank_fusion, tokenize
from tests.fakes import TRAVEL_MD, ScriptedLLM

POLICIES = Path(__file__).resolve().parents[1] / "data" / "policies"

# ---- documents + chunking ----


def test_front_matter_parsed(policy_dir):
    doc = load_markdown(policy_dir / "leave.md")
    assert doc.doc_id == "test-leave"
    assert doc.version == "3.0"
    assert doc.effective_date == "2026-01-01"
    assert doc.keywords == ["sick leave", "annual leave"]
    assert not doc.text.startswith("---")


def test_chunks_follow_sections_with_context_header(policy_dir):
    chunks = chunk_document(load_markdown(policy_dir / "leave.md"))
    paths = [c.metadata["section_path"] for c in chunks]
    assert paths == ["1. Purpose", "4. Types of Leave > 4.1 Annual Leave", "4. Types of Leave > 4.2 Sick Leave"]
    sick = chunks[-1]
    assert sick.text.startswith("Test Leave Policy > 4. Types of Leave > 4.2 Sick Leave")
    assert sick.metadata["section"] == "4.2 Sick Leave"
    assert "medical certificate" in sick.body


def test_long_sections_are_split_with_same_section_metadata(policy_dir):
    long_doc = load_markdown(policy_dir / "leave.md")
    long_doc.text += "\n## 9. Long Section\n" + "\n\n".join(f"Rule {i}: " + "word " * 60 for i in range(10))
    chunks = [c for c in chunk_document(long_doc, chunk_size=400, chunk_overlap=50)
              if c.metadata["section"] == "9. Long Section"]
    assert len(chunks) > 1
    assert all(len(c.body) <= 400 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_real_knowledge_base_loads():
    docs = load_policy_documents(POLICIES)
    assert len(docs) >= 15
    assert {d.file_type for d in docs} >= {"md", "pdf"}
    pdf = next(d for d in docs if d.file_type == "pdf")
    assert pdf.version and pdf.effective_date and pdf.category != "general"
    for d in docs:
        assert chunk_document(d), f"{d.source} produced no chunks"


# ---- retrieval primitives ----


def test_tokenize_normalises_numbers_and_plurals():
    assert tokenize("Leaves of INR 7,000 per night") == ["leave", "inr", "7000", "night"]


def test_reciprocal_rank_fusion_rewards_agreement():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert scores["a"] == scores["b"] > scores["c"] > 0
    assert scores["c"] == scores["d"]


# ---- index + hybrid retriever ----


def test_incremental_ingest(index, policy_dir):
    first = index.ingest()
    assert sorted(first.added) == ["test-leave", "test-leave-old", "test-travel"]
    second = index.ingest()
    assert second.added == [] and len(second.unchanged) == 3 and second.chunks_written == 0

    (policy_dir / "travel.md").write_text(TRAVEL_MD.replace("7,000", "7,500"))
    (policy_dir / "leave-old.md").unlink()
    third = index.ingest()
    assert third.updated == ["test-travel"] and third.removed == ["test-leave-old"]
    assert index.count() == third.total_chunks


def test_keyword_search_finds_exact_terms(index, settings):
    index.ingest()
    retriever = HybridRetriever(index, settings)
    results = retriever.search("hotel limit Mumbai", k=2)
    assert results[0].metadata["doc_id"] == "test-travel"
    assert results[0].bm25_rank == 1


def test_superseded_documents_filtered_by_default(index, settings):
    index.ingest()
    retriever = HybridRetriever(index, settings)
    active = retriever.search("annual leave days", k=10)
    assert all(r.metadata["status"] == "active" for r in active)
    everything = retriever.search("annual leave days", k=10, include_superseded=True)
    assert any(r.metadata["doc_id"] == "test-leave-old" for r in everything)


# ---- agentic RAG graph (scripted fake LLM) ----


def _retriever(index, settings):
    index.ingest()
    return HybridRetriever(index, settings)


def test_graph_retries_when_grader_says_insufficient(index, settings):
    llm = ScriptedLLM({
        QueryPlan: [QueryPlan(standalone_question="How many sick days?", search_queries=["time off unwell"]),
                    QueryPlan(standalone_question="How many sick days?", search_queries=["sick leave days"])],
        Grade: [Grade(relevant_ids=[], sufficient=False, missing_info="sick leave entitlement"),
                Grade(relevant_ids=[1], sufficient=True, missing_info="")],
        Answer: [Answer(answer="You get 10 days of sick leave [1].", cited_ids=[1], found=True)],
        Groundedness: [Groundedness(grounded=True, unsupported_claims=[])],
    })
    graph = build_rag_graph(llm, _retriever(index, settings), settings)
    state = graph.invoke({"question": "how many sick days?", "history": [], "trace": []})

    assert state["attempts"] == 2
    assert llm.calls["QueryPlan"] == 2
    assert state["found"] and state["grounded"]
    steps = [t["step"] for t in state["trace"]]
    assert steps == ["plan", "retrieve", "grade", "plan", "retrieve", "grade", "generate", "verify"]
    citations = build_citations(state)
    assert len(citations) == 1 and citations[0]["title"]


def test_graph_regenerates_once_when_answer_not_grounded(index, settings):
    llm = ScriptedLLM({
        QueryPlan: [QueryPlan(standalone_question="Sick leave?", search_queries=["sick leave"])],
        Grade: [Grade(relevant_ids=[1, 2], sufficient=True, missing_info="")],
        Answer: [Answer(answer="12 days [1].", cited_ids=[1], found=True),
                 Answer(answer="10 days [1].", cited_ids=[1], found=True)],
        Groundedness: [Groundedness(grounded=False, unsupported_claims=["12 days"]),
                       Groundedness(grounded=True, unsupported_claims=[])],
    })
    graph = build_rag_graph(llm, _retriever(index, settings), settings)
    state = graph.invoke({"question": "sick leave?", "history": [], "trace": []})
    assert llm.calls["Answer"] == 2
    assert state["answer"] == "10 days [1]."
    assert state["grounded"] is True


def test_graph_gives_up_after_max_attempts(index, settings):
    llm = ScriptedLLM({
        QueryPlan: [QueryPlan(standalone_question="Pet policy?", search_queries=["pets in office"])] * 2,
        Grade: [Grade(relevant_ids=[], sufficient=False, missing_info="pet policy")] * 2,
        Answer: [],
        Groundedness: [],
    })
    graph = build_rag_graph(llm, _retriever(index, settings), settings)
    state = graph.invoke({"question": "can I bring my dog?", "history": [], "trace": []})
    assert state["attempts"] == settings.max_retrieval_attempts
    assert state["found"] is False
    assert state["answer"] == NOT_FOUND_ANSWER
    assert llm.calls["Answer"] == 0
