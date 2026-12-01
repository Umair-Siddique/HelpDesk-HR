"""Agentic RAG as a LangGraph state machine.

    START -> plan -> retrieve -> grade --sufficient--> generate -> verify --grounded--> END
                ^                  |                       ^          |
                +---- not enough --+ (max N attempts)      +-- not grounded (once)

- plan:     turn the chat turn into a standalone question (resolves "what about
            for contractors?") and 1-3 search queries (splits comparisons).
            On a retry it rewrites the queries using what the grader said is missing.
- retrieve: hybrid search (vector + BM25 -> RRF -> cross-encoder rerank).
- grade:    LLM keeps only relevant chunks and decides if they are enough.
- generate: answers ONLY from the kept chunks, citing them as [n].
- verify:   checks every claim is supported by the cited chunks; if not, it
            regenerates once with the unsupported claims removed.

In Phase 3 this compiled graph becomes the "policy" node of the main router graph.
"""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.rag.llm import for_step
from app.rag.retriever import HybridRetriever, RetrievedChunk

NOT_FOUND_ANSWER = (
    "I couldn't find this in ABC Corporation's policy documents. "
    "Please contact HR at hr@abccorp.com for help with this question."
)

# --------------------------------------------------------------------------
# Structured LLM outputs
# --------------------------------------------------------------------------


class QueryPlan(BaseModel):
    standalone_question: str = Field(description="The user's question rewritten to be self-contained")
    search_queries: list[str] = Field(
        description="1-3 short search queries. Use several only for multi-part or comparison questions.",
        min_length=1,
        max_length=3,
    )


class Grade(BaseModel):
    relevant_ids: list[int] = Field(description="Numbers of the passages that help answer the question")
    sufficient: bool = Field(description="True if the relevant passages are enough to fully answer")
    missing_info: str = Field(description="What information is still missing; empty if sufficient")


class Answer(BaseModel):
    answer: str = Field(description="Markdown answer with [n] citation markers after each claim")
    cited_ids: list[int] = Field(description="Passage numbers actually cited in the answer")
    found: bool = Field(description="False if the passages do not contain the answer")


class Groundedness(BaseModel):
    grounded: bool = Field(description="True if every factual claim is supported by the passages")
    unsupported_claims: list[str] = Field(description="Claims not supported by the passages")


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

PLAN_PROMPT = """You prepare search queries for an HR policy knowledge base of ABC Corporation
(leave, holidays, work from home, shifts, overtime, travel, expenses, payroll, benefits,
code of conduct, IT security, data privacy, POSH, grievances, learning, performance reviews,
onboarding/probation, exit).

Conversation so far:
{history}

Latest user message: {question}

1. Rewrite the latest message as a standalone question (resolve pronouns and follow-ups using the conversation).
2. Write 1-3 concise search queries using policy vocabulary (e.g. "sick leave medical certificate",
   "hotel limit tier 1 city"). Split comparisons and multi-part questions into separate queries.
{retry_hint}"""

RETRY_HINT = """
A previous search did not find enough. Previous queries: {previous}. Missing: {missing}.
Use DIFFERENT wording: synonyms, the likely policy name, or the specific rule/number being asked about."""

GRADE_PROMPT = """Question: {question}

Passages from policy documents:
{passages}

Which passages contain information that helps answer the question? Then decide whether the
relevant passages are sufficient to answer it completely. If not, say briefly what is missing."""

GENERATE_PROMPT = """You are the HR Helpdesk assistant for ABC Corporation. Answer the employee's question
using ONLY the policy passages below.

Rules:
- Every factual sentence must end with citation markers like [1] or [2][3] referring to passage numbers.
- Quote exact numbers, limits and deadlines from the passages. Never invent or estimate a rule.
- If the passages only partly answer, answer that part and say what is not covered.
- If they do not answer it at all, set found=false.
- Be concise and practical: short paragraphs or bullet points, written for an employee.
{feedback}
Question: {question}

Passages:
{passages}"""

VERIFY_PROMPT = """Check whether this answer is fully supported by the passages.
A claim is unsupported if it states a number, rule or condition that the passages do not contain.

Passages:
{passages}

Answer:
{answer}"""

# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------


class RAGState(TypedDict, total=False):
    question: str
    history: list[dict]  # [{"role": "user"|"assistant", "content": str}]
    standalone_question: str
    search_queries: list[str]
    attempts: int
    candidates: list[dict]
    relevant: list[dict]
    sufficient: bool
    missing_info: str
    answer: str
    cited_ids: list[int]
    found: bool
    grounded: bool | None
    unsupported_claims: list[str]
    regenerations: int
    trace: Annotated[list[dict], operator.add]


def format_passages(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        m = c["metadata"]
        page = f", page {m['page']}" if m.get("page", -1) not in (-1, None) else ""
        blocks.append(
            f"[{i}] {m['title']} (v{m['version']}, effective {m['effective_date']}{page}) "
            f"— {m['section_path']}\n{c['text']}"
        )
    return "\n\n".join(blocks)


def _history_text(history: list[dict], limit: int = 6) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{h['role']}: {h['content'][:500]}" for h in history[-limit:])


def build_rag_graph(llm, retriever: HybridRetriever, settings: Settings):
    """`llm`: one chat model for every step, or a ModelRouter (model per step)."""
    planner = for_step(llm, "plan").with_structured_output(QueryPlan)
    grader = for_step(llm, "grade").with_structured_output(Grade)
    writer = for_step(llm, "generate").with_structured_output(Answer)
    verifier = for_step(llm, "verify").with_structured_output(Groundedness)

    def plan(state: RAGState) -> dict:
        attempts = state.get("attempts", 0)
        retry_hint = ""
        if attempts > 0:
            retry_hint = RETRY_HINT.format(
                previous="; ".join(state.get("search_queries", [])), missing=state.get("missing_info") or "unknown"
            )
        result: QueryPlan = planner.invoke(
            PLAN_PROMPT.format(
                history=_history_text(state.get("history", [])), question=state["question"], retry_hint=retry_hint
            )
        )
        return {
            "standalone_question": result.standalone_question,
            "search_queries": result.search_queries,
            "attempts": attempts + 1,
            "trace": [{"step": "plan", "attempt": attempts + 1, "standalone_question": result.standalone_question,
                       "search_queries": result.search_queries}],
        }

    def retrieve(state: RAGState) -> dict:
        results: list[RetrievedChunk] = retriever.search(
            state["search_queries"], rerank_query=state["standalone_question"], k=settings.final_k
        )
        # Keep chunks already judged relevant in earlier attempts; add new ones.
        kept_ids = {c["chunk_id"] for c in state.get("relevant", [])}
        new = [r.to_dict() for r in results if r.chunk_id not in kept_ids]
        return {
            "candidates": state.get("relevant", []) + new,
            "trace": [{"step": "retrieve", "results": [
                {"chunk_id": r.chunk_id, "title": r.metadata["title"], "section": r.metadata["section"],
                 "vector_rank": r.vector_rank, "bm25_rank": r.bm25_rank, "rerank_score": r.rerank_score}
                for r in results]}],
        }

    def grade(state: RAGState) -> dict:
        candidates = state.get("candidates", [])
        if not candidates:
            return {"relevant": [], "sufficient": False, "missing_info": "no passages found",
                    "trace": [{"step": "grade", "kept": 0, "sufficient": False}]}
        result: Grade = grader.invoke(
            GRADE_PROMPT.format(question=state["standalone_question"], passages=format_passages(candidates))
        )
        ids = sorted({i for i in result.relevant_ids if 1 <= i <= len(candidates)})
        relevant = [candidates[i - 1] for i in ids]
        return {
            "relevant": relevant,
            "sufficient": result.sufficient and bool(relevant),
            "missing_info": result.missing_info,
            "trace": [{"step": "grade", "kept": len(relevant), "of": len(candidates),
                       "sufficient": result.sufficient, "missing_info": result.missing_info}],
        }

    def after_grade(state: RAGState) -> str:
        if state.get("sufficient") or state.get("attempts", 0) >= settings.max_retrieval_attempts:
            return "generate"
        return "plan"

    def generate(state: RAGState) -> dict:
        relevant = state.get("relevant", [])
        if not relevant:
            return {"answer": NOT_FOUND_ANSWER, "cited_ids": [], "found": False, "grounded": None,
                    "trace": [{"step": "generate", "found": False}]}
        feedback = ""
        if state.get("unsupported_claims"):
            feedback = ("\nA previous draft contained claims not supported by the passages; do NOT repeat them: "
                        + "; ".join(state["unsupported_claims"]) + "\n")
        result: Answer = writer.invoke(
            GENERATE_PROMPT.format(question=state["standalone_question"], passages=format_passages(relevant),
                                   feedback=feedback)
        )
        cited = sorted({i for i in result.cited_ids if 1 <= i <= len(relevant)})
        return {
            "answer": result.answer if result.found else NOT_FOUND_ANSWER,
            "cited_ids": cited if result.found else [],
            "found": result.found,
            "regenerations": state.get("regenerations", -1) + 1,
            "trace": [{"step": "generate", "found": result.found, "cited": cited}],
        }

    def verify(state: RAGState) -> dict:
        if not state.get("found"):
            return {"grounded": None}
        result: Groundedness = verifier.invoke(
            VERIFY_PROMPT.format(passages=format_passages(state["relevant"]), answer=state["answer"])
        )
        return {
            "grounded": result.grounded,
            "unsupported_claims": result.unsupported_claims,
            "trace": [{"step": "verify", "grounded": result.grounded, "unsupported_claims": result.unsupported_claims}],
        }

    def after_verify(state: RAGState) -> str:
        if state.get("grounded") is False and state.get("regenerations", 0) < 1:
            return "generate"
        return END

    def entry(state: RAGState) -> str:
        # The main assistant's router already writes the standalone question and
        # search queries, so the first plan call is skipped (one LLM call saved).
        return "retrieve" if state.get("search_queries") and state.get("standalone_question") else "plan"

    graph = StateGraph(RAGState)
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("generate", generate)
    graph.add_conditional_edges(START, entry, {"plan": "plan", "retrieve": "retrieve"})
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, {"generate": "generate", "plan": "plan"})
    if settings.rag_verify:
        graph.add_node("verify", verify)
        graph.add_edge("generate", "verify")
        graph.add_conditional_edges("verify", after_verify, {"generate": "generate", END: END})
    else:
        graph.add_edge("generate", END)
    return graph.compile()


def build_citations(state: RAGState) -> list[dict]:
    relevant = state.get("relevant", [])
    citations = []
    for i in state.get("cited_ids", []):
        c = relevant[i - 1]
        m = c["metadata"]
        citations.append({
            "id": i,
            "chunk_id": c["chunk_id"],
            "doc_id": m["doc_id"],
            "title": m["title"],
            "section": m["section"],
            "section_path": m["section_path"],
            "version": m["version"],
            "effective_date": m["effective_date"],
            "source": m["source"],
            "page": m.get("page") if m.get("page", -1) != -1 else None,
            "snippet": c["text"],
        })
    return citations
