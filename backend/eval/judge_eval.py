"""Answer-quality evaluation with RAGAS and an LLM judge. Run from backend/:

    python -m eval.judge_eval                         # 23 policy / mixed / memory / not-found cases
    python -m eval.judge_eval --limit 5
    python -m eval.judge_eval --judge-model gpt-5.4-mini --step-models '{"cypher": "gpt-5.4-mini"}'

What it adds to eval/assistant_eval.py (which checks exact facts, routes and SQL results):
  RAGAS (ragas 0.4)  faithfulness       every claim in the answer is supported by the passages used
                     answer_relevancy   the answer addresses the question
                     answer_correctness the answer agrees with a hand-written reference answer
                     context_precision  the passages used are the relevant ones (vs the reference)
                     context_recall     the passages contain what the reference needs
  LLM judge          a 1-5 rubric score for correctness, completeness and sourcing, with a reason

The judge is a stronger model than the one under test (default gpt-5.4-mini judging the
assistant's models). Before scoring, a calibration step checks that the judge gives the
reference answers a high score and deliberately corrupted answers (numbers changed) a low
one; the report shows that agreement, so the scores can be trusted.
Costs tokens on the judge model: about 15-20 calls per case.
"""

import argparse
import asyncio
import json
import re
import statistics
import time
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


class JudgeScore(BaseModel):
    correctness: Literal[1, 2, 3, 4, 5] = Field(description="5 = fully agrees with the reference, 1 = wrong")
    completeness: Literal[1, 2, 3, 4, 5] = Field(description="5 = covers everything the reference covers")
    sourcing: Literal[1, 2, 3, 4, 5] = Field(description="5 = names or cites the policy it relies on")
    reason: str = Field(description="One or two sentences explaining the scores")


JUDGE_PROMPT = """You are grading an HR assistant's answer against a reference answer written by HR.

Question: {question}
Reference answer: {reference}
Assistant's answer: {answer}

Score 1-5:
- correctness: are the facts (numbers, limits, conditions) the same as the reference? Any wrong number = 2 or lower.
- completeness: does it cover the points in the reference? Extra correct detail is fine.
- sourcing: does it name or cite the policy it relies on? For "not found" answers, 5 if it says the
  policies do not cover it and points to HR.
Be strict and consistent."""


def corrupt(text: str) -> str | None:
    """A wrong version of a reference answer: the first number is changed."""
    m = re.search(r"\d[\d,]*", text)
    if not m:
        return None
    value = int(m.group(0).replace(",", "")) + 3
    return text[: m.start()] + f"{value:,}" + text[m.end():]


class LocalEmbeddings:
    """Adapter: the project's local fastembed model as a RAGAS embedding (no API cost)."""

    def __new__(cls, settings):
        from ragas.embeddings.base import BaseRagasEmbedding

        from app.rag.index import build_embeddings

        class _Local(BaseRagasEmbedding):
            def __init__(self, lc):
                super().__init__()
                self.lc = lc

            def embed_text(self, text, **_):
                return self.lc.embed_query(text)

            async def aembed_text(self, text, **_):
                return self.lc.embed_query(text)

        return _Local(build_embeddings(settings)[0])


def run_assistant(graph, case: dict, settings) -> dict:
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    from app.assistant.graph import format_table, new_turn_input
    from app.assistant.service import load_user
    from app.assistant.sql_guard import QueryResult
    from app.db.session import SessionLocal
    from app.rag.llm import summarize_usage

    with SessionLocal() as db:
        user = load_user(db, case["user"])
    usage = UsageMetadataCallbackHandler()
    config = {"configurable": {"thread_id": f"judge-{case['id']}-{time.time_ns()}"}, "callbacks": [usage]}
    turns = case["q"] if isinstance(case["q"], list) else [case["q"]]
    for message in turns:
        graph.invoke(new_turn_input(message, user, date.today()), config)
    v = graph.get_state(config).values
    contexts = list((v.get("policy") or {}).get("contexts", []))
    for key in ("data", "graph"):  # records the answer used count as context too
        part = v.get(key)
        if part and part.get("rows"):
            contexts.append(format_table(QueryResult(sql="", columns=part["columns"], rows=part["rows"],
                                                     row_count=part["row_count"], truncated=False, elapsed_ms=0), 30))
    answer = v.get("answer") or ""
    citations = (v.get("policy") or {}).get("citations") or []
    # the judge sees the source list the user sees under the answer, not just the [n] markers
    shown = answer + ("\n\nSources: " + "; ".join(
        f"[{c['id']}] {c['title']} v{c['version']}, {c['section']}" for c in citations) if citations else "")
    return {"question": turns[-1], "answer": answer, "shown": shown, "contexts": contexts, "route": v.get("route"),
            "usage": summarize_usage(usage.usage_metadata, settings)}


async def ragas_scores(metrics: dict, case: dict, out: dict) -> dict:
    q, a, ref, ctx = out["question"], out["answer"], case["reference"], out["contexts"] or [""]
    jobs = {
        "faithfulness": metrics["faithfulness"].ascore(user_input=q, response=a, retrieved_contexts=ctx),
        "answer_relevancy": metrics["answer_relevancy"].ascore(user_input=q, response=a),
        "answer_correctness": metrics["answer_correctness"].ascore(user_input=q, response=a, reference=ref),
        "context_precision": metrics["context_precision"].ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": metrics["context_recall"].ascore(user_input=q, retrieved_contexts=ctx, reference=ref),
    }
    if case["cat"] == "not_found" or not out["contexts"]:
        # A correct "not in the policies" answer has no claims to check (faithfulness), RAGAS scores it 0 on
        # relevancy by design (non-committal), and the reference lists no passages; only correctness applies.
        for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
            jobs.pop(k)
    results = await asyncio.gather(*jobs.values(), return_exceptions=True)
    return {k: (None if isinstance(r, Exception) else round(float(r.value), 3)) for k, r in zip(jobs, results)}


def main() -> None:
    import openai
    from langchain_core.callbacks import get_usage_metadata_callback
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    from app.core.config import get_settings
    from app.rag.llm import build_chat_model, summarize_usage
    from eval.assistant_eval import build_graph, load_cases

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge-model", default="gpt-5.4-mini")
    parser.add_argument("--model", help="override LLM_MODEL of the assistant under test")
    parser.add_argument("--step-models", help="JSON per-step overrides for the assistant under test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tag")
    args = parser.parse_args()

    settings = get_settings()
    if args.model:
        settings = settings.model_copy(update={"llm_model": args.model})
    if args.step_models is not None:
        settings = settings.model_copy(update={"llm_step_models": json.loads(args.step_models)})
    cases = [c for c in load_cases() if c.get("reference")][: args.limit]

    ragas_llm = llm_factory(args.judge_model, client=openai.AsyncOpenAI(api_key=settings.openai_api_key),
                            max_tokens=8000, reasoning_effort=settings.llm_reasoning_effort or "low")
    emb = LocalEmbeddings(settings)
    metrics = {"faithfulness": Faithfulness(llm=ragas_llm), "answer_relevancy": AnswerRelevancy(llm=ragas_llm, embeddings=emb),
               "answer_correctness": AnswerCorrectness(llm=ragas_llm, embeddings=emb),
               "context_precision": ContextPrecisionWithReference(llm=ragas_llm), "context_recall": ContextRecall(llm=ragas_llm)}
    judge = build_chat_model(settings, args.judge_model, max_tokens=4000).with_structured_output(JudgeScore)

    def grade(question, reference, answer) -> JudgeScore:
        return judge.invoke(JUDGE_PROMPT.format(question=question, reference=reference, answer=answer))

    # 1. calibration: the judge must score the reference high and a corrupted copy low
    print(f"Calibrating the judge ({args.judge_model})…")
    calibration = []
    with get_usage_metadata_callback() as judge_usage:
        for c in [c for c in cases if c["cat"] == "policy"][:5]:
            wrong = corrupt(c["reference"])
            if not wrong:
                continue
            good, bad = grade(c["q"], c["reference"], c["reference"]), grade(c["q"], c["reference"], wrong)
            calibration.append({"id": c["id"], "reference_score": good.correctness, "corrupted_score": bad.correctness})
        agree = sum(r["reference_score"] >= 4 and r["corrupted_score"] <= 2 for r in calibration)
        print(f"  judge separated right from wrong in {agree}/{len(calibration)} cases")

        # 2. run the assistant, then score every answer
        graph = build_graph(settings)
        rows = []
        loop = asyncio.new_event_loop()  # one loop for the whole run: the RAGAS async client is bound to it
        print(f"Scoring {len(cases)} cases (assistant: {settings.llm_model}"
              f"{', overrides ' + str(settings.llm_step_models) if settings.llm_step_models else ''})…")
        for c in cases:
            started = time.perf_counter()
            out = run_assistant(graph, c, settings)
            scores = loop.run_until_complete(ragas_scores(metrics, c, out))
            j = grade(out["question"], c["reference"], out["shown"])
            rows.append({"id": c["id"], "cat": c["cat"], "route": out["route"], "answer": out["answer"][:600],
                         "ragas": scores, "judge": j.model_dump(), "assistant_usage": out["usage"],
                         "seconds": round(time.perf_counter() - started, 1)})
            print(f"  {c['id']:<4} {c['cat']:<10} " + " ".join(
                f"{k[:12]}={'-' if v is None else f'{v:.2f}'}" for k, v in scores.items())
                  + f"  judge={j.correctness}/{j.completeness}/{j.sourcing}")

    def mean(values):
        values = [v for v in values if v is not None]
        return round(statistics.mean(values), 3) if values else None

    summary = {k: mean(r["ragas"].get(k) for r in rows) for k in metrics}
    summary.update({
        "judge_correctness": mean(r["judge"]["correctness"] for r in rows),
        "judge_completeness": mean(r["judge"]["completeness"] for r in rows),
        "judge_sourcing": mean(r["judge"]["sourcing"] for r in rows),
        "judge_calibration": f"{agree}/{len(calibration)}",
        "cases": len(rows),
        "assistant_cost_usd": round(sum(r["assistant_usage"]["cost_usd"] or 0 for r in rows), 4),
        "judge_cost_usd": summarize_usage(judge_usage.usage_metadata, settings)["cost_usd"],
    })
    print("\nSummary (RAGAS scores 0-1, judge 1-5)")
    for k, v in summary.items():
        print(f"  {k:<22} {v}")
    RESULTS.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    path = RESULTS / f"judge_{datetime.now():%Y%m%d_%H%M%S}{tag}.json"
    path.write_text(json.dumps({"judge_model": args.judge_model, "model": settings.llm_model,
                                "step_models": settings.llm_step_models, "summary": summary,
                                "calibration": calibration, "results": rows}, indent=2, default=str))
    print(f"\nSaved {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
