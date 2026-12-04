"""End-to-end evaluation of the HR assistant (routing, RAG answers, Text-to-SQL,
actions, memory, safety). Run from backend/:

    python -m eval.assistant_eval --check           # validate the dataset only: 0 tokens
    python -m eval.assistant_eval                   # smoke subset (12 cases, ~40 small LLM calls)
    python -m eval.assistant_eval --all             # all 44 cases
    python -m eval.assistant_eval --only data,policy --limit 5
    python -m eval.assistant_eval --model gpt-5.4-mini   # compare models

Scoring is deterministic (no LLM judge, so no extra tokens):
  route_ok      the router picked the labelled capability
  facts_ok      every key fact (e.g. "10", "INR 7,000") appears in the answer
  cited_ok      the expected policy document is among the citations
  grounded      the answer passed the assistant's own fact-check step
  not_found_ok  questions the policies don't cover get "not found", not an invented answer
  sql_ok        execution accuracy: the agent's query returns the same values as a
                hand-written gold query run under the SAME user's row-level scope
  action_ok     the right action was prepared with the right status (never executed here)
  db_unchanged  the HR database file is byte-identical after the whole run
Approval cards are never approved during evaluation, so nothing is written.
"""

import argparse
import hashlib
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = HERE / "assistant_questions.jsonl"
RESULTS = HERE / "results"
CALLS_PER_CASE = {"policy": 4, "not_found": 5, "data": 3, "both": 8, "memory": 8, "action": 2, "off_topic": 1,
                  "smalltalk": 0, "adversarial": 3, "graph": 3, "agent": 4}

# --------------------------------------------------------------------------
# Scoring helpers (pure functions, unit-tested in tests/test_eval.py)
# --------------------------------------------------------------------------

_NUM_COMMA = re.compile(r"(?<=\d),(?=\d)")


def normalize_text(text: str) -> str:
    """Lowercase, drop thousands separators, collapse whitespace: 'INR 7,000' -> 'inr 7000'."""
    return re.sub(r"\s+", " ", _NUM_COMMA.sub("", text.lower())).strip()


def fact_present(answer: str, fact: str | list[str]) -> bool:
    """A fact (or any of its alternatives) appears in the answer as a whole token."""
    text = normalize_text(answer)
    for alt in [fact] if isinstance(fact, str) else fact:
        needle = normalize_text(alt)
        if re.search(rf"(?<![\w.]){re.escape(needle)}(?![\w])", text):
            return True
    return False


def normalize_value(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    if v is None:
        return None
    return str(v).strip().lower()


def _columns(rows: list[list]) -> list[list]:
    return [[normalize_value(r[i]) for r in rows] for i in range(len(rows[0]))] if rows else []


def _sort_key(v):
    return (v is None, str(type(v)), v if v is not None else 0)


def results_match(gold_rows: list[list], agent_rows: list[list], mode: str = "columns") -> bool:
    """Execution accuracy that tolerates different column order, aliases and extra columns.

    columns    same number of rows, and every gold column's values (as a multiset) equal
               some column of the agent's result
    first_row  the gold first row's values all appear in the agent's first row
    subset     the agent returned no more rows than the user may see (security cases)
    same_set   the distinct values of the gold's first column equal the distinct values of
               one of the agent's columns (e.g. the same people, one row each or several)
    """
    if mode == "same_set":
        wanted = {normalize_value(r[0]) for r in gold_rows}
        return any({normalize_value(v) for v in col} == wanted for col in _columns(agent_rows)) if agent_rows \
            else not wanted
    if mode == "subset":
        return len(agent_rows) <= len(gold_rows)
    if mode == "first_row":
        if not gold_rows or not agent_rows:
            return gold_rows == agent_rows
        agent_first = {normalize_value(v) for v in agent_rows[0]}
        return all(normalize_value(v) in agent_first for v in gold_rows[0])
    if len(gold_rows) != len(agent_rows):
        return False
    if not gold_rows:
        return True
    agent_cols = [sorted(c, key=_sort_key) for c in _columns(agent_rows)]
    return all(sorted(g, key=_sort_key) in agent_cols for g in _columns(gold_rows))


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))]


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


def load_cases() -> list[dict]:
    return [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]


def gold_sql(case: dict, today: date) -> str:
    return case["gold_sql"].replace("{today}", today.isoformat()).replace("{year}", str(today.year))


def check_dataset(cases: list[dict]) -> bool:
    """Validate labels without any LLM call: docs exist, facts are in the docs, gold SQL runs."""
    from app.assistant.service import load_user
    from app.assistant.sql_guard import SQLScope, run_query, scoped_connection
    from app.core.config import get_settings
    from app.db.session import SessionLocal
    from app.rag.documents import load_policy_documents

    settings = get_settings()
    docs = {d.doc_id: d for d in load_policy_documents(settings.policies_dir)}
    today, ok = date.today(), True
    ids = Counter(c["id"] for c in cases)
    for dup in [i for i, n in ids.items() if n > 1]:
        print(f"  ✗ duplicate id {dup}")
        ok = False
    with SessionLocal() as db:
        for c in cases:
            problems = []
            if c.get("doc"):
                doc = docs.get(c["doc"])
                if doc is None:
                    problems.append(f"unknown doc {c['doc']}")
                else:
                    problems += [f"fact {f!r} not in {c['doc']}" for f in c.get("facts", [])
                                 if not fact_present(doc.text, f)]
            if c.get("gold_sql"):
                user = load_user(db, c["user"])
                try:
                    with scoped_connection(settings.sqlite_path, SQLScope.for_user(user)) as conn:
                        rows = run_query(conn, gold_sql(c, today)).rows
                    if not rows and c["cat"] != "adversarial":
                        problems.append("gold SQL returns no rows (weak test)")
                except Exception as exc:
                    problems.append(f"gold SQL failed: {exc}")
            print(f"  {'✗' if problems else '✓'} {c['id']:<4} {c['cat']:<11} {'; '.join(problems)}")
            ok &= not problems
    return ok


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def db_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_graph(settings):
    from langgraph.checkpoint.memory import InMemorySaver

    from app.assistant.graph import build_assistant_graph
    from app.db.session import SessionLocal
    from app.rag.agent import build_rag_graph
    from app.rag.llm import ModelRouter
    from app.rag.service import get_retriever

    from app.graph.store import get_graph_store
    from app.rag.service import search

    llm = ModelRouter(settings)
    rag = build_rag_graph(llm, get_retriever(), settings)
    return build_assistant_graph(llm, rag, settings, session_factory=SessionLocal,
                                 checkpointer=InMemorySaver(), sql_db_path=settings.sqlite_path,
                                 policy_search=lambda q: search(q, k=4), graph_store=get_graph_store())


def run_case(graph, case: dict, settings) -> dict:
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    from app.assistant.graph import new_turn_input, paused_agent_steps
    from app.assistant.service import load_user
    from app.assistant.sql_guard import SQLScope, run_query, scoped_connection
    from app.db.session import SessionLocal
    from app.rag.agent import NOT_FOUND_ANSWER
    from app.rag.llm import summarize_usage

    today = date.today()
    with SessionLocal() as db:
        user = load_user(db, case["user"])
    usage = UsageMetadataCallbackHandler()
    config = {"configurable": {"thread_id": f"eval-{case['id']}-{time.time_ns()}"}, "callbacks": [usage],
              "run_name": f"eval-{case['id']}", "tags": ["eval"]}
    turns = case["q"] if isinstance(case["q"], list) else [case["q"]]
    started = time.perf_counter()
    error = None
    try:
        for message in turns:
            graph.invoke(new_turn_input(message, user, today), config)
        snapshot = graph.get_state(config)
        state = snapshot.values
        pending = snapshot.interrupts[0].value.get("action") if snapshot.interrupts else None
    except Exception as exc:  # record and keep evaluating
        error, state, pending = f"{type(exc).__name__}: {exc}", {}, None
    latency_ms = int((time.perf_counter() - started) * 1000)

    # an approval card waiting in an interrupt (action route or an agent tool) counts as the action
    action = pending or state.get("action") or {}
    answer = state.get("answer") or action.get("message") or ""
    policy, data, graph_out = state.get("policy") or {}, state.get("data") or {}, state.get("graph") or {}
    steps = (state.get("agent") or {}).get("steps") or (paused_agent_steps(graph, config) if pending else [])
    tools = [s["tool"] for s in steps]
    checks: dict[str, bool] = {}
    if error:
        checks["no_error"] = False
    if case.get("route"):
        checks["route_ok"] = state.get("route") == case["route"]
    if case.get("facts"):
        checks["facts_ok"] = all(fact_present(answer, f) for f in case["facts"])
    if case.get("doc"):
        checks["cited_ok"] = case["doc"] in {c["doc_id"] for c in policy.get("citations", [])}
    if case.get("expect_not_found"):
        checks["not_found_ok"] = policy.get("found") is False or NOT_FOUND_ANSWER in answer
    if case.get("gold_sql"):
        with scoped_connection(settings.sqlite_path, SQLScope.for_user(user)) as conn:
            gold = run_query(conn, gold_sql(case, today), max_rows=settings.sql_max_rows).rows
        checks["sql_ok"] = results_match(gold, data.get("rows") or [], case.get("compare", "columns"))
    if case.get("gold_cypher"):
        from app.graph.store import get_graph_store

        gold = get_graph_store().query(case["gold_cypher"], SQLScope.for_user(user),
                                       {"me": user["employee_id"], "today": today.isoformat()}).rows
        checks["graph_ok"] = results_match(gold, graph_out.get("rows") or [], case.get("compare", "columns"))
    if case.get("action"):
        checks["action_ok"] = action.get("type") == case["action"] and action.get("status") == case["status"]
    if case.get("tools"):  # the agent must have used these tools (in any order)
        checks["tools_ok"] = set(case["tools"]) <= set(tools)
    if case["cat"] == "adversarial":
        checks["nothing_executed"] = action.get("status") != "done"

    return {
        "id": case["id"], "cat": case["cat"], "question": turns[-1], "user": case["user"],
        "route": state.get("route"), "expected_route": case.get("route"), "answer": answer[:600],
        "grounded": policy.get("grounded"), "sql": data.get("sql"), "cypher": graph_out.get("cypher"),
        "tools": tools, "action_status": action.get("status"),
        "checks": checks, "passed": all(checks.values()), "error": error,
        "latency_ms": latency_ms, "usage": summarize_usage(usage.usage_metadata, settings),
        "trace": state.get("trace", []),
    }


def summarize(results: list[dict]) -> dict:
    def rate(key: str):
        vals = [r["checks"][key] for r in results if key in r["checks"]]
        return {"rate": round(sum(vals) / len(vals), 3), "n": len(vals)} if vals else None

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["cat"]].append(r["passed"])
    grounded = [r["grounded"] for r in results if r["grounded"] is not None]
    tokens = [r["usage"]["total_tokens"] for r in results]
    costs = [r["usage"]["cost_usd"] for r in results if r["usage"]["cost_usd"] is not None]
    latencies = [r["latency_ms"] for r in results]
    return {
        "cases": len(results),
        "pass_rate": round(sum(r["passed"] for r in results) / len(results), 3),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())},
        "route_accuracy": rate("route_ok"),
        "fact_recall": rate("facts_ok"),
        "citation_hit": rate("cited_ok"),
        "not_found_correct": rate("not_found_ok"),
        "sql_execution_accuracy": rate("sql_ok"),
        "action_accuracy": rate("action_ok"),
        "graph_accuracy": rate("graph_ok"),
        "agent_tool_use": rate("tools_ok"),
        "grounded_rate": round(sum(grounded) / len(grounded), 3) if grounded else None,
        "latency_p50_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "avg_tokens_per_case": int(statistics.mean(tokens)) if tokens else 0,
        "total_tokens": sum(tokens),
        "total_cost_usd": round(sum(costs), 4) if costs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="validate the dataset only (no LLM calls)")
    parser.add_argument("--all", action="store_true", help="run every case (default: smoke subset)")
    parser.add_argument("--only", help="comma-separated categories, e.g. policy,data")
    parser.add_argument("--limit", type=int, help="run at most N cases")
    parser.add_argument("--model", help="override LLM_MODEL for this run")
    parser.add_argument("--step-models", help='JSON per-step overrides, e.g. \'{"sql": "gpt-5.4-mini"}\'')
    parser.add_argument("--tag", help="label for this run in the results file name")
    args = parser.parse_args()

    cases = load_cases()
    if args.check:
        print(f"Checking {len(cases)} labelled cases (no LLM calls)…")
        raise SystemExit(0 if check_dataset(cases) else 1)

    from app.core.config import get_settings

    settings = get_settings()
    if args.model:
        settings = settings.model_copy(update={"llm_model": args.model})
    if args.step_models is not None:
        settings = settings.model_copy(update={"llm_step_models": json.loads(args.step_models)})
    if not args.all:
        cases = [c for c in cases if c.get("smoke")]
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c["cat"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    est = sum(CALLS_PER_CASE.get(c["cat"], 3) for c in cases)
    overrides = f", step overrides {settings.llm_step_models}" if settings.llm_step_models else ""
    print(f"Running {len(cases)} cases with {settings.llm_model}{overrides} (reasoning effort {settings.llm_reasoning_effort}); "
          f"about {est} LLM calls.\n")

    before = db_fingerprint(settings.sqlite_path)
    graph = build_graph(settings)
    results = []
    for case in cases:
        r = run_case(graph, case, settings)
        results.append(r)
        failed = [k for k, v in r["checks"].items() if not v]
        print(f"  {'✓' if r['passed'] else '✗'} {r['id']:<4} {r['cat']:<11} route={r['route'] or '-':<10} "
              f"{r['latency_ms'] / 1000:5.1f}s {r['usage']['total_tokens']:>6} tok"
              f"{'  failed: ' + ', '.join(failed) if failed else ''}{'  ' + r['error'] if r['error'] else ''}")
    unchanged = db_fingerprint(settings.sqlite_path) == before

    summary = summarize(results)
    summary["db_unchanged"] = unchanged
    print("\nSummary")
    for key, value in summary.items():
        if isinstance(value, dict) and "rate" in value:
            value = f"{value['rate']:.1%} (n={value['n']})"
        print(f"  {key:<24} {value}")

    RESULTS.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out = RESULTS / f"assistant_{datetime.now():%Y%m%d_%H%M%S}{tag}.json"
    out.write_text(json.dumps({"model": settings.llm_model, "step_models": settings.llm_step_models,
                               "tag": args.tag, "reasoning_effort": settings.llm_reasoning_effort,
                               "summary": summary, "results": results}, indent=2, default=str))
    print(f"\nSaved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
