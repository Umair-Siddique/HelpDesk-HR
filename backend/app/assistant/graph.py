"""The main assistant graph (LangGraph).

                       ┌─ policy ──► Agentic RAG subgraph (retrieve, grade, generate, verify) ─┐
                       ├─ data ────► Text-to-SQL agent (scoped, read-only, self-correcting) ───┤
  START ─► route ──────┼─ both ────► policy ‖ data in parallel ─────────────────────────────────┼─► compose ─► END
   (LLM; greetings     ├─ action ──► prepare ─► confirm ⏸ (human approval) ─► execute ─────────┤
    skip the LLM)      └─ smalltalk / off_topic (fixed replies, no LLM) ─────────────────────────┘

- route:   one structured LLM call: picks the capability, rewrites the message as a
           standalone question (memory) and writes the policy search queries, so
           the RAG subgraph can skip its own planning call.
- confirm: `interrupt()` pauses the graph; the checkpointer stores it until the
           employee clicks Approve/Reject, then the graph resumes from here.
- compose: produces the reply and appends it to the conversation memory.

Conversation memory = the `messages` channel, persisted per thread by the
checkpointer (SQLite). Per-turn fields are reset by the service on each new turn.
"""

import re
from datetime import date
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from app.assistant.actions import execute_action, prepare_action
from app.assistant.prompts import (
    ACTION_PROMPT,
    DATA_ANSWER_PROMPT,
    MERGE_PROMPT,
    OFF_TOPIC_ANSWER,
    ROUTER_PROMPT,
    SMALLTALK_ANSWER,
    SQL_PROMPT,
    SQL_RETRY_FEEDBACK,
    SQL_SCHEMA,
    ActionRequest,
    DataAnswer,
    MergedAnswer,
    RouteDecision,
    SQLQuery,
)
from app.assistant.sql_guard import QueryResult, SQLScope, run_query, scoped_connection
from app.core.config import Settings
from app.core.errors import DomainError
from app.rag.agent import build_citations

GREETING = re.compile(
    r"^\s*(hi+|hello|hey|hiya|good (morning|afternoon|evening)|what can you do\??|help)\s*(there)?[\s!.,:)]*$", re.I
)
THANKS = re.compile(r"^\s*(thanks|thank you|thx|ty|cheers)( (so|very) much| a lot)?[\s!.,:)]*$", re.I)


def reset_or_append(left: list | None, right: list | None) -> list:
    """Trace reducer: parallel branches append; a new turn sends None to reset."""
    if right is None:
        return []
    return (left or []) + right


class AssistantState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # conversation memory (checkpointed)
    user: dict  # identity from the session, never from the LLM
    today: str
    route: str | None
    standalone_question: str | None
    policy_question: str | None  # "both" route: the policy part only, for the RAG branch
    data_question: str | None  # "both" route: the user's-records part only, for the SQL branch
    search_queries: list[str]
    policy: dict | None
    data: dict | None
    action: dict | None
    answer: str | None
    trace: Annotated[list[dict], reset_or_append]


def new_turn_input(message: str, user: dict, today: date) -> dict:
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=message)],
        "user": user,
        "today": today.isoformat(),
        "route": None,
        "standalone_question": None,
        "policy_question": None,
        "data_question": None,
        "search_queries": [],
        "policy": None,
        "data": None,
        "action": None,
        "answer": None,
        "trace": None,
    }


def history_text(messages: list[AnyMessage], limit: int) -> str:
    prior = messages[:-1][-limit:] if limit else []
    if not prior:
        return "(none)"
    return "\n".join(f"{'user' if m.type == 'human' else 'assistant'}: {str(m.content)[:400]}" for m in prior)


def format_table(result: QueryResult, limit: int) -> str:
    def cell(v) -> str:
        return "" if v is None else str(v)[:60]

    lines = [" | ".join(result.columns)]
    lines += [" | ".join(cell(v) for v in row) for row in result.rows[:limit]]
    return "\n".join(lines)


def _rag_status(node: str, update: dict, verify_enabled: bool) -> str | None:
    if node == "retrieve":
        return "Reading the most relevant policy passages…"
    if node == "grade":
        return "Writing the answer…" if update.get("sufficient") else "Not enough found, searching again…"
    if node == "generate":
        return "Checking the answer against the sources…" if verify_enabled and update.get("found") else None
    if node == "verify" and update.get("grounded") is False:
        return "Removing unsupported claims…"
    return None


def build_assistant_graph(
    llm: BaseChatModel,
    rag_graph,
    settings: Settings,
    *,
    session_factory,
    checkpointer=None,
    sql_db_path=None,
):
    router_llm = llm.with_structured_output(RouteDecision)
    sql_llm = llm.with_structured_output(SQLQuery)
    data_llm = llm.with_structured_output(DataAnswer)
    merge_llm = llm.with_structured_output(MergedAnswer)
    action_llm = llm.with_structured_output(ActionRequest)
    db_path = sql_db_path or settings.sqlite_path

    def emit(step: str, label: str, **extra) -> None:
        get_stream_writer()({"step": step, "label": label, **extra})

    # ---------------- route ----------------
    def route(state: AssistantState) -> dict:
        message = str(state["messages"][-1].content).strip()
        user = state["user"]
        if THANKS.match(message):
            return {"route": "smalltalk", "standalone_question": message, "search_queries": [],
                    "answer": "You're welcome! Is there anything else I can help you with?",
                    "trace": [{"step": "route", "route": "smalltalk", "llm": False}]}
        if GREETING.match(message):
            return {"route": "smalltalk", "standalone_question": message, "search_queries": [],
                    "trace": [{"step": "route", "route": "smalltalk", "llm": False}]}

        emit("route", "Understanding your question…")
        decision: RouteDecision = router_llm.invoke(ROUTER_PROMPT.format(
            name=user["name"], access_role=user["access_role"], department=user.get("department") or "-",
            history=history_text(state["messages"], settings.history_messages), message=message,
        ))
        queries = [q.strip() for q in decision.search_queries if q.strip()][:3]
        if decision.route in ("policy", "both") and not queries:
            queries = [decision.standalone_question]
        both = decision.route == "both"
        policy_question = (decision.policy_question or "").strip() if both else ""
        data_question = (decision.data_question or "").strip() if both else ""
        return {
            "route": decision.route,
            "standalone_question": decision.standalone_question or message,
            "policy_question": policy_question or None,
            "data_question": data_question or None,
            "search_queries": queries if decision.route in ("policy", "both") else [],
            "trace": [{"step": "route", "route": decision.route, "llm": True,
                       "standalone_question": decision.standalone_question,
                       "policy_question": policy_question or None, "data_question": data_question or None,
                       "search_queries": queries}],
        }

    def after_route(state: AssistantState) -> list[str]:
        r = state["route"]
        if r == "both":
            return ["policy", "data"]
        if r in ("policy", "data"):
            return [r]
        if r == "action":
            return ["action_prepare"]
        return ["compose"]

    # ---------------- policy: Agentic RAG subgraph ----------------
    def policy(state: AssistantState) -> dict:
        emit("policy", "Searching HR policies…")
        # For "both", ask RAG only the policy part: personal data comes from the SQL branch,
        # and a grader shown "how many days do I have left" would rightly say the policies can't answer it.
        question = state.get("policy_question") or state["standalone_question"]
        rag_input = {"question": question, "history": [], "trace": []}
        if state.get("search_queries"):
            rag_input.update(standalone_question=question, search_queries=state["search_queries"], attempts=1)
        final: dict = {}
        for mode, chunk in rag_graph.stream(rag_input, stream_mode=["updates", "values"]):
            if mode == "values":
                final = chunk
                continue
            for node, update in chunk.items():
                label = _rag_status(node, update or {}, settings.rag_verify)
                if label:
                    emit(f"rag.{node}", label)
        answer = final.get("answer", "")
        if final.get("grounded") is False:  # still unsupported after one rewrite: say so
            answer += ("\n\n> ⚠️ Parts of this answer could not be verified against the policy text. "
                       "Please check the cited sections or contact HR.")
        result = {
            "answer": answer,
            "found": final.get("found", False),
            "grounded": final.get("grounded"),
            "citations": build_citations(final),
            "attempts": final.get("attempts", 0),
        }
        return {"policy": result,
                "trace": [{"step": "policy", "attempts": result["attempts"], "found": result["found"],
                           "grounded": result["grounded"], "rag": final.get("trace", [])}]}

    # ---------------- data: Text-to-SQL agent ----------------
    def data(state: AssistantState) -> dict:
        emit("data", "Querying the HR database…")
        user = state["user"]
        scope = SQLScope.for_user(user)
        question = state.get("data_question") or state["standalone_question"]  # "both": records part only
        today = date.fromisoformat(state["today"])
        feedback, explanation = "", ""
        last_sql, error, result = None, None, None
        attempts_log: list[dict] = []

        with scoped_connection(db_path, scope) as conn:
            for attempt in range(1, settings.sql_max_attempts + 1):
                out: SQLQuery = sql_llm.invoke(SQL_PROMPT.format(
                    schema=SQL_SCHEMA, name=user["name"], employee_id=user["employee_id"],
                    access_role=user["access_role"], scope=scope.describe(user), today=today.isoformat(),
                    year=today.year, feedback=feedback, question=question,
                ))
                explanation = out.explanation
                if not out.sql:
                    attempts_log.append({"attempt": attempt, "sql": None, "explanation": explanation})
                    break
                last_sql = out.sql
                emit("sql", "Running the query…" if attempt == 1 else "Fixing the query and retrying…", sql=out.sql)
                try:
                    result = run_query(conn, out.sql, max_rows=settings.sql_max_rows,
                                       timeout_s=settings.sql_timeout_seconds)
                    error = None
                    attempts_log.append({"attempt": attempt, "sql": result.sql, "rows": result.row_count,
                                         "ms": result.elapsed_ms})
                    break
                except DomainError as exc:
                    error = exc.message
                    attempts_log.append({"attempt": attempt, "sql": out.sql, "error": error})
                    feedback = SQL_RETRY_FEEDBACK.format(sql=out.sql, error=error)

        trace = [{"step": "data", "scope": scope.access_role, "attempts": attempts_log}]
        if result is None:
            answer = (f"I couldn't get that from the HR database: {error}" if error
                      else f"I can't answer that from the HR database. {explanation}")
            return {"data": {"answer": answer, "sql": last_sql, "explanation": explanation, "columns": [],
                             "rows": [], "row_count": 0, "truncated": False, "error": error,
                             "attempts": len(attempts_log)},
                    "trace": trace}

        if result.row_count == 0:
            answer = "I didn't find any matching records."  # no LLM call needed
        else:
            emit("summarise", "Summarising the results…")
            shown = f", first {settings.sql_rows_for_llm} shown" if result.row_count > settings.sql_rows_for_llm else ""
            answer = data_llm.invoke(DATA_ANSWER_PROMPT.format(
                question=question, row_count=result.row_count, shown=shown,
                table=format_table(result, settings.sql_rows_for_llm),
            )).answer
        return {"data": {**result.to_dict(), "answer": answer, "explanation": explanation, "error": None,
                         "attempts": len(attempts_log)},
                "trace": trace}

    # ---------------- action: human-in-the-loop ----------------
    def action_prepare(state: AssistantState) -> dict:
        emit("action", "Preparing your request…")
        today = date.fromisoformat(state["today"])
        req: ActionRequest = action_llm.invoke(ACTION_PROMPT.format(
            today_long=today.strftime("%A, %d %B %Y"), question=state["standalone_question"],
        ))
        with session_factory() as db:
            action = prepare_action(db, state["user"], req, today)
        return {"action": action,
                "trace": [{"step": "action", "extracted": req.model_dump(exclude_none=True),
                           "status": action["status"]}]}

    def after_prepare(state: AssistantState) -> str:
        return "confirm" if state["action"]["status"] == "awaiting_approval" else "compose"

    def confirm(state: AssistantState) -> dict:
        # Pauses the run. Everything above this line must be side-effect free,
        # because the node re-runs from the top when the graph resumes.
        decision = interrupt({"type": "approval", "action": state["action"]})
        approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
        return {"action": {**state["action"], "status": "approved" if approved else "declined"},
                "trace": [{"step": "confirm", "approved": approved}]}

    def execute(state: AssistantState) -> dict:
        action = state["action"]
        if action["status"] != "approved":
            return {"action": {**action, "message": "No problem, I haven't submitted anything."}}
        emit("execute", "Saving your request…")
        try:
            with session_factory() as db:
                result = execute_action(db, state["user"], action, date.fromisoformat(state["today"]))
        except DomainError as exc:
            return {"action": {**action, "status": "failed", "message": f"The request could not be saved: {exc.message}."},
                    "trace": [{"step": "execute", "ok": False, "error": exc.message}]}
        return {"action": {**action, "status": "done", "message": result["message"], "record_id": result["record_id"]},
                "trace": [{"step": "execute", "ok": True, "record_id": result["record_id"]}]}

    # ---------------- compose ----------------
    def compose(state: AssistantState) -> dict:
        route_name, user = state["route"], state["user"]
        if route_name == "smalltalk":
            is_lead = user["access_role"] in ("manager", "hr")
            answer = state.get("answer") or SMALLTALK_ANSWER.format(
                first_name=user["name"].split()[0],
                team_hint=" and your team's records" if is_lead else "",
                approve_hint="; you can also approve or reject leave requests" if is_lead else "",
            )
        elif route_name == "off_topic":
            answer = OFF_TOPIC_ANSWER
        elif route_name == "action":
            answer = state["action"]["message"]
        elif route_name == "policy":
            answer = state["policy"]["answer"]
        elif route_name == "data":
            answer = state["data"]["answer"]
        else:  # both
            answer = merge(state)
        return {"answer": answer, "messages": [AIMessage(content=answer)]}

    def merge(state: AssistantState) -> str:
        pol, dat = state["policy"], state["data"]
        if not pol["found"]:  # nothing in the policies: answer from the records only
            return dat["answer"]
        if dat.get("error") or not dat.get("rows"):  # no records: the policy answer stands alone
            return f"{pol['answer']}\n\n{dat['answer']}"
        emit("compose", "Combining policy and your records…")
        try:
            return merge_llm.invoke(MERGE_PROMPT.format(
                question=state["standalone_question"], policy_answer=pol["answer"], data_answer=dat["answer"],
            )).answer
        except Exception:  # the two partial answers are still correct on their own
            return f"{dat['answer']}\n\n{pol['answer']}"

    graph = StateGraph(AssistantState)
    graph.add_node("route", route)
    graph.add_node("policy", policy)
    graph.add_node("data", data)
    graph.add_node("action_prepare", action_prepare)
    graph.add_node("confirm", confirm)
    graph.add_node("execute", execute)
    graph.add_node("compose", compose)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, ["policy", "data", "action_prepare", "compose"])
    graph.add_edge("policy", "compose")
    graph.add_edge("data", "compose")
    graph.add_conditional_edges("action_prepare", after_prepare, ["confirm", "compose"])
    graph.add_edge("confirm", "execute")
    graph.add_edge("execute", "compose")
    graph.add_edge("compose", END)
    return graph.compile(checkpointer=checkpointer)
