"""Assistant service: conversations, streaming turns, approvals, feedback, analytics.

A turn runs the LangGraph graph in a worker thread and forwards its progress
events through a queue, which the API turns into Server-Sent Events. The
graph run therefore stays on one thread (LangGraph's context variables are
not safe to resume across threads), and it finishes and saves the reply even
if the browser disconnects mid-answer.
"""

import json
import logging
import queue
import sqlite3
import statistics
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.types import Command
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.assistant.graph import build_assistant_graph, new_turn_input, paused_agent_steps
from app.core.concurrency import thread_safe_singleton
from app.core.config import Settings, get_settings
from app.core.errors import ConflictError, NotFoundError
from app.db.models import ChatMessage, ChatThread, Employee
from app.db.session import SessionLocal
from app.graph.store import get_graph_store
from app.rag import service as rag_service
from app.rag.llm import describe_llm_error, summarize_usage

log = logging.getLogger(__name__)
DEFAULT_TITLE = "New conversation"
PUBLIC_ACTION_KEYS = ("type", "title", "status", "message", "fields", "notes", "record_id")


# --------------------------------------------------------------------------
# Runtime (graph + dependencies), built once
# --------------------------------------------------------------------------


@dataclass
class AssistantRuntime:
    graph: Any
    session_factory: Callable[[], Session]
    settings: Settings


@thread_safe_singleton
def get_checkpointer():
    from langgraph.checkpoint.sqlite import SqliteSaver

    settings = get_settings()
    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(str(settings.checkpoint_db), check_same_thread=False))
    saver.setup()
    return saver


@thread_safe_singleton
def get_runtime() -> AssistantRuntime:
    settings = get_settings()
    graph = build_assistant_graph(
        rag_service.get_models(), rag_service.get_rag_graph(), settings,
        session_factory=SessionLocal, checkpointer=get_checkpointer(),
        policy_search=lambda query: rag_service.search(query, k=4),
        graph_store=get_graph_store(),
    )
    return AssistantRuntime(graph=graph, session_factory=SessionLocal, settings=settings)


def utcnow() -> datetime:
    """Naive UTC, matching SQLite's CURRENT_TIMESTAMP used for created_at columns."""
    return datetime.now(UTC).replace(tzinfo=None)


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _thread_lock(thread_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(thread_id, threading.Lock())


# --------------------------------------------------------------------------
# Identity
# --------------------------------------------------------------------------


def load_user(db: Session, employee_id: int) -> dict:
    """The acting user, as the graph sees it. In production this comes from SSO/JWT."""
    employee = db.get(Employee, employee_id, options=[joinedload(Employee.manager)])
    if employee is None:
        raise NotFoundError(f"Employee {employee_id} not found")
    team_ids: list[int] = []
    if employee.access_role == "manager":
        team_ids = list(db.scalars(select(Employee.employee_id).where(Employee.manager_id == employee_id)))
    return {
        "employee_id": employee.employee_id,
        "name": employee.name,
        "access_role": employee.access_role,
        "department": employee.department,
        "employment_type": employee.employment_type,
        "manager_id": employee.manager_id,
        "manager_name": employee.manager.name if employee.manager else None,
        "team_ids": team_ids,
    }


# --------------------------------------------------------------------------
# Threads and messages
# --------------------------------------------------------------------------


def list_threads(db: Session, employee_id: int) -> list[ChatThread]:
    return list(db.scalars(
        select(ChatThread).where(ChatThread.employee_id == employee_id).order_by(ChatThread.updated_at.desc())
    ))


def create_thread(db: Session, employee_id: int, title: str | None = None) -> ChatThread:
    if db.get(Employee, employee_id) is None:
        raise NotFoundError(f"Employee {employee_id} not found")
    thread = ChatThread(thread_id=uuid.uuid4().hex, employee_id=employee_id, title=title or DEFAULT_TITLE)
    db.add(thread)
    db.commit()
    db.refresh(thread)
    return thread


def get_thread(db: Session, thread_id: str, employee_id: int) -> ChatThread:
    thread = db.get(ChatThread, thread_id)
    if thread is None or thread.employee_id != employee_id:  # don't reveal other users' threads
        raise NotFoundError("Conversation not found")
    return thread


def delete_thread(db: Session, thread_id: str, employee_id: int, checkpointer=None) -> None:
    thread = get_thread(db, thread_id, employee_id)
    db.delete(thread)
    db.commit()
    if checkpointer is not None:
        checkpointer.delete_thread(thread_id)


def list_messages(db: Session, thread_id: str, employee_id: int) -> list[ChatMessage]:
    get_thread(db, thread_id, employee_id)
    return list(db.scalars(
        select(ChatMessage).where(ChatMessage.thread_id == thread_id).order_by(ChatMessage.message_id)
    ))


def set_feedback(db: Session, message_id: int, employee_id: int, rating: int | None, comment: str | None) -> ChatMessage:
    message = db.get(ChatMessage, message_id)
    if message is None or message.role != "assistant":
        raise NotFoundError("Message not found")
    get_thread(db, message.thread_id, employee_id)
    message.feedback = rating
    message.feedback_comment = comment
    db.commit()
    db.refresh(message)
    return message


def message_to_dict(m: ChatMessage) -> dict:
    return {
        "message_id": m.message_id, "thread_id": m.thread_id, "role": m.role, "content": m.content,
        "route": m.route, "payload": m.payload, "latency_ms": m.latency_ms, "input_tokens": m.input_tokens,
        "output_tokens": m.output_tokens, "feedback": m.feedback, "feedback_comment": m.feedback_comment,
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


def _set_action_status(message: ChatMessage, status: str) -> None:
    payload = dict(message.payload or {})
    payload["action"] = {**payload.get("action", {}), "status": status}
    message.payload = payload  # reassign so SQLAlchemy notices the JSON change


def _expire_pending_actions(db: Session, thread_id: str) -> None:
    """A new message starts a new graph run, which abandons any unanswered approval."""
    for m in db.scalars(select(ChatMessage).where(ChatMessage.thread_id == thread_id, ChatMessage.route == "action")):
        if (m.payload or {}).get("action", {}).get("status") == "awaiting_approval":
            _set_action_status(m, "expired")


# --------------------------------------------------------------------------
# Turns (streamed)
# --------------------------------------------------------------------------


def start_turn(db: Session, runtime: AssistantRuntime, thread_id: str, employee_id: int, content: str) -> Iterator[str]:
    """Save the user's message, then stream the assistant's reply as SSE strings."""
    thread = get_thread(db, thread_id, employee_id)
    user = load_user(db, employee_id)
    lock = _thread_lock(thread_id)
    if not lock.acquire(blocking=False):
        raise ConflictError("The assistant is still answering the previous message in this conversation")
    try:
        _expire_pending_actions(db, thread_id)
        message = ChatMessage(thread_id=thread_id, role="user", content=content)
        if thread.title == DEFAULT_TITLE:
            thread.title = content if len(content) <= 60 else content[:57].rstrip() + "…"
        thread.updated_at = utcnow()
        db.add(message)
        db.commit()
        db.refresh(message)
        user_message = message_to_dict(message)
    except Exception:
        lock.release()
        raise
    graph_input = new_turn_input(content, user, date.today())
    return _stream(runtime, thread_id, graph_input, lock, first_event=("user_message", user_message))


def start_resume(db: Session, runtime: AssistantRuntime, thread_id: str, employee_id: int,
                 message_id: int, approved: bool) -> Iterator[str]:
    """Approve or reject a pending action, then stream the result."""
    get_thread(db, thread_id, employee_id)
    message = db.get(ChatMessage, message_id)
    if message is None or message.thread_id != thread_id or message.role != "assistant":
        raise NotFoundError("Message not found")
    if (message.payload or {}).get("action", {}).get("status") != "awaiting_approval":
        raise ConflictError("This request is no longer waiting for approval")
    lock = _thread_lock(thread_id)
    if not lock.acquire(blocking=False):
        raise ConflictError("The assistant is still busy in this conversation")
    try:
        snapshot = runtime.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.interrupts:
            _set_action_status(message, "expired")
            db.commit()
            raise ConflictError("This request has expired; please ask again")
        _set_action_status(message, "approved" if approved else "declined")
        db.commit()
        updated = message_to_dict(message)
    except Exception:
        lock.release()
        raise
    return _stream(runtime, thread_id, Command(resume={"approved": approved}), lock,
                   first_event=("message_updated", updated))


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


_END = object()


def _stream(runtime: AssistantRuntime, thread_id: str, graph_input: Any, lock: threading.Lock,
            first_event: tuple[str, Any]) -> Iterator[str]:
    events: queue.Queue = queue.Queue()

    def worker() -> None:
        try:
            run_graph(runtime, thread_id, graph_input, lambda event, data: events.put((event, data)))
        except Exception as exc:  # never leave the client hanging
            log.exception("Assistant turn failed")
            events.put(("error", {"detail": describe_llm_error(exc)[1]}))
        finally:
            lock.release()
            events.put(_END)

    threading.Thread(target=worker, name=f"assistant-{thread_id[:8]}", daemon=True).start()

    def generate() -> Iterator[str]:
        yield _sse(*first_event)
        while True:
            try:
                item = events.get(timeout=15)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if item is _END:
                yield _sse("done", {})
                return
            yield _sse(*item)

    return generate()


def run_graph(runtime: AssistantRuntime, thread_id: str, graph_input: Any,
              emit: Callable[[str, Any], None]) -> dict:
    """Run (or resume) the graph for one turn, save the assistant message, emit events."""
    usage = UsageMetadataCallbackHandler()
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [usage],
              "run_name": "hr-assistant", "metadata": {"thread_id": thread_id}}
    started = time.perf_counter()
    for mode, chunk in runtime.graph.stream(graph_input, config, stream_mode=["custom", "updates"]):
        if mode == "custom":
            emit("status", chunk)
    snapshot = runtime.graph.get_state(config)
    values = snapshot.values
    # A paused run (action route or an agent tool) carries its approval card in the interrupt.
    pending = snapshot.interrupts[0].value.get("action") if snapshot.interrupts else None
    tokens = summarize_usage(usage.usage_metadata, runtime.settings)
    latency_ms = int((time.perf_counter() - started) * 1000)

    payload = build_payload(values, tokens, pending)
    if pending and values.get("route") == "agent":  # show the steps taken before the approval card
        payload["agent"] = {"steps": paused_agent_steps(runtime.graph, config)}
    content = pending["message"] if pending else (values.get("answer") or "")
    with runtime.session_factory() as db:
        message = ChatMessage(
            thread_id=thread_id, role="assistant", content=content, route=values.get("route"), payload=payload,
            latency_ms=latency_ms, input_tokens=tokens["input_tokens"], output_tokens=tokens["output_tokens"],
        )
        db.add(message)
        thread = db.get(ChatThread, thread_id)
        if thread is not None:
            thread.updated_at = utcnow()
        db.commit()
        db.refresh(message)
        out = message_to_dict(message)
    emit("assistant_message", out)
    return out


def build_payload(values: dict, tokens: dict, pending_action: dict | None = None) -> dict:
    payload: dict = {
        "route": values.get("route"),
        "standalone_question": values.get("standalone_question"),
        "trace": values.get("trace") or [],
        "usage": tokens,
    }
    if values.get("policy"):
        p = values["policy"]
        payload["citations"] = p["citations"]
        payload["policy"] = {"found": p["found"], "grounded": p["grounded"], "attempts": p["attempts"]}
    if values.get("data"):
        d = values["data"]
        payload["data"] = {k: d.get(k) for k in ("sql", "explanation", "columns", "rows", "row_count",
                                                 "truncated", "error", "attempts")}
    if values.get("graph"):
        g = values["graph"]
        payload["graph"] = {k: g.get(k) for k in ("cypher", "explanation", "columns", "rows", "row_count",
                                                  "truncated", "error", "attempts")}
    if values.get("agent"):
        payload["agent"] = {"steps": values["agent"]["steps"]}
    action = pending_action or values.get("action")
    if action:
        payload["action"] = {k: action.get(k) for k in PUBLIC_ACTION_KEYS}
    return payload


# --------------------------------------------------------------------------
# Analytics
# --------------------------------------------------------------------------


def stats(db: Session) -> dict:
    rows = db.execute(
        select(ChatMessage.route, ChatMessage.latency_ms, ChatMessage.input_tokens, ChatMessage.output_tokens,
               ChatMessage.feedback, ChatMessage.payload).where(ChatMessage.role == "assistant")
    ).all()
    latencies = sorted(r.latency_ms for r in rows if r.latency_ms is not None)
    tokens = [(r.input_tokens or 0) + (r.output_tokens or 0) for r in rows]
    policy = [r.payload.get("policy") for r in rows if r.payload and r.payload.get("policy")]
    answered = [p for p in policy if p.get("found")]
    actions = [r.payload["action"]["status"] for r in rows if r.payload and r.payload.get("action")]
    up = sum(1 for r in rows if r.feedback == 1)
    down = sum(1 for r in rows if r.feedback == -1)
    return {
        "conversations": db.scalar(select(func.count()).select_from(ChatThread)) or 0,
        "answers": len(rows),
        "by_route": dict(Counter(r.route or "unknown" for r in rows)),
        "avg_latency_ms": int(statistics.mean(latencies)) if latencies else None,
        "p95_latency_ms": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else None,
        "avg_tokens": int(statistics.mean(tokens)) if tokens else None,
        "policy_answer_rate": round(len(answered) / len(policy), 3) if policy else None,
        "grounded_rate": round(sum(1 for p in answered if p.get("grounded")) / len(answered), 3) if answered else None,
        "actions_completed": sum(1 for s in actions if s == "done"),
        "actions_declined": sum(1 for s in actions if s in ("declined", "expired")),
        "feedback_up": up,
        "feedback_down": down,
        "helpful_rate": round(up / (up + down), 3) if up + down else None,
    }
