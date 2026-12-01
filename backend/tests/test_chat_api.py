"""Chat API tests: SSE streaming, approvals over HTTP, ownership, feedback, analytics.
The assistant runtime is swapped for one driven by the scripted LLM (no tokens)."""

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.api.routes import chat as chat_routes
from app.assistant.graph import build_assistant_graph
from app.assistant.prompts import ActionRequest, RouteDecision
from app.assistant.service import AssistantRuntime
from app.db.models import ExpenseClaim
from app.main import app
from app.rag.agent import Answer, Grade, Groundedness, build_rag_graph
from app.rag.retriever import HybridRetriever
from tests.fakes import FakeToolModel, ScriptedLLM, StepModels, tool_call

ME, OTHER = 20, 21


def expense_request() -> ActionRequest:
    return ActionRequest(action="submit_expense", leave_type=None, start_date=None, end_date=None, reason=None,
                         category="travel", amount=1500, expense_date=None, description="Cab to client site",
                         request_id=None, decision=None)


@pytest.fixture()
def install(client, db_factory, settings, index):
    index.ingest()
    retriever = HybridRetriever(index, settings)

    def _install(script: dict, agent_messages=None) -> ScriptedLLM:
        llm = ScriptedLLM(script)
        saver = InMemorySaver()
        models = StepModels(llm, agent=FakeToolModel(messages=iter(agent_messages))) if agent_messages else llm
        graph = build_assistant_graph(models, build_rag_graph(llm, retriever, settings), settings,
                                      session_factory=db_factory, checkpointer=saver,
                                      sql_db_path=Path("unused.db"))
        runtime = AssistantRuntime(graph=graph, session_factory=db_factory, settings=settings)
        app.dependency_overrides[chat_routes.get_runtime] = lambda: runtime
        app.dependency_overrides[chat_routes.get_checkpointer] = lambda: saver
        return llm

    return _install


def sse(response) -> list[tuple[str, dict]]:
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln and not ln.startswith(":")]
        if lines:
            event = next(ln[7:] for ln in lines if ln.startswith("event: "))
            events.append((event, json.loads(next(ln[6:] for ln in lines if ln.startswith("data: ")))))
    return events


def new_thread(client, employee_id=ME) -> str:
    r = client.post("/api/chat/threads", json={"employee_id": employee_id})
    assert r.status_code == 201
    return r.json()["thread_id"]


def send(client, thread_id, content, employee_id=ME):
    return client.post(f"/api/chat/threads/{thread_id}/messages", json={"employee_id": employee_id, "content": content})


def test_threads_are_private_to_their_owner(client, install):
    install({})
    thread_id = new_thread(client)
    assert [t["thread_id"] for t in client.get("/api/chat/threads", params={"employee_id": ME}).json()] == [thread_id]
    assert client.get(f"/api/chat/threads/{thread_id}/messages", params={"employee_id": OTHER}).status_code == 404
    assert send(client, thread_id, "hi", employee_id=OTHER).status_code == 404
    assert client.delete(f"/api/chat/threads/{thread_id}", params={"employee_id": ME}).status_code == 204
    assert client.get("/api/chat/threads", params={"employee_id": ME}).json() == []


def test_message_streams_progress_and_saves_cited_answer(client, install):
    install({
        RouteDecision: [RouteDecision(route="policy", standalone_question="How many sick days?",
                                      search_queries=["sick leave days"])],
        Grade: [Grade(relevant_ids=[1], sufficient=True, missing_info="")],
        Answer: [Answer(answer="10 days [1].", cited_ids=[1], found=True)],
        Groundedness: [Groundedness(grounded=True, unsupported_claims=[])],
    })
    thread_id = new_thread(client)
    events = sse(send(client, thread_id, "How many sick days do I get?"))
    names = [e for e, _ in events]
    assert names[0] == "user_message" and names[-2:] == ["assistant_message", "done"]
    assert "status" in names
    reply = events[-2][1]
    assert reply["content"] == "10 days [1]." and reply["route"] == "policy"
    assert reply["payload"]["citations"][0]["doc_id"]

    history = client.get(f"/api/chat/threads/{thread_id}/messages", params={"employee_id": ME}).json()
    assert [m["role"] for m in history] == ["user", "assistant"]
    thread = client.get("/api/chat/threads", params={"employee_id": ME}).json()[0]
    assert thread["title"] == "How many sick days do I get?"


def test_action_needs_approval_over_http(client, install, db_factory):
    install({
        RouteDecision: [RouteDecision(route="action", standalone_question="Submit a travel claim of 1500",
                                      search_queries=[])],
        ActionRequest: [expense_request()],
    })
    thread_id = new_thread(client)
    card = sse(send(client, thread_id, "claim 1500 for a cab to the client site"))[-2][1]
    assert card["payload"]["action"]["status"] == "awaiting_approval"
    with db_factory() as db:
        before = db.query(ExpenseClaim).filter_by(employee_id=ME).count()

    events = sse(client.post(f"/api/chat/threads/{thread_id}/resume",
                             json={"employee_id": ME, "message_id": card["message_id"], "approved": True}))
    assert events[0][0] == "message_updated" and events[0][1]["payload"]["action"]["status"] == "approved"
    result = events[-2][1]
    assert result["payload"]["action"]["status"] == "done" and "Expense claim" in result["content"]
    with db_factory() as db:
        assert db.query(ExpenseClaim).filter_by(employee_id=ME).count() == before + 1

    again = client.post(f"/api/chat/threads/{thread_id}/resume",
                        json={"employee_id": ME, "message_id": card["message_id"], "approved": True})
    assert again.status_code == 409  # cannot approve twice


def test_new_message_expires_unanswered_approval(client, install):
    install({
        RouteDecision: [RouteDecision(route="action", standalone_question="Submit a claim", search_queries=[])],
        ActionRequest: [expense_request()],
    })
    thread_id = new_thread(client)
    card = sse(send(client, thread_id, "claim 1500 for a cab"))[-2][1]
    sse(send(client, thread_id, "hello"))  # greeting: answered without the LLM
    history = client.get(f"/api/chat/threads/{thread_id}/messages", params={"employee_id": ME}).json()
    assert history[1]["payload"]["action"]["status"] == "expired"
    r = client.post(f"/api/chat/threads/{thread_id}/resume",
                    json={"employee_id": ME, "message_id": card["message_id"], "approved": True})
    assert r.status_code == 409


def test_feedback_feeds_analytics(client, install):
    install({})
    thread_id = new_thread(client)
    reply = sse(send(client, thread_id, "hi"))[-2][1]
    r = client.post(f"/api/chat/messages/{reply['message_id']}/feedback", json={"employee_id": ME, "rating": 1})
    assert r.status_code == 200 and r.json()["feedback"] == 1
    assert client.post(f"/api/chat/messages/{reply['message_id']}/feedback",
                       json={"employee_id": OTHER, "rating": -1}).status_code == 404
    stats = client.get("/api/chat/stats").json()
    assert stats["answers"] == 1 and stats["by_route"] == {"smalltalk": 1} and stats["helpful_rate"] == 1.0


def test_agent_approval_over_http(client, install, db_factory):
    from langchain_core.messages import AIMessage

    install({RouteDecision: [RouteDecision(route="agent", standalone_question="Claim my cab", search_queries=[])]},
            agent_messages=[tool_call("submit_expense_claim", "c1", category="travel", amount=900,
                                      description="Cab to client"),
                            AIMessage(content="Your claim is submitted.")])
    thread_id = new_thread(client)
    card = sse(send(client, thread_id, "check and claim my 900 cab fare"))[-2][1]
    assert card["route"] == "agent" and card["payload"]["action"]["status"] == "awaiting_approval"
    events = sse(client.post(f"/api/chat/threads/{thread_id}/resume",
                             json={"employee_id": ME, "message_id": card["message_id"], "approved": True}))
    result = events[-2][1]
    assert result["content"] == "Your claim is submitted."
    assert result["payload"]["action"]["status"] == "done"
    assert [s["tool"] for s in result["payload"]["agent"]["steps"]] == ["submit_expense_claim"]
