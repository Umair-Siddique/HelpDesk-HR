"""Main assistant graph tests: routing, RAG + SQL branches, approvals, memory.

All LLM calls are scripted (tests/fakes.py), so these run offline and cost no tokens.
"""

from datetime import date

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from sqlalchemy import select

from app.assistant.graph import build_assistant_graph, new_turn_input
from app.assistant.prompts import ActionRequest, DataAnswer, MergedAnswer, RouteDecision, SQLQuery
from app.assistant.service import load_user
from app.db.models import Employee, LeaveRequest
from app.rag.agent import Answer, Grade, Groundedness, QueryPlan
from app.rag.retriever import HybridRetriever
from app.services.leave import get_balances
from tests.fakes import ScriptedLLM

TODAY = date(2026, 11, 20)  # the seed's reference date
DEC_1, DEC_2 = date(2026, 12, 1), date(2026, 12, 2)  # Tue + Wed, no holidays


def leave_request(**overrides) -> ActionRequest:
    fields = dict(action="apply_leave", leave_type="ANNUAL", start_date=DEC_1.isoformat(), end_date=DEC_2.isoformat(),
                  reason="Family function", category=None, amount=None, expense_date=None, description=None,
                  request_id=None, decision=None)
    return ActionRequest(**{**fields, **overrides})


def rag_script(answer="You get 10 days of sick leave [1].") -> dict:
    return {
        Grade: [Grade(relevant_ids=[1], sufficient=True, missing_info="")],
        Answer: [Answer(answer=answer, cited_ids=[1], found=True)],
        Groundedness: [Groundedness(grounded=True, unsupported_claims=[])],
    }


@pytest.fixture()
def env(settings, index, seeded_db_file):
    db_path, factory = seeded_db_file
    index.ingest()
    retriever = HybridRetriever(index, settings)

    def build(script: dict):
        from app.rag.agent import build_rag_graph

        llm = ScriptedLLM(script)
        graph = build_assistant_graph(llm, build_rag_graph(llm, retriever, settings), settings,
                                      session_factory=factory, checkpointer=InMemorySaver(), sql_db_path=db_path)
        return graph, llm

    def user(employee_id: int) -> dict:
        with factory() as db:
            return load_user(db, employee_id)

    def free_employee() -> dict:
        """An employee with >= 2 annual leave days and nothing booked on Dec 1-2."""
        with factory() as db:
            for emp in db.scalars(select(Employee).where(Employee.access_role == "employee")):
                annual = next(b for b in get_balances(db, emp.employee_id, 2026) if b["leave_type_code"] == "ANNUAL")
                overlap = db.scalar(select(LeaveRequest.leave_request_id).where(
                    LeaveRequest.employee_id == emp.employee_id, LeaveRequest.status.in_(("pending", "approved")),
                    LeaveRequest.start_date <= DEC_2, LeaveRequest.end_date >= DEC_1))
                if annual["available_days"] >= 2 and overlap is None:
                    return load_user(db, emp.employee_id)
        pytest.skip("no suitable employee in seed data")

    env = type("Env", (), {})()
    env.build, env.user, env.free_employee, env.factory = build, user, free_employee, factory
    return env


def run(graph, message, user, thread="t1"):
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(new_turn_input(message, user, TODAY), config)
    return graph.get_state(config)


# ---- routing ----


def test_greeting_is_answered_without_any_llm_call(env):
    graph, llm = env.build({})
    state = run(graph, "hi", env.user(20))
    assert state.values["route"] == "smalltalk"
    assert env.user(20)["name"].split()[0] in state.values["answer"]
    assert sum(llm.calls.values()) == 0


def test_off_topic_gets_fixed_reply(env):
    graph, llm = env.build({RouteDecision: [RouteDecision(route="off_topic", standalone_question="Best pizza?",
                                                          search_queries=[])]})
    state = run(graph, "best pizza in town?", env.user(20))
    assert "only help with HR topics" in state.values["answer"]
    assert dict(llm.calls) == {"RouteDecision": 1}


# ---- policy branch (Agentic RAG) ----


def test_policy_route_reuses_router_queries_and_skips_planning(env):
    graph, llm = env.build({
        RouteDecision: [RouteDecision(route="policy", standalone_question="How many sick days do I get?",
                                      search_queries=["sick leave days"])],
        **rag_script(),
    })
    state = run(graph, "how many sick days?", env.user(20))
    v = state.values
    assert v["answer"] == "You get 10 days of sick leave [1]."
    assert v["policy"]["grounded"] is True and v["policy"]["citations"][0]["doc_id"]
    assert llm.calls["QueryPlan"] == 0  # router already planned the search
    assert [m.type for m in v["messages"]] == ["human", "ai"]


# ---- data branch (Text-to-SQL) ----


def test_data_route_retries_blocked_sql_and_stays_in_scope(env):
    me = env.user(20)
    graph, llm = env.build({
        RouteDecision: [RouteDecision(route="data", standalone_question="Whose leave requests exist?",
                                      search_queries=[])],
        SQLQuery: [SQLQuery(sql="SELECT DISTINCT employee_id FROM main.LeaveRequest", explanation="bypass"),
                   SQLQuery(sql="SELECT DISTINCT employee_id FROM LeaveRequest", explanation="fixed")],
        DataAnswer: [DataAnswer(answer="Only your own requests.")],
    })
    data = run(graph, "show everyone's leave", me).values["data"]
    assert data["attempts"] == 2 and data["error"] is None
    assert data["rows"] == [[20]]  # row-level security: only the user's own rows
    assert "Query was blocked" in llm.prompts["SQLQuery"][1]  # error fed back for self-correction
    assert "employee_id = 20" in llm.prompts["SQLQuery"][0]


def test_data_route_with_no_rows_skips_summary_call(env):
    graph, llm = env.build({
        RouteDecision: [RouteDecision(route="data", standalone_question="My rejected claims?", search_queries=[])],
        SQLQuery: [SQLQuery(sql="SELECT * FROM ExpenseClaim WHERE amount < 0", explanation="none")],
    })
    data = run(graph, "my rejected claims", env.user(20)).values["data"]
    assert data["answer"] == "I didn't find any matching records."
    assert llm.calls["DataAnswer"] == 0


def test_both_route_runs_policy_and_sql_in_parallel_then_merges(env):
    graph, llm = env.build({
        RouteDecision: [RouteDecision(route="both", standalone_question="How many annual leave days do I have left "
                                      "and how many can I carry forward?",
                                      policy_question="How many unused annual leave days can be carried forward?",
                                      data_question="How many annual leave days do I have left?",
                                      search_queries=["carry forward annual leave"])],
        **rag_script("Up to 10 days can be carried forward [1]."),
        SQLQuery: [SQLQuery(sql="SELECT entitled_days - used_days AS left FROM LeaveBalance WHERE leave_type_id = 1",
                            explanation="balance")],
        DataAnswer: [DataAnswer(answer="You have 12 days left.")],
        MergedAnswer: [MergedAnswer(answer="You have 12 days left; up to 10 can be carried forward [1].")],
    })
    v = run(graph, "can I carry forward my leave?", env.user(20)).values
    assert v["answer"] == "You have 12 days left; up to 10 can be carried forward [1]."
    assert v["policy"]["citations"] and v["data"]["rows"]
    steps = [t["step"] for t in v["trace"]]
    assert {"policy", "data"} <= set(steps)
    # RAG is asked only the policy part; the personal part goes to SQL
    assert "can be carried forward?" in llm.prompts["Grade"][0]
    assert "do I have left" not in llm.prompts["Grade"][0]
    assert "Question: How many annual leave days do I have left?" in llm.prompts["SQLQuery"][0]
    assert "carry forward?" not in llm.prompts["SQLQuery"][0]


def test_both_route_drops_not_found_policy_part(env):
    graph, llm = env.build({
        RouteDecision: [RouteDecision(route="both", standalone_question="My leave left and the pet policy?",
                                      policy_question="Can pets come to the office?", search_queries=["pets"])],
        Grade: [Grade(relevant_ids=[], sufficient=False, missing_info="pets")] * 2,  # both attempts find nothing
        QueryPlan: [QueryPlan(standalone_question="Pets?", search_queries=["pet policy"])],
        SQLQuery: [SQLQuery(sql="SELECT used_days FROM LeaveBalance WHERE leave_type_id = 1", explanation="used")],
        DataAnswer: [DataAnswer(answer="You have used 3 days.")],
    })
    v = run(graph, "leave left and pets?", env.user(20)).values
    assert v["answer"] == "You have used 3 days."  # no "couldn't find this in the policies" tacked on
    assert llm.calls["MergedAnswer"] == 0


def test_unverified_policy_answer_carries_a_warning(env):
    graph, _ = env.build({
        RouteDecision: [RouteDecision(route="policy", standalone_question="Sick days?", search_queries=["sick"])],
        Grade: [Grade(relevant_ids=[1], sufficient=True, missing_info="")],
        Answer: [Answer(answer="12 days [1].", cited_ids=[1], found=True)] * 2,
        Groundedness: [Groundedness(grounded=False, unsupported_claims=["12 days"])] * 2,
    })
    v = run(graph, "sick days?", env.user(20)).values
    assert v["policy"]["grounded"] is False
    assert "could not be verified" in v["answer"]


# ---- actions with human approval ----


def test_leave_action_pauses_for_approval_then_creates_request(env):
    me = env.free_employee()
    graph, llm = env.build({
        RouteDecision: [RouteDecision(route="action", standalone_question="Apply annual leave Dec 1-2",
                                      search_queries=[])],
        ActionRequest: [leave_request()],
    })
    paused = run(graph, "apply annual leave on 1st and 2nd Dec", me)
    action = paused.values["action"]
    assert paused.next == ("confirm",) and paused.interrupts
    assert action["status"] == "awaiting_approval"
    assert {"label": "Working days", "value": "2"} in action["fields"]
    with env.factory() as db:  # nothing written before approval
        assert db.scalar(select(LeaveRequest).where(LeaveRequest.employee_id == me["employee_id"],
                                                    LeaveRequest.start_date == DEC_1)) is None

    config = {"configurable": {"thread_id": "t1"}}
    graph.invoke(Command(resume={"approved": True}), config)
    done = graph.get_state(config).values
    assert done["action"]["status"] == "done"
    with env.factory() as db:
        created = db.get(LeaveRequest, done["action"]["record_id"])
        assert created.employee_id == me["employee_id"] and created.days == 2 and created.status == "pending"


def test_declined_action_writes_nothing(env):
    me = env.free_employee()
    graph, _ = env.build({
        RouteDecision: [RouteDecision(route="action", standalone_question="Apply leave", search_queries=[])],
        ActionRequest: [leave_request()],
    })
    run(graph, "apply leave dec 1-2", me)
    config = {"configurable": {"thread_id": "t1"}}
    graph.invoke(Command(resume={"approved": False}), config)
    assert graph.get_state(config).values["action"]["status"] == "declined"
    with env.factory() as db:
        assert db.scalar(select(LeaveRequest).where(LeaveRequest.employee_id == me["employee_id"],
                                                    LeaveRequest.start_date == DEC_1)) is None


def test_missing_details_are_asked_for_without_pausing(env):
    graph, _ = env.build({
        RouteDecision: [RouteDecision(route="action", standalone_question="Apply for leave", search_queries=[])],
        ActionRequest: [leave_request(leave_type=None, start_date=None, end_date=None)],
    })
    state = run(graph, "I want to apply for leave", env.user(20))
    assert not state.interrupts
    assert state.values["action"]["status"] == "needs_info"
    assert "leave type" in state.values["answer"] and "dates" in state.values["answer"]


def test_policy_rule_violation_is_explained_not_submitted(env):
    graph, _ = env.build({
        RouteDecision: [RouteDecision(route="action", standalone_question="Annual leave tomorrow",
                                      search_queries=[])],
        ActionRequest: [leave_request(start_date="2026-11-21", end_date="2026-11-23")],
    })
    state = run(graph, "annual leave from tomorrow", env.free_employee())
    assert state.values["action"]["status"] == "invalid"
    assert "3 days in advance" in state.values["answer"]


def test_employee_cannot_approve_leave(env):
    graph, _ = env.build({
        RouteDecision: [RouteDecision(route="action", standalone_question="Approve request 5", search_queries=[])],
        ActionRequest: [leave_request(action="decide_leave", request_id=5, decision="approve", leave_type=None)],
    })
    state = run(graph, "approve leave request 5", env.user(20))
    assert state.values["action"]["status"] == "invalid"
    assert "only managers and HR" in state.values["answer"]


# ---- memory ----


def test_memory_carries_history_and_resets_turn_fields(env):
    me = env.user(20)
    graph, llm = env.build({
        RouteDecision: [
            RouteDecision(route="data", standalone_question="How many expense claims do I have?", search_queries=[]),
            RouteDecision(route="policy", standalone_question="What is the claim deadline?",
                          search_queries=["expense claim deadline"]),
        ],
        SQLQuery: [SQLQuery(sql="SELECT COUNT(*) AS claims FROM ExpenseClaim", explanation="count")],
        DataAnswer: [DataAnswer(answer="You have 2 expense claims.")],
        **rag_script("Submit claims within 30 days [1]."),
    })
    run(graph, "how many expense claims do I have?", me)
    second = run(graph, "and what's the deadline to submit one?", me).values

    assert "You have 2 expense claims." in llm.prompts["RouteDecision"][1]  # previous turn is in the context
    assert [m.type for m in second["messages"]] == ["human", "ai", "human", "ai"]
    assert second["data"] is None  # per-turn fields were reset
    assert [t["step"] for t in second["trace"]] == ["route", "policy"]
