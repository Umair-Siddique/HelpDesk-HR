"""Tool-calling HR agent: multi-step tool use, approval before changes, identity and limits.
The agent's model is a scripted fake (tests/fakes.py), so no API calls are made."""

from datetime import date

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from sqlalchemy import select

from app.assistant.agent_tools import build_agent_tools
from app.assistant.graph import build_assistant_graph, new_turn_input
from app.assistant.prompts import AGENT_LIMIT_ANSWER, RouteDecision
from app.assistant.service import load_user
from app.db.models import Employee, LeaveRequest
from app.rag.agent import build_rag_graph
from app.rag.retriever import HybridRetriever
from tests.fakes import FakeToolModel, ScriptedLLM, StepModels, tool_call

TODAY = date(2026, 11, 20)
DEC_4 = "2026-12-04"  # a Friday


def to_agent(text="multi-step request"):
    return RouteDecision(route="agent", standalone_question=text, search_queries=[])


@pytest.fixture()
def env(settings, index, seeded_db_file):
    db_path, factory = seeded_db_file
    index.ingest()
    retriever = HybridRetriever(index, settings)

    def search(query):
        return [r.to_dict() for r in retriever.search(query, k=4)]

    def build(agent_messages, route=None, **overrides):
        scripted = ScriptedLLM({RouteDecision: [route or to_agent()]})
        agent_model = FakeToolModel(messages=iter(agent_messages))
        s = settings.model_copy(update=overrides) if overrides else settings
        graph = build_assistant_graph(StepModels(scripted, agent=agent_model), build_rag_graph(scripted, retriever, s),
                                      s, session_factory=factory, checkpointer=InMemorySaver(),
                                      sql_db_path=db_path, policy_search=search)
        return graph

    def free_employee():
        with factory() as db:
            busy = select(LeaveRequest.employee_id).where(LeaveRequest.start_date <= date(2026, 12, 4),
                                                          LeaveRequest.end_date >= date(2026, 12, 3))
            emp = db.scalar(select(Employee).where(Employee.access_role == "employee",
                                                   Employee.employee_id.not_in(busy)))
            return load_user(db, emp.employee_id)

    env = type("Env", (), {})()
    env.build, env.factory, env.free_employee = build, factory, free_employee
    return env


def run(graph, user, text="please do it", thread="t1"):
    config = {"configurable": {"thread_id": thread}}
    graph.invoke(new_turn_input(text, user, TODAY), config)
    return graph.get_state(config), config


def test_agent_checks_then_applies_after_approval(env):
    me = env.free_employee()
    graph = env.build([
        tool_call("check_leave_request", "c1", leave_type="CASUAL", start_date=DEC_4),
        tool_call("apply_for_leave", "c2", leave_type="CASUAL", start_date=DEC_4, reason="family"),
        AIMessage(content="Your casual leave for 4 December is submitted."),
    ])
    paused, config = run(graph, me, "If casual leave on 4 Dec is allowed, apply for it")

    card = paused.interrupts[0].value["action"]
    from app.assistant.graph import paused_agent_steps

    assert [st["tool"] for st in paused_agent_steps(graph, config)] == ["check_leave_request", "apply_for_leave"]
    assert card["status"] == "awaiting_approval" and card["type"] == "apply_leave"
    with env.factory() as db:  # nothing saved before approval
        assert db.scalar(select(LeaveRequest).where(LeaveRequest.employee_id == me["employee_id"],
                                                    LeaveRequest.start_date == date(2026, 12, 4))) is None

    graph.invoke(Command(resume={"approved": True}), config)
    v = graph.get_state(config).values
    assert v["route"] == "agent" and v["answer"] == "Your casual leave for 4 December is submitted."
    assert [s["tool"] for s in v["agent"]["steps"]] == ["check_leave_request", "apply_for_leave"]
    assert v["agent"]["steps"][0]["result"].startswith("Allowed: 1 working day")
    assert v["action"]["status"] == "done"
    with env.factory() as db:
        saved = db.get(LeaveRequest, v["action"]["record_id"])
        assert saved.employee_id == me["employee_id"] and saved.status == "pending"


def test_agent_tools_accept_everyday_leave_names_and_dates(env):
    me = env.free_employee()
    graph = env.build([
        tool_call("check_leave_request", "c1", leave_type="Casual Leave", start_date="December 4, 2026"),
        tool_call("apply_for_leave", "c2", leave_type="casual", start_date="4 December 2026"),
        AIMessage(content="Done."),
    ])
    paused, config = run(graph, me, "Apply for a casual leave on 4 December if allowed")
    from app.assistant.graph import paused_agent_steps

    assert paused_agent_steps(graph, config)[0]["result"].startswith("Allowed: 1 working day")
    card = paused.interrupts[0].value["action"]
    assert card["status"] == "awaiting_approval"
    assert {"label": "Leave type", "value": "Casual Leave"} in card["fields"]


def test_rejected_change_saves_nothing(env):
    me = env.free_employee()
    graph = env.build([
        tool_call("apply_for_leave", "c1", leave_type="CASUAL", start_date=DEC_4),
        AIMessage(content="Okay, nothing was submitted."),
    ])
    _, config = run(graph, me)
    graph.invoke(Command(resume={"approved": False}), config)
    v = graph.get_state(config).values
    assert v["action"]["status"] == "declined"
    assert "rejected" in v["agent"]["steps"][0]["result"]
    with env.factory() as db:
        assert db.scalar(select(LeaveRequest).where(LeaveRequest.employee_id == me["employee_id"],
                                                    LeaveRequest.start_date == date(2026, 12, 4))) is None


def test_rule_violation_is_reported_back_to_the_agent_without_a_card(env):
    me = env.free_employee()
    graph = env.build([
        tool_call("apply_for_leave", "c1", leave_type="CASUAL", start_date="2026-12-07", end_date="2026-12-10"),
        AIMessage(content="Casual leave is limited to 2 days in a row."),
    ])
    state, _ = run(graph, me)
    assert not state.interrupts
    assert "at most 2 consecutive" in state.values["agent"]["steps"][0]["result"]


def test_read_only_lookups_and_policy_search(env):
    me = env.free_employee()
    graph = env.build([
        tool_call("get_my_leave_balance", "c1"),
        tool_call("search_hr_policies", "c2", query="sick leave medical certificate"),
        AIMessage(content="You have casual leave left; sick leave over 2 days needs a certificate."),
    ])
    state, _ = run(graph, me)
    steps = state.values["agent"]["steps"]
    assert "CASUAL: available" in steps[0]["result"]
    assert "[Test Leave Policy > 4.2 Sick Leave]" in steps[1]["result"]
    assert not state.interrupts


def test_tools_cannot_target_another_employee(env):
    me = env.free_employee()
    for t in build_agent_tools(env.factory):
        assert not {"employee_id", "user_id", "employee"} & set(t.args), t.name


def test_step_limit_stops_a_looping_agent(env):
    loop = [tool_call("get_my_leave_balance", f"c{i}") for i in range(20)]
    graph = env.build(loop, agent_max_steps=5)
    state, _ = run(graph, env.free_employee())
    assert state.values["answer"] == AGENT_LIMIT_ANSWER
