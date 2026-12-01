"""Knowledge graph: Cypher safety, extraction checks, graph assembly and the graph route.

Most tests need neither an LLM nor Neo4j. The ones marked `neo4j` run against a real
Neo4j (NEO4J_URI in .env) only when NEO4J_TESTS=1, because they rebuild the graph.
"""

import os
from datetime import date

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from app.assistant.graph import build_assistant_graph, new_turn_input
from app.assistant.prompts import CypherQuery, DataAnswer, RouteDecision
from app.assistant.service import load_user
from app.assistant.sql_guard import QueryResult, SQLScope
from app.core.config import DATA_DIR
from app.graph.build import collect
from app.graph.extract import ExtractedRule, normalise_subject, validate
from app.graph.guard import UnsafeCypherError, relax_directions, validate_cypher
from app.rag.agent import build_rag_graph
from app.rag.documents import load_policy_documents
from app.rag.retriever import HybridRetriever
from tests.fakes import ScriptedLLM

POLICIES = load_policy_documents(DATA_DIR / "policies")


# ---- Cypher safety ----


@pytest.mark.parametrize("cypher", [
    "MATCH (n) DETACH DELETE n",
    "MATCH (n:Employee) SET n.name = 'x' RETURN n",
    "MATCH (n) WITH n CALL { WITH n DELETE n } RETURN 1",
    "MERGE (n:Employee {employee_id: 1}) RETURN n",
    "CALL dbms.components() YIELD name RETURN name",
    "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
    "MATCH (n) RETURN n; MATCH (m) DELETE m",
    "SHOW USERS",
    "MATCH (n) RETURN apoc.text.join(['a'], ',')",
    "MATCH (n:Employee)",
    "",
])
def test_unsafe_cypher_is_rejected(cypher):
    with pytest.raises(UnsafeCypherError):
        validate_cypher(cypher)


def test_safe_cypher_passes_with_aliases_strings_and_comments():
    q = ("// team rules\nMATCH (e:Employee {name: 'Set Remove'})-[:REQUESTED]->(l:LeaveRequest) "
         "RETURN e.name AS start, l.status AS set, 'DELETE' AS note;")
    assert validate_cypher(q).startswith("MATCH (e:Employee {name: 'Set Remove'})")
    assert validate_cypher("MATCH (n) WITH n CALL { WITH n RETURN count(*) AS c } RETURN c")


def test_directions_are_relaxed_only_where_they_carry_no_meaning():
    q = "MATCH (e)<-[:REQUESTED]-(l)-[b:BREAKS]->(r) MATCH (e)-[:REPORTS_TO]->(m) MATCH (a)-[:SUPERSEDES]->(o) RETURN 1"
    out = relax_directions(q)
    assert "(e)-[:REQUESTED]-(l)-[b:BREAKS]-(r)" in out
    assert "(e)-[:REPORTS_TO]->(m)" in out and "(a)-[:SUPERSEDES]->(o)" in out


# ---- rule extraction checks (no LLM: the model's output is given) ----


def rule(quote, value="2", subject_type="leave_type", subject="Casual Leave", attribute="Max consecutive days"):
    return ExtractedRule(subject_type=subject_type, subject=subject, attribute=attribute, value=value,
                         unit="days", condition=None, quote=quote)


def test_extraction_keeps_only_rules_quoted_from_the_policy():
    leave = next(d for d in POLICIES if d.doc_id == "leave-policy")
    kept, rejected = validate(leave, [
        rule("Casual leave may be taken for a maximum of 2 consecutive days."),
        rule("Casual leave may be taken for a maximum of 5 consecutive days.", value="5"),  # invented
        rule("Casual leave may be taken for a maximum of 2 consecutive days.", value="3"),  # wrong number
    ])
    assert len(kept) == 1 and len(rejected) == 2
    assert kept[0]["section"] == "4.3 Casual Leave"
    assert (kept[0]["subject_type"], kept[0]["subject"], kept[0]["attribute"]) == (
        "leave_type", "CASUAL", "max_consecutive_days")


def test_subjects_are_linked_to_known_entities_or_left_general():
    assert normalise_subject(rule("x", subject_type="shift", subject="night shift")) == ("shift", "Night")
    assert normalise_subject(rule("x", subject_type="expense_category", subject="Accommodation")) == (
        "expense_category", "accommodation")
    assert normalise_subject(rule("x", subject_type="shift", subject="graveyard")) == ("general", "graveyard")


# ---- graph assembly (pure Python) ----


def test_collect_links_records_rules_and_policies(db_factory):
    with db_factory() as db:
        g = collect(db, POLICIES)
    assert len(g["employees"]) == 120 and len(g["policies"]) == len(POLICIES)
    assert {"from": "leave-policy", "to": "leave-policy-2024"} in g["supersedes"]
    assert {"from": "leave-policy", "to": "public-holiday-policy"} in g["related"]
    sections = {s["section_id"] for s in g["sections"]}
    assert all(r["section_id"] in sections for r in g["rules"])
    enforced = {r["rule_id"] for r in g["rules"] if r["enforced"]}
    assert all(b["rule_id"] in enforced for b in g["breaks"])
    # the extracted copy of an enforced limit is not added twice
    casual_limits = [r for r in g["rules"] if r["subject"] == "CASUAL" and r["attribute"].startswith("max_consecutive")]
    assert len(casual_limits) == 1 and casual_limits[0]["enforced"]


# ---- the graph route, with a fake store ----


class FakeGraphStore:
    def __init__(self, results):
        self.results, self.calls = list(results), []

    def ensure_fresh(self, _session_factory):
        return False

    def query(self, cypher, scope, params=None, *, max_rows=200, timeout_s=5.0):
        self.calls.append({"cypher": cypher, "scope": scope, "params": params})
        out = self.results.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_graph_route_retries_bad_cypher_and_uses_the_users_scope(settings, index, seeded_db_file):
    db_path, factory = seeded_db_file
    index.ingest()
    rows = QueryResult(sql="MATCH ...", columns=["employee", "policy", "section"],
                       rows=[["Amit Yadav", "Leave Policy", "9. Leave During Probation"]], row_count=1,
                       truncated=False, elapsed_ms=3)
    store = FakeGraphStore([UnsafeCypherError("'SET' is not allowed"), rows])
    llm = ScriptedLLM({
        RouteDecision: [RouteDecision(route="graph", standalone_question="Who in my team broke a rule?",
                                      search_queries=[])],
        CypherQuery: [CypherQuery(cypher="MATCH (n) SET n.x = 1 RETURN n", explanation="bad"),
                      CypherQuery(cypher="MATCH (e:Employee) RETURN e.name", explanation="fixed")],
        DataAnswer: [DataAnswer(answer="Amit Yadav (Leave Policy, 9. Leave During Probation).")],
    })
    graph = build_assistant_graph(llm, build_rag_graph(llm, HybridRetriever(index, settings), settings), settings,
                                  session_factory=factory, checkpointer=InMemorySaver(), sql_db_path=db_path,
                                  graph_store=store)
    with factory() as db:
        manager = load_user(db, 3)
    config = {"configurable": {"thread_id": "g"}}
    graph.invoke(new_turn_input("anyone in my team broke a rule?", manager, date(2026, 11, 20)), config)
    v = graph.get_state(config).values

    assert v["route"] == "graph" and v["graph"]["attempts"] == 2
    assert "is not allowed" in llm.prompts["CypherQuery"][1]  # the error was fed back
    assert store.calls[1]["scope"] == SQLScope.for_user(manager)
    assert store.calls[1]["params"]["me"] == 3
    assert v["answer"].startswith("Amit Yadav")


def test_without_a_graph_store_graph_questions_fall_back_to_sql(settings, index, seeded_db_file):
    db_path, factory = seeded_db_file
    index.ingest()
    from app.assistant.prompts import SQLQuery

    llm = ScriptedLLM({
        RouteDecision: [RouteDecision(route="graph", standalone_question="Who broke a rule?", search_queries=[])],
        SQLQuery: [SQLQuery(sql="SELECT employee_name FROM LeavePolicyViolation", explanation="violations")],
        DataAnswer: [DataAnswer(answer="See the list.")],
    })
    graph = build_assistant_graph(llm, build_rag_graph(llm, HybridRetriever(index, settings), settings), settings,
                                  session_factory=factory, checkpointer=InMemorySaver(), sql_db_path=db_path)
    with factory() as db:
        hr = load_user(db, 1)
    config = {"configurable": {"thread_id": "s"}}
    graph.invoke(new_turn_input("who broke a rule?", hr, date(2026, 11, 20)), config)
    assert graph.get_state(config).values["route"] == "data"


# ---- against a real Neo4j (opt-in: rebuilds the graph) ----

neo4j = pytest.mark.skipif(os.environ.get("NEO4J_TESTS") != "1", reason="set NEO4J_TESTS=1 to run against Neo4j")


@pytest.fixture()
def live_store(seeded_db_file):
    from app.graph.store import GraphStore
    from app.core.config import get_settings

    settings = get_settings()
    if not settings.neo4j_uri:
        pytest.skip("NEO4J_URI not set")
    store = GraphStore(settings)
    _, factory = seeded_db_file
    store.rebuild(factory)
    yield store, factory
    store.close()


VIOLATIONS = ("MATCH (e:Employee)-[:REQUESTED]->(l:LeaveRequest)-[:BREAKS]->(r:Rule)-[:DEFINED_IN]->(s:Section) "
              "RETURN DISTINCT e.employee_id AS id")


@neo4j
def test_live_scoping_and_rollback(live_store):
    store, factory = live_store
    with factory() as db:
        hr, manager = load_user(db, 1), load_user(db, 3)
    everyone = {r[0] for r in store.query(VIOLATIONS, SQLScope.for_user(hr)).rows}
    team = {r[0] for r in store.query(VIOLATIONS, SQLScope.for_user(manager)).rows}
    assert team and team < everyone and team <= {3, *manager["team_ids"]}
    total = store.driver.execute_query("MATCH (l:LeaveRequest) RETURN count(l) AS n").records[0]["n"]
    with factory() as db:
        from app.db.models import LeaveRequest

        assert total == len(db.scalars(select(LeaveRequest)).all())  # the scoped removal was rolled back


@neo4j
def test_live_read_transaction_rejects_writes_even_without_the_static_check(live_store):
    from neo4j import READ_ACCESS
    from neo4j.exceptions import ClientError

    store, _ = live_store
    with store.driver.session(database=store.database, default_access_mode=READ_ACCESS) as s:
        with pytest.raises(ClientError):
            s.execute_read(lambda tx: tx.run("CREATE (:Probe) RETURN 1").consume())


@neo4j
def test_live_graph_rebuilds_when_records_change(live_store):
    from app.db.models import LeaveRequest

    store, factory = live_store
    assert store.is_fresh(factory)
    with factory() as db:
        db.add(LeaveRequest(employee_id=20, leave_type_id=3, start_date=date(2026, 12, 14),
                            end_date=date(2026, 12, 17), days=4, status="pending"))
        db.commit()
    assert not store.is_fresh(factory)
    assert store.ensure_fresh(factory) is True
    assert store.is_fresh(factory)
