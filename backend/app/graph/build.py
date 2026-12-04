"""Build the knowledge graph in Neo4j from the HR database, the policies and the rules.

    python -m app.graph.build          # rebuild now
    python -m app.graph.build --check  # only report whether it is up to date

Graph model (also the schema the LLM writes Cypher against, see prompts.GRAPH_SCHEMA):

  (Employee)-[:REPORTS_TO]->(Employee)
  (Employee)-[:HAS_ROLE]->(Role)  (Employee)-[:WORKS_SHIFT]->(Shift)  (Employee)-[:IN_STREAM]->(Stream)
  (Employee)-[:REQUESTED]->(LeaveRequest)-[:OF_TYPE]->(LeaveType)
  (LeaveRequest)-[:BREAKS {severity, message}]->(Rule)          from the leave rule engine
  (Policy)-[:HAS_SECTION]->(Section)<-[:DEFINED_IN]-(Rule)
  (Rule)-[:APPLIES_TO]->(LeaveType | Shift | Stream | ExpenseCategory | EmploymentType)
  (Policy)-[:RELATED_TO]->(Policy)   (Policy)-[:SUPERSEDES]->(Policy)

No LLM calls: rules come from data/graph/policy_rules.json (app.graph.extract) and from
the enforced leave rules. The build runs automatically when the source data changes.
"""

import argparse
import hashlib
import json
import re
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.core.config import get_settings
from app.db.models import Employee, EmployeeAllocation, LeaveRequest, LeaveType, PublicHoliday
from app.graph.extract import EXPENSE_CATEGORIES, RULES_FILE
from app.rag.chunking import chunk_document
from app.rag.documents import PolicyDocument, load_policy_documents
from app.services.leave import policy_violations
from app.services.leave_rules import enforced_rules

SUBJECT_LABELS = {"leave_type": ("LeaveType", "code"), "shift": ("Shift", "name"), "stream": ("Stream", "name"),
                  "expense_category": ("ExpenseCategory", "name"), "employment_type": ("EmploymentType", "name")}


# --------------------------------------------------------------------------
# Freshness: rebuild when the database, the policies or the rules change
# --------------------------------------------------------------------------


def fingerprint(db: Session, docs: list[PolicyDocument]) -> str:
    parts = [
        db.execute(select(func.count(), func.max(LeaveRequest.leave_request_id), func.max(LeaveRequest.decided_at),
                          func.sum(LeaveRequest.days))).one(),
        db.execute(select(func.count(), func.max(Employee.employee_id))).one(),
        db.execute(select(func.count(), func.max(EmployeeAllocation.allocation_id),
                          func.count(EmployeeAllocation.end_date))).one(),
        db.scalar(select(func.count()).select_from(PublicHoliday)),
        sorted((d.doc_id, d.sha256) for d in docs),
        hashlib.sha256(RULES_FILE.read_bytes()).hexdigest() if RULES_FILE.exists() else None,
        [r["rule_id"] for r in enforced_rules()],
    ]
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# Collect nodes and relationships (pure Python, unit-tested without Neo4j)
# --------------------------------------------------------------------------


def _related_titles(doc: PolicyDocument, chunks) -> list[str]:
    section = next((c for c in chunks if "Related" in c.metadata["section"]), None)
    if section is None:
        return []
    return [re.sub(r"^[-*•\s]+", "", line).strip() for line in section.body.splitlines() if line.strip()]


def collect(db: Session, docs: list[PolicyDocument]) -> dict:
    """Everything the graph contains, as plain lists of dicts."""
    g: dict[str, list] = {k: [] for k in (
        "employees", "reports_to", "allocations", "leave_types", "leave_requests", "breaks", "policies",
        "sections", "rules", "related", "supersedes", "categories", "employment_types")}

    for e in db.scalars(select(Employee)):
        g["employees"].append({"employee_id": e.employee_id, "name": e.name, "department": e.department,
                               "access_role": e.access_role, "employment_type": e.employment_type,
                               "joining_date": e.joining_date.isoformat() if e.joining_date else None})
        if e.manager_id:
            g["reports_to"].append({"employee_id": e.employee_id, "manager_id": e.manager_id})
    current = db.scalars(select(EmployeeAllocation)
                         .options(joinedload(EmployeeAllocation.role), joinedload(EmployeeAllocation.shift),
                                  joinedload(EmployeeAllocation.stream))
                         .where(EmployeeAllocation.end_date.is_(None)))
    g["allocations"] = [{"employee_id": a.employee_id, "role": a.role.role_name, "shift": a.shift.shift_name,
                         "start_time": a.shift.start_time, "end_time": a.shift.end_time,
                         "stream": a.stream.stream_name} for a in current]
    g["leave_types"] = [{"code": t.code, "name": t.name} for t in db.scalars(select(LeaveType))]
    g["leave_requests"] = [
        {"request_id": r.leave_request_id, "employee_id": r.employee_id, "code": r.leave_type.code,
         "start_date": r.start_date.isoformat(), "end_date": r.end_date.isoformat(), "days": r.days,
         "status": r.status}
        for r in db.scalars(select(LeaveRequest).options(joinedload(LeaveRequest.leave_type)))
    ]
    for v in policy_violations(db):
        for rec in v.records:
            if rec.request_id is not None:
                g["breaks"].append({"request_id": rec.request_id, "rule_id": f"enforced:{v.code}:{v.rule}",
                                    "severity": v.severity, "message": v.message})

    titles = {d.title.lower(): d.doc_id for d in docs}
    for d in docs:
        chunks = chunk_document(d)
        g["policies"].append({"doc_id": d.doc_id, "title": d.title, "category": d.category, "version": d.version,
                              "effective_date": d.effective_date, "status": d.status, "owner": d.owner,
                              "applies_to": d.applies_to})
        for path in dict.fromkeys(c.metadata["section_path"] for c in chunks):
            g["sections"].append({"section_id": f"{d.doc_id}#{path}", "doc_id": d.doc_id,
                                  "title": path.split(" > ")[-1], "path": path})
        for line in _related_titles(d, chunks):
            low = line.lower()
            # longest matching title, so "Leave Policy (2024, superseded)" is not read as "Leave Policy"
            match = max((t for t in titles if low.startswith(t)), key=len, default=None)
            if match and titles[match] != d.doc_id:
                target = titles[match]
                g["related"].append({"from": d.doc_id, "to": target})
                if d.status == "active" and next(x for x in docs if x.doc_id == target).status == "superseded":
                    g["supersedes"].append({"from": d.doc_id, "to": target})

    sections = {(s["doc_id"], s["title"]): s["section_id"] for s in g["sections"]}
    for r in enforced_rules():
        g["rules"].append({"rule_id": r["rule_id"], "attribute": r["rule"], "value": str(r["value"]),
                           "unit": r["unit"], "condition": None, "text": r["text"], "enforced": True,
                           "source": "enforced", "section_id": sections[(r["doc_id"], r["section"])],
                           "subject_type": "leave_type", "subject": r["code"]})
    if RULES_FILE.exists():
        enforced_keys = {(r["code"], r["section"]) for r in enforced_rules()}
        for r in json.loads(RULES_FILE.read_text(encoding="utf-8"))["rules"]:
            section_id = f"{r['doc_id']}#{r['section_path']}"
            if section_id not in {s["section_id"] for s in g["sections"]}:
                continue  # the policy changed since extraction; skip rules that no longer match
            duplicate = (r["subject"], r["section"]) in enforced_keys and r["attribute"].startswith("max_consecutive")
            if duplicate:
                continue
            g["rules"].append({**{k: r[k] for k in ("rule_id", "attribute", "value", "unit", "condition", "text",
                                                     "subject_type", "subject")},
                               "enforced": False, "source": "extracted", "section_id": section_id})
    g["categories"] = [{"name": c} for c in EXPENSE_CATEGORIES]
    g["employment_types"] = [{"name": "full_time"}, {"name": "contract"}]
    return g


# --------------------------------------------------------------------------
# Write to Neo4j
# --------------------------------------------------------------------------

CONSTRAINTS = [
    "CREATE CONSTRAINT employee_id IF NOT EXISTS FOR (n:Employee) REQUIRE n.employee_id IS UNIQUE",
    "CREATE CONSTRAINT request_id IF NOT EXISTS FOR (n:LeaveRequest) REQUIRE n.request_id IS UNIQUE",
    "CREATE CONSTRAINT policy_id IF NOT EXISTS FOR (n:Policy) REQUIRE n.doc_id IS UNIQUE",
    "CREATE CONSTRAINT section_id IF NOT EXISTS FOR (n:Section) REQUIRE n.section_id IS UNIQUE",
    "CREATE CONSTRAINT rule_id IF NOT EXISTS FOR (n:Rule) REQUIRE n.rule_id IS UNIQUE",
    "CREATE CONSTRAINT leave_type IF NOT EXISTS FOR (n:LeaveType) REQUIRE n.code IS UNIQUE",
]

WRITES = [
    ("employees", "UNWIND $rows AS r CREATE (:Employee {employee_id: r.employee_id, name: r.name, "
                  "department: r.department, access_role: r.access_role, employment_type: r.employment_type, "
                  "joining_date: r.joining_date})"),
    ("reports_to", "UNWIND $rows AS r MATCH (e:Employee {employee_id: r.employee_id}), "
                   "(m:Employee {employee_id: r.manager_id}) CREATE (e)-[:REPORTS_TO]->(m)"),
    ("allocations", "UNWIND $rows AS r MATCH (e:Employee {employee_id: r.employee_id}) "
                    "MERGE (ro:Role {name: r.role}) MERGE (s:Shift {name: r.shift}) "
                    "SET s.start_time = r.start_time, s.end_time = r.end_time "
                    "MERGE (st:Stream {name: r.stream}) "
                    "CREATE (e)-[:HAS_ROLE]->(ro), (e)-[:WORKS_SHIFT]->(s), (e)-[:IN_STREAM]->(st)"),
    ("leave_types", "UNWIND $rows AS r CREATE (:LeaveType {code: r.code, name: r.name})"),
    ("categories", "UNWIND $rows AS r CREATE (:ExpenseCategory {name: r.name})"),
    ("employment_types", "UNWIND $rows AS r CREATE (:EmploymentType {name: r.name})"),
    ("leave_requests", "UNWIND $rows AS r MATCH (e:Employee {employee_id: r.employee_id}), (t:LeaveType {code: r.code}) "
                       "CREATE (e)-[:REQUESTED]->(l:LeaveRequest {request_id: r.request_id, "
                       "employee_id: r.employee_id, start_date: r.start_date, end_date: r.end_date, days: r.days, "
                       "status: r.status})-[:OF_TYPE]->(t)"),
    ("policies", "UNWIND $rows AS r CREATE (:Policy {doc_id: r.doc_id, title: r.title, category: r.category, "
                 "version: r.version, effective_date: r.effective_date, status: r.status, owner: r.owner, "
                 "applies_to: r.applies_to})"),
    ("sections", "UNWIND $rows AS r MATCH (p:Policy {doc_id: r.doc_id}) "
                 "CREATE (p)-[:HAS_SECTION]->(:Section {section_id: r.section_id, title: r.title, path: r.path})"),
    ("related", "UNWIND $rows AS r MATCH (a:Policy {doc_id: r.from}), (b:Policy {doc_id: r.to}) "
                "MERGE (a)-[:RELATED_TO]->(b)"),
    ("supersedes", "UNWIND $rows AS r MATCH (a:Policy {doc_id: r.from}), (b:Policy {doc_id: r.to}) "
                   "MERGE (a)-[:SUPERSEDES]->(b)"),
    ("rules", "UNWIND $rows AS r MATCH (s:Section {section_id: r.section_id}) "
              "CREATE (x:Rule {rule_id: r.rule_id, attribute: r.attribute, value: r.value, unit: r.unit, "
              "condition: r.condition, text: r.text, enforced: r.enforced, source: r.source})-[:DEFINED_IN]->(s)"),
    ("breaks", "UNWIND $rows AS r MATCH (l:LeaveRequest {request_id: r.request_id}), (x:Rule {rule_id: r.rule_id}) "
               "CREATE (l)-[:BREAKS {severity: r.severity, message: r.message}]->(x)"),
]


def write(driver, database: str, g: dict, fp: str) -> dict:
    for stmt in CONSTRAINTS:
        driver.execute_query(stmt, database_=database)

    def work(tx):
        tx.run("MATCH (n) DETACH DELETE n")
        for key, cypher in WRITES:
            if g[key]:
                tx.run(cypher, rows=g[key])
        for kind, (label, prop) in SUBJECT_LABELS.items():
            rows = [{"rule_id": r["rule_id"], "subject": r["subject"]} for r in g["rules"]
                    if r["subject_type"] == kind and r["subject"]]
            tx.run(f"UNWIND $rows AS r MATCH (x:Rule {{rule_id: r.rule_id}}), (t:{label} {{{prop}: r.subject}}) "
                   "MERGE (x)-[:APPLIES_TO]->(t)", rows=rows)
        tx.run("CREATE (:GraphMeta {fingerprint: $fp, built_at: $at})", fp=fp, at=datetime.now().isoformat())

    with driver.session(database=database) as session:
        session.execute_write(work)
    counts = driver.execute_query("MATCH (n) WHERE NOT n:GraphMeta RETURN labels(n)[0] AS label, count(*) AS n "
                                  "ORDER BY n DESC", database_=database).records
    return {r["label"]: r["n"] for r in counts}


def main() -> None:
    from app.db.session import SessionLocal
    from app.graph.store import get_graph_store

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only report whether the graph is up to date")
    args = parser.parse_args()
    store = get_graph_store()
    if store is None:
        raise SystemExit("NEO4J_URI is not set; the knowledge graph is disabled.")
    if args.check:
        print("up to date" if store.is_fresh(SessionLocal) else "out of date")
        return
    counts = store.rebuild(SessionLocal)
    print("Knowledge graph built:", ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
