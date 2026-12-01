"""Neo4j access for the knowledge graph: freshness, scoped read-only queries, stats.

Row-level security for LLM-written Cypher. Neo4j Community has no per-user views,
so for employees and managers each query runs inside its own transaction that
first removes the LeaveRequest nodes the user may not see, then runs the query,
and is ALWAYS rolled back. Transaction isolation means nobody else ever sees the
removal, and nothing is ever saved. HR (who may see everything) gets a plain READ
transaction, where Neo4j itself rejects any write. In both cases validate_cypher()
has already refused write clauses, procedure calls and multiple statements.
"""

import logging
import threading
import time
from typing import Any

from neo4j import READ_ACCESS, GraphDatabase
from neo4j.exceptions import ClientError, Neo4jError, ServiceUnavailable, TransientError
from neo4j.graph import Node, Path, Relationship

from app.assistant.sql_guard import QueryResult, SQLScope
from app.core.concurrency import thread_safe_singleton
from app.core.config import Settings, get_settings
from app.core.errors import DomainError
from app.graph.guard import UnsafeCypherError, relax_directions, validate_cypher

log = logging.getLogger(__name__)


class GraphUnavailableError(DomainError):
    status_code = 503


class GraphQueryError(DomainError):
    status_code = 422


def _plain(value: Any) -> Any:
    """Neo4j values -> JSON-friendly values for the UI and the LLM."""
    if isinstance(value, Node):
        props = dict(value)
        return props.get("name") or props.get("title") or props.get("path") or props.get("text") or props
    if isinstance(value, Relationship):
        return value.type
    if isinstance(value, Path):
        return " -> ".join(str(_plain(n)) for n in value.nodes)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if hasattr(value, "iso_format"):
        return value.iso_format()
    return value


class GraphStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.database = settings.neo4j_database
        self.driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
        self._build_lock = threading.Lock()

    # ---------------- freshness ----------------
    def _stored_fingerprint(self) -> str | None:
        records = self.driver.execute_query("MATCH (m:GraphMeta) RETURN m.fingerprint AS fp",
                                            database_=self.database, routing_="r").records
        return records[0]["fp"] if records else None

    def _current_fingerprint(self, session_factory) -> tuple[str, list]:
        from app.graph.build import fingerprint
        from app.rag.documents import load_policy_documents

        docs = load_policy_documents(self.settings.policies_dir)
        with session_factory() as db:
            return fingerprint(db, docs), docs

    def is_fresh(self, session_factory) -> bool:
        return self._stored_fingerprint() == self._current_fingerprint(session_factory)[0]

    def rebuild(self, session_factory) -> dict:
        from app.graph.build import collect, write

        with self._build_lock:
            fp, docs = self._current_fingerprint(session_factory)
            with session_factory() as db:
                graph = collect(db, docs)
            return write(self.driver, self.database, graph, fp)

    def ensure_fresh(self, session_factory) -> bool:
        """Rebuild when the HR data, policies or rules changed. Returns True if it rebuilt."""
        try:
            if self.is_fresh(session_factory):
                return False
            with self._build_lock:  # another request may have rebuilt it meanwhile
                pass
            if self.is_fresh(session_factory):
                return False
            self.rebuild(session_factory)
            return True
        except ServiceUnavailable as exc:
            raise GraphUnavailableError("The knowledge graph database (Neo4j) is not reachable.") from exc

    # ---------------- queries ----------------
    def query(self, cypher: str, scope: SQLScope, params: dict | None = None, *, max_rows: int = 200,
              timeout_s: float = 5.0) -> QueryResult:
        clean = relax_directions(validate_cypher(cypher))
        started = time.perf_counter()
        keys, rows = self._scoped(scope, timeout_s, lambda tx: self._fetch(tx, clean, params or {}, max_rows))
        return QueryResult(sql=clean, columns=keys, rows=[[_plain(v) for v in r] for r in rows[:max_rows]],
                           row_count=min(len(rows), max_rows), truncated=len(rows) > max_rows,
                           elapsed_ms=int((time.perf_counter() - started) * 1000))

    def _scoped(self, scope: SQLScope, timeout_s: float, work):
        """Run `work(tx)` in a transaction that only sees what `scope` allows, and never saves."""
        for attempt in range(2):  # retry once on a transient lock conflict between scoped queries
            try:
                if scope.employee_ids is None:  # HR: read-only transaction
                    with self.driver.session(database=self.database, default_access_mode=READ_ACCESS) as s:
                        with s.begin_transaction(timeout=timeout_s) as tx:
                            out = work(tx)
                            tx.rollback()
                            return out
                with self.driver.session(database=self.database) as s:
                    tx = s.begin_transaction(timeout=timeout_s)
                    try:
                        tx.run("MATCH (l:LeaveRequest) WHERE NOT l.employee_id IN $visible DETACH DELETE l",
                               visible=list(scope.employee_ids)).consume()
                        return work(tx)
                    finally:
                        tx.rollback()  # always: the removal above must never be saved
            except TransientError:
                if attempt:
                    raise GraphQueryError("The knowledge graph is busy, please try again.")
            except ServiceUnavailable as exc:
                raise GraphUnavailableError("The knowledge graph database (Neo4j) is not reachable.") from exc
            except ClientError as exc:
                message = exc.message or str(exc)
                if "access mode" in message.lower() or "read" in message.lower() and "write" in message.lower():
                    raise UnsafeCypherError("Query was blocked: the knowledge graph is read-only") from exc
                if "timeout" in message.lower() or "terminated" in message.lower():
                    raise GraphQueryError(f"Query took longer than {timeout_s:g}s and was stopped") from exc
                raise GraphQueryError(message.split("\n")[0][:300]) from exc
            except Neo4jError as exc:
                raise GraphQueryError(str(exc).split("\n")[0][:300]) from exc

    @staticmethod
    def _fetch(tx, cypher: str, params: dict, max_rows: int):
        result = tx.run(cypher, params)
        rows = []
        for record in result:
            rows.append(list(record.values()))
            if len(rows) > max_rows:
                break
        return list(result.keys()), rows

    # ---------------- explorer for the UI (fixed queries, same scoping) ----------------
    EMPLOYEE_VIEW = """
        MATCH (e:Employee {employee_id: $focus})
        OPTIONAL MATCH p1 = (e)-[:REPORTS_TO|HAS_ROLE|WORKS_SHIFT|IN_STREAM]->()
        OPTIONAL MATCH p2 = (e)<-[:REPORTS_TO]-(:Employee)
        OPTIONAL MATCH p3 = (e)-[:REQUESTED]->(l:LeaveRequest)-[:OF_TYPE]->(:LeaveType)
        OPTIONAL MATCH p4 = (l)-[:BREAKS]->(:Rule)-[:DEFINED_IN]->(:Section)<-[:HAS_SECTION]-(:Policy)
        OPTIONAL MATCH p5 = (e)-[:WORKS_SHIFT]->(:Shift)<-[:APPLIES_TO]-(:Rule)-[:DEFINED_IN]->(:Section)
                            <-[:HAS_SECTION]-(:Policy)
        RETURN collect(DISTINCT p1) + collect(DISTINCT p2) + collect(DISTINCT p3) + collect(DISTINCT p4)
               + collect(DISTINCT p5) AS paths"""
    POLICY_VIEW = """
        MATCH (p:Policy {doc_id: $focus})
        OPTIONAL MATCH p1 = (p)-[:RELATED_TO|SUPERSEDES]-(:Policy)
        OPTIONAL MATCH p2 = (p)-[:HAS_SECTION]->(:Section)<-[:DEFINED_IN]-(r:Rule)
        OPTIONAL MATCH p3 = (r)-[:APPLIES_TO]->()
        RETURN collect(DISTINCT p1) + collect(DISTINCT p2) + collect(DISTINCT p3) AS paths"""

    def neighborhood(self, scope: SQLScope, *, employee_id: int | None = None, doc_id: str | None = None,
                     limit: int = 150) -> dict:
        cypher, focus = (self.EMPLOYEE_VIEW, employee_id) if employee_id is not None else (self.POLICY_VIEW, doc_id)

        def work(tx):
            nodes, links = {}, {}
            record = tx.run(cypher, focus=focus).single()
            for path in (record["paths"] if record else []):
                for n in path.nodes:
                    if n.element_id not in nodes and len(nodes) < limit:
                        props = dict(n)
                        caption = (props.get("name") or props.get("title") or props.get("path") or props.get("code")
                                   or (f"#{props['request_id']} {props.get('start_date', '')}" if "request_id" in props
                                       else None) or str(props.get("text", ""))[:60])
                        nodes[n.element_id] = {"id": n.element_id, "label": next(iter(n.labels), ""),
                                               "caption": caption, "props": _plain(props)}
                for r in path.relationships:
                    a, b = r.start_node.element_id, r.end_node.element_id
                    if a in nodes and b in nodes:
                        links[r.element_id] = {"source": a, "target": b, "type": r.type}
            return {"nodes": list(nodes.values()), "links": list(links.values())}

        return self._scoped(scope, self.settings.graph_timeout_seconds, work)

    # ---------------- overview for the UI ----------------
    def stats(self) -> dict:
        nodes = self.driver.execute_query("MATCH (n) WHERE NOT n:GraphMeta RETURN labels(n)[0] AS k, count(*) AS n "
                                          "ORDER BY n DESC", database_=self.database, routing_="r").records
        rels = self.driver.execute_query("MATCH ()-[r]->() RETURN type(r) AS k, count(*) AS n ORDER BY n DESC",
                                         database_=self.database, routing_="r").records
        meta = self.driver.execute_query("MATCH (m:GraphMeta) RETURN m.built_at AS at", database_=self.database,
                                         routing_="r").records
        return {"nodes": {r["k"]: r["n"] for r in nodes}, "relationships": {r["k"]: r["n"] for r in rels},
                "built_at": meta[0]["at"] if meta else None}

    def close(self) -> None:
        self.driver.close()


@thread_safe_singleton
def get_graph_store() -> GraphStore | None:
    """None when NEO4J_URI is not set: the assistant then works without the graph route."""
    settings = get_settings()
    if not settings.neo4j_uri:
        return None
    return GraphStore(settings)
