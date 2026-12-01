"""Knowledge graph API: status, rebuild and an explorer view (fixed queries, scoped per user)."""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.assistant.service import load_user
from app.assistant.sql_guard import SQLScope
from app.core.errors import NotFoundError
from app.db.session import SessionLocal, get_db
from app.graph.store import GraphUnavailableError, get_graph_store

router = APIRouter(prefix="/graph", tags=["knowledge graph"])


def _store():
    store = get_graph_store()
    if store is None:
        raise GraphUnavailableError("The knowledge graph is not configured (NEO4J_URI is not set).")
    return store


@router.get("/status")
async def graph_status():
    store = get_graph_store()
    if store is None:
        return {"enabled": False}
    try:
        fresh = await run_in_threadpool(store.is_fresh, SessionLocal)
        return {"enabled": True, "fresh": fresh, **(await run_in_threadpool(store.stats))}
    except Exception as exc:  # Neo4j down: report, don't fail the page
        return {"enabled": True, "error": f"Neo4j is not reachable ({type(exc).__name__})"}


@router.post("/rebuild")
async def rebuild_graph():
    counts = await run_in_threadpool(_store().rebuild, SessionLocal)
    return {"rebuilt": True, "nodes": counts}


@router.get("/explore")
async def explore(viewer_id: int, employee_id: int | None = None, doc_id: str | None = None,
                  db: Session = Depends(get_db)):
    """Neighbourhood of one employee or one policy, as nodes and links, limited to what the viewer may see."""
    viewer = load_user(db, viewer_id)
    if employee_id is None and doc_id is None:
        employee_id = viewer_id
    if employee_id is not None:
        allowed = viewer["access_role"] == "hr" or employee_id == viewer_id or employee_id in viewer["team_ids"]
        if not allowed:
            raise NotFoundError("You can explore yourself, your team, or any policy.")
    store = _store()
    await run_in_threadpool(store.ensure_fresh, SessionLocal)
    return await run_in_threadpool(store.neighborhood, SQLScope.for_user(viewer), employee_id=employee_id,
                                   doc_id=doc_id)
