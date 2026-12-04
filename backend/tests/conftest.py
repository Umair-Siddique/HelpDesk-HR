import os

# Never send test runs to LangSmith (set before app imports load .env).
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import random

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import Settings
from app.db import seed as seed_module
from app.db.models import Base
from app.db.session import get_db
from app.main import app
from app.rag.index import PolicyIndex
from tests.fakes import LEAVE_MD, OLD_MD, TRAVEL_MD


def _enable_fk(engine):
    @event.listens_for(engine, "connect")
    def _fk(dbapi_connection, _record):
        dbapi_connection.execute("PRAGMA foreign_keys = ON")


def _seed(engine):
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with factory() as db:
        seed_module.seed(db, random.Random(seed_module.RANDOM_SEED))
    return factory


@pytest.fixture()
def db_factory():
    """Session factory for a fresh, seeded in-memory database."""
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    _enable_fk(engine)
    return _seed(engine)


@pytest.fixture()
def seeded_db_file(tmp_path):
    """A seeded SQLite *file* (the SQL agent opens it read-only). Returns (path, session factory)."""
    path = tmp_path / "hr.db"
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    _enable_fk(engine)
    return path, _seed(engine)


@pytest.fixture()
def client(db_factory):
    """API client backed by a fresh, seeded in-memory database."""

    def override_get_db():
        with db_factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_get_db
    # Not `with TestClient(app)`: that runs the app's startup, which opens leave years in the real database.
    yield TestClient(app)
    app.dependency_overrides.clear()


# ---- RAG fixtures: tiny knowledge base, fake embeddings, no reranker ----


@pytest.fixture()
def policy_dir(tmp_path):
    d = tmp_path / "policies"
    d.mkdir()
    (d / "leave.md").write_text(LEAVE_MD)
    (d / "travel.md").write_text(TRAVEL_MD)
    (d / "leave-old.md").write_text(OLD_MD)
    return d


@pytest.fixture()
def settings(tmp_path, policy_dir):
    return Settings(
        policies_dir=policy_dir, vectorstore_dir=tmp_path / "vs", reranker="none",
        embedding_provider="fastembed", openai_api_key=None, final_k=4,
    )


@pytest.fixture()
def index(settings):
    return PolicyIndex(settings, embeddings=DeterministicFakeEmbedding(size=64), model_label="fake/64")
