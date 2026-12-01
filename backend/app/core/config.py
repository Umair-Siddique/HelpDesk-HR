"""Application settings, loaded from environment variables / .env files."""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = BACKEND_DIR / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Later files win: backend/.env overrides the project-root .env.
        env_file=(PROJECT_ROOT / ".env", BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "HR Helpdesk Assistant API"
    environment: str = "development"

    database_url: str = f"sqlite:///{DATA_DIR / 'hr_helpdesk.db'}"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # LLM / tracing (used from Phase 2 onwards). API_KEY is accepted for
    # backward compatibility with the legacy app's .env.
    openai_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "API_KEY")
    )
    langsmith_api_key: str | None = None
    langsmith_project: str = "hr-helpdesk"

    # ---- LLM ----
    # Smallest/cheapest model for most steps. Every LLM step uses structured output, so nano is
    # enough there; the two steps where nano measurably fails use mini (see llm_step_models).
    llm_model: str = "gpt-5.4-nano"
    # None = provider default (GPT-5 family models only accept the default).
    llm_temperature: float | None = None
    # GPT-5 family "thinking" budget. "low" keeps hidden reasoning tokens (= cost and
    # latency) down. Set LLM_REASONING_EFFORT= (empty) for non-reasoning models.
    llm_reasoning_effort: str | None = "low"
    llm_max_output_tokens: int = 2000  # hard cap per call, includes reasoning tokens
    # Per-step model overrides. Steps without an entry use llm_model; step names: app/rag/llm.py STEPS.
    # Default from the model comparison (eval/results/model_comparison.md): on 50 cases, nano
    # everywhere passed 44 (5 of 6 failures were routing), mini everywhere 50 at 3.3x the cost,
    # and mini only for the router and the Cypher writer 50 at about half of mini's cost.
    # LLM_STEP_MODELS= (empty) uses llm_model for every step.
    llm_step_models: dict[str, str] = {"route": "gpt-5.4-mini", "cypher": "gpt-5.4-mini"}
    # USD per 1M tokens: (input, cached input, output). OpenAI list prices, checked 2026-12-01.
    # Used to report cost per answer and in the model comparison; override with LLM_PRICES.
    llm_prices: dict[str, tuple[float, float, float]] = {
        "gpt-5.4-nano": (0.20, 0.02, 1.25),
        "gpt-5.4-mini": (0.75, 0.075, 4.50),
    }

    @field_validator("llm_reasoning_effort", "llm_temperature", mode="before")
    @classmethod
    def _empty_is_none(cls, value):
        return None if value == "" else value

    @field_validator("llm_step_models", mode="before")
    @classmethod
    def _empty_is_no_overrides(cls, value):
        return {} if value in ("", None) else value

    # ---- RAG ----
    policies_dir: Path = DATA_DIR / "policies"
    vectorstore_dir: Path = DATA_DIR / "vectorstore"
    models_cache_dir: Path = DATA_DIR / "models"
    # "openai" (text-embedding-3-small) or "fastembed" (local BAAI/bge-small-en-v1.5,
    # no API key needed). "auto" = openai when a key is set, else fastembed.
    embedding_provider: str = "auto"
    openai_embedding_model: str = "text-embedding-3-small"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    # "flashrank" (local cross-encoder, ONNX, no torch) or "none".
    reranker: str = "flashrank"
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    vector_k: int = 20  # candidates from vector search
    bm25_k: int = 20  # candidates from keyword search
    rerank_candidates: int = 20  # fused candidates sent to the reranker
    final_k: int = 6  # chunks handed to the LLM
    rrf_k: int = 60  # Reciprocal Rank Fusion constant
    rrf_vector_weight: float = 1.0
    rrf_bm25_weight: float = 1.0
    max_retrieval_attempts: int = 2  # Agentic RAG: query rewrites before giving up
    rag_verify: bool = True  # groundedness check after generation (one extra LLM call)

    # ---- Assistant (Phase 3) ----
    checkpoint_db: Path = DATA_DIR / "checkpoints.db"  # LangGraph checkpoints (memory + approvals)
    history_messages: int = 6  # recent chat messages sent to the LLM (token budget)
    sql_max_attempts: int = 2  # generate -> run -> on error, fix and retry
    sql_max_rows: int = 200  # rows returned to the UI
    sql_rows_for_llm: int = 30  # rows the LLM sees when writing the answer
    sql_timeout_seconds: float = 5.0
    agent_max_steps: int = 16  # tool-calling agent: max model + tool steps per request

    # ---- Knowledge graph (Neo4j). Unset NEO4J_URI = graph route disabled. ----
    neo4j_uri: str | None = None
    neo4j_user: str = "neo4j"
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"
    graph_max_rows: int = 200
    graph_timeout_seconds: float = 5.0

    @field_validator("neo4j_uri", "neo4j_password", mode="before")
    @classmethod
    def _blank_is_unset(cls, value):
        return None if value == "" else value

    @property
    def sqlite_path(self) -> Path:
        """File path of the SQLite database (the SQL agent opens it read-only)."""
        prefix = "sqlite:///"
        if not self.database_url.startswith(prefix):
            raise ValueError("The SQL agent currently supports SQLite only")
        return Path(self.database_url[len(prefix):])

    @property
    def resolved_embedding_provider(self) -> str:
        if self.embedding_provider == "auto":
            return "openai" if self.openai_api_key else "fastembed"
        return self.embedding_provider


@lru_cache
def get_settings() -> Settings:
    return Settings()
