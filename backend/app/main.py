"""FastAPI entrypoint: `uvicorn app.main:app --reload` (run from backend/)."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import openai
from dotenv import load_dotenv

from app.api.routes import chat, graph, hr, policy, workforce
from app.core.config import BACKEND_DIR, PROJECT_ROOT, get_settings
from app.core.errors import DomainError
from app.db.models import Base
from app.db.session import SessionLocal, engine
from app.rag.llm import describe_llm_error
from app.services import leave as leave_service

# Export .env into os.environ so LangChain/LangSmith pick up LANGSMITH_* tracing vars.
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env")

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Creates any missing tables. Data is loaded with `python -m app.db.seed`.
    Base.metadata.create_all(engine)
    # Leave balances for this year and next (a new year, employees added later): idempotent.
    with SessionLocal() as db:
        leave_service.open_current_leave_years(db)
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(DomainError)
async def domain_error_handler(_request: Request, exc: DomainError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(openai.APIError)
async def openai_error_handler(_request: Request, exc: openai.APIError) -> JSONResponse:
    status, detail = describe_llm_error(exc)
    return JSONResponse(status_code=status, content={"detail": detail})


@app.get("/api/health", tags=["health"])
def health() -> dict:
    return {"status": "ok", "environment": settings.environment}


app.include_router(workforce.router, prefix="/api")
app.include_router(hr.router, prefix="/api")
app.include_router(policy.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(graph.router, prefix="/api")
