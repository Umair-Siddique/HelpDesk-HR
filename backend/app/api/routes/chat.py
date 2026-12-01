"""AI assistant API: conversations, streamed answers (SSE), approvals, feedback, analytics.

Identity: `employee_id` stands in for the signed-in user (the UI's "Acting as"
switcher). In production it would come from the SSO/JWT session instead.
"""

from fastapi import APIRouter, Depends, Response
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.assistant import service
from app.core.config import get_settings
from app.db.session import get_db
from app.schemas.chat import (
    AssistantStatus,
    ChatMessageOut,
    ChatStats,
    ChatThreadCreate,
    ChatThreadOut,
    FeedbackIn,
    ResumeAction,
    SendMessage,
)

router = APIRouter(prefix="/chat", tags=["assistant"])
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def get_runtime() -> service.AssistantRuntime:
    """Raises 503 (LLMNotConfiguredError) when no OpenAI key is set."""
    return service.get_runtime()


def get_checkpointer():
    return service.get_checkpointer()


@router.get("/status", response_model=AssistantStatus)
def assistant_status():
    settings = get_settings()
    embedding = None
    try:
        from app.rag.service import get_index

        embedding = get_index().model_label
    except Exception:
        pass
    from app.rag.llm import STEPS

    step_models = {step: settings.llm_step_models.get(step, settings.llm_model) for step in STEPS}
    return {"llm_configured": bool(settings.openai_api_key), "llm_model": settings.llm_model,
            "step_models": step_models,
            "reasoning_effort": settings.llm_reasoning_effort, "embedding_model": embedding}


@router.get("/threads", response_model=list[ChatThreadOut])
def list_threads(employee_id: int, db: Session = Depends(get_db)):
    return service.list_threads(db, employee_id)


@router.post("/threads", response_model=ChatThreadOut, status_code=201)
def create_thread(payload: ChatThreadCreate, db: Session = Depends(get_db)):
    return service.create_thread(db, payload.employee_id, payload.title)


@router.delete("/threads/{thread_id}", status_code=204)
def delete_thread(thread_id: str, employee_id: int, db: Session = Depends(get_db),
                  checkpointer=Depends(get_checkpointer)):
    service.delete_thread(db, thread_id, employee_id, checkpointer)
    return Response(status_code=204)


@router.get("/threads/{thread_id}/messages", response_model=list[ChatMessageOut])
def list_messages(thread_id: str, employee_id: int, db: Session = Depends(get_db)):
    return service.list_messages(db, thread_id, employee_id)


@router.post("/threads/{thread_id}/messages", responses={200: {"content": {"text/event-stream": {}}}})
def send_message(thread_id: str, payload: SendMessage, db: Session = Depends(get_db),
                 runtime: service.AssistantRuntime = Depends(get_runtime)):
    """Streams Server-Sent Events: user_message, status*, assistant_message | error, done."""
    stream = service.start_turn(db, runtime, thread_id, payload.employee_id, payload.content.strip())
    return StreamingResponse(stream, media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/threads/{thread_id}/resume", responses={200: {"content": {"text/event-stream": {}}}})
def resume_action(thread_id: str, payload: ResumeAction, db: Session = Depends(get_db),
                  runtime: service.AssistantRuntime = Depends(get_runtime)):
    """Approve or reject the action card in `message_id`; streams the result like send_message."""
    stream = service.start_resume(db, runtime, thread_id, payload.employee_id, payload.message_id, payload.approved)
    return StreamingResponse(stream, media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/messages/{message_id}/feedback", response_model=ChatMessageOut)
def feedback(message_id: int, payload: FeedbackIn, db: Session = Depends(get_db)):
    return service.set_feedback(db, message_id, payload.employee_id, payload.rating, payload.comment)


@router.get("/stats", response_model=ChatStats)
def chat_stats(db: Session = Depends(get_db)):
    return service.stats(db)
