from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ChatThreadCreate(BaseModel):
    employee_id: int
    title: str | None = Field(default=None, max_length=120)


class ChatThreadOut(BaseModel):
    thread_id: str
    employee_id: int
    title: str
    created_at: datetime | None
    updated_at: datetime | None

    model_config = {"from_attributes": True}


class ChatMessageOut(BaseModel):
    message_id: int
    thread_id: str
    role: Literal["user", "assistant"]
    content: str
    route: str | None
    payload: dict | None
    latency_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    feedback: int | None
    feedback_comment: str | None
    created_at: datetime | None

    model_config = {"from_attributes": True}


class SendMessage(BaseModel):
    employee_id: int
    content: str = Field(min_length=1, max_length=2000)


class ResumeAction(BaseModel):
    employee_id: int
    message_id: int
    approved: bool


class FeedbackIn(BaseModel):
    employee_id: int
    rating: Literal[1, -1] | None
    comment: str | None = Field(default=None, max_length=1000)


class AssistantStatus(BaseModel):
    llm_configured: bool
    llm_model: str
    step_models: dict[str, str] = {}
    reasoning_effort: str | None
    embedding_model: str | None
    sql_scoping: str = "row-level (employee: own records, manager: own + direct reports, HR: all)"


class ChatStats(BaseModel):
    conversations: int
    answers: int
    by_route: dict[str, int]
    avg_latency_ms: int | None
    p95_latency_ms: int | None
    avg_tokens: int | None
    policy_answer_rate: float | None
    grounded_rate: float | None
    actions_completed: int
    actions_declined: int
    feedback_up: int
    feedback_down: int
    helpful_rate: float | None
