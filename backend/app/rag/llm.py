"""Chat models (one per step, configurable), token accounting and error messages."""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.core.config import Settings
from app.core.errors import DomainError

# Every LLM step in the system. Each can use its own model via LLM_STEP_MODELS.
STEPS = {
    "route": "Router: picks the capability and rewrites the question",
    "plan": "RAG: rewrites search queries on a retry",
    "grade": "RAG: keeps the relevant passages, decides if they are enough",
    "generate": "RAG: writes the cited answer",
    "verify": "RAG: checks every claim against the passages",
    "sql": "Text-to-SQL: writes the query",
    "data_answer": "Text-to-SQL: summarises the rows",
    "merge": "Combines policy and data answers",
    "action": "Extracts a leave or expense request",
    "agent": "Tool-calling HR agent",
    "cypher": "Knowledge graph: writes the Cypher query",
    "graph_answer": "Knowledge graph: summarises the results",
}


# Steps that call tools. OpenAI only supports tools together with a reasoning effort on the
# Responses API, so these steps use it; the structured-output steps keep Chat Completions.
TOOL_STEPS = {"agent"}


class LLMNotConfiguredError(DomainError):
    status_code = 503


def build_chat_model(settings: Settings, model: str | None = None, responses_api: bool = False,
                     max_tokens: int | None = None) -> ChatOpenAI:
    if not settings.openai_api_key:
        raise LLMNotConfiguredError("OPENAI_API_KEY is not set. Add it to .env and restart the backend.")
    kwargs = {
        "model": model or settings.llm_model,
        "api_key": settings.openai_api_key,
        "max_retries": 2,
        "timeout": 60,
        "max_tokens": max_tokens or settings.llm_max_output_tokens,
    }
    if settings.llm_temperature is not None:
        kwargs["temperature"] = settings.llm_temperature
    if settings.llm_reasoning_effort:
        kwargs["reasoning_effort"] = settings.llm_reasoning_effort
    if responses_api:
        kwargs["use_responses_api"] = True
    return ChatOpenAI(**kwargs)


class ModelRouter:
    """Returns the chat model for a step: LLM_STEP_MODELS override, else LLM_MODEL.

    Models are created once per name (and API) and shared between steps."""

    def __init__(self, settings: Settings):
        unknown = set(settings.llm_step_models) - set(STEPS)
        if unknown:
            raise ValueError(f"Unknown step(s) in LLM_STEP_MODELS: {sorted(unknown)}. Valid: {sorted(STEPS)}")
        self.settings = settings
        self._models: dict[tuple[str, bool], ChatOpenAI] = {}

    def model_name(self, step: str) -> str:
        return self.settings.llm_step_models.get(step, self.settings.llm_model)

    def __call__(self, step: str) -> ChatOpenAI:
        key = (self.model_name(step), step in TOOL_STEPS)
        if key not in self._models:
            self._models[key] = build_chat_model(self.settings, *key)
        return self._models[key]

    def plan(self) -> dict[str, str]:
        return {step: self.model_name(step) for step in STEPS}


def for_step(llm, step: str) -> BaseChatModel:
    """`llm` is one model used for every step (e.g. a fake in tests), or a ModelRouter /
    any callable that maps a step name to a model."""
    if step not in STEPS:
        raise ValueError(f"Unknown LLM step '{step}'")
    if isinstance(llm, ModelRouter) or (callable(llm) and not hasattr(llm, "with_structured_output")):
        return llm(step)
    return llm


def _price(model: str, settings: Settings):
    # Usage is reported under the dated model id (gpt-5.4-nano-2026-03-17): match the longest prefix.
    matches = [name for name in settings.llm_prices if model.startswith(name)]
    return settings.llm_prices[max(matches, key=len)] if matches else None


def summarize_usage(usage_by_model: dict, settings: Settings) -> dict:
    """Collapse LangChain's per-model usage metadata into totals, with cost when prices are known."""
    input_tokens = sum(u.get("input_tokens", 0) for u in usage_by_model.values())
    output_tokens = sum(u.get("output_tokens", 0) for u in usage_by_model.values())
    reasoning = sum((u.get("output_token_details") or {}).get("reasoning", 0) for u in usage_by_model.values())
    cost, priced = 0.0, True
    for model, u in usage_by_model.items():
        price = _price(model, settings)
        if price is None:
            priced = False
            continue
        cached = (u.get("input_token_details") or {}).get("cache_read", 0) or 0
        cost += ((u.get("input_tokens", 0) - cached) * price[0] + cached * price[1]
                 + u.get("output_tokens", 0) * price[2]) / 1e6
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": round(cost, 6) if priced else None,
        "models": sorted(usage_by_model),
    }


def describe_llm_error(exc: Exception) -> tuple[int, str]:
    """Map an exception from an LLM run to (HTTP status, user-facing message)."""
    import openai

    if isinstance(exc, DomainError):
        return exc.status_code, exc.message
    if isinstance(exc, openai.AuthenticationError):
        return 503, "OpenAI rejected the API key. Set a valid OPENAI_API_KEY in .env and restart the backend."
    if isinstance(exc, openai.RateLimitError):
        return 429, "OpenAI rate limit or quota exceeded. Try again shortly or check billing."
    if isinstance(exc, openai.APIConnectionError):
        return 503, "Could not reach OpenAI. Check your internet connection."
    if isinstance(exc, openai.APIError):
        return 502, f"OpenAI error: {exc.message}"
    return 500, "Something went wrong while generating the answer. Please try again."
