"""Chat model factory and token accounting."""

from langchain_openai import ChatOpenAI

from app.core.config import Settings
from app.core.errors import DomainError


class LLMNotConfiguredError(DomainError):
    status_code = 503


def build_chat_model(settings: Settings) -> ChatOpenAI:
    if not settings.openai_api_key:
        raise LLMNotConfiguredError("OPENAI_API_KEY is not set. Add it to .env and restart the backend.")
    kwargs = {
        "model": settings.llm_model,
        "api_key": settings.openai_api_key,
        "max_retries": 2,
        "timeout": 60,
        "max_tokens": settings.llm_max_output_tokens,
    }
    if settings.llm_temperature is not None:
        kwargs["temperature"] = settings.llm_temperature
    if settings.llm_reasoning_effort:
        kwargs["reasoning_effort"] = settings.llm_reasoning_effort
    return ChatOpenAI(**kwargs)


def summarize_usage(usage_by_model: dict, settings: Settings) -> dict:
    """Collapse LangChain's per-model usage metadata into totals (+ optional cost)."""
    input_tokens = sum(u.get("input_tokens", 0) for u in usage_by_model.values())
    output_tokens = sum(u.get("output_tokens", 0) for u in usage_by_model.values())
    reasoning = sum(
        (u.get("output_token_details") or {}).get("reasoning", 0) for u in usage_by_model.values()
    )
    out = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": None,
    }
    if settings.llm_input_price_per_1m is not None and settings.llm_output_price_per_1m is not None:
        out["cost_usd"] = round(
            input_tokens / 1e6 * settings.llm_input_price_per_1m
            + output_tokens / 1e6 * settings.llm_output_price_per_1m,
            6,
        )
    return out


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
