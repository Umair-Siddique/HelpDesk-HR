"""Per-step model selection and cost accounting (no API calls)."""

import pytest

from app.core.config import Settings
from app.rag.llm import STEPS, ModelRouter, for_step, summarize_usage


def settings(**kw):
    return Settings(openai_api_key="sk-test", **kw)


def test_steps_use_default_model_unless_overridden():
    router = ModelRouter(settings(llm_model="gpt-5.4-nano", llm_step_models={"sql": "gpt-5.4-mini"}))
    plan = router.plan()
    assert plan["sql"] == "gpt-5.4-mini"
    assert {m for s, m in plan.items() if s != "sql"} == {"gpt-5.4-nano"}
    assert router("sql").model_name == "gpt-5.4-mini"
    assert router("route") is router("grade")  # one client per model name, shared by steps
    assert router("agent").use_responses_api and not router("route").use_responses_api


def test_unknown_step_is_rejected():
    with pytest.raises(ValueError, match="Unknown step"):
        ModelRouter(settings(llm_step_models={"sqll": "gpt-5.4-mini"}))
    with pytest.raises(ValueError):
        for_step(object(), "not-a-step")


def test_single_model_is_used_for_every_step():
    fake = object()
    assert all(for_step(fake, s) is fake for s in STEPS)


def test_cost_uses_each_models_price_and_cached_tokens():
    usage = {
        "gpt-5.4-nano-2026-03-17": {"input_tokens": 1_000_000, "output_tokens": 100_000,
                                    "input_token_details": {"cache_read": 200_000}},
        "gpt-5.4-mini-2026-03-17": {"input_tokens": 100_000, "output_tokens": 10_000},
    }
    out = summarize_usage(usage, settings())
    nano = 800_000 * 0.20 / 1e6 + 200_000 * 0.02 / 1e6 + 100_000 * 1.25 / 1e6
    mini = 100_000 * 0.75 / 1e6 + 10_000 * 4.50 / 1e6
    assert out["cost_usd"] == pytest.approx(nano + mini)
    assert out["total_tokens"] == 1_210_000


def test_unknown_model_price_gives_no_cost():
    assert summarize_usage({"some-other-model": {"input_tokens": 10, "output_tokens": 5}}, settings())["cost_usd"] is None
