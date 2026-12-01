"""Test doubles: a scripted LLM (no API calls, no tokens) and small policy documents."""

from collections import defaultdict

from langchain_core.runnables import RunnableLambda


class ScriptedLLM:
    """Stands in for ChatOpenAI. `with_structured_output(Schema)` returns the next
    pre-scripted object for that schema and records the prompt it was given."""

    def __init__(self, script: dict):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = defaultdict(int)
        self.prompts = defaultdict(list)

    def with_structured_output(self, schema, **_kwargs):
        def respond(prompt):
            name = schema.__name__
            self.calls[name] += 1
            self.prompts[name].append(str(prompt))
            queue = self.script.get(schema)
            if not queue:
                raise AssertionError(f"Unexpected LLM call for {name}")
            return queue.pop(0)

        return RunnableLambda(respond)


LEAVE_MD = """---
doc_id: test-leave
title: Test Leave Policy
category: leave
version: "3.0"
effective_date: 2026-01-01
status: active
owner: HR
applies_to: Everyone
keywords: [sick leave, annual leave]
---

# Test Leave Policy

## 1. Purpose
Explains leave.

## 4. Types of Leave
### 4.1 Annual Leave
Employees get 18 days of annual leave. Carry forward is capped at 10 days.

### 4.2 Sick Leave
Employees get 10 days of sick leave. A medical certificate is required beyond 2 consecutive days.
"""

TRAVEL_MD = """---
doc_id: test-travel
title: Test Travel Policy
category: finance
version: "1.0"
effective_date: 2026-04-01
status: active
---

# Test Travel Policy

## 6. Accommodation
Hotel limit in Tier 1 cities such as Mumbai is INR 7,000 per night.
"""

OLD_MD = """---
doc_id: test-leave-old
title: Old Leave Policy
category: leave
version: "2.0"
effective_date: 2024-01-01
status: superseded
---

# Old Leave Policy

## 1. Entitlement
Employees get 20 days of annual leave and 10 days of sick leave.
"""


from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402


class FakeToolModel(GenericFakeChatModel):
    """Tool-calling chat model for agent tests: replays scripted AIMessages (with tool_calls)."""

    def bind_tools(self, tools, **_kwargs):
        return self


def tool_call(name: str, call_id: str = "c1", **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class StepModels:
    """Different fake per step, like ModelRouter: StepModels(default, agent=fake_tool_model)."""

    def __init__(self, default, **per_step):
        self.default, self.per_step = default, per_step

    def __call__(self, step):
        return self.per_step.get(step, self.default)
