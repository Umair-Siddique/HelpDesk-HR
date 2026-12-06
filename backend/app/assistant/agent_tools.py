"""Tools for the HR self-service agent (LangChain @tool functions).

The agent decides which tools to call and in what order, for requests that need
several steps ("if I have enough balance, book next Monday"). Safety rules:

- Tools read the signed-in user from the run's context (AgentContext), which the
  assistant sets from the session; there is no employee_id argument, so the model
  can never read or act for someone else.
- Read tools only look things up. Tools that change data (apply, cancel, submit)
  reuse prepare_action/execute_action: the same business rules as the forms, and
  an approval card. `interrupt()` pauses the whole conversation until the user
  clicks Approve or Reject; nothing is written before that.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from langchain_core.tools import tool
from langgraph.runtime import get_runtime
from langgraph.types import interrupt
from sqlalchemy import select
from sqlalchemy.orm import joinedload

from app.assistant.actions import (
    EXPENSE_CATEGORIES,
    execute_action,
    fmt_date,
    leave_type_code,
    parse_date,
    prepare_action,
)
from app.assistant.prompts import ActionRequest
from app.core.errors import DomainError
from app.db.models import LeaveRequest, LeaveType, PublicHoliday
from app.services import leave as leave_service

LEAVE_TYPES = "ANNUAL, SICK, CASUAL, MATERNITY, PATERNITY, BEREAVEMENT, UNPAID"
WRITE_TOOLS = {"apply_for_leave", "cancel_leave_request", "submit_expense_claim"}


def _request(**fields) -> ActionRequest:
    blank = dict(action="unsupported", leave_type=None, start_date=None, end_date=None, reason=None, category=None,
                 amount=None, expense_date=None, description=None, request_id=None, decision=None)
    return ActionRequest(**{**blank, **fields})


@dataclass
class AgentContext:
    """Per-request context: who is asking (from the session) and today's date."""

    user: dict
    today: date
    log: dict = field(default_factory=lambda: {"action": None})  # latest approval card and its outcome


def build_agent_tools(session_factory, policy_search: Callable[[str], list[dict]] | None = None) -> list:
    """The agent's tools. Built once; each call reads the user from the run's AgentContext."""

    def _ctx() -> AgentContext:
        return get_runtime(AgentContext).context

    def _approve_and_run(req: ActionRequest) -> str:
        ctx = _ctx()
        user, today, log = ctx.user, ctx.today, ctx.log
        with session_factory() as db:
            card = prepare_action(db, user, req, today)
        if card["status"] != "awaiting_approval":  # missing details or a rule says no
            log["action"] = card
            return card["message"]
        decision = interrupt({"type": "approval", "action": card})  # pauses until Approve / Reject
        if not (decision.get("approved") if isinstance(decision, dict) else decision):
            log["action"] = {**card, "status": "declined", "message": "The user rejected this. Nothing was saved."}
            return "The user rejected the request. Nothing was saved."
        try:
            with session_factory() as db:
                result = execute_action(db, user, card, today)
        except DomainError as exc:
            log["action"] = {**card, "status": "failed", "message": f"Could not save: {exc.message}."}
            return f"Could not save: {exc.message}"
        log["action"] = {**card, "status": "done", "message": result["message"], "record_id": result["record_id"]}
        return f"Saved. {result['message']}"

    @tool
    def get_my_leave_balance(year: int | None = None) -> str:
        """Leave balance of the signed-in user for a year (default: this year): entitled, used, pending, available."""
        ctx = _ctx()
        with session_factory() as db:
            rows = leave_service.get_balances(db, ctx.user["employee_id"], year or ctx.today.year)
        if not rows:
            return "No leave balances found."
        return "\n".join(f"{b['leave_type_code']}: available {b['available_days']:g} (entitled "
                         f"{b['entitled_days']:g} + carried {b['carried_forward_days']:g}, used {b['used_days']:g}, "
                         f"pending {b['pending_days']:g})" for b in rows)

    @tool
    def list_my_leave_requests(status: str | None = None) -> str:
        """The signed-in user's leave requests, newest first. Optional status: pending, approved, rejected, cancelled."""
        me = _ctx().user["employee_id"]
        with session_factory() as db:
            query = (select(LeaveRequest).options(joinedload(LeaveRequest.leave_type))
                     .where(LeaveRequest.employee_id == me).order_by(LeaveRequest.start_date.desc()).limit(15))
            if status:
                query = query.where(LeaveRequest.status == status.lower())
            rows = list(db.scalars(query))
        if not rows:
            return "No matching leave requests."
        return "\n".join(f"#{r.leave_request_id} {r.leave_type.code} {r.start_date} to {r.end_date} "
                         f"({r.days:g} working days) {r.status}" for r in rows)

    @tool
    def list_public_holidays(from_date: str | None = None, to_date: str | None = None) -> str:
        """Company public holidays between two dates (YYYY-MM-DD). Defaults: today to the end of this year."""
        try:
            start = parse_date(from_date) if from_date else _ctx().today
            end = parse_date(to_date) if to_date else date(start.year, 12, 31)
        except ValueError:
            return "Dates must be YYYY-MM-DD."
        with session_factory() as db:
            rows = list(db.scalars(select(PublicHoliday).where(PublicHoliday.holiday_date.between(start, end))
                                   .order_by(PublicHoliday.holiday_date)))
        return "\n".join(f"{fmt_date(h.holiday_date)}: {h.name}" for h in rows) or "No public holidays in that period."

    @tool
    def check_leave_request(leave_type: str, start_date: str, end_date: str | None = None) -> str:
        """Check a possible leave request against the leave policy without saving anything.
        Returns the working days and the balance afterwards, or the rule that blocks it.
        leave_type is one of: ANNUAL, SICK, CASUAL, MATERNITY, PATERNITY, BEREAVEMENT, UNPAID."""
        ctx = _ctx()
        me, today = ctx.user["employee_id"], ctx.today
        try:
            start = parse_date(start_date)
            end = parse_date(end_date) if end_date else start
            with session_factory() as db:
                lt = db.scalar(select(LeaveType).where(LeaveType.code == (leave_type_code(leave_type) or "")))
                if lt is None:
                    return f"Unknown leave type '{leave_type}'. Use one of: {LEAVE_TYPES}."
                check = leave_service.check_leave_application(db, employee_id=me, leave_type_id=lt.leave_type_id,
                                                              start_date=start, end_date=end, today=today)
        except ValueError:
            return "Dates must be YYYY-MM-DD."
        except DomainError as exc:
            return f"Not allowed: {exc.message}"
        after = (f", balance afterwards {check['balance']['available_days'] - check['days']:g}"
                 if check["balance"] else "")
        notes = (" Notes: " + " ".join(check["notes"])) if check["notes"] else ""
        return f"Allowed: {check['days']:g} working day(s){after}.{notes}"

    @tool
    def search_hr_policies(query: str) -> str:
        """Search ABC Corporation's HR policy documents. Returns the most relevant passages with their source."""
        if policy_search is None:
            return "Policy search is not available."
        hits = policy_search(query)[:4]
        if not hits:
            return "Nothing relevant found in the policies."
        return "\n\n".join(f"[{h['metadata']['title']} > {h['metadata']['section']}]\n{h['text'][:700]}" for h in hits)

    @tool
    def apply_for_leave(leave_type: str, start_date: str, end_date: str | None = None, reason: str | None = None) -> str:
        """Apply for leave for the signed-in user. The user sees a confirmation card and must approve it;
        the result says whether it was saved. leave_type is one of: ANNUAL, SICK, CASUAL, MATERNITY,
        PATERNITY, BEREAVEMENT, UNPAID. Dates are YYYY-MM-DD."""
        return _approve_and_run(_request(action="apply_leave", leave_type=leave_type_code(leave_type),
                                         start_date=start_date, end_date=end_date or start_date, reason=reason))

    @tool
    def cancel_leave_request(request_id: int) -> str:
        """Cancel one of the signed-in user's own pending leave requests. Needs the user's approval."""
        return _approve_and_run(_request(action="cancel_leave", request_id=request_id))

    @tool
    def submit_expense_claim(category: str, amount: float, expense_date: str | None = None,
                             description: str | None = None) -> str:
        """Submit an expense claim for the signed-in user. Needs the user's approval.
        category is one of: travel, accommodation, meals, equipment, training, internet, other. Amount in INR."""
        if category.lower() not in EXPENSE_CATEGORIES:
            return f"Unknown category '{category}'. Use one of: {', '.join(EXPENSE_CATEGORIES)}."
        return _approve_and_run(_request(action="submit_expense", category=category.lower(), amount=amount,
                                         expense_date=expense_date, description=description))

    return [get_my_leave_balance, list_my_leave_requests, list_public_holidays, check_leave_request,
            search_hr_policies, apply_for_leave, cancel_leave_request, submit_expense_claim]
