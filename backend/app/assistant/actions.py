"""HR actions the assistant can take, always with the employee's approval.

prepare_action()  validates the request with the SAME service-layer rules the UI
                  uses (balance, 3-day notice, overlaps, permissions) and builds a
                  preview card. Nothing is written.
execute_action()  runs only after the human approves (LangGraph interrupt), and the
                  service re-checks every rule at that moment.

The acting employee always comes from the session, never from the LLM output,
so a prompt cannot make the assistant act for someone else.
"""

import re
from datetime import date, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.assistant.prompts import ActionRequest
from app.core.errors import DomainError, ValidationError
from app.db.models import Employee, LeaveRequest, LeaveType
from app.services import expenses as expense_service
from app.services import leave as leave_service

TITLES = {
    "apply_leave": "Apply for leave",
    "submit_expense": "Submit expense claim",
    "cancel_leave": "Cancel leave request",
    "decide_leave": "Decide leave request",
}
EXPENSE_CATEGORIES = ("travel", "accommodation", "meals", "equipment", "training", "internet", "other")
CLAIM_DEADLINE_DAYS = 30  # Expense Reimbursement Policy §3
CLAIM_REJECT_AFTER_DAYS = 90


def fmt_date(d: date) -> str:
    # Not strftime("%-d"): "%-d" exists only on Linux/macOS and raises ValueError on Windows.
    return f"{d:%a} {d.day} {d:%b %Y}"


def fmt_inr(amount: float) -> str:
    return f"INR {amount:,.0f}" if float(amount).is_integer() else f"INR {amount:,.2f}"


LEAVE_CODES = ("ANNUAL", "SICK", "CASUAL", "MATERNITY", "PATERNITY", "BEREAVEMENT", "UNPAID")
# Everyday names for the leave types, so "vacation", "CL" or "Casual Leave" all work.
LEAVE_SYNONYMS = {
    "VACATION": "ANNUAL", "HOLIDAY": "ANNUAL", "PTO": "ANNUAL", "EARNED": "ANNUAL", "PRIVILEGE": "ANNUAL",
    "EL": "ANNUAL", "PL": "ANNUAL", "AL": "ANNUAL", "MEDICAL": "SICK", "SL": "SICK", "CL": "CASUAL",
    "COMPASSIONATE": "BEREAVEMENT", "LOP": "UNPAID", "LWP": "UNPAID",
}
DATE_FORMATS = ("%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y", "%d %B, %Y", "%B %d, %Y", "%b %d, %Y")


def leave_type_code(value: str | None) -> str | None:
    """'Casual Leave', 'casual', 'CL' or 'vacation' -> the leave type code; None if not recognised."""
    words = re.sub(r"[^A-Z]+", " ", (value or "").upper()).split()
    for word in words:
        if word in LEAVE_CODES:
            return word
    for word in words:
        if word in LEAVE_SYNONYMS:
            return LEAVE_SYNONYMS[word]
    if "LOSS OF PAY" in " ".join(words) or "WITHOUT PAY" in " ".join(words):
        return "UNPAID"
    return None


def parse_date(value: str) -> date:
    """YYYY-MM-DD, plus a few unambiguous spellings a model may return ("10 December 2026"). Raises ValueError."""
    text = value.strip()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date '{value}'")


def _parse_date(value: str | None, label: str) -> date | None:
    if not value:
        return None
    try:
        return parse_date(value)
    except ValueError as exc:
        raise ValidationError(f"I couldn't read the {label} '{value}'. Please give a date like 2026-12-03.") from exc


def _reply(status: str, action_type: str, message: str) -> dict:
    return {"type": action_type, "title": TITLES.get(action_type, "Request"), "status": status, "message": message,
            "fields": [], "notes": [], "params": {}}


def _proposal(action_type: str, fields: list[tuple[str, str]], params: dict, notes: list[str] | None = None) -> dict:
    return {
        "type": action_type,
        "title": TITLES[action_type],
        "status": "awaiting_approval",
        "message": "Please review the details and confirm.",
        "fields": [{"label": k, "value": v} for k, v in fields],
        "notes": notes or [],
        "params": params,
    }


def _leave_line(r: LeaveRequest) -> str:
    span = fmt_date(r.start_date) if r.start_date == r.end_date else f"{fmt_date(r.start_date)} – {fmt_date(r.end_date)}"
    return f"#{r.leave_request_id} {r.employee.name}: {r.leave_type.name}, {span} ({r.days:g} day(s))"


def _pending_requests(db: Session, user: dict, *, own: bool) -> list[LeaveRequest]:
    query = (
        select(LeaveRequest)
        .options(joinedload(LeaveRequest.employee), joinedload(LeaveRequest.leave_type))
        .where(LeaveRequest.status == "pending")
        .order_by(LeaveRequest.start_date)
        .limit(10)
    )
    if own:
        query = query.where(LeaveRequest.employee_id == user["employee_id"])
    elif user["access_role"] == "manager":
        query = query.join(Employee, Employee.employee_id == LeaveRequest.employee_id).where(
            Employee.manager_id == user["employee_id"]
        )
    else:  # HR: anyone except themselves
        query = query.where(LeaveRequest.employee_id != user["employee_id"])
    return list(db.scalars(query).unique())


def prepare_action(db: Session, user: dict, req: ActionRequest, today: date) -> dict:
    try:
        if req.action == "apply_leave":
            return _prepare_leave(db, user, req, today)
        if req.action == "submit_expense":
            return _prepare_expense(user, req, today)
        if req.action == "cancel_leave":
            return _prepare_cancel(db, user, req)
        if req.action == "decide_leave":
            return _prepare_decision(db, user, req)
    except DomainError as exc:
        return _reply("invalid", req.action, f"I can't submit this yet: {exc.message}.")
    return _reply(
        "unsupported", req.action,
        "I can apply for leave, submit an expense claim, cancel a pending leave request, or (for managers "
        "and HR) approve or reject leave. For anything else, please use the HR portal or contact HR.",
    )


def _prepare_leave(db: Session, user: dict, req: ActionRequest, today: date) -> dict:
    types = {lt.code: lt for lt in db.scalars(select(LeaveType))}
    code = leave_type_code(req.leave_type) or ""
    missing = []
    if code not in types:
        missing.append("leave type (" + ", ".join(lt.name for lt in types.values()) + ")")
    if not req.start_date:
        missing.append("dates")
    if missing:
        return _reply("needs_info", "apply_leave", f"Sure, I can apply for leave. Please tell me the {' and the '.join(missing)}.")

    leave_type = types[code]
    start = _parse_date(req.start_date, "start date")
    end = _parse_date(req.end_date, "end date") or start
    check = leave_service.check_leave_application(
        db, employee_id=user["employee_id"], leave_type_id=leave_type.leave_type_id,
        start_date=start, end_date=end, today=today,
    )
    fields = [
        ("Leave type", leave_type.name),
        ("From", fmt_date(start)),
        ("To", fmt_date(end)),
        ("Working days", f"{check['days']:g}"),
    ]
    if check["balance"] is not None:
        fields.append(("Balance after this request", f"{check['balance']['available_days'] - check['days']:g} day(s)"))
    fields.append(("Reason", req.reason or "—"))
    fields.append(("Approver", user.get("manager_name") or "HR"))
    params = {"leave_type_id": leave_type.leave_type_id, "start_date": start.isoformat(),
              "end_date": end.isoformat(), "reason": req.reason}
    return _proposal("apply_leave", fields, params, check["notes"])


def _prepare_expense(user: dict, req: ActionRequest, today: date) -> dict:
    missing = []
    if not req.category:
        missing.append("category (" + ", ".join(EXPENSE_CATEGORIES) + ")")
    if not req.amount:
        missing.append("amount in INR")
    if missing:
        return _reply("needs_info", "submit_expense",
                      f"Sure, I can submit an expense claim. Please tell me the {' and the '.join(missing)}.")
    if req.amount <= 0:
        raise ValidationError("the amount must be greater than zero")
    notes = []
    expense_date = _parse_date(req.expense_date, "expense date")
    if expense_date is None:
        expense_date = today
        notes.append("No expense date was given, so today's date is used.")
    if expense_date > today:
        raise ValidationError("the expense date cannot be in the future")
    age = (today - expense_date).days
    if age > CLAIM_REJECT_AFTER_DAYS:
        raise ValidationError(f"claims more than {CLAIM_REJECT_AFTER_DAYS} days after the expense date are rejected "
                              "under the Expense Reimbursement Policy")
    if age > CLAIM_DEADLINE_DAYS:
        notes.append(f"This claim is {age} days old; the policy asks for claims within {CLAIM_DEADLINE_DAYS} days.")
    notes.append("Keep the receipt; your approver may ask for it.")
    fields = [
        ("Category", req.category.title()),
        ("Amount", fmt_inr(req.amount)),
        ("Expense date", fmt_date(expense_date)),
        ("Description", req.description or "—"),
        ("Approver", user.get("manager_name") or "HR"),
    ]
    params = {"category": req.category, "amount": round(req.amount, 2), "expense_date": expense_date.isoformat(),
              "description": req.description}
    return _proposal("submit_expense", fields, params, notes)


def _prepare_cancel(db: Session, user: dict, req: ActionRequest) -> dict:
    if not req.request_id:
        pending = _pending_requests(db, user, own=True)
        if not pending:
            return _reply("invalid", "cancel_leave", "You have no pending leave requests to cancel.")
        lines = "\n".join(f"- {_leave_line(r)}" for r in pending)
        return _reply("needs_info", "cancel_leave", f"Which request should I cancel? Your pending requests:\n\n{lines}")
    request = _load_request(db, req.request_id)
    if request is None or request.employee_id != user["employee_id"]:
        raise ValidationError(f"leave request #{req.request_id} is not one of your requests")
    if request.status != "pending":
        raise ValidationError(f"leave request #{request.leave_request_id} is already {request.status}")
    fields = [("Request", f"#{request.leave_request_id}"), ("Leave type", request.leave_type.name),
              ("Dates", f"{fmt_date(request.start_date)} – {fmt_date(request.end_date)}"),
              ("Working days", f"{request.days:g}")]
    return _proposal("cancel_leave", fields, {"request_id": request.leave_request_id})


def _prepare_decision(db: Session, user: dict, req: ActionRequest) -> dict:
    if user["access_role"] not in ("manager", "hr"):
        raise ValidationError("only managers and HR can approve or reject leave requests")
    if not req.request_id or not req.decision:
        pending = _pending_requests(db, user, own=False)
        if not pending:
            return _reply("invalid", "decide_leave", "There are no pending leave requests waiting for your decision.")
        lines = "\n".join(f"- {_leave_line(r)}" for r in pending)
        return _reply("needs_info", "decide_leave",
                      f"Which request, and should I approve or reject it? Pending requests:\n\n{lines}")
    request = _load_request(db, req.request_id)
    if request is None:
        raise ValidationError(f"leave request #{req.request_id} was not found")
    if request.employee_id == user["employee_id"]:
        raise ValidationError("you cannot decide your own leave request")
    if user["access_role"] == "manager" and request.employee.manager_id != user["employee_id"]:
        raise ValidationError(f"leave request #{request.leave_request_id} is not from one of your direct reports")
    if request.status != "pending":
        raise ValidationError(f"leave request #{request.leave_request_id} is already {request.status}")
    fields = [("Request", f"#{request.leave_request_id}"), ("Employee", request.employee.name),
              ("Leave type", request.leave_type.name),
              ("Dates", f"{fmt_date(request.start_date)} – {fmt_date(request.end_date)}"),
              ("Working days", f"{request.days:g}"), ("Reason", request.reason or "—"),
              ("Decision", req.decision.title())]
    return _proposal("decide_leave", fields, {"request_id": request.leave_request_id, "decision": req.decision})


def _load_request(db: Session, request_id: int) -> LeaveRequest | None:
    return db.get(LeaveRequest, request_id,
                  options=[joinedload(LeaveRequest.employee), joinedload(LeaveRequest.leave_type)])


def execute_action(db: Session, user: dict, action: dict, today: date) -> dict:
    """Perform an approved action. Returns {"message", "record_id"}; raises DomainError if a rule now fails."""
    p, kind = action["params"], action["type"]
    if kind == "apply_leave":
        request, notes = leave_service.apply_for_leave(
            db, employee_id=user["employee_id"], leave_type_id=p["leave_type_id"],
            start_date=date.fromisoformat(p["start_date"]), end_date=date.fromisoformat(p["end_date"]),
            reason=p.get("reason"), today=today,
        )
        approver = user.get("manager_name") or "HR"
        message = (f"Leave request **#{request.leave_request_id}** submitted: {request.days:g} working day(s) "
                   f"from {fmt_date(request.start_date)} to {fmt_date(request.end_date)}. "
                   f"It is now pending approval from {approver}.")
        if notes:
            message += "\n\n" + "\n".join(f"- {n}" for n in notes)
        return {"message": message, "record_id": request.leave_request_id}
    if kind == "submit_expense":
        claim = expense_service.submit_claim(
            db, employee_id=user["employee_id"], category=p["category"], amount=p["amount"],
            expense_date=date.fromisoformat(p["expense_date"]), description=p.get("description"), today=today,
        )
        return {"message": f"Expense claim **#{claim.expense_claim_id}** for {fmt_inr(claim.amount)} "
                           f"({claim.category}) submitted for approval.",
                "record_id": claim.expense_claim_id}
    if kind == "cancel_leave":
        request = leave_service.decide_leave_request(db, p["request_id"], action="cancel",
                                                     approver_id=user["employee_id"])
        return {"message": f"Leave request **#{request.leave_request_id}** has been cancelled.",
                "record_id": request.leave_request_id}
    if kind == "decide_leave":
        request = leave_service.decide_leave_request(db, p["request_id"], action=p["decision"],
                                                     approver_id=user["employee_id"])
        return {"message": f"Leave request **#{request.leave_request_id}** from {request.employee.name} "
                           f"is now **{request.status}**.",
                "record_id": request.leave_request_id}
    raise ValidationError(f"Unknown action '{kind}'")
