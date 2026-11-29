"""Leave business rules (mirrors the HR Leave Policy document)."""

from datetime import date, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.models import Employee, LeaveBalance, LeaveRequest, LeaveType, PublicHoliday
from app.services.calendar import working_days
from app.services.leave_rules import ACTIVE_STATUSES, LeaveRecord, Violation, find_violations

ADVANCE_NOTICE_DAYS = 3  # Policy §5: planned leave must be applied 3 days in advance
SICK_DOC_THRESHOLD_DAYS = 2  # Policy §4.2: medical documentation beyond 2 consecutive days


def _holidays(db: Session, start: date, end: date) -> list[date]:
    return list(
        db.scalars(
            select(PublicHoliday.holiday_date).where(PublicHoliday.holiday_date.between(start, end))
        )
    )


def _record(r: LeaveRequest) -> LeaveRecord:
    return LeaveRecord(r.leave_request_id, r.employee_id, r.leave_type.code, r.start_date, r.end_date,
                       r.days, r.status)


def policy_violations(
    db: Session, *, employee_ids: list[int] | None = None, extra: LeaveRecord | None = None
) -> list[Violation]:
    """Pending/approved leave that breaks the policy. `extra` is a not-yet-saved application."""
    query = (
        select(LeaveRequest)
        .options(joinedload(LeaveRequest.leave_type))
        .where(LeaveRequest.status.in_(ACTIVE_STATUSES))
    )
    people = select(Employee.employee_id, Employee.joining_date)
    if employee_ids is not None:
        query = query.where(LeaveRequest.employee_id.in_(employee_ids))
        people = people.where(Employee.employee_id.in_(employee_ids))
    records = [_record(r) for r in db.scalars(query)]
    if extra is not None:
        records.append(extra)
    joining = {i: d for i, d in db.execute(people)}
    holidays = db.scalars(select(PublicHoliday.holiday_date))
    return find_violations(records, joining, holidays)


def violation_report(db: Session, *, employee_ids: list[int] | None = None) -> list[dict]:
    people = {e.employee_id: e for e in db.scalars(select(Employee))}
    rows = [
        {
            "employee_id": v.employee_id,
            "employee_name": people[v.employee_id].name,
            "leave_type_code": v.code,
            "rule": v.rule,
            "severity": v.severity,
            "status": v.status,
            "start_date": min(r.start for r in v.records),
            "end_date": max(r.end for r in v.records),
            "days": sum(r.days for r in v.records),
            "request_ids": [r.request_id for r in v.records],
            "message": v.message,
        }
        for v in policy_violations(db, employee_ids=employee_ids)
    ]
    return sorted(rows, key=lambda x: x["start_date"], reverse=True)


def get_leave_type(db: Session, leave_type_id: int) -> LeaveType:
    leave_type = db.get(LeaveType, leave_type_id)
    if leave_type is None:
        raise NotFoundError(f"Leave type {leave_type_id} not found")
    return leave_type


def pending_days(db: Session, employee_id: int, leave_type_id: int, year: int) -> float:
    rows = db.scalars(
        select(LeaveRequest.days).where(
            LeaveRequest.employee_id == employee_id,
            LeaveRequest.leave_type_id == leave_type_id,
            LeaveRequest.status == "pending",
            LeaveRequest.start_date >= date(year, 1, 1),
            LeaveRequest.start_date <= date(year, 12, 31),
        )
    )
    return float(sum(rows))


def get_balances(db: Session, employee_id: int, year: int) -> list[dict]:
    if db.get(Employee, employee_id) is None:
        raise NotFoundError(f"Employee {employee_id} not found")
    balances = db.scalars(
        select(LeaveBalance)
        .options(joinedload(LeaveBalance.leave_type))
        .where(LeaveBalance.employee_id == employee_id, LeaveBalance.year == year)
        .order_by(LeaveBalance.leave_type_id)
    ).all()
    result = []
    for b in balances:
        pending = pending_days(db, employee_id, b.leave_type_id, year)
        total = b.entitled_days + b.carried_forward_days
        result.append(
            {
                "leave_type_id": b.leave_type_id,
                "leave_type_code": b.leave_type.code,
                "leave_type_name": b.leave_type.name,
                "year": b.year,
                "entitled_days": b.entitled_days,
                "carried_forward_days": b.carried_forward_days,
                "used_days": b.used_days,
                "pending_days": pending,
                "available_days": total - b.used_days - pending,
            }
        )
    return result


def check_leave_application(
    db: Session,
    *,
    employee_id: int,
    leave_type_id: int,
    start_date: date,
    end_date: date,
    today: date | None = None,
) -> dict:
    """Run every policy rule without writing anything (raises DomainError on a violation).

    Used by apply_for_leave and by the AI assistant to preview a request before
    the employee approves it, so both paths enforce exactly the same rules.
    Returns {"leave_type", "days", "balance" (or None), "notes"}.
    """
    today = today or date.today()
    employee = db.get(Employee, employee_id)
    if employee is None:
        raise NotFoundError(f"Employee {employee_id} not found")
    leave_type = get_leave_type(db, leave_type_id)

    if end_date < start_date:
        raise ValidationError("End date must be on or after start date")
    if start_date.year != end_date.year:
        raise ValidationError("A leave request cannot span two calendar years; split it into two")

    days = working_days(start_date, end_date, _holidays(db, start_date, end_date))
    if days == 0:
        raise ValidationError("The selected dates contain no working days")

    if leave_type.requires_advance_notice and start_date < today + timedelta(days=ADVANCE_NOTICE_DAYS):
        raise ValidationError(
            f"{leave_type.name} must be applied at least {ADVANCE_NOTICE_DAYS} days in advance"
        )

    overlap = db.scalar(
        select(LeaveRequest.leave_request_id).where(
            LeaveRequest.employee_id == employee_id,
            LeaveRequest.status.in_(("pending", "approved")),
            LeaveRequest.start_date <= end_date,
            LeaveRequest.end_date >= start_date,
        )
    )
    if overlap is not None:
        raise ConflictError(f"Overlaps with existing leave request #{overlap}")

    balance = None
    if leave_type.tracks_balance:
        balance = next(
            (b for b in get_balances(db, employee_id, start_date.year) if b["leave_type_id"] == leave_type_id),
            None,
        )
        if balance is None:
            raise ValidationError(f"No {leave_type.name} balance set up for {start_date.year}")
        if days > balance["available_days"]:
            raise ValidationError(
                f"Insufficient {leave_type.name} balance: requested {days} day(s), "
                f"available {balance['available_days']:g}"
            )

    notes: list[str] = []
    candidate = LeaveRecord(None, employee_id, leave_type.code, start_date, end_date, days, "pending")
    for violation in policy_violations(db, employee_ids=[employee_id], extra=candidate):
        if candidate not in violation.records:
            continue
        if violation.severity == "violation":
            raise ValidationError(violation.message)
        notes.append(violation.message + ".")
    if leave_type.code == "SICK" and days > SICK_DOC_THRESHOLD_DAYS:
        notes.append("Medical documentation is mandatory for sick leave longer than 2 consecutive days.")
    if employee.employment_type == "contract":
        notes.append("Contract employees may be governed by separate agreements; HR will verify eligibility.")
    return {"leave_type": leave_type, "days": days, "balance": balance, "notes": notes}


def apply_for_leave(
    db: Session,
    *,
    employee_id: int,
    leave_type_id: int,
    start_date: date,
    end_date: date,
    reason: str | None,
    today: date | None = None,
) -> tuple[LeaveRequest, list[str]]:
    """Validate against policy rules and create a pending leave request.

    Returns the request plus non-blocking policy notes (e.g. documents needed).
    """
    check = check_leave_application(
        db, employee_id=employee_id, leave_type_id=leave_type_id,
        start_date=start_date, end_date=end_date, today=today,
    )
    request = LeaveRequest(
        employee_id=employee_id,
        leave_type_id=leave_type_id,
        start_date=start_date,
        end_date=end_date,
        days=check["days"],
        reason=reason,
        status="pending",
    )
    db.add(request)
    db.commit()
    db.refresh(request)
    return request, check["notes"]


def decide_leave_request(
    db: Session, request_id: int, *, action: str, approver_id: int | None
) -> LeaveRequest:
    request = db.get(LeaveRequest, request_id, options=[joinedload(LeaveRequest.leave_type)])
    if request is None:
        raise NotFoundError(f"Leave request {request_id} not found")
    if request.status != "pending":
        raise ConflictError(f"Leave request is already {request.status}")
    if approver_id is not None and db.get(Employee, approver_id) is None:
        raise NotFoundError(f"Approver {approver_id} not found")

    if action == "approve":
        # Re-checked here too: requests saved before a rule existed must not get approved.
        for violation in policy_violations(db, employee_ids=[request.employee_id]):
            if violation.severity == "violation" and any(r.request_id == request_id for r in violation.records):
                raise ValidationError(f"Cannot approve: {violation.message}")
        if request.leave_type.tracks_balance:
            balance = db.scalar(
                select(LeaveBalance).where(
                    LeaveBalance.employee_id == request.employee_id,
                    LeaveBalance.leave_type_id == request.leave_type_id,
                    LeaveBalance.year == request.start_date.year,
                )
            )
            if balance is None:
                raise ValidationError("No leave balance found for this request")
            balance.used_days += request.days
        request.status = "approved"
    elif action == "reject":
        request.status = "rejected"
    elif action == "cancel":
        request.status = "cancelled"
    else:
        raise ValidationError(f"Unknown action '{action}'")

    request.approver_id = approver_id
    request.decided_at = datetime.now()
    db.commit()
    db.refresh(request)
    return request
