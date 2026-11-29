"""Leave management, public holidays and expense claims."""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased, joinedload

from app.db.models import Employee, ExpenseClaim, LeaveRequest, LeaveType, PublicHoliday
from app.db.session import get_db
from app.schemas.hr import (
    Decision,
    ExpenseClaimCreate,
    ExpenseClaimOut,
    HolidayOut,
    LeaveBalanceOut,
    LeaveRequestCreate,
    LeaveRequestCreated,
    LeaveRequestOut,
    LeaveTypeOut,
    LeaveViolationOut,
)
from app.services import expenses, leave

router = APIRouter()
DB = Annotated[Session, Depends(get_db)]


def _leave_out(r: LeaveRequest) -> dict:
    return {
        "leave_request_id": r.leave_request_id,
        "employee_id": r.employee_id,
        "employee_name": r.employee.name,
        "leave_type_id": r.leave_type_id,
        "leave_type_name": r.leave_type.name,
        "start_date": r.start_date,
        "end_date": r.end_date,
        "days": r.days,
        "reason": r.reason,
        "status": r.status,
        "approver_id": r.approver_id,
        "approver_name": r.approver.name if r.approver else None,
        "created_at": r.created_at,
        "decided_at": r.decided_at,
    }


def _expense_out(c: ExpenseClaim) -> dict:
    return {
        "expense_claim_id": c.expense_claim_id,
        "employee_id": c.employee_id,
        "employee_name": c.employee.name,
        "category": c.category,
        "amount": c.amount,
        "currency": c.currency,
        "expense_date": c.expense_date,
        "description": c.description,
        "status": c.status,
        "approver_id": c.approver_id,
        "submitted_at": c.submitted_at,
        "decided_at": c.decided_at,
    }


# ---- Leave ----


@router.get("/leave/types", response_model=list[LeaveTypeOut], tags=["leave"])
def list_leave_types(db: DB):
    return db.scalars(select(LeaveType).order_by(LeaveType.leave_type_id)).all()


@router.get("/employees/{employee_id}/leave-balances", response_model=list[LeaveBalanceOut], tags=["leave"])
def leave_balances(employee_id: int, db: DB, year: int | None = None):
    return leave.get_balances(db, employee_id, year or date.today().year)


@router.get("/leave/requests", response_model=list[LeaveRequestOut], tags=["leave"])
def list_leave_requests(
    db: DB,
    status: str | None = None,
    employee_id: int | None = None,
    manager_id: int | None = None,
    limit: int = 200,
):
    Emp = aliased(Employee)
    query = (
        select(LeaveRequest)
        .join(Emp, LeaveRequest.employee_id == Emp.employee_id)
        .options(
            joinedload(LeaveRequest.employee),
            joinedload(LeaveRequest.leave_type),
            joinedload(LeaveRequest.approver),
        )
        .order_by(LeaveRequest.start_date.desc())
        .limit(min(limit, 1000))
    )
    if status:
        query = query.where(LeaveRequest.status == status)
    if employee_id is not None:
        query = query.where(LeaveRequest.employee_id == employee_id)
    if manager_id is not None:
        query = query.where(Emp.manager_id == manager_id)
    return [_leave_out(r) for r in db.scalars(query).unique()]


@router.get("/leave/violations", response_model=list[LeaveViolationOut], tags=["leave"])
def leave_violations(db: DB, employee_id: int | None = None, manager_id: int | None = None):
    """Pending or approved leave that breaks a Leave Policy rule."""
    ids = None
    if employee_id is not None:
        ids = [employee_id]
    elif manager_id is not None:
        ids = list(db.scalars(select(Employee.employee_id).where(Employee.manager_id == manager_id)))
    return leave.violation_report(db, employee_ids=ids)


@router.post(
    "/leave/requests", response_model=LeaveRequestCreated, status_code=status.HTTP_201_CREATED, tags=["leave"]
)
def apply_for_leave(payload: LeaveRequestCreate, db: DB):
    request, notes = leave.apply_for_leave(db, **payload.model_dump())
    db.refresh(request, ["employee", "leave_type", "approver"])
    return {**_leave_out(request), "policy_notes": notes}


@router.post("/leave/requests/{request_id}/decision", response_model=LeaveRequestOut, tags=["leave"])
def decide_leave(request_id: int, payload: Decision, db: DB):
    request = leave.decide_leave_request(db, request_id, action=payload.action, approver_id=payload.approver_id)
    db.refresh(request, ["employee", "leave_type", "approver"])
    return _leave_out(request)


@router.get("/holidays", response_model=list[HolidayOut], tags=["leave"])
def list_holidays(db: DB, year: int | None = None):
    query = select(PublicHoliday).order_by(PublicHoliday.holiday_date)
    if year:
        query = query.where(PublicHoliday.holiday_date.between(date(year, 1, 1), date(year, 12, 31)))
    return db.scalars(query).all()


# ---- Expenses ----


@router.get("/expenses", response_model=list[ExpenseClaimOut], tags=["expenses"])
def list_expenses(
    db: DB,
    status: str | None = None,
    employee_id: int | None = None,
    category: str | None = None,
    limit: int = 200,
):
    query = (
        select(ExpenseClaim)
        .options(joinedload(ExpenseClaim.employee))
        .order_by(ExpenseClaim.expense_date.desc(), ExpenseClaim.expense_claim_id.desc())
        .limit(min(limit, 1000))
    )
    if status:
        query = query.where(ExpenseClaim.status == status)
    if employee_id is not None:
        query = query.where(ExpenseClaim.employee_id == employee_id)
    if category:
        query = query.where(ExpenseClaim.category == category)
    return [_expense_out(c) for c in db.scalars(query)]


@router.post("/expenses", response_model=ExpenseClaimOut, status_code=status.HTTP_201_CREATED, tags=["expenses"])
def submit_expense(payload: ExpenseClaimCreate, db: DB):
    claim = expenses.submit_claim(db, **payload.model_dump())
    db.refresh(claim, ["employee"])
    return _expense_out(claim)


@router.post("/expenses/{claim_id}/decision", response_model=ExpenseClaimOut, tags=["expenses"])
def decide_expense(claim_id: int, payload: Decision, db: DB):
    claim = expenses.decide_claim(db, claim_id, action=payload.action, approver_id=payload.approver_id)
    db.refresh(claim, ["employee"])
    return _expense_out(claim)
