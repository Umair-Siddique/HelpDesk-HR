"""Employees, allocations and the stream/dashboard views."""

from datetime import date, timedelta

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.models import (
    Employee,
    EmployeeAllocation,
    ExpenseClaim,
    LeaveRequest,
    Role,
    Shift,
    Stream,
)
from app.services import leave as leave_service

Manager = aliased(Employee)


def _employee_rows_query():
    """Employees joined with their manager and *current* allocation."""
    return (
        select(
            Employee,
            Manager.name.label("manager_name"),
            Role.role_id,
            Role.role_name,
            Shift.shift_id,
            Shift.shift_name,
            Stream.stream_id,
            Stream.stream_name,
            EmployeeAllocation.start_date.label("allocation_start_date"),
        )
        .outerjoin(Manager, Employee.manager_id == Manager.employee_id)
        .outerjoin(
            EmployeeAllocation,
            (EmployeeAllocation.employee_id == Employee.employee_id) & EmployeeAllocation.end_date.is_(None),
        )
        .outerjoin(Role, EmployeeAllocation.role_id == Role.role_id)
        .outerjoin(Shift, EmployeeAllocation.shift_id == Shift.shift_id)
        .outerjoin(Stream, EmployeeAllocation.stream_id == Stream.stream_id)
    )


def _row_to_dict(row) -> dict:
    e: Employee = row.Employee
    return {
        "employee_id": e.employee_id,
        "name": e.name,
        "email": e.email,
        "department": e.department,
        "joining_date": e.joining_date,
        "manager_id": e.manager_id,
        "manager_name": row.manager_name,
        "access_role": e.access_role,
        "employment_type": e.employment_type,
        "role_id": row.role_id,
        "role_name": row.role_name,
        "shift_id": row.shift_id,
        "shift_name": row.shift_name,
        "stream_id": row.stream_id,
        "stream_name": row.stream_name,
        "allocation_start_date": row.allocation_start_date,
    }


def list_employees(
    db: Session,
    *,
    search: str | None = None,
    department: str | None = None,
    stream_id: int | None = None,
    shift_id: int | None = None,
) -> list[dict]:
    query = _employee_rows_query()
    if search:
        like = f"%{search.strip()}%"
        query = query.where(or_(Employee.name.ilike(like), Employee.email.ilike(like)))
    if department:
        query = query.where(Employee.department == department)
    if stream_id is not None:
        query = query.where(Stream.stream_id == stream_id)
    if shift_id is not None:
        query = query.where(Shift.shift_id == shift_id)
    return [_row_to_dict(r) for r in db.execute(query.order_by(Employee.name))]


def get_employee(db: Session, employee_id: int) -> dict:
    row = db.execute(_employee_rows_query().where(Employee.employee_id == employee_id)).first()
    if row is None:
        raise NotFoundError(f"Employee {employee_id} not found")
    return _row_to_dict(row)


def create_employee(db: Session, **fields) -> dict:
    if fields.get("manager_id") is not None and db.get(Employee, fields["manager_id"]) is None:
        raise NotFoundError(f"Manager {fields['manager_id']} not found")
    employee = Employee(**fields)
    db.add(employee)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("An employee with this email already exists") from exc
    leave_service.open_current_leave_years(db, employee_ids=[employee.employee_id])
    return get_employee(db, employee.employee_id)


def update_employee(db: Session, employee_id: int, **fields) -> dict:
    employee = db.get(Employee, employee_id)
    if employee is None:
        raise NotFoundError(f"Employee {employee_id} not found")
    if fields.get("manager_id") == employee_id:
        raise ValidationError("An employee cannot be their own manager")
    for key, value in fields.items():
        setattr(employee, key, value)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ConflictError("An employee with this email already exists") from exc
    return get_employee(db, employee_id)


def departments(db: Session) -> list[str]:
    return [d for d in db.scalars(select(Employee.department).distinct().order_by(Employee.department)) if d]


# --------------------------------------------------------------------------
# Allocations
# --------------------------------------------------------------------------


def allocation_history(db: Session, employee_id: int) -> list[dict]:
    rows = db.execute(
        select(EmployeeAllocation, Role.role_name, Shift.shift_name, Stream.stream_name)
        .join(Role)
        .join(Shift)
        .join(Stream)
        .where(EmployeeAllocation.employee_id == employee_id)
        .order_by(EmployeeAllocation.start_date.desc())
    )
    return [
        {
            "allocation_id": r.EmployeeAllocation.allocation_id,
            "role_name": r.role_name,
            "shift_name": r.shift_name,
            "stream_name": r.stream_name,
            "start_date": r.EmployeeAllocation.start_date,
            "end_date": r.EmployeeAllocation.end_date,
        }
        for r in rows
    ]


def allocate_employee(
    db: Session, *, employee_id: int, role_id: int, shift_id: int, stream_id: int, start_date: date
) -> dict:
    """Assign an employee; closes their current allocation the day before."""
    for model, pk, label in (
        (Employee, employee_id, "Employee"),
        (Role, role_id, "Role"),
        (Shift, shift_id, "Shift"),
        (Stream, stream_id, "Stream"),
    ):
        if db.get(model, pk) is None:
            raise NotFoundError(f"{label} {pk} not found")

    current = db.scalar(
        select(EmployeeAllocation).where(
            EmployeeAllocation.employee_id == employee_id, EmployeeAllocation.end_date.is_(None)
        )
    )
    if current is not None:
        if start_date <= current.start_date:
            raise ValidationError(
                f"Start date must be after the current allocation's start date ({current.start_date})"
            )
        current.end_date = start_date - timedelta(days=1)

    db.add(
        EmployeeAllocation(
            employee_id=employee_id,
            role_id=role_id,
            shift_id=shift_id,
            stream_id=stream_id,
            start_date=start_date,
        )
    )
    db.commit()
    return get_employee(db, employee_id)


# --------------------------------------------------------------------------
# Stream views + dashboard
# --------------------------------------------------------------------------


def stream_matrix(db: Session, stream_id: int) -> dict:
    """Role x Shift matrix of employee names for one stream (the original 'Stream Views')."""
    stream = db.get(Stream, stream_id)
    if stream is None:
        raise NotFoundError(f"Stream {stream_id} not found")
    rows = db.execute(
        select(Employee.employee_id, Employee.name, Role.role_name, Shift.shift_name, Shift.start_time)
        .join(EmployeeAllocation, EmployeeAllocation.employee_id == Employee.employee_id)
        .join(Role, EmployeeAllocation.role_id == Role.role_id)
        .join(Shift, EmployeeAllocation.shift_id == Shift.shift_id)
        .where(EmployeeAllocation.stream_id == stream_id, EmployeeAllocation.end_date.is_(None))
        .order_by(Role.role_name, Employee.name)
    ).all()

    shifts = sorted({(r.start_time or "", r.shift_name) for r in rows})
    shift_names = [name for _, name in shifts]
    matrix: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        matrix.setdefault(r.role_name, {s: [] for s in shift_names})[r.shift_name].append(
            {"employee_id": r.employee_id, "name": r.name}
        )
    return {
        "stream_id": stream.stream_id,
        "stream_name": stream.stream_name,
        "description": stream.description,
        "headcount": len(rows),
        "shifts": shift_names,
        "rows": [{"role_name": role, "cells": cells} for role, cells in matrix.items()],
    }


def dashboard_summary(db: Session, today: date | None = None) -> dict:
    today = today or date.today()
    headcount = db.scalar(select(func.count(Employee.employee_id))) or 0
    allocated = (
        db.scalar(
            select(func.count(func.distinct(EmployeeAllocation.employee_id))).where(
                EmployeeAllocation.end_date.is_(None)
            )
        )
        or 0
    )
    by_department = db.execute(
        select(Employee.department, func.count()).group_by(Employee.department).order_by(func.count().desc())
    ).all()
    by_stream = db.execute(
        select(Stream.stream_id, Stream.stream_name, func.count(EmployeeAllocation.allocation_id))
        .outerjoin(
            EmployeeAllocation,
            (EmployeeAllocation.stream_id == Stream.stream_id) & EmployeeAllocation.end_date.is_(None),
        )
        .group_by(Stream.stream_id)
        .order_by(Stream.stream_id)
    ).all()
    pending_leave = (
        db.scalar(select(func.count()).select_from(LeaveRequest).where(LeaveRequest.status == "pending")) or 0
    )
    on_leave_today = (
        db.scalar(
            select(func.count(func.distinct(LeaveRequest.employee_id))).where(
                LeaveRequest.status == "approved",
                LeaveRequest.start_date <= today,
                LeaveRequest.end_date >= today,
            )
        )
        or 0
    )
    pending_claims, pending_amount = db.execute(
        select(func.count(), func.coalesce(func.sum(ExpenseClaim.amount), 0)).where(
            ExpenseClaim.status == "submitted"
        )
    ).one()
    return {
        "headcount": headcount,
        "allocated": allocated,
        "unallocated": headcount - allocated,
        "on_leave_today": on_leave_today,
        "pending_leave_requests": pending_leave,
        "pending_expense_claims": pending_claims,
        "pending_expense_amount": float(pending_amount),
        "by_department": [{"name": d or "Unassigned", "count": c} for d, c in by_department],
        "by_stream": [{"stream_id": i, "name": n, "count": c} for i, n, c in by_stream],
    }
