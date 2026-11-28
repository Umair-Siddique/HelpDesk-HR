"""Employees, org setup (roles/shifts/streams), allocations, stream views, dashboard."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.db.models import Role, Shift, Stream
from app.db.session import get_db
from app.schemas.workforce import (
    AllocationCreate,
    AllocationHistoryOut,
    DashboardSummaryOut,
    EmployeeCreate,
    EmployeeOut,
    EmployeeUpdate,
    RoleCreate,
    RoleOut,
    ShiftCreate,
    ShiftOut,
    StreamCreate,
    StreamMatrixOut,
    StreamOut,
)
from app.services import workforce

router = APIRouter()
DB = Annotated[Session, Depends(get_db)]


# ---- Dashboard ----


@router.get("/dashboard/summary", response_model=DashboardSummaryOut, tags=["dashboard"])
def dashboard_summary(db: DB):
    return workforce.dashboard_summary(db)


# ---- Employees ----


@router.get("/employees", response_model=list[EmployeeOut], tags=["employees"])
def list_employees(
    db: DB,
    search: str | None = None,
    department: str | None = None,
    stream_id: int | None = None,
    shift_id: int | None = None,
):
    return workforce.list_employees(
        db, search=search, department=department, stream_id=stream_id, shift_id=shift_id
    )


@router.get("/employees/departments", response_model=list[str], tags=["employees"])
def list_departments(db: DB):
    return workforce.departments(db)


@router.get("/employees/{employee_id}", response_model=EmployeeOut, tags=["employees"])
def get_employee(employee_id: int, db: DB):
    return workforce.get_employee(db, employee_id)


@router.post("/employees", response_model=EmployeeOut, status_code=status.HTTP_201_CREATED, tags=["employees"])
def create_employee(payload: EmployeeCreate, db: DB):
    return workforce.create_employee(db, **payload.model_dump())


@router.patch("/employees/{employee_id}", response_model=EmployeeOut, tags=["employees"])
def update_employee(employee_id: int, payload: EmployeeUpdate, db: DB):
    return workforce.update_employee(db, employee_id, **payload.model_dump(exclude_unset=True))


@router.get(
    "/employees/{employee_id}/allocations", response_model=list[AllocationHistoryOut], tags=["employees"]
)
def employee_allocations(employee_id: int, db: DB):
    workforce.get_employee(db, employee_id)  # 404 if missing
    return workforce.allocation_history(db, employee_id)


# ---- Allocations ----


@router.post(
    "/allocations", response_model=EmployeeOut, status_code=status.HTTP_201_CREATED, tags=["allocations"]
)
def allocate(payload: AllocationCreate, db: DB):
    return workforce.allocate_employee(db, **payload.model_dump())


# ---- Org setup ----


@router.get("/roles", response_model=list[RoleOut], tags=["org"])
def list_roles(db: DB):
    return db.scalars(select(Role).order_by(Role.role_name)).all()


@router.post("/roles", response_model=RoleOut, status_code=status.HTTP_201_CREATED, tags=["org"])
def create_role(payload: RoleCreate, db: DB):
    role = Role(**payload.model_dump())
    db.add(role)
    db.commit()
    return role


@router.get("/shifts", response_model=list[ShiftOut], tags=["org"])
def list_shifts(db: DB):
    return db.scalars(select(Shift).order_by(Shift.start_time)).all()


@router.post("/shifts", response_model=ShiftOut, status_code=status.HTTP_201_CREATED, tags=["org"])
def create_shift(payload: ShiftCreate, db: DB):
    shift = Shift(**payload.model_dump())
    db.add(shift)
    db.commit()
    return shift


@router.get("/streams", response_model=list[StreamOut], tags=["org"])
def list_streams(db: DB):
    return db.scalars(select(Stream).order_by(Stream.stream_id)).all()


@router.post("/streams", response_model=StreamOut, status_code=status.HTTP_201_CREATED, tags=["org"])
def create_stream(payload: StreamCreate, db: DB):
    stream = Stream(**payload.model_dump())
    db.add(stream)
    db.commit()
    return stream


@router.get("/streams/{stream_id}/matrix", response_model=StreamMatrixOut, tags=["org"])
def stream_matrix(stream_id: int, db: DB):
    return workforce.stream_matrix(db, stream_id)


@router.get("/streams/{stream_id}", response_model=StreamOut, tags=["org"])
def get_stream(stream_id: int, db: DB):
    stream = db.get(Stream, stream_id)
    if stream is None:
        raise NotFoundError(f"Stream {stream_id} not found")
    return stream

