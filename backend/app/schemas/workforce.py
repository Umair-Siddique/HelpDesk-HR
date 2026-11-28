from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

AccessRole = Literal["employee", "manager", "hr"]
EmploymentType = Literal["full_time", "contract"]


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---- Employees ----


class EmployeeCreate(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    department: str = Field(min_length=1, max_length=60)
    joining_date: date
    manager_id: int | None = None
    access_role: AccessRole = "employee"
    employment_type: EmploymentType = "full_time"

    @field_validator("name", "department")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class EmployeeUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=100)
    email: EmailStr | None = None
    department: str | None = None
    manager_id: int | None = None
    access_role: AccessRole | None = None
    employment_type: EmploymentType | None = None


class EmployeeOut(BaseModel):
    employee_id: int
    name: str
    email: str | None
    department: str | None
    joining_date: date | None
    manager_id: int | None
    manager_name: str | None
    access_role: str
    employment_type: str
    role_id: int | None
    role_name: str | None
    shift_id: int | None
    shift_name: str | None
    stream_id: int | None
    stream_name: str | None
    allocation_start_date: date | None


# ---- Roles / shifts / streams ----


class RoleCreate(BaseModel):
    role_name: str = Field(min_length=2, max_length=80)
    description: str | None = None


class RoleOut(ORMModel):
    role_id: int
    role_name: str
    description: str | None


class ShiftCreate(BaseModel):
    shift_name: str = Field(min_length=1, max_length=40)
    start_time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$", examples=["09:00"])
    end_time: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$", examples=["17:00"])


class ShiftOut(ORMModel):
    shift_id: int
    shift_name: str
    start_time: str | None
    end_time: str | None


class StreamCreate(BaseModel):
    stream_name: str = Field(min_length=2, max_length=60)
    description: str | None = None


class StreamOut(ORMModel):
    stream_id: int
    stream_name: str
    description: str | None


# ---- Allocations ----


class AllocationCreate(BaseModel):
    employee_id: int
    role_id: int
    shift_id: int
    stream_id: int
    start_date: date


class AllocationHistoryOut(BaseModel):
    allocation_id: int
    role_name: str
    shift_name: str
    stream_name: str
    start_date: date
    end_date: date | None


# ---- Stream view + dashboard ----


class MatrixEmployee(BaseModel):
    employee_id: int
    name: str


class MatrixRow(BaseModel):
    role_name: str
    cells: dict[str, list[MatrixEmployee]]


class StreamMatrixOut(BaseModel):
    stream_id: int
    stream_name: str
    description: str | None
    headcount: int
    shifts: list[str]
    rows: list[MatrixRow]


class NameCount(BaseModel):
    name: str
    count: int


class StreamCount(NameCount):
    stream_id: int


class DashboardSummaryOut(BaseModel):
    headcount: int
    allocated: int
    unallocated: int
    on_leave_today: int
    pending_leave_requests: int
    pending_expense_claims: int
    pending_expense_amount: float
    by_department: list[NameCount]
    by_stream: list[StreamCount]
