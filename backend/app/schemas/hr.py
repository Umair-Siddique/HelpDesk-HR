from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ExpenseCategory = Literal["travel", "accommodation", "meals", "equipment", "training", "internet", "other"]


class LeaveViolationOut(BaseModel):
    employee_id: int
    employee_name: str
    leave_type_code: str
    rule: str
    severity: str
    status: str
    start_date: date
    end_date: date
    days: float
    request_ids: list[int]
    message: str


class LeaveTypeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    leave_type_id: int
    code: str
    name: str
    annual_entitlement_days: float | None
    max_carry_forward_days: float
    requires_advance_notice: bool
    is_paid: bool
    description: str | None


class LeaveBalanceOut(BaseModel):
    leave_type_id: int
    leave_type_code: str
    leave_type_name: str
    year: int
    entitled_days: float
    carried_forward_days: float
    used_days: float
    pending_days: float
    available_days: float


class LeaveRequestCreate(BaseModel):
    employee_id: int
    leave_type_id: int
    start_date: date
    end_date: date
    reason: str | None = Field(default=None, max_length=500)


class LeaveRequestOut(BaseModel):
    leave_request_id: int
    employee_id: int
    employee_name: str
    leave_type_id: int
    leave_type_name: str
    start_date: date
    end_date: date
    days: float
    reason: str | None
    status: str
    approver_id: int | None
    approver_name: str | None
    created_at: datetime | None
    decided_at: datetime | None


class LeaveRequestCreated(LeaveRequestOut):
    policy_notes: list[str] = []


class Decision(BaseModel):
    action: str = Field(description="approve | reject | cancel (leave) / approve | reject | reimburse (expense)")
    approver_id: int | None = None


class HolidayOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    holiday_id: int
    holiday_date: date
    name: str


class ExpenseClaimCreate(BaseModel):
    employee_id: int
    category: ExpenseCategory
    amount: float = Field(gt=0, le=1_000_000)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    expense_date: date
    description: str | None = Field(default=None, max_length=500)


class ExpenseClaimOut(BaseModel):
    expense_claim_id: int
    employee_id: int
    employee_name: str
    category: str
    amount: float
    currency: str
    expense_date: date
    description: str | None
    status: str
    approver_id: int | None
    submitted_at: datetime | None
    decided_at: datetime | None
