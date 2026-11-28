"""ORM models.

The first five tables keep the names and columns of the original KGP_OPS.db
(Employee, Role, Shift, Stream, EmployeeAllocation) so existing SQL and the
legacy app keep working. Phase 1 adds HR self-service data: leave types,
balances, requests, expense claims and public holidays.
"""

from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Float,
    JSON,
    ForeignKey,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


# --------------------------------------------------------------------------
# Workforce (original schema, extended)
# --------------------------------------------------------------------------


class Employee(Base):
    __tablename__ = "Employee"

    employee_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    email: Mapped[str | None] = mapped_column(Text, unique=True)
    department: Mapped[str | None] = mapped_column(Text)
    joining_date: Mapped[date | None] = mapped_column(Date)
    # New in v3
    manager_id: Mapped[int | None] = mapped_column(
        ForeignKey("Employee.employee_id", ondelete="SET NULL")
    )
    access_role: Mapped[str] = mapped_column(String(20), default="employee", nullable=False)
    employment_type: Mapped[str] = mapped_column(String(20), default="full_time", nullable=False)

    manager: Mapped["Employee | None"] = relationship(remote_side=[employee_id])
    allocations: Mapped[list["EmployeeAllocation"]] = relationship(
        back_populates="employee", cascade="all, delete-orphan"
    )

    __table_args__ = (
        CheckConstraint("access_role IN ('employee','manager','hr')", name="ck_employee_access_role"),
        CheckConstraint("employment_type IN ('full_time','contract')", name="ck_employee_type"),
    )


class Role(Base):
    __tablename__ = "Role"

    role_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    role_name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)


class Shift(Base):
    __tablename__ = "Shift"

    shift_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    shift_name: Mapped[str] = mapped_column(Text, nullable=False)
    start_time: Mapped[str | None] = mapped_column(Text)  # "HH:MM"
    end_time: Mapped[str | None] = mapped_column(Text)  # "HH:MM"


class Stream(Base):
    __tablename__ = "Stream"

    stream_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    stream_name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)


class EmployeeAllocation(Base):
    """Which role/shift/stream an employee works in. end_date NULL = current."""

    __tablename__ = "EmployeeAllocation"

    allocation_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("Employee.employee_id", ondelete="CASCADE"), nullable=False
    )
    role_id: Mapped[int] = mapped_column(ForeignKey("Role.role_id", ondelete="RESTRICT"), nullable=False)
    shift_id: Mapped[int] = mapped_column(ForeignKey("Shift.shift_id", ondelete="RESTRICT"), nullable=False)
    stream_id: Mapped[int] = mapped_column(ForeignKey("Stream.stream_id", ondelete="RESTRICT"), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date | None] = mapped_column(Date)

    employee: Mapped[Employee] = relationship(back_populates="allocations")
    role: Mapped[Role] = relationship()
    shift: Mapped[Shift] = relationship()
    stream: Mapped[Stream] = relationship()


# --------------------------------------------------------------------------
# Leave management
# --------------------------------------------------------------------------


class LeaveType(Base):
    __tablename__ = "LeaveType"

    leave_type_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    # NULL = event-based leave (maternity, bereavement...) without a yearly balance.
    annual_entitlement_days: Mapped[float | None] = mapped_column(Float)
    max_carry_forward_days: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    requires_advance_notice: Mapped[bool] = mapped_column(default=False, nullable=False)
    is_paid: Mapped[bool] = mapped_column(default=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)

    @property
    def tracks_balance(self) -> bool:
        return self.annual_entitlement_days is not None


class LeaveBalance(Base):
    __tablename__ = "LeaveBalance"

    leave_balance_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("Employee.employee_id", ondelete="CASCADE"), nullable=False
    )
    leave_type_id: Mapped[int] = mapped_column(ForeignKey("LeaveType.leave_type_id"), nullable=False)
    year: Mapped[int] = mapped_column(nullable=False)
    entitled_days: Mapped[float] = mapped_column(Float, nullable=False)
    carried_forward_days: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    used_days: Mapped[float] = mapped_column(Float, default=0, nullable=False)

    leave_type: Mapped[LeaveType] = relationship()

    __table_args__ = (UniqueConstraint("employee_id", "leave_type_id", "year", name="uq_leave_balance"),)


class LeaveRequest(Base):
    __tablename__ = "LeaveRequest"

    leave_request_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("Employee.employee_id", ondelete="CASCADE"), nullable=False
    )
    leave_type_id: Mapped[int] = mapped_column(ForeignKey("LeaveType.leave_type_id"), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    days: Mapped[float] = mapped_column(Float, nullable=False)  # working days
    reason: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    approver_id: Mapped[int | None] = mapped_column(ForeignKey("Employee.employee_id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    decided_at: Mapped[datetime | None] = mapped_column(DateTime)

    employee: Mapped[Employee] = relationship(foreign_keys=[employee_id])
    approver: Mapped[Employee | None] = relationship(foreign_keys=[approver_id])
    leave_type: Mapped[LeaveType] = relationship()

    __table_args__ = (
        CheckConstraint("status IN ('pending','approved','rejected','cancelled')", name="ck_leave_status"),
        CheckConstraint("end_date >= start_date", name="ck_leave_dates"),
    )


class PublicHoliday(Base):
    __tablename__ = "PublicHoliday"

    holiday_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    holiday_date: Mapped[date] = mapped_column(Date, unique=True, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)


# --------------------------------------------------------------------------
# Finance: expense reimbursement
# --------------------------------------------------------------------------


class ExpenseClaim(Base):
    __tablename__ = "ExpenseClaim"

    expense_claim_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("Employee.employee_id", ondelete="CASCADE"), nullable=False
    )
    category: Mapped[str] = mapped_column(String(30), nullable=False)
    amount: Mapped[float] = mapped_column(Numeric(12, 2, asdecimal=False), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), default="INR", nullable=False)
    expense_date: Mapped[date] = mapped_column(Date, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="submitted", nullable=False)
    approver_id: Mapped[int | None] = mapped_column(ForeignKey("Employee.employee_id", ondelete="SET NULL"))
    submitted_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    decided_at: Mapped[datetime | None] = mapped_column(DateTime)

    employee: Mapped[Employee] = relationship(foreign_keys=[employee_id])

    __table_args__ = (
        CheckConstraint(
            "category IN ('travel','accommodation','meals','equipment','training','internet','other')",
            name="ck_expense_category",
        ),
        CheckConstraint(
            "status IN ('submitted','approved','rejected','reimbursed')", name="ck_expense_status"
        ),
        CheckConstraint("amount > 0", name="ck_expense_amount"),
    )


# --------------------------------------------------------------------------
# AI assistant: conversations (Phase 3)
# --------------------------------------------------------------------------


class ChatThread(Base):
    """One conversation. The LangGraph checkpoint for it uses the same thread_id."""

    __tablename__ = "ChatThread"

    thread_id: Mapped[str] = mapped_column(String(32), primary_key=True)  # uuid4 hex
    employee_id: Mapped[int] = mapped_column(
        ForeignKey("Employee.employee_id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(Text, nullable=False, default="New conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())

    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="thread", cascade="all, delete-orphan", order_by="ChatMessage.message_id"
    )


class ChatMessage(Base):
    """A chat message as the UI shows it: text plus citations / SQL result / action card.

    The LLM's working memory lives in the LangGraph checkpoint; this table is the
    product record (history list, feedback, analytics).
    """

    __tablename__ = "ChatMessage"

    message_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(
        ForeignKey("ChatThread.thread_id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(10), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    route: Mapped[str | None] = mapped_column(String(20))
    payload: Mapped[dict | None] = mapped_column(JSON)
    latency_ms: Mapped[int | None] = mapped_column()
    input_tokens: Mapped[int | None] = mapped_column()
    output_tokens: Mapped[int | None] = mapped_column()
    feedback: Mapped[int | None] = mapped_column()  # 1 = helpful, -1 = not helpful
    feedback_comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.current_timestamp())

    thread: Mapped[ChatThread] = relationship(back_populates="messages")

    __table_args__ = (
        CheckConstraint("role IN ('user','assistant')", name="ck_chat_role"),
        CheckConstraint("feedback IS NULL OR feedback IN (1, -1)", name="ck_chat_feedback"),
    )
