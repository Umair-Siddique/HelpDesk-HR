"""Expense claim workflow: submitted -> approved -> reimbursed, or submitted -> rejected."""

from datetime import date, datetime

from sqlalchemy.orm import Session

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.models import Employee, ExpenseClaim

TRANSITIONS = {
    "approve": ("submitted", "approved"),
    "reject": ("submitted", "rejected"),
    "reimburse": ("approved", "reimbursed"),
}


def submit_claim(
    db: Session,
    *,
    employee_id: int,
    category: str,
    amount: float,
    expense_date: date,
    description: str | None,
    currency: str = "INR",
    today: date | None = None,
) -> ExpenseClaim:
    if db.get(Employee, employee_id) is None:
        raise NotFoundError(f"Employee {employee_id} not found")
    if expense_date > (today or date.today()):
        raise ValidationError("Expense date cannot be in the future")
    claim = ExpenseClaim(
        employee_id=employee_id,
        category=category,
        amount=round(amount, 2),
        currency=currency,
        expense_date=expense_date,
        description=description,
        status="submitted",
    )
    db.add(claim)
    db.commit()
    db.refresh(claim)
    return claim


def decide_claim(db: Session, claim_id: int, *, action: str, approver_id: int | None) -> ExpenseClaim:
    claim = db.get(ExpenseClaim, claim_id)
    if claim is None:
        raise NotFoundError(f"Expense claim {claim_id} not found")
    if action not in TRANSITIONS:
        raise ValidationError(f"Unknown action '{action}'")
    expected, new_status = TRANSITIONS[action]
    if claim.status != expected:
        raise ConflictError(f"Cannot {action} a claim that is {claim.status}")
    if approver_id is not None and db.get(Employee, approver_id) is None:
        raise NotFoundError(f"Approver {approver_id} not found")
    claim.status = new_status
    claim.approver_id = approver_id
    claim.decided_at = datetime.now()
    db.commit()
    db.refresh(claim)
    return claim
