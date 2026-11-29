"""Leave Policy limits: enforced on apply and approve, and listed in the violations report."""

from datetime import date

import pytest
from sqlalchemy import select

from app.assistant.sql_guard import SQLScope, run_query, scoped_connection
from app.core.errors import ValidationError
from app.db.models import Employee, LeaveRequest, LeaveType
from app.services import leave as leave_service
from app.services.leave_rules import LeaveRecord, add_months, find_violations

TODAY = date(2026, 11, 20)


def rec(i, code, start, end, days, status="pending"):
    return LeaveRecord(i, 1, code, date.fromisoformat(start), date.fromisoformat(end), days, status)


def rules(records, joined="2020-01-01", holidays=()):
    return [v.rule for v in find_violations(records, {1: date.fromisoformat(joined)}, holidays)]


def test_consecutive_limit_counts_split_requests_and_skips_weekends():
    assert rules([rec(1, "CASUAL", "2026-12-07", "2026-12-08", 2)]) == []
    assert rules([rec(1, "CASUAL", "2026-12-07", "2026-12-10", 4)]) == ["max_consecutive_days"]
    # Thu+Fri then Mon+Tue: only a weekend between them, so 4 in a row
    split = [rec(1, "CASUAL", "2026-12-03", "2026-12-04", 2), rec(2, "CASUAL", "2026-12-07", "2026-12-08", 2)]
    assert rules(split) == ["max_consecutive_days"]
    # a working day in between breaks the stretch
    gap = [rec(1, "CASUAL", "2026-12-07", "2026-12-08", 2), rec(2, "CASUAL", "2026-12-10", "2026-12-11", 2)]
    assert rules(gap) == []
    assert rules([rec(1, "CASUAL", "2026-12-07", "2026-12-10", 4, "cancelled")]) == []


def test_other_limits():
    assert rules([rec(1, "BEREAVEMENT", "2026-12-07", "2026-12-10", 4)]) == ["max_consecutive_days"]
    assert rules([rec(1, "UNPAID", "2026-08-03", "2026-09-15", 31)]) == ["max_days_per_year"]
    assert rules([rec(1, "ANNUAL", "2026-12-07", "2026-12-07", 1)], joined="2026-10-15") == ["probation"]
    assert add_months(date(2026, 11, 30), 3) == date(2027, 2, 28)


def test_casual_with_annual_is_flagged_only_until_the_manager_approves():
    pair = [rec(1, "ANNUAL", "2026-12-07", "2026-12-08", 2, "approved"), rec(2, "CASUAL", "2026-12-09", "2026-12-09", 1)]
    found = find_violations(pair, {1: date(2020, 1, 1)})
    assert [(v.rule, v.severity) for v in found] == [("casual_with_annual", "needs_approval")]
    approved = [pair[0], rec(2, "CASUAL", "2026-12-09", "2026-12-09", 1, "approved")]
    assert rules(approved) == []


def _free_employee(db, start, end):
    busy = select(LeaveRequest.employee_id).where(LeaveRequest.start_date <= end, LeaveRequest.end_date >= start)
    return db.scalar(select(Employee).where(
        Employee.access_role == "employee", Employee.employment_type == "full_time",
        Employee.joining_date < date(2025, 1, 1), Employee.employee_id.not_in(busy)))


def _casual(db):
    return db.scalar(select(LeaveType.leave_type_id).where(LeaveType.code == "CASUAL"))


def test_four_days_of_casual_leave_cannot_be_applied(db_factory):
    with db_factory() as db:
        emp = _free_employee(db, date(2026, 12, 1), date(2026, 12, 18))
        with pytest.raises(ValidationError, match="at most 2 consecutive"):
            leave_service.apply_for_leave(db, employee_id=emp.employee_id, leave_type_id=_casual(db),
                                          start_date=date(2026, 12, 7), end_date=date(2026, 12, 10),
                                          reason=None, today=TODAY)


def test_old_violating_request_is_reported_and_cannot_be_approved(seeded_db_file):
    path, factory = seeded_db_file
    with factory() as db:
        emp = _free_employee(db, date(2026, 12, 1), date(2026, 12, 18))
        bad = LeaveRequest(employee_id=emp.employee_id, leave_type_id=_casual(db), start_date=date(2026, 12, 7),
                           end_date=date(2026, 12, 10), days=4, status="pending")
        db.add(bad)  # saved before the rule existed
        db.commit()
        report = leave_service.violation_report(db, employee_ids=[emp.employee_id])
        assert any(bad.leave_request_id in v["request_ids"] for v in report)
        with pytest.raises(ValidationError, match="Cannot approve"):
            leave_service.decide_leave_request(db, bad.leave_request_id, action="approve",
                                               approver_id=emp.manager_id)
        manager_id, emp_id = emp.manager_id, emp.employee_id

    sql = "SELECT employee_id FROM LeavePolicyViolation"
    def seen(user):
        with scoped_connection(path, SQLScope.for_user(user)) as conn:
            return {r[0] for r in run_query(conn, sql).rows}

    team = {"employee_id": manager_id, "access_role": "manager", "team_ids": [emp_id]}
    assert seen(team) == {emp_id}  # manager sees only the team
    assert emp_id in seen({"employee_id": 1, "access_role": "hr"})
    assert seen({"employee_id": emp_id, "access_role": "employee"}) == {emp_id}
    assert emp_id not in seen({"employee_id": 1, "access_role": "employee"})


def test_violations_endpoint(client):
    res = client.get("/api/leave/violations")
    assert res.status_code == 200
    assert all(v["rule"] and v["employee_name"] for v in res.json())
