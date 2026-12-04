"""Leave years: next year's balances, carry forward, new employees, and the assistant's date format."""

from datetime import date

from sqlalchemy import func, select

from app.assistant.actions import fmt_date, prepare_action
from app.assistant.agent_tools import _request
from app.assistant.service import load_user
from app.db.models import Employee, LeaveBalance, LeaveType
from app.services import leave as leave_service

DECEMBER = date(2026, 12, 3)
JANUARY = date(2027, 1, 4)


def _balance(db, employee_id, code, year):
    return db.scalar(select(LeaveBalance).join(LeaveType).where(
        LeaveBalance.employee_id == employee_id, LeaveType.code == code, LeaveBalance.year == year))


def test_fmt_date_has_no_leading_zero_and_works_on_every_os():
    # strftime("%-d") raises ValueError on Windows, which broke every approval card there.
    assert fmt_date(date(2026, 12, 5)) == "Sat 5 Dec 2026"
    assert fmt_date(date(2027, 1, 15)) == "Fri 15 Jan 2027"


def test_assistant_can_apply_in_december_for_january(db_factory):
    with db_factory() as db:
        user = load_user(db, 31)
        card = prepare_action(db, user, _request(action="apply_leave", leave_type="ANNUAL",
                                                 start_date="2027-01-05", end_date="2027-01-06"), DECEMBER)
        assert card["status"] == "awaiting_approval", card["message"]
        fields = {f["label"]: f["value"] for f in card["fields"]}
        assert fields["From"] == "Tue 5 Jan 2027" and fields["Working days"] == "2"
        # Opened on demand with the full entitlement; carry forward waits until 2026 has ended.
        assert fields["Balance after this request"] == "16 day(s)"
        assert _balance(db, 31, "ANNUAL", 2027).carried_forward_days == 0


def test_open_leave_year_is_idempotent_and_carries_forward_after_year_end(db_factory):
    with db_factory() as db:
        employees = db.scalar(select(func.count(Employee.employee_id)))
        assert leave_service.open_leave_year(db, 2027, today=DECEMBER) == employees * 3
        assert leave_service.open_leave_year(db, 2027, today=DECEMBER) == 0

        leave_service.open_leave_year(db, 2027, today=JANUARY)  # 2026 has ended: carry forward
        for emp_id in (1, 31, 81):
            last = _balance(db, emp_id, "ANNUAL", 2026)
            unused = last.entitled_days + last.carried_forward_days - last.used_days
            assert _balance(db, emp_id, "ANNUAL", 2027).carried_forward_days == min(10, max(0, unused))
            assert _balance(db, emp_id, "SICK", 2027).carried_forward_days == 0  # sick leave lapses
            assert _balance(db, emp_id, "ANNUAL", 2027).entitled_days == 18


def test_new_employee_gets_pro_rated_balances_for_this_year_and_next(client):
    year = date.today().year
    res = client.post("/api/employees", json={"name": "New Joiner", "email": "new.joiner@abccorp.com",
                                              "department": "Engineering", "joining_date": f"{year}-07-01"})
    emp_id = res.json()["employee_id"]
    balances = {b["leave_type_code"]: b["entitled_days"] for b in
                client.get(f"/api/employees/{emp_id}/leave-balances", params={"year": year}).json()}
    assert balances == {"ANNUAL": 9, "SICK": 5, "CASUAL": 3.5}  # July-December: 6 of 12 months
    next_year = client.get(f"/api/employees/{emp_id}/leave-balances", params={"year": year + 1}).json()
    assert {b["leave_type_code"]: b["entitled_days"] for b in next_year} == {"ANNUAL": 18, "SICK": 10, "CASUAL": 7}
    assert leave_service.entitlement_for_year(18, date(2027, 2, 1), 2026) is None  # not joined yet
