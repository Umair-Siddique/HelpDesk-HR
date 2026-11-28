from datetime import date, timedelta

import pytest

from app.services.calendar import working_days


def _next_weekday(start: date, offset_days: int) -> date:
    d = start + timedelta(days=offset_days)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def _new_employee(client, email="test.user@abccorp.com"):
    res = client.post(
        "/api/employees",
        json={"name": "Test User", "email": email, "department": "Engineering",
              "joining_date": "2025-01-10"},
    )
    assert res.status_code == 201, res.text
    return res.json()


def test_working_days_skips_weekends_and_holidays():
    # Mon 2026-01-26 is Republic Day; week of 26-30 Jan has 4 working days.
    assert working_days(date(2026, 1, 26), date(2026, 2, 1), [date(2026, 1, 26)]) == 4
    assert working_days(date(2026, 1, 3), date(2026, 1, 4)) == 0  # weekend


def test_health_and_dashboard(client):
    assert client.get("/api/health").json()["status"] == "ok"
    summary = client.get("/api/dashboard/summary").json()
    assert summary["headcount"] == 120
    assert summary["unallocated"] == 10  # HR + Finance corporate staff
    assert sum(s["count"] for s in summary["by_stream"]) == summary["allocated"]


def test_stream_matrix(client):
    matrix = client.get("/api/streams/1/matrix").json()
    assert matrix["stream_name"] == "Support"
    total = sum(len(names) for row in matrix["rows"] for names in row["cells"].values())
    assert total == matrix["headcount"] == 32


def test_employee_create_duplicate_email_conflict(client):
    _new_employee(client)
    res = client.post(
        "/api/employees",
        json={"name": "Other", "email": "test.user@abccorp.com", "department": "HR",
              "joining_date": "2025-01-10"},
    )
    assert res.status_code == 409


def test_allocation_closes_previous(client):
    emp = _new_employee(client)
    body = {"employee_id": emp["employee_id"], "role_id": 1, "shift_id": 1, "stream_id": 1}
    assert client.post("/api/allocations", json={**body, "start_date": "2025-02-01"}).status_code == 201
    res = client.post("/api/allocations", json={**body, "shift_id": 2, "start_date": "2025-06-01"})
    assert res.status_code == 201
    history = client.get(f"/api/employees/{emp['employee_id']}/allocations").json()
    assert len(history) == 2
    assert history[0]["end_date"] is None
    assert history[1]["end_date"] == "2025-05-31"


def test_leave_apply_approve_updates_balance(client):
    emp = _new_employee(client)
    # A new employee has no balance rows yet -> annual leave is rejected.
    types = {t["code"]: t for t in client.get("/api/leave/types").json()}
    start = _next_weekday(date.today(), 10)
    req = {"employee_id": emp["employee_id"], "leave_type_id": types["ANNUAL"]["leave_type_id"],
           "start_date": str(start), "end_date": str(start)}
    assert client.post("/api/leave/requests", json=req).status_code == 422

    # Use seeded employees (balances exist for the seed year); skip ones whose
    # seeded history overlaps the chosen date.
    year = start.year
    if year != 2026:
        pytest.skip("seed data only has leave balances for 2026")
    req["leave_type_id"] = types["CASUAL"]["leave_type_id"]
    for seeded in client.get("/api/employees", params={"department": "Engineering"}).json():
        before = {b["leave_type_code"]: b for b in client.get(
            f"/api/employees/{seeded['employee_id']}/leave-balances", params={"year": year}).json()}
        if before["CASUAL"]["available_days"] < 1:
            continue
        req["employee_id"] = seeded["employee_id"]
        res = client.post("/api/leave/requests", json=req)
        if res.status_code == 201:
            break
        assert res.status_code == 409, res.text
    else:
        raise AssertionError("no seeded employee could apply for leave")
    request_id = res.json()["leave_request_id"]

    decided = client.post(f"/api/leave/requests/{request_id}/decision", json={"action": "approve"})
    assert decided.json()["status"] == "approved"
    after = {b["leave_type_code"]: b for b in
             client.get(f"/api/employees/{seeded['employee_id']}/leave-balances", params={"year": year}).json()}
    assert after["CASUAL"]["used_days"] == before["CASUAL"]["used_days"] + 1

    # Cannot decide twice.
    again = client.post(f"/api/leave/requests/{request_id}/decision", json={"action": "reject"})
    assert again.status_code == 409


def test_annual_leave_requires_advance_notice(client):
    seeded = client.get("/api/employees").json()[0]
    types = {t["code"]: t for t in client.get("/api/leave/types").json()}
    tomorrow = date.today() + timedelta(days=1)
    res = client.post("/api/leave/requests", json={
        "employee_id": seeded["employee_id"], "leave_type_id": types["ANNUAL"]["leave_type_id"],
        "start_date": str(tomorrow), "end_date": str(tomorrow)})
    assert res.status_code == 422
    assert "advance" in res.json()["detail"]


def test_expense_workflow(client):
    emp = _new_employee(client)
    res = client.post("/api/expenses", json={
        "employee_id": emp["employee_id"], "category": "travel", "amount": 4500.5,
        "expense_date": str(date.today() - timedelta(days=3)), "description": "Cab fares"})
    assert res.status_code == 201, res.text
    claim_id = res.json()["expense_claim_id"]
    assert client.post(f"/api/expenses/{claim_id}/decision", json={"action": "reimburse"}).status_code == 409
    assert client.post(f"/api/expenses/{claim_id}/decision", json={"action": "approve"}).json()["status"] == "approved"
    assert client.post(f"/api/expenses/{claim_id}/decision", json={"action": "reimburse"}).json()["status"] == "reimbursed"

    future = client.post("/api/expenses", json={
        "employee_id": emp["employee_id"], "category": "meals", "amount": 100,
        "expense_date": str(date.today() + timedelta(days=2))})
    assert future.status_code == 422
