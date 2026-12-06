"""The assistant's leave requests: leave type and date spellings, and clear messages when a request is refused."""

from datetime import date

import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import select

from app.assistant.actions import leave_type_code, parse_date, prepare_action
from app.assistant.agent_tools import _request
from app.assistant.prompts import ActionRequest
from app.assistant.service import load_user
from app.db.models import LeaveRequest

TODAY = date(2026, 12, 6)  # Sunday; "casual leave on December 10" is the Thursday after


@pytest.mark.parametrize("text, code", [
    ("CASUAL", "CASUAL"), ("Casual", "CASUAL"), ("Casual Leave", "CASUAL"), ("casual leave", "CASUAL"),
    ("CL", "CASUAL"), ("Annual Leave", "ANNUAL"), ("vacation", "ANNUAL"), ("PTO", "ANNUAL"),
    ("medical leave", "SICK"), ("Loss of pay", "UNPAID"), ("bereavement", "BEREAVEMENT"), ("study leave", None),
    (None, None), ("", None),
])
def test_leave_type_spellings(text, code):
    assert leave_type_code(text) == code


@pytest.mark.parametrize("text", ["2026-12-10", "2026-12-10T00:00:00", "2026/12/10", "10 December 2026",
                                  "December 10, 2026", "Dec 10 2026", "10 Dec 2026"])
def test_date_spellings(text):
    assert parse_date(text) == date(2026, 12, 10)


def test_ambiguous_or_broken_dates_are_refused():
    for text in ("10/12/2026", "next Thursday", "2026-13-01"):
        with pytest.raises(ValueError):
            parse_date(text)


def test_action_schema_only_accepts_leave_codes():
    # Structured output returns one of the codes, never free text like "Casual Leave".
    assert ActionRequest.model_json_schema()["properties"]["leave_type"]["anyOf"][0]["enum"][2] == "CASUAL"
    with pytest.raises(PydanticValidationError):
        _request(action="apply_leave", leave_type="Casual Leave")


def test_casual_leave_on_december_10_gets_an_approval_card(db_factory):
    """The client's request: "Apply for a casual leave on December 10"."""
    with db_factory() as db:
        user = load_user(db, 7)  # the default "Acting as" user in the web app (first HR employee)
        card = prepare_action(db, user, _request(action="apply_leave", leave_type="CASUAL",
                                                 start_date="2026-12-10", end_date=None), TODAY)
        assert card["status"] == "awaiting_approval", card["message"]
        fields = {f["label"]: f["value"] for f in card["fields"]}
        assert fields["Leave type"] == "Casual Leave" and fields["From"] == "Thu 10 Dec 2026"
        assert fields["Working days"] == "1"


def test_overlap_is_explained_with_the_existing_request(db_factory):
    with db_factory() as db:
        booked = db.scalar(select(LeaveRequest).where(LeaveRequest.status == "pending",
                                                      LeaveRequest.start_date > TODAY).limit(1))
        user = load_user(db, booked.employee_id)
        card = prepare_action(db, user, _request(action="apply_leave", leave_type="CASUAL",
                                                 start_date=booked.start_date.isoformat(), end_date=None), TODAY)
        assert card["status"] == "invalid"
        assert f"existing leave request #{booked.leave_request_id}" in card["message"]
        assert booked.leave_type.name in card["message"] and "pending" in card["message"]
