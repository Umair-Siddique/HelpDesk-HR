"""Leave limits from the Leave Policy, written once as structured rules.

Used in three places so they can never disagree: applying for leave, approving a
request, and the "policy violations" report (REST API, Leave page and the table
the assistant's SQL agent can query). No database access here, only plain data.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta

from app.services.calendar import working_days

ACTIVE_STATUSES = ("pending", "approved")
# Longest unbroken stretch, in working days (Leave Policy §4.3, §4.5, §4.6).
MAX_CONSECUTIVE_DAYS = {"CASUAL": 2, "PATERNITY": 5, "BEREAVEMENT": 3}
MAX_DAYS_PER_YEAR = {"UNPAID": 30}  # §4.7
ANNUAL_LEAVE_WAIT_MONTHS = 3  # §9: usable only after 3 months of service

# Where each enforced rule is written in the Leave Policy (doc_id, section), keyed by
# (leave type code, rule). The knowledge graph links violations to these sections.
RULE_SOURCES = {
    ("CASUAL", "max_consecutive_days"): ("leave-policy", "4.3 Casual Leave"),
    ("PATERNITY", "max_consecutive_days"): ("leave-policy", "4.5 Paternity Leave"),
    ("BEREAVEMENT", "max_consecutive_days"): ("leave-policy", "4.6 Bereavement Leave"),
    ("UNPAID", "max_days_per_year"): ("leave-policy", "4.7 Unpaid Leave"),
    ("ANNUAL", "probation"): ("leave-policy", "9. Leave During Probation"),
    ("CASUAL", "casual_with_annual"): ("leave-policy", "4.3 Casual Leave"),
}


def enforced_rules() -> list[dict]:
    """The enforced limits as plain records (used to build the knowledge graph)."""
    rows = [{"code": c, "rule": "max_consecutive_days", "value": v, "unit": "working days",
             "text": f"{c.title()} leave: at most {v} consecutive working days"} for c, v in MAX_CONSECUTIVE_DAYS.items()]
    rows += [{"code": c, "rule": "max_days_per_year", "value": v, "unit": "days",
              "text": f"{c.title()} leave: at most {v} days per year"} for c, v in MAX_DAYS_PER_YEAR.items()]
    rows.append({"code": "ANNUAL", "rule": "probation", "value": ANNUAL_LEAVE_WAIT_MONTHS, "unit": "months",
                 "text": f"Annual leave can be used only after {ANNUAL_LEAVE_WAIT_MONTHS} months of service"})
    rows.append({"code": "CASUAL", "rule": "casual_with_annual", "value": "manager approval", "unit": "",
                 "text": "Casual leave combined with annual leave needs the reporting manager's approval"})
    for r in rows:
        r["doc_id"], r["section"] = RULE_SOURCES[(r["code"], r["rule"])]
        r["rule_id"] = f"enforced:{r['code']}:{r['rule']}"
    return rows


@dataclass(frozen=True)
class LeaveRecord:
    request_id: int | None  # None = a new application that is not saved yet
    employee_id: int
    code: str
    start: date
    end: date
    days: float
    status: str


@dataclass(frozen=True)
class Violation:
    employee_id: int
    code: str
    rule: str  # max_consecutive_days | max_days_per_year | probation | casual_with_annual
    severity: str  # "violation" = not allowed; "needs_approval" = manager's decision
    records: tuple[LeaveRecord, ...]
    message: str

    @property
    def status(self) -> str:
        return "pending" if any(r.status == "pending" for r in self.records) else "approved"


def add_months(d: date, months: int) -> date:
    year, month = divmod(d.month - 1 + months, 12)
    year, month = d.year + year, month + 1
    last_day = (date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)).day
    return date(year, month, min(d.day, last_day))


def _back_to_back(first: LeaveRecord, second: LeaveRecord, holidays: set[date]) -> bool:
    """No working day between the two (only weekends / holidays, or nothing)."""
    return working_days(first.end + timedelta(days=1), second.start - timedelta(days=1), holidays) == 0


def _stretches(records: list[LeaveRecord], holidays: set[date]) -> list[list[LeaveRecord]]:
    """Group requests with no working day between them: 2 days + 2 days is 4 in a row."""
    out: list[list[LeaveRecord]] = []
    for r in sorted(records, key=lambda x: x.start):
        if out and _back_to_back(out[-1][-1], r, holidays):
            out[-1].append(r)
        else:
            out.append([r])
    return out


def find_violations(
    records: Iterable[LeaveRecord], joining_dates: dict[int, date], holidays: Iterable[date] = ()
) -> list[Violation]:
    holidays = set(holidays)
    by_employee: dict[int, list[LeaveRecord]] = {}
    for r in records:
        if r.status in ACTIVE_STATUSES:
            by_employee.setdefault(r.employee_id, []).append(r)

    found: list[Violation] = []
    for employee_id, own in by_employee.items():
        for code, limit in MAX_CONSECUTIVE_DAYS.items():
            for stretch in _stretches([r for r in own if r.code == code], holidays):
                total = sum(r.days for r in stretch)
                if total > limit:
                    found.append(Violation(
                        employee_id, code, "max_consecutive_days", "violation", tuple(stretch),
                        f"{code.title()} leave may be taken for at most {limit} consecutive working days "
                        f"(this is {total:g} in a row)",
                    ))

        for code, limit in MAX_DAYS_PER_YEAR.items():
            for year in sorted({r.start.year for r in own if r.code == code}):
                rows = [r for r in own if r.code == code and r.start.year == year]
                total = sum(r.days for r in rows)
                if total > limit:
                    found.append(Violation(
                        employee_id, code, "max_days_per_year", "violation", tuple(rows),
                        f"{code.title()} leave is limited to {limit} days per year (this makes {total:g})",
                    ))

        joined = joining_dates.get(employee_id)
        if joined:
            usable_from = add_months(joined, ANNUAL_LEAVE_WAIT_MONTHS)
            for r in own:
                if r.code == "ANNUAL" and r.start < usable_from:
                    found.append(Violation(
                        employee_id, r.code, "probation", "violation", (r,),
                        f"Annual leave can only be used after {ANNUAL_LEAVE_WAIT_MONTHS} months of service "
                        f"(from {usable_from.isoformat()})",
                    ))

        # §4.3: allowed only if the manager approves, so only unapproved combinations are reported.
        casual = [r for r in own if r.code == "CASUAL"]
        for c in casual:
            for a in (r for r in own if r.code == "ANNUAL"):
                first, second = sorted((c, a), key=lambda x: x.start)
                if "pending" in (c.status, a.status) and _back_to_back(first, second, holidays):
                    found.append(Violation(
                        employee_id, "CASUAL", "casual_with_annual", "needs_approval", (first, second),
                        "Casual leave combined with annual leave needs the reporting manager's approval",
                    ))
    return found
