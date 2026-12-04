"""Build the HR database with realistic, *reproducible* demo data.

    python -m app.db.seed            # create tables + seed if empty
    python -m app.db.seed --reset    # drop everything and re-seed

A fixed random seed and reference date mean every run produces the same data,
which the Phase 4 evaluation set (questions with known answers) relies on.
"""

import argparse
import random
from datetime import date, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import (
    Base,
    Employee,
    EmployeeAllocation,
    ExpenseClaim,
    LeaveBalance,
    LeaveRequest,
    LeaveType,
    PublicHoliday,
    Role,
    Shift,
    Stream,
)
from app.db.session import SessionLocal, engine
from app.services.calendar import working_days
from app.services.leave import entitlement_for_year, open_current_leave_years

RANDOM_SEED = 42
REFERENCE_DATE = date(2026, 11, 20)  # "today" for generated history
YEAR = REFERENCE_DATE.year

FIRST_NAMES = [
    "Aarav", "Aditi", "Akash", "Ananya", "Arjun", "Bhavna", "Deepak", "Divya", "Gaurav", "Isha",
    "Karan", "Kavya", "Manish", "Meera", "Neha", "Nikhil", "Pooja", "Pranav", "Priya", "Rahul",
    "Riya", "Rohan", "Sakshi", "Sameer", "Sanjana", "Shreya", "Siddharth", "Sneha", "Tanvi", "Varun",
    "Vikram", "Yash", "Amit", "Anjali", "Harsh", "Kriti", "Mohit", "Nisha", "Rakesh", "Swati",
]
LAST_NAMES = [
    "Agarwal", "Bansal", "Bhatt", "Chopra", "Das", "Desai", "Gupta", "Iyer", "Jain", "Joshi",
    "Kapoor", "Khan", "Kulkarni", "Kumar", "Malhotra", "Mehta", "Menon", "Mishra", "Nair", "Patel",
    "Rao", "Reddy", "Saxena", "Shah", "Sharma", "Singh", "Sinha", "Srinivasan", "Verma", "Yadav",
]

STREAMS = [
    ("Support", "Customer support and incident handling, 24x7 coverage"),
    ("Development", "Product engineering and software development"),
    ("Analytics", "Reporting, data engineering and business analytics"),
    ("Compliance", "Regulatory compliance, audits and risk"),
    ("Testing", "Quality assurance and release testing"),
]

SHIFTS = [
    ("Split", "06:00", "10:00"),
    ("Morning", "08:00", "16:00"),
    ("General", "09:00", "17:00"),
    ("Late Morning", "10:00", "18:00"),
    ("Flexible", "11:00", "19:00"),
    ("Afternoon", "12:00", "20:00"),
    ("Evening", "14:00", "22:00"),
    ("Night", "20:00", "04:00"),
]

# stream -> department, headcount, [(role, description, weight)], allowed shifts
TEAMS = {
    "Support": {
        "department": "Customer Support",
        "headcount": 32,
        "roles": [
            ("Support Team Lead", "Leads a support pod and owns escalations", 0),
            ("Senior Support Engineer", "Handles L2 tickets and mentors engineers", 3),
            ("Support Engineer", "Resolves L1 customer tickets", 8),
        ],
        "shifts": ["Morning", "General", "Evening", "Night", "Split"],
    },
    "Development": {
        "department": "Engineering",
        "headcount": 34,
        "roles": [
            ("Engineering Manager", "Manages the development teams", 0),
            ("Tech Lead", "Owns technical design for a product area", 1),
            ("Senior Software Engineer", "Builds and reviews core features", 3),
            ("Software Engineer", "Develops product features", 5),
        ],
        "shifts": ["General", "Late Morning", "Flexible"],
    },
    "Analytics": {
        "department": "Analytics",
        "headcount": 18,
        "roles": [
            ("Analytics Manager", "Leads the analytics function", 0),
            ("Data Engineer", "Builds data pipelines", 2),
            ("Senior Data Analyst", "Owns KPI reporting", 2),
            ("Data Analyst", "Builds dashboards and ad-hoc analysis", 4),
        ],
        "shifts": ["General", "Flexible"],
    },
    "Compliance": {
        "department": "Legal & Compliance",
        "headcount": 10,
        "roles": [
            ("Compliance Officer", "Accountable for regulatory compliance", 0),
            ("Compliance Analyst", "Runs audits and control testing", 1),
        ],
        "shifts": ["General"],
    },
    "Testing": {
        "department": "Quality Assurance",
        "headcount": 16,
        "roles": [
            ("QA Lead", "Owns test strategy and release sign-off", 0),
            ("Senior QA Engineer", "Builds test automation", 2),
            ("QA Engineer", "Executes functional and regression testing", 4),
        ],
        "shifts": ["General", "Late Morning", "Afternoon"],
    },
}

# Corporate staff are not allocated to an operational stream.
CORPORATE = [
    ("Human Resources", "Head of HR", "hr", None),
    ("Human Resources", "HR Business Partner", "hr", "Head of HR"),
    ("Human Resources", "HR Business Partner", "hr", "Head of HR"),
    ("Human Resources", "HR Executive", "hr", "Head of HR"),
    ("Human Resources", "HR Executive", "hr", "Head of HR"),
    ("Finance", "Finance Manager", "manager", None),
    ("Finance", "Finance Analyst", "employee", "Finance Manager"),
    ("Finance", "Payroll Specialist", "employee", "Finance Manager"),
    ("Finance", "Payroll Specialist", "employee", "Finance Manager"),
    ("Finance", "Finance Analyst", "employee", "Finance Manager"),
]

LEAVE_TYPES = [
    # code, name, entitlement, carry forward, advance notice, paid, description
    ("ANNUAL", "Annual Leave", 18, 10, True, True, "Paid annual leave, credited pro-rata monthly"),
    ("SICK", "Sick Leave", 10, 0, False, True, "Medical documentation needed beyond 2 consecutive days"),
    ("CASUAL", "Casual Leave", 7, 0, False, True, "Urgent or unforeseen personal matters"),
    ("MATERNITY", "Maternity Leave", None, 0, True, True, "26 weeks of paid leave"),
    ("PATERNITY", "Paternity Leave", None, 0, True, True, "5 days of paid leave"),
    ("BEREAVEMENT", "Bereavement Leave", None, 0, False, True, "Up to 3 days for immediate family"),
    ("UNPAID", "Unpaid Leave", None, 0, True, False, "Exceptional circumstances, subject to approval"),
]

HOLIDAYS_2026 = [
    (date(2026, 1, 1), "New Year's Day"),
    (date(2026, 1, 26), "Republic Day"),
    (date(2026, 3, 4), "Holi"),
    (date(2026, 4, 3), "Good Friday"),
    (date(2026, 5, 1), "Labour Day"),
    (date(2026, 8, 15), "Independence Day"),
    (date(2026, 10, 2), "Gandhi Jayanti"),
    (date(2026, 10, 20), "Dussehra"),
    (date(2026, 11, 9), "Diwali"),
    (date(2026, 12, 25), "Christmas"),
]

EXPENSES = {
    # category: (min, max, descriptions)
    "travel": (1500, 42000, ["Flight to Bengaluru for client visit", "Train tickets to Pune office",
                             "Cab fares for client meetings", "Flight to Delhi for audit"]),
    "accommodation": (2500, 24000, ["Hotel stay during client visit", "Hotel for offsite workshop"]),
    "meals": (250, 3500, ["Team dinner after release", "Client lunch", "Meals during business travel"]),
    "equipment": (1200, 18000, ["Ergonomic keyboard", "External monitor for WFH", "Noise-cancelling headset"]),
    "training": (3000, 38000, ["AWS certification exam", "Online course subscription", "Conference ticket"]),
    "internet": (500, 1500, ["Monthly home broadband (WFH allowance)"]),
}


def _pick_name(rng: random.Random, used: set[str]) -> str:
    while True:
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        if name not in used:
            used.add(name)
            return name


def _email(name: str) -> str:
    return name.lower().replace(" ", ".") + "@abccorp.com"


def _joining_date(rng: random.Random) -> date:
    start = date(2019, 1, 1)
    span = (date(2026, 10, 15) - start).days
    # Bias toward more recent hires.
    return start + timedelta(days=int(span * (rng.random() ** 0.7)))


def _prorate(entitlement: float, joining: date) -> float:
    return entitlement_for_year(entitlement, joining, YEAR)


def seed(db: Session, rng: random.Random) -> None:
    holidays = [d for d, _ in HOLIDAYS_2026]
    db.add_all(PublicHoliday(holiday_date=d, name=n) for d, n in HOLIDAYS_2026)

    leave_types = {}
    for code, name, ent, cf, notice, paid, desc in LEAVE_TYPES:
        lt = LeaveType(
            code=code, name=name, annual_entitlement_days=ent, max_carry_forward_days=cf,
            requires_advance_notice=notice, is_paid=paid, description=desc,
        )
        db.add(lt)
        leave_types[code] = lt

    streams = {name: Stream(stream_name=name, description=desc) for name, desc in STREAMS}
    shifts = {name: Shift(shift_name=name, start_time=s, end_time=e) for name, s, e in SHIFTS}
    db.add_all([*streams.values(), *shifts.values()])

    roles: dict[str, Role] = {}
    for team in TEAMS.values():
        for role_name, desc, _ in team["roles"]:
            roles[role_name] = Role(role_name=role_name, description=desc)
    for _, role_name, _, _ in CORPORATE:
        roles.setdefault(role_name, Role(role_name=role_name, description=f"{role_name} (corporate function)"))
    db.add_all(roles.values())
    db.flush()

    used_names: set[str] = set()
    employees: list[Employee] = []

    # ---- Corporate staff (HR + Finance) ----
    corporate_heads: dict[str, Employee] = {}
    for dept, role_name, access, reports_to in CORPORATE:
        name = _pick_name(rng, used_names)
        emp = Employee(
            name=name, email=_email(name), department=dept, joining_date=_joining_date(rng),
            access_role=access, employment_type="full_time",
            manager=corporate_heads.get(reports_to) if reports_to else None,
        )
        if reports_to is None:
            corporate_heads[role_name] = emp
        db.add(emp)
        employees.append(emp)

    # ---- Stream teams ----
    for stream_name, team in TEAMS.items():
        stream = streams[stream_name]
        lead_role, _, _ = team["roles"][0]
        lead = None
        weighted_roles = [r for r, _, w in team["roles"][1:] for _ in range(w)]
        for i in range(team["headcount"]):
            name = _pick_name(rng, used_names)
            role_name = lead_role if i == 0 else rng.choice(weighted_roles)
            joining = _joining_date(rng)
            emp = Employee(
                name=name, email=_email(name), department=team["department"], joining_date=joining,
                access_role="manager" if i == 0 else "employee",
                employment_type="contract" if (i > 0 and rng.random() < 0.08) else "full_time",
                manager=lead,
            )
            if i == 0:
                lead = emp
            db.add(emp)
            employees.append(emp)
            db.flush()

            shift_name = "General" if i == 0 else rng.choice(team["shifts"])
            current_start = max(joining, REFERENCE_DATE - timedelta(days=rng.randint(30, 700)))
            # ~25% have an earlier allocation they moved from (shift change history).
            other_shifts = [s for s in team["shifts"] if s != shift_name]
            if i > 0 and other_shifts and rng.random() < 0.25 and (current_start - joining).days > 90:
                previous_shift = rng.choice(other_shifts)
                db.add(EmployeeAllocation(
                    employee_id=emp.employee_id, role_id=roles[role_name].role_id,
                    shift_id=shifts[previous_shift].shift_id, stream_id=stream.stream_id,
                    start_date=joining, end_date=current_start - timedelta(days=1),
                ))
            db.add(EmployeeAllocation(
                employee_id=emp.employee_id, role_id=roles[role_name].role_id,
                shift_id=shifts[shift_name].shift_id, stream_id=stream.stream_id,
                start_date=current_start, end_date=None,
            ))
    db.flush()

    # ---- Leave balances + request history ----
    balance_types = [lt for lt in leave_types.values() if lt.annual_entitlement_days is not None]
    for emp in employees:
        used = {lt.code: 0.0 for lt in balance_types}
        reserved = {lt.code: 0.0 for lt in balance_types}
        entitled = {lt.code: _prorate(lt.annual_entitlement_days, emp.joining_date) for lt in balance_types}
        carried = {lt.code: 0.0 for lt in balance_types}
        if emp.joining_date.year < YEAR:
            carried["ANNUAL"] = float(rng.randint(0, int(leave_types["ANNUAL"].max_carry_forward_days)))

        taken_ranges: list[tuple[date, date]] = []
        year_start = max(date(YEAR, 1, 2), emp.joining_date + timedelta(days=14))
        for _ in range(rng.randint(1, 6)):
            code = rng.choices(["ANNUAL", "SICK", "CASUAL", "BEREAVEMENT", "UNPAID"], [55, 25, 15, 3, 2])[0]
            length = {"ANNUAL": rng.randint(1, 6), "SICK": rng.randint(1, 3), "CASUAL": rng.randint(1, 2),
                      "BEREAVEMENT": rng.randint(1, 3), "UNPAID": rng.randint(2, 5)}[code]
            span = (date(YEAR, 12, 20) - year_start).days
            if span <= 0:
                break
            start = year_start + timedelta(days=rng.randint(0, span))
            end = start + timedelta(days=length - 1)
            days = working_days(start, end, holidays)
            if days == 0 or any(s <= end and e >= start for s, e in taken_ranges):
                continue
            if code in used:
                available = entitled[code] + carried[code] - used[code] - reserved[code]
                if days > available:
                    continue

            if end < REFERENCE_DATE:
                status = rng.choices(["approved", "rejected", "cancelled"], [88, 8, 4])[0]
            elif start <= REFERENCE_DATE:
                status = "approved"
            else:
                status = rng.choices(["pending", "approved"], [60, 40])[0]
            if status in ("approved", "pending"):
                taken_ranges.append((start, end))
            if status == "approved" and code in used:
                used[code] += days
            if status == "pending" and code in used:
                reserved[code] += days  # pending requests also count against the balance

            created = datetime.combine(start - timedelta(days=rng.randint(3, 25)), datetime.min.time())
            created = max(created, datetime.combine(emp.joining_date, datetime.min.time()))
            created = min(created, datetime.combine(REFERENCE_DATE, datetime.min.time()))
            approver = emp.manager_id
            db.add(LeaveRequest(
                employee_id=emp.employee_id, leave_type_id=leave_types[code].leave_type_id,
                start_date=start, end_date=end, days=days,
                reason={"ANNUAL": rng.choice(["Family vacation", "Personal travel", "Wedding in family",
                                              "Rest and recharge"]),
                        "SICK": rng.choice(["Fever", "Viral infection", "Medical appointment"]),
                        "CASUAL": rng.choice(["Personal errand", "Home repair", "Bank work"]),
                        "BEREAVEMENT": "Bereavement in immediate family",
                        "UNPAID": "Extended personal leave"}[code],
                status=status, approver_id=approver if status in ("approved", "rejected") else None,
                created_at=created,
                decided_at=created + timedelta(days=rng.randint(0, 2)) if status != "pending" else None,
            ))

        for lt in balance_types:
            db.add(LeaveBalance(
                employee_id=emp.employee_id, leave_type_id=lt.leave_type_id, year=YEAR,
                entitled_days=entitled[lt.code], carried_forward_days=carried[lt.code], used_days=used[lt.code],
            ))

    # ---- Expense claims ----
    for _ in range(170):
        emp = rng.choice(employees)
        category = rng.choices(list(EXPENSES), [30, 15, 20, 12, 10, 13])[0]
        low, high, descriptions = EXPENSES[category]
        earliest = max(date(YEAR, 1, 5), emp.joining_date)
        if earliest >= REFERENCE_DATE:
            continue
        expense_date = earliest + timedelta(days=rng.randint(0, (REFERENCE_DATE - earliest).days))
        age = (REFERENCE_DATE - expense_date).days
        if age > 45:
            status = rng.choices(["reimbursed", "rejected", "approved"], [80, 10, 10])[0]
        elif age > 10:
            status = rng.choices(["approved", "submitted", "rejected", "reimbursed"], [40, 30, 10, 20])[0]
        else:
            status = "submitted"
        submitted = datetime.combine(expense_date + timedelta(days=rng.randint(0, 6)), datetime.min.time())
        db.add(ExpenseClaim(
            employee_id=emp.employee_id, category=category,
            amount=round(rng.uniform(low, high) / 10) * 10, currency="INR",
            expense_date=expense_date, description=rng.choice(descriptions), status=status,
            approver_id=emp.manager_id if status != "submitted" else None,
            submitted_at=submitted,
            decided_at=submitted + timedelta(days=rng.randint(1, 7)) if status != "submitted" else None,
        ))

    db.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create and seed the HR Helpdesk database")
    parser.add_argument("--reset", action="store_true", help="drop all tables and re-seed")
    args = parser.parse_args()

    if args.reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    with SessionLocal() as db:
        if db.scalar(select(func.count(Employee.employee_id))):
            print("Database already has data. Use --reset to rebuild it.")
            return
        seed(db, random.Random(RANDOM_SEED))
        open_current_leave_years(db)  # the demo history is 2026; also open balances for today's year and the next
        counts = {
            model.__tablename__: db.scalar(select(func.count()).select_from(model))
            for model in (Employee, Role, Shift, Stream, EmployeeAllocation, LeaveType,
                          LeaveBalance, LeaveRequest, ExpenseClaim, PublicHoliday)
        }
    print("Seeded:", ", ".join(f"{k}={v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
