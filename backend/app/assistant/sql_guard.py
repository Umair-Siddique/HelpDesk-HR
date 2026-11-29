"""Safe execution of LLM-written SQL.

An LLM-written query is untrusted input, so it passes five independent layers:

1. Static checks   one statement, must start with SELECT/WITH, length limit.
2. Read-only file  SQLite opened with mode=ro, plus PRAGMA query_only.
3. Authorizer      the SQLite engine itself refuses anything except reading the
                   allowed HR tables: no INSERT/UPDATE/DELETE, PRAGMA, ATTACH,
                   CREATE, sqlite_master, load_extension...
4. Row-level       for employees and managers, the personal tables (leave,
   security        balances, expenses) are shadowed by TEMP views filtered to
                   the rows that user may see. Unqualified table names resolve
                   to temp views first, and reading the base table directly
                   (`main.LeaveRequest`) is refused by the authorizer.
5. Limits          a progress-handler timeout and a row cap.

So even a prompt-injected or wrong query cannot change data or read another
employee's leave or expense records.
"""

import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from app.core.errors import DomainError
from app.services.leave_rules import ACTIVE_STATUSES, LeaveRecord, find_violations

ALLOWED_TABLES = frozenset({
    "Employee", "Role", "Shift", "Stream", "EmployeeAllocation",
    "LeaveType", "LeaveBalance", "LeaveRequest", "PublicHoliday", "ExpenseClaim",
})
# Tables holding personal records -> column that identifies the owner.
PERSONAL_TABLES = {"LeaveBalance": "employee_id", "LeaveRequest": "employee_id", "ExpenseClaim": "employee_id"}
BLOCKED_FUNCTIONS = frozenset({"load_extension", "randomblob", "zeroblob", "fts3_tokenizer", "readfile", "writefile"})
# Computed per connection from the same rules the leave service enforces.
VIOLATION_TABLE = "LeavePolicyViolation"
MAX_SQL_LENGTH = 4000

_STRING_OR_COMMENT = re.compile(r"('(?:[^']|'')*')|(--[^\n]*|/\*.*?\*/)", re.S)
_STRING = re.compile(r"'(?:[^']|'')*'")


class UnsafeSQLError(DomainError):
    status_code = 422


class SQLExecutionError(DomainError):
    status_code = 422


@dataclass(frozen=True)
class SQLScope:
    """Which employees' personal records a user may read. None = everyone (HR)."""

    access_role: str
    employee_ids: tuple[int, ...] | None

    @classmethod
    def for_user(cls, user: dict) -> "SQLScope":
        role = user["access_role"]
        if role == "hr":
            return cls(role, None)
        ids = (user["employee_id"],)
        if role == "manager":
            ids += tuple(user.get("team_ids", []))
        return cls(role, ids)

    def describe(self, user: dict) -> str:
        if self.employee_ids is None:
            return "HR access: all employees' records are visible."
        if self.access_role == "manager":
            return (f"Manager access: LeaveBalance, LeaveRequest and ExpenseClaim contain only rows for "
                    f"the user and their direct reports (Employee.manager_id = {user['employee_id']}). "
                    f"Other tables are fully visible.")
        return ("Employee access: LeaveBalance, LeaveRequest and ExpenseClaim contain only the user's own rows. "
                "Other tables are fully visible.")


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[list]
    row_count: int
    truncated: bool
    elapsed_ms: int

    def to_dict(self) -> dict:
        return asdict(self)


def strip_comments(sql: str) -> str:
    return _STRING_OR_COMMENT.sub(lambda m: m.group(1) or " ", sql)


def validate_sql(sql: str) -> str:
    """Static checks. Returns the query without comments and trailing semicolons."""
    cleaned = strip_comments(sql or "").strip()
    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if not cleaned:
        raise UnsafeSQLError("Empty query")
    if len(cleaned) > MAX_SQL_LENGTH:
        raise UnsafeSQLError("Query is too long")
    if ";" in _STRING.sub("''", cleaned):
        raise UnsafeSQLError("Only a single SQL statement is allowed")
    if cleaned.split(None, 1)[0].upper() not in ("SELECT", "WITH"):
        raise UnsafeSQLError("Only read-only SELECT queries are allowed")
    return cleaned


def _authorizer(scoped: frozenset[str]):
    ok, deny = sqlite3.SQLITE_OK, sqlite3.SQLITE_DENY

    def authorize(action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return ok
        if action == sqlite3.SQLITE_READ:
            if db_name is None:  # a CTE name; the tables inside the CTE are checked on their own
                return ok
            if db_name == "temp":  # our row-level-security views and the violations table
                return ok if arg1 in scoped or arg1 == VIOLATION_TABLE else deny
            if arg1 not in ALLOWED_TABLES:
                return deny
            if arg1 in scoped and source not in scoped:  # base table read that bypasses the view
                return deny
            return ok
        if action == sqlite3.SQLITE_FUNCTION:
            return deny if (arg2 or "").lower() in BLOCKED_FUNCTIONS else ok
        return deny  # INSERT/UPDATE/DELETE/PRAGMA/ATTACH/CREATE/DROP/TRANSACTION/...

    return authorize


def _create_violation_table(conn: sqlite3.Connection, scope: SQLScope) -> None:
    """Fill a TEMP table with policy violations, limited to the people this user may see."""
    sql = ("SELECT r.leave_request_id, r.employee_id, t.code, r.start_date, r.end_date, r.days, r.status "
           "FROM main.LeaveRequest r JOIN main.LeaveType t ON t.leave_type_id = r.leave_type_id "
           f"WHERE r.status IN {ACTIVE_STATUSES}")
    if scope.employee_ids is not None:
        sql += f" AND r.employee_id IN ({','.join(str(int(i)) for i in scope.employee_ids) or 'NULL'})"
    records = [
        LeaveRecord(i, e, c, date.fromisoformat(s), date.fromisoformat(end), d, st)
        for i, e, c, s, end, d, st in conn.execute(sql)
    ]
    names, joining = {}, {}
    for employee_id, name, joined in conn.execute("SELECT employee_id, name, joining_date FROM main.Employee"):
        names[employee_id] = name
        if joined:
            joining[employee_id] = date.fromisoformat(joined)
    holidays = [date.fromisoformat(r[0]) for r in conn.execute("SELECT holiday_date FROM main.PublicHoliday")]
    conn.execute(f"CREATE TEMP TABLE {VIOLATION_TABLE} (employee_id INTEGER, employee_name TEXT, "
                 "leave_type_code TEXT, rule TEXT, severity TEXT, status TEXT, start_date TEXT, end_date TEXT, "
                 "days REAL, request_ids TEXT, message TEXT)")
    conn.executemany(f"INSERT INTO temp.{VIOLATION_TABLE} VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
        (v.employee_id, names.get(v.employee_id), v.code, v.rule, v.severity, v.status,
         min(r.start for r in v.records).isoformat(), max(r.end for r in v.records).isoformat(),
         sum(r.days for r in v.records), ", ".join(str(r.request_id) for r in v.records), v.message)
        for v in find_violations(records, joining, holidays)
    ])
    conn.commit()


def open_connection(db_path: Path, scope: SQLScope) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    scoped: set[str] = set()
    if scope.employee_ids is not None:
        ids = ",".join(str(int(i)) for i in scope.employee_ids) or "NULL"
        for table, column in PERSONAL_TABLES.items():
            conn.execute(f'CREATE TEMP VIEW "{table}" AS SELECT * FROM main."{table}" WHERE "{column}" IN ({ids})')
            scoped.add(table)
    _create_violation_table(conn, scope)
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_authorizer(frozenset(scoped)))
    return conn


@contextmanager
def scoped_connection(db_path: Path, scope: SQLScope) -> Iterator[sqlite3.Connection]:
    conn = open_connection(db_path, scope)
    try:
        yield conn
    finally:
        conn.close()


def run_query(conn: sqlite3.Connection, sql: str, *, max_rows: int = 200, timeout_s: float = 5.0) -> QueryResult:
    clean = validate_sql(sql)
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    started = time.perf_counter()
    try:
        cursor = conn.execute(clean)
        rows = cursor.fetchmany(max_rows + 1)
    except sqlite3.ProgrammingError as exc:
        raise UnsafeSQLError(str(exc)) from exc
    except sqlite3.DatabaseError as exc:
        message = str(exc)
        if "interrupted" in message:
            raise SQLExecutionError(f"Query took longer than {timeout_s:g}s and was stopped") from exc
        if "not authorized" in message or "prohibited" in message:
            raise UnsafeSQLError(
                f"Query was blocked: {message}. Only read the listed tables, by their plain names."
            ) from exc
        raise SQLExecutionError(message) from exc
    finally:
        conn.set_progress_handler(None, 0)
    columns = [d[0] for d in cursor.description or []]
    return QueryResult(
        sql=clean,
        columns=columns,
        rows=[list(r) for r in rows[:max_rows]],
        row_count=min(len(rows), max_rows),
        truncated=len(rows) > max_rows,
        elapsed_ms=int((time.perf_counter() - started) * 1000),
    )
