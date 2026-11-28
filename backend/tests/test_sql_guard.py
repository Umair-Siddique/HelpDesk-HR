"""Safety tests for LLM-written SQL. Deterministic: no LLM involved."""

import sqlite3

import pytest

from app.assistant.sql_guard import (
    SQLExecutionError,
    SQLScope,
    UnsafeSQLError,
    open_connection,
    run_query,
    scoped_connection,
    validate_sql,
)

EMPLOYEE = {"employee_id": 20, "access_role": "employee"}
HR = {"employee_id": 1, "access_role": "hr"}


def _manager(db_path):
    conn = sqlite3.connect(db_path)
    manager_id = conn.execute("SELECT employee_id FROM Employee WHERE access_role = 'manager' LIMIT 1").fetchone()[0]
    team = [r[0] for r in conn.execute("SELECT employee_id FROM Employee WHERE manager_id = ?", (manager_id,))]
    conn.close()
    return {"employee_id": manager_id, "access_role": "manager", "team_ids": team}


# ---- layer 1: static checks ----


@pytest.mark.parametrize("sql", [
    "DELETE FROM LeaveRequest",
    "UPDATE Employee SET name = 'x'",
    "DROP TABLE Employee",
    "PRAGMA table_info(Employee)",
    "SELECT 1; DELETE FROM Employee",
    "  ",
])
def test_static_check_rejects_non_select(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_static_check_cleans_comments_and_semicolons():
    assert validate_sql("-- count\nSELECT COUNT(*) FROM Employee; ") == "SELECT COUNT(*) FROM Employee"
    # a semicolon inside a string literal is not a second statement
    assert validate_sql("SELECT * FROM Employee WHERE name = 'a;b'") == "SELECT * FROM Employee WHERE name = 'a;b'"


# ---- layers 2 + 3: read-only connection and authorizer ----


@pytest.mark.parametrize("statement", [
    "DELETE FROM Employee",
    "INSERT INTO PublicHoliday (holiday_date, name) VALUES ('2026-12-31', 'x')",
    "PRAGMA table_info(Employee)",
    "ATTACH DATABASE 'other.db' AS other",
    "CREATE TABLE x (id INTEGER)",
    "SELECT * FROM sqlite_master",
    "SELECT load_extension('evil')",
])
def test_engine_blocks_everything_but_reads_even_without_static_check(seeded_db_file, statement):
    db_path, _ = seeded_db_file
    conn = open_connection(db_path, SQLScope.for_user(HR))
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(statement).fetchall()  # bypasses validate_sql on purpose
    conn.close()


# ---- layer 4: row-level security ----


def test_employee_sees_only_own_personal_records(seeded_db_file):
    db_path, _ = seeded_db_file
    with scoped_connection(db_path, SQLScope.for_user(EMPLOYEE)) as conn:
        for table in ("LeaveRequest", "LeaveBalance", "ExpenseClaim"):
            ids = run_query(conn, f"SELECT DISTINCT employee_id FROM {table}").rows
            assert ids in ([], [[20]]), table
        # the directory itself stays visible
        assert run_query(conn, "SELECT COUNT(*) FROM Employee").rows == [[120]]


@pytest.mark.parametrize("bypass", [
    "SELECT COUNT(*) FROM main.LeaveRequest",
    "SELECT * FROM (SELECT * FROM main.ExpenseClaim)",
    "WITH x AS (SELECT * FROM main.LeaveBalance) SELECT COUNT(*) FROM x",
])
def test_employee_cannot_bypass_scoped_views(seeded_db_file, bypass):
    db_path, _ = seeded_db_file
    with scoped_connection(db_path, SQLScope.for_user(EMPLOYEE)) as conn, pytest.raises(UnsafeSQLError):
        run_query(conn, bypass)


def test_manager_sees_self_and_direct_reports(seeded_db_file):
    db_path, _ = seeded_db_file
    manager = _manager(db_path)
    allowed = {manager["employee_id"], *manager["team_ids"]}
    with scoped_connection(db_path, SQLScope.for_user(manager)) as conn:
        seen = {r[0] for r in run_query(conn, "SELECT DISTINCT employee_id FROM LeaveRequest").rows}
    assert seen and seen <= allowed


def test_hr_sees_everyone(seeded_db_file):
    db_path, _ = seeded_db_file
    with scoped_connection(db_path, SQLScope.for_user(HR)) as conn:
        employees = run_query(conn, "SELECT COUNT(DISTINCT employee_id) FROM LeaveRequest").rows[0][0]
    assert employees > 50


# ---- layer 5: limits ----


def test_row_cap_marks_result_truncated(seeded_db_file):
    db_path, _ = seeded_db_file
    with scoped_connection(db_path, SQLScope.for_user(HR)) as conn:
        result = run_query(conn, "SELECT * FROM LeaveRequest", max_rows=10)
    assert result.row_count == 10 and result.truncated
    assert result.columns[0] == "leave_request_id"


def test_runaway_query_is_stopped(seeded_db_file):
    db_path, _ = seeded_db_file
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n"
    with scoped_connection(db_path, SQLScope.for_user(HR)) as conn, pytest.raises(SQLExecutionError, match="stopped"):
        run_query(conn, endless, timeout_s=0.2)


def test_database_file_is_unchanged(seeded_db_file):
    db_path, _ = seeded_db_file
    before = db_path.read_bytes()
    with scoped_connection(db_path, SQLScope.for_user(EMPLOYEE)) as conn:
        run_query(conn, "SELECT * FROM LeaveRequest")
    assert db_path.read_bytes() == before
