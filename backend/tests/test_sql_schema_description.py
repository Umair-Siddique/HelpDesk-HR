"""The hand-written table description the SQL step uses must match the real database.

The AI writes SQL from SQL_SCHEMA instead of reading the schema at run time. When someone adds or renames
a table or column, these tests fail until the description is updated in the same change, so it cannot
silently drift out of date.
"""

import re

from sqlalchemy import select

from app.assistant.prompts import SQL_SCHEMA
from app.assistant.sql_guard import ALLOWED_TABLES, VIOLATION_TABLE, SQLScope, open_connection
from app.db.models import Employee, LeaveType, Shift, Stream

_TABLE = re.compile(r"^(\w+)\(([^)]*)\)", re.M)


def described_tables() -> dict[str, set[str]]:
    """Table -> column names, parsed from 'Table(col, col 'a'|'b', col -> Other.id, ...)' in SQL_SCHEMA."""
    return {name: {re.match(r"\s*(\w+)", part).group(1) for part in body.split(",")}
            for name, body in _TABLE.findall(SQL_SCHEMA)}


def described_values(label: str) -> set[str]:
    line = re.search(rf"\b{label}: ([^\n]+)", SQL_SCHEMA).group(1)
    return {v.strip() for v in line.split(",")}


def test_every_queryable_table_is_described_and_nothing_else():
    assert set(described_tables()) == ALLOWED_TABLES | {VIOLATION_TABLE}


def test_described_columns_match_the_database(seeded_db_file):
    """Compared with what the AI's own read-only connection sees, so the check covers the extra view too."""
    path, _ = seeded_db_file
    conn = open_connection(path, SQLScope("hr", None))
    try:
        for table, columns in described_tables().items():
            real = {d[0] for d in conn.execute(f"SELECT * FROM {table} LIMIT 0").description}
            assert columns == real, f"{table}: described {sorted(columns ^ real)} differently from the database"
    finally:
        conn.close()


def test_listed_values_match_the_data(db_factory):
    with db_factory() as db:
        assert described_values("streams") == set(db.scalars(select(Stream.stream_name)))
        assert described_values("shifts") == set(db.scalars(select(Shift.shift_name)))
        assert described_values("departments") == set(db.scalars(select(Employee.department).distinct()))
        assert described_values("codes") == set(db.scalars(select(LeaveType.code)))
