"""Working-day calculations shared by the leave service and the seed script."""

from collections.abc import Iterable
from datetime import date, timedelta


def working_days(start: date, end: date, holidays: Iterable[date] = ()) -> int:
    """Count Monday-Friday days in [start, end] that are not public holidays."""
    if end < start:
        return 0
    holiday_set = set(holidays)
    days = 0
    current = start
    while current <= end:
        if current.weekday() < 5 and current not in holiday_set:
            days += 1
        current += timedelta(days=1)
    return days
