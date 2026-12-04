from __future__ import annotations

from datetime import date


def month_start(d: date) -> date:
    return d.replace(day=1)


def add_months(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, 1) if d.day == 1 else _clamp(d.year + y, m + 1, d.day)


def _clamp(y: int, m: int, day: int) -> date:
    import calendar

    return date(y, m, min(day, calendar.monthrange(y, m)[1]))
