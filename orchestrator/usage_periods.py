"""The periods of the Usage page, and the steps of its chart (MLX-206, MLX-222).

Every limit is a moment on the clock of this Mac: a day can have 23 or 25 hours.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from django.db.models import Case, IntegerField, Max, Min, QuerySet, Value, When
from django.utils import timezone

from orchestrator.models import UsageLine
from orchestrator.usage import start_of_month

PERIODS = {"day": "Day", "month": "Month", "calendar": "Year", "year": "12 months", "dates": "Dates…"}
_FIRST_YEAR = 1970
_DAYS_BY_HOUR, _DAYS_BY_DAY, _DAYS_BY_MONTH = 2, 92, 1830


@dataclass(frozen=True)
class Period:
    name: str
    first: date
    # Today at most, except when the user wrote the dates.
    last: date
    # Where the chart ends: a month that is not over has all its days.
    end: date

    @property
    def lines(self) -> QuerySet[UsageLine]:
        return UsageLine.objects.filter(at__gte=_midnight(self.first), at__lt=_midnight(self.last + timedelta(days=1)))

    @property
    def title(self) -> str:
        if self.name == "month":
            return f"{self.first:%B %Y}"
        if self.name == "calendar":
            return str(self.first.year)
        first, last = (f"{day.day} {day:%B %Y}" for day in (self.first, self.last))
        return first if first == last else f"{first} to {last}"

    @property
    def before(self) -> dict[str, str] | None:
        """What to ask for the period just before."""
        return self._moved(self.first - timedelta(days=1)) if self.first.year > _FIRST_YEAR else None

    @property
    def after(self) -> dict[str, str] | None:
        return self._moved(self.end + timedelta(days=1)) if self.end < timezone.localdate() else None

    def _moved(self, day: date) -> dict[str, str] | None:
        return {"period": self.name, "on": day.isoformat()} if self.name in ("day", "month", "calendar") else None


def _midnight(day: date) -> datetime:
    return timezone.make_aware(datetime.combine(day, time()))


def read_period(asked: Mapping[str, str]) -> Period:
    """The period of the form. A date that is not one gives the current month."""
    now = timezone.now()
    today, name = timezone.localdate(now), asked.get("period")
    day = min(_read_date(asked.get("on"), today), today)
    if name == "last-month":  # The former name, in the links that people kept.
        name, day = "month", start_of_month(now).date() - timedelta(days=1)
    if name == "day":
        return Period(name, day, day, day)
    if name == "calendar":
        return Period(name, day.replace(month=1, day=1), min(day.replace(month=12, day=31), today), day.replace(month=12, day=31))
    if name == "year":
        return Period(name, start_of_month(now, 11).date(), today, today)
    if name == "dates":
        one, other = _read_date(asked.get("from"), today.replace(day=1)), _read_date(asked.get("to"), today)
        return Period(name, min(one, other), max(one, other), max(one, other))
    end = _next_month(day) - timedelta(days=1)
    return Period("month", day.replace(day=1), min(end, today), end)


def _read_date(written: str | None, otherwise: date) -> date:
    try:
        day = date.fromisoformat(written or "")
    except ValueError:
        return otherwise
    # The clock of the Mac adds or removes some hours: the first and last years would go out of the calendar.
    return day if _FIRST_YEAR <= day.year <= 9000 else otherwise


def _next_month(day: date) -> date:
    return (day.replace(day=28) + timedelta(days=4)).replace(day=1)


@dataclass(frozen=True)
class Steps:
    """The columns of the chart: the first moment of each one."""

    unit: str
    starts: tuple[datetime, ...]

    @property
    def number(self) -> Case | Value:
        """The step of a line, for the database. It compares a few dates: much faster than to cut each date."""
        return self._between(0, len(self.starts))

    def _between(self, low: int, high: int) -> Case | Value:
        if high - low == 1:
            return Value(low, output_field=IntegerField())
        middle = (low + high) // 2
        return Case(
            When(at__lt=self.starts[middle], then=self._between(low, middle)),
            default=self._between(middle, high), output_field=IntegerField(),
        )

    @property
    def to_come(self) -> int:
        """The first step that has not started yet: nothing is drawn from there."""
        now = timezone.now()
        return sum(start <= now for start in self.starts)

    def names(self) -> list[tuple[str, str]]:
        """For each step: a short name for the axis, and a full one."""
        return [_NAMES[self.unit](timezone.localtime(start)) for start in self.starts]


_NAMES = {
    "hour": lambda at: (f"{at:%H:%M}", f"{at.day} {at:%B}, {at:%H:%M}"),
    "day": lambda at: (str(at.day), f"{at.day} {at:%B %Y}"),
    "month": lambda at: (f"{at:%b}", f"{at:%B %Y}"),
    "year": lambda at: (str(at.year), str(at.year)),
}


def steps_of(period: Period) -> Steps:
    days = (period.end - period.first).days + 1
    if period.name == "day" or period.name == "dates" and days <= _DAYS_BY_HOUR:
        # In UTC: an hour of the clock is missing or comes twice when the time changes.
        first, end = (_midnight(day).astimezone(UTC) for day in (period.first, period.end + timedelta(days=1)))
        return Steps("hour", tuple(first + timedelta(hours=hour) for hour in range(round((end - first) / timedelta(hours=1)))))
    if period.name == "month" or period.name == "dates" and days <= _DAYS_BY_DAY:
        return Steps("day", tuple(_midnight(period.first + timedelta(days=day)) for day in range(days)))
    if days <= _DAYS_BY_MONTH:
        return Steps("month", _starts(period.first, period.end, _next_month))
    return Steps("year", _starts(*_years_with_lines(period), lambda day: date(day.year + 1, 1, 1)))


def _starts(first: date, end: date, following) -> tuple[datetime, ...]:
    starts = []
    while first <= end:
        starts.append(_midnight(first))
        first = following(first)
    return tuple(starts)


def _years_with_lines(period: Period) -> tuple[date, date]:
    """Dates that are far apart: the empty years before the first line and after the last one are not shown."""
    used = period.lines.aggregate(first=Min("at"), last=Max("at"))
    if used["first"] is None:
        return period.first, period.first
    return timezone.localdate(used["first"]).replace(month=1, day=1), timezone.localdate(used["last"])
