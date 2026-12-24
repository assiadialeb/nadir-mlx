"""What the Usage page and its file show: the sums of the register, for a period (MLX-206)."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

from django.db.models import Q, QuerySet, Sum
from django.db.models.functions import TruncDate
from django.utils import timezone

from orchestrator import costs
from orchestrator.models import ModelPrice, PeopleGroup, Person, PersonKey, UsageLine
from orchestrator.usage import AMOUNTS, start_of_month

ADMINISTRATOR, REMOVED = "administrator", "removed"
PERIODS = {
    "month": "This month", "last-month": "Last month", "year": "Last 12 months", "dates": "Choose the dates…",
}
# One token at the smallest price: a file rounds nothing above it.
_EXACT = Decimal("1e-10")
# A cell that starts so is a formula for a spreadsheet.
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True)
class Period:
    name: str
    first: date
    last: date

    @property
    def lines(self) -> QuerySet[UsageLine]:
        return UsageLine.objects.filter(at__gte=_midnight(self.first), at__lt=_midnight(self.last + timedelta(days=1)))


def _midnight(day: date) -> datetime:
    return timezone.make_aware(datetime.combine(day, time()))


def read_period(asked: Mapping[str, str]) -> Period:
    """The period of the form. A date that is not one gives the current month."""
    now = timezone.now()
    today = timezone.localdate(now)
    name = asked.get("period") if asked.get("period") in PERIODS else "month"
    first = start_of_month(now).date()
    if name == "last-month":
        return Period(name, start_of_month(now, 1).date(), first - timedelta(days=1))
    if name == "year":
        return Period(name, start_of_month(now, 11).date(), today)
    if name == "dates":
        first, last = _read_date(asked.get("from"), first), _read_date(asked.get("to"), today)
        return Period(name, min(first, last), max(first, last))
    return Period("month", first, today)


def _read_date(written: str | None, otherwise: date) -> date:
    try:
        day = date.fromisoformat(written or "")
    except ValueError:
        return otherwise
    # The clock of the Mac adds or removes some hours: the first and last years would go out of the calendar.
    return day if 1970 <= day.year <= 9000 else otherwise


class Names:
    """The names of today. Those of removed people are not kept anywhere in the register."""

    def __init__(self) -> None:
        self.people = dict(Person.objects.values_list("pk", "name"))
        self.groups = dict(PeopleGroup.objects.values_list("pk", "name"))

    def person(self, number: int | None) -> str:
        return "Administrator" if number is None else self.people.get(number, "Removed person")

    def group(self, number: int | None) -> str:
        return "No group" if number is None else self.groups.get(number, "Removed group")


@dataclass
class Row:
    name: str
    amounts: dict[str, int] = field(default_factory=lambda: dict.fromkeys((*AMOUNTS, "estimates"), 0))
    cost: Decimal = costs.FREE

    def add(self, sums: Mapping[str, Any], cost: Decimal) -> None:
        for name in self.amounts:
            self.amounts[name] += sums[f"all_{name}"] or 0
        self.cost += cost

    @property
    def seconds(self) -> float:
        return self.amounts["milliseconds"] / 1000


@dataclass(frozen=True)
class Report:
    total: Row
    people: list[Row]
    groups: list[Row]
    models: list[Row]

    @property
    def tables(self) -> list[tuple[str, list[Row]]]:
        return [("People and apps", self.people), ("Groups", self.groups), ("Models", self.models)]


def filtered(period: Period, asked: Mapping[str, str], names: Names) -> QuerySet[UsageLine]:
    lines = period.lines
    lines = _only(lines, "person", asked.get("person", ""), names.people)
    lines = _only(lines, "group", asked.get("group", ""), names.groups)
    return lines.filter(model=asked["model"]) if asked.get("model") else lines


def _only(lines: QuerySet[UsageLine], column: str, wanted: str, known: Iterable[int]) -> QuerySet[UsageLine]:
    if wanted == ADMINISTRATOR:
        return lines.filter(**{f"{column}__isnull": True})
    if wanted == REMOVED:
        return lines.filter(**{f"{column}__isnull": False}).exclude(**{f"{column}__in": list(known)})
    return lines.filter(**{column: int(wanted)}) if wanted.isdecimal() and int(wanted) in known else lines


def _sums(lines: QuerySet[UsageLine], *columns: str) -> Any:
    sums = {f"all_{name}": Sum(name) for name in AMOUNTS}
    return lines.order_by().values(*columns).annotate(
        **sums, all_estimates=Sum("requests", filter=Q(is_estimate=True), default=0),
    )


def _priced(lines: QuerySet[UsageLine], *columns: str) -> Iterator[tuple[Any, Decimal]]:
    """The sums for each group of lines with the same price, and what they cost."""
    prices = ModelPrice.objects.in_bulk()
    for sums in _sums(lines, *columns, "price"):
        yield sums, costs.cost_of(prices.get(sums["price"]), {name: sums[f"all_{name}"] or 0 for name in AMOUNTS})


def make_report(lines: QuerySet[UsageLine], names: Names) -> Report:
    """One reading of the register for all the tables."""
    total = Row("Total")
    people, groups, models = _Table(names.person), _Table(names.group), _Table(str)
    for sums, cost in _priced(lines, "person", "group", "model"):
        for row in (total, people[sums["person"]], groups[sums["group"]], models[sums["model"]]):
            row.add(sums, cost)
    return Report(total, people.rows(), groups.rows(), models.rows())


class _Table:
    """The rows of a table. Two numbers with the same name, such as removed people, make one row."""

    def __init__(self, name_of: Callable[[Any], str]) -> None:
        self._name_of = name_of
        self._rows: dict[str, Row] = {}

    def __getitem__(self, value: Any) -> Row:
        name = self._name_of(value)
        return self._rows.setdefault(name, Row(name))

    def rows(self) -> list[Row]:
        return sorted(self._rows.values(), key=lambda row: (-row.cost, -row.amounts["tokens_read"] - row.amounts["tokens_written"], row.name))


def as_csv(lines: QuerySet[UsageLine], names: Names) -> str:
    """One line for each day, person, key, group and model."""
    keys = dict(PersonKey.objects.values_list("pk", "name"))
    days: dict[tuple[Any, ...], Row] = defaultdict(lambda: Row(""))
    for sums, cost in _priced(lines.annotate(day=TruncDate("at")), "day", "person", "key", "group", "model"):
        key = "" if sums["key"] is None else keys.get(sums["key"], "Removed key")
        days[sums["day"], names.person(sums["person"]), key, names.group(sums["group"]), sums["model"]].add(sums, cost)
    file = io.StringIO()
    writer = csv.writer(file)
    writer.writerow([
        "Day", "Person", "Key", "Group", "Model", "Requests", "Tokens read", "Of which from the cache", "Tokens written",
        "Images", "Characters spoken", "Seconds of recording", "Requests with an estimate", f"Cost ({costs.currency()})",
    ])
    for (day, *texts), row in sorted(days.items()):
        amounts = row.amounts
        writer.writerow([
            day.isoformat(), *(_as_text(text) for text in texts), amounts["requests"], amounts["tokens_read"],
            amounts["tokens_cached"], amounts["tokens_written"], amounts["images"], amounts["characters"],
            f"{row.seconds:.3f}", amounts["estimates"], f"{row.cost.quantize(_EXACT).normalize():f}",
        ])
    return file.getvalue()


def _as_text(name: str) -> str:
    return f"'{name}" if name.startswith(_FORMULA_STARTS) else name
