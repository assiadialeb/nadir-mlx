"""What the Usage page and its file show: the sums of the register, for a period (MLX-206)."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from django.db.models import Q, QuerySet, Sum
from django.db.models.functions import TruncDate

from orchestrator import costs
from orchestrator.models import MacLink, ModelPrice, PeopleGroup, Person, PersonKey, UsageLine
from orchestrator.usage import AMOUNTS
from orchestrator.usage_periods import Period, Steps

ADMINISTRATOR, REMOVED = "administrator", "removed"
# One token at the smallest price: a file rounds nothing above it.
_EXACT = Decimal("1e-10")
# A cell that starts so is a formula for a spreadsheet.
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


class Names:
    """The names of today. Those of removed people are not kept anywhere in the register."""

    def __init__(self) -> None:
        self.people = dict(Person.objects.values_list("pk", "name"))
        self.groups = dict(PeopleGroup.objects.values_list("pk", "name"))
        self.macs = dict(MacLink.objects.filter(role=MacLink.HELPER).values_list("pk", "name"))

    def person(self, number: int | None) -> str:
        return "Administrator" if number is None else self.people.get(number, "Removed person")

    def group(self, number: int | None) -> str:
        return "No group" if number is None else self.groups.get(number, "Removed group")


@dataclass
class Row:
    name: str
    amounts: dict[str, int] = field(default_factory=lambda: dict.fromkeys((*AMOUNTS, "estimates"), 0))
    cost: Decimal = costs.FREE
    # What to ask to see this row alone.
    value: str = ""
    steps: dict[int, Row] = field(default_factory=dict)

    def step(self, number: int) -> Row:
        return self.steps.get(number) or _NOTHING

    def add(self, sums: Mapping[str, Any], cost: Decimal) -> None:
        for name in self.amounts:
            self.amounts[name] += sums[f"all_{name}"] or 0
        self.cost += cost

    @property
    def seconds(self) -> float:
        return self.amounts["milliseconds"] / 1000


_NOTHING = Row("")


@dataclass(frozen=True)
class Report:
    total: Row
    people: list[Row]
    groups: list[Row]
    models: list[Row]
    # Some of its lines are the totals of a day: their hour is not known any more.
    has_totals: bool = False


def filtered(period: Period, asked: Mapping[str, str], names: Names) -> QuerySet[UsageLine]:
    lines = period.lines
    lines = _only(lines, "person", asked.get("person", ""), names.people)
    lines = _only(lines, "group", asked.get("group", ""), names.groups)
    lines = _only(lines, "mac", asked.get("mac", ""), names.macs)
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
        all_totals=Sum("requests", filter=Q(is_total=True), default=0),
    )


def _priced(lines: QuerySet[UsageLine], *columns: str) -> Iterator[tuple[Any, Decimal]]:
    """The sums for each group of lines with the same price, and what they cost."""
    prices = ModelPrice.objects.in_bulk()
    for sums in _sums(lines, *columns, "price"):
        yield sums, costs.cost_of(prices.get(sums["price"]), {name: sums[f"all_{name}"] or 0 for name in AMOUNTS})


def make_report(lines: QuerySet[UsageLine], names: Names, steps: Steps | None = None) -> Report:
    """One reading of the register for the tables and the chart."""
    total, has_totals = Row("Total"), False
    people, groups, models = _Table(names.person, names.people), _Table(names.group, names.groups), _Table(str)
    columns = ("person", "group", "model")
    if steps:
        lines, columns = lines.annotate(step=steps.number), (*columns, "step")
    for sums, cost in _priced(lines, *columns):
        has_totals = has_totals or bool(sums["all_totals"])
        for row in (total, people[sums["person"]], groups[sums["group"]], models[sums["model"]]):
            row.add(sums, cost)
            if steps:
                row.steps.setdefault(sums["step"], Row("")).add(sums, cost)
    return Report(total, people.rows(), groups.rows(), models.rows(), has_totals)


class _Table:
    """The rows of a table. Two numbers with the same name, such as removed people, make one row."""

    def __init__(self, name_of: Callable[[Any], str], known: Mapping[int, str] | None = None) -> None:
        self._name_of, self._known = name_of, known
        self._rows: dict[str, Row] = {}

    def __getitem__(self, value: Any) -> Row:
        name = self._name_of(value)
        return self._rows.get(name) or self._rows.setdefault(name, Row(name, value=self._to_ask(value)))

    def _to_ask(self, value: Any) -> str:
        if self._known is None or value in self._known:
            return str(value)
        return ADMINISTRATOR if value is None else REMOVED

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
