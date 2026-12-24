"""The chart of the Usage page (MLX-222): what a period used, step by step."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from orchestrator import costs
from orchestrator.usage_periods import Steps
from orchestrator.usage_report import Row

# Three colours stay easy to tell apart, also for the colour-blind. The rest is grey.
_COLOURS = 3


@dataclass(frozen=True)
class Measure:
    label: str
    of: Callable[[Row], Any]
    unit: str = ""


MEASURES = {
    "cost": Measure("Cost", lambda row: row.cost),
    "tokens": Measure("Tokens", lambda row: row.amounts["tokens_read"] + row.amounts["tokens_written"]),
    "requests": Measure("Requests", lambda row: row.amounts["requests"]),
    "images": Measure("Images", lambda row: row.amounts["images"]),
    "characters": Measure("Characters", lambda row: row.amounts["characters"]),
    "recordings": Measure("Recordings", lambda row: row.seconds, " s"),
}
# The tokens read again from the cache are among those read: here they are apart, and the three make the total.
_KINDS = (
    Measure("Read, not in the cache", lambda row: row.amounts["tokens_read"] - row.amounts["tokens_cached"]),
    Measure("From the cache", lambda row: row.amounts["tokens_cached"]),
    Measure("Written", lambda row: row.amounts["tokens_written"]),
)


def measures_of(total: Row) -> dict[str, str]:
    """Those that say something for this period."""
    return {name: measure.label for name, measure in MEASURES.items() if measure.of(total) or name == "requests"}


def shown(value: Any, measure: str, code: str) -> str:
    return costs.as_money(value, code) if measure == "cost" else f"{value:,.0f}{MEASURES[measure].unit}"


@dataclass(frozen=True)
class View:
    """What the user chose for the chart."""

    measure: str
    # Tokens only: read, from the cache and written, instead of the names.
    by_kind: bool = False
    # Each step adds to those before.
    adds_up: bool = False


@dataclass(frozen=True)
class Series:
    name: str
    colour: str
    values: list[Any]


def _series(rows: list[Row], count: int, measure: str) -> list[Series]:
    """The largest rows, then the others together. A name keeps its colour while the same names are the largest."""
    of = MEASURES[measure].of
    largest = sorted((row for row in rows if of(row)), key=of, reverse=True)
    named, others = largest[:_COLOURS], largest[_COLOURS:]
    drawn = [
        Series(row.name, str(number), [of(row.step(step)) for step in range(count)])
        for number, row in enumerate(sorted(named, key=lambda row: row.name.casefold()), start=1)
    ]
    if others:
        name = others[0].name if len(others) == 1 else f"{len(others)} others"
        drawn.append(Series(name, "other", [sum(of(row.step(step)) for row in others) for step in range(count)]))
    return drawn


def make_chart(
    total: Row, rows: list[Row], steps: Steps, view: View, *, code: str, limit: Decimal | None,
) -> dict[str, Any]:
    """What the page draws, and writes in its table. ``None``: a step to come."""
    count, measure = len(steps.starts), view.measure
    of = MEASURES[measure].of
    if view.adds_up:
        series = [Series("Total", "1", [of(total.step(step)) for step in range(count)])]
        for step in range(1, count):
            series[0].values[step] += series[0].values[step - 1]
    elif view.by_kind:
        series = [Series(kind.label, str(number), [kind.of(total.step(step)) for step in range(count)]) for number, kind in enumerate(_KINDS, start=1)]
    else:
        series = _series(rows, count, measure)
    begun = steps.to_come
    totals = [sum(one.values[step] for one in series) for step in range(begun)]
    names = steps.names()
    return {
        "adds_up": view.adds_up,
        "symbol": costs.CURRENCIES[code][1] if measure == "cost" else "",
        "labels": [short for short, _full in names],
        "names": [full for _short, full in names],
        "series": [
            {"name": one.name, "colour": one.colour, "values": [float(value) if step < begun else None for step, value in enumerate(one.values)],
             "shown": [shown(value, measure, code) for value in one.values[:begun]]}
            for one in series
        ],
        "totals": [shown(value, measure, code) for value in totals],
        "limit": None if limit is None else {"value": float(limit), "shown": shown(limit, measure, code)},
    }


def table_of(chart: Mapping[str, Any]) -> list[tuple[str, list[str], str]]:
    """The same numbers as text: the name of each step, those of each series, and the total."""
    columns = [one["shown"] for one in chart["series"]]
    return [(chart["names"][step], [column[step] for column in columns], total) for step, total in enumerate(chart["totals"])]
