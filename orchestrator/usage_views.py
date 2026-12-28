"""The Usage page, its file (MLX-206), and the prices (MLX-207)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any
from urllib.parse import urlencode

from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect, render
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from . import budgets, costs, people, usage, usage_chart, usage_report
from .gateway.route_cache import clear_gateway_route_cache
from .models import PeopleGroup, Person
from .settings_views import staff_only
from .usage_periods import PERIODS, Period, read_period, steps_of

_FILTERS = ("person", "group", "model", "mac")
_SPLITS = {"models": "Models", "people": "People and apps", "groups": "Groups"}
_FILTER_OF = {"models": "model", "people": "person", "groups": "group"}


def _choices(names: usage_report.Names, asked: dict[str, str], used: list[str]) -> list[dict[str, Any]]:
    """The menus above the tables. The models: those of now, and those used in the period."""
    models = sorted({*people.model_names(), *used, asked["model"]} - {""}, key=str.casefold)
    persons = [("", "Everybody"), (usage_report.ADMINISTRATOR, "Administrator"), *_by_name(names.people), (usage_report.REMOVED, "Removed people")]
    groups = [("", "All the groups"), *_by_name(names.groups), (usage_report.ADMINISTRATOR, "No group"), (usage_report.REMOVED, "Removed groups")]
    menus = [("person", "Person", persons), ("group", "Group", groups), ("model", "Model", [("", "All the models"), *((name, name) for name in models)])]
    if names.macs:
        macs = [("", "All the Macs"), (usage_report.ADMINISTRATOR, "This Mac"), *_by_name(names.macs), (usage_report.REMOVED, "Removed Macs")]
        menus.append(("mac", "Mac", macs))
    return [{"name": name, "label": label, "choices": choices, "value": asked[name]} for name, label, choices in menus]


def _by_name(rows: dict[int, str]) -> list[tuple[str, str]]:
    return [(str(number), name) for number, name in sorted(rows.items(), key=lambda row: row[1].casefold())]


def _one_of(choices: Iterable[str], asked: str | None) -> str:
    """What was asked when it is a choice, or the first choice."""
    choices = list(choices)
    return asked if asked in choices else choices[0]


def _budget_of(asked: dict[str, str], measure: str, month: list[budgets.Budget]) -> budgets.Budget | None:
    """The budget of the person or the group that is alone in the chart."""
    chosen = [name for name in _FILTERS if asked[name]]
    kind = {("person",): Person, ("group",): PeopleGroup}.get(tuple(chosen))
    if kind is None or measure not in ("cost", "tokens"):
        return None
    return next((
        budget for budget in month
        if type(budget.owner) is kind and str(budget.owner.pk) == asked[chosen[0]] and budget.owner.budget_in_tokens == (measure == "tokens")
    ), None)


def _read_choices(asked: Mapping[str, str], measures: Iterable[str]) -> dict[str, str]:
    allowed = {"split": _SPLITS, "measure": measures, "view": ("steps", "sum"), "kinds": ("", "yes")}
    return {name: _one_of(choices, asked.get(name)) for name, choices in allowed.items()}


def _links(period: Period, asked: dict[str, str], choices: dict[str, str]) -> dict[str, str]:
    """The other pages that keep what is chosen on this one."""
    kept = {**choices, "period": period.name, "on": period.last, "from": period.first, "to": period.last}
    row_filter = _FILTER_OF[choices["split"]]
    others = {name: value for name, value in asked.items() if name != row_filter}
    # A click on a name shows it alone, with what it is made of.
    split = "models" if choices["split"] == "people" else "people"
    return {
        "before": urlencode({**kept, **asked, **period.before}) if period.before else "",
        "after": urlencode({**kept, **asked, **period.after}) if period.after else "",
        "everything": urlencode(kept) if any(asked.values()) else "",
        "row_query": urlencode({**kept, **others, "split": split}), "row_filter": row_filter,
        "file_query": urlencode({"period": "dates", "from": period.first, "to": period.last, **asked}),
    }


@staff_only
@require_GET
def usage_view(request: HttpRequest) -> HttpResponse:
    period, names = read_period(request.GET), usage_report.Names()
    asked = {name: request.GET.get(name, "") for name in _FILTERS}
    steps, now, code = steps_of(period), timezone.now(), costs.currency()
    report, month = usage_report.make_report(usage_report.filtered(period, asked, names), names, steps), budgets.budgets_of_the_month(now)
    measures = usage_chart.measures_of(report.total)
    choices = _read_choices(request.GET, measures)
    rows = {"models": report.models, "people": report.people, "groups": report.groups}[choices["split"]]
    measure, adds_up = usage_chart.MEASURES[choices["measure"]], choices["view"] == "sum"
    whole = measure.of(report.total)
    for row in (report.total, *rows):
        row.shown_cost = costs.as_money(row.cost, code)
        row.share = f"{round(100 * measure.of(row) / whole)} %" if whole else ""
    chart = None
    if steps.unit != "hour" or not report.has_totals:
        is_this_month = period.name == "month" and period.last == timezone.localdate(now)
        budget = _budget_of(asked, choices["measure"], month) if adds_up and is_this_month else None
        view = usage_chart.View(choices["measure"], by_kind=choices["measure"] == "tokens" and choices["kinds"] == "yes", adds_up=adds_up)
        chart = usage_chart.make_chart(report.total, rows, steps, view, code=code, limit=budget.owner.budget if budget else None)
    return render(request, "orchestrator/usage.html", {
        "period": period, "periods": PERIODS, "menus": _choices(names, asked, [row.name for row in report.models]), "report": report,
        "budgets": month, "next_month": budgets.next_month(now),
        "waiting": usage.lines_that_cannot_be_written(), "months": usage.months_of_detail(),
        "choices": choices, "measures": measures, "unit": steps.unit, "splits": _SPLITS, "rows": rows,
        "headline": usage_chart.shown(whole, choices["measure"], code),
        "chart": chart, "chart_table": usage_chart.table_of(chart) if chart else [], **_links(period, asked, choices),
    })


@staff_only
@require_GET
def usage_file_view(request: HttpRequest) -> HttpResponse:
    period, names = read_period(request.GET), usage_report.Names()
    lines = usage_report.filtered(period, request.GET.dict(), names)
    # The mark tells Excel that the names are in UTF-8.
    file = HttpResponse("\ufeff" + usage_report.as_csv(lines, names), content_type="text/csv; charset=utf-8")
    file["Content-Disposition"] = f'attachment; filename="nadir-usage-{period.first}-{period.last}.csv"'
    return file


@staff_only
@require_GET
def prices_view(request: HttpRequest) -> HttpResponse:
    own, names = costs.current_prices(), costs.names_to_price()
    kinds: dict[tuple[str, ...], list[dict[str, Any]]] = {units: [] for units in costs.KINDS}
    for row in names:
        price = own.get(row.name.casefold())
        amounts = price.amounts() if price else {}
        kinds[row.units].append({"name": row.name, "model": "" if row.name == row.model else row.model, "prices": [
            {"unit": unit, "label": costs.UNITS[unit].label, "value": _plain(amounts.get(unit))} for unit in row.units
        ]})
    # The fields are numbered in the order of the page, like the names that come back.
    groups = [
        {"title": costs.KINDS[units], "per": costs.UNITS[units[0]].per, "columns": [costs.UNITS[unit].label for unit in units], "rows": rows}
        for units, rows in kinds.items() if rows
    ]
    for number, row in enumerate(row for group in groups for row in group["rows"]):
        row["number"] = number
    gone = sorted(own.keys() - {row.name.casefold() for row in names})
    return render(request, "orchestrator/prices.html", {
        "groups": groups, "gone": gone, "currency": costs.currency(),
        "currencies": [(code, name) for code, (name, _symbol) in costs.CURRENCIES.items()],
    })


def _plain(price: Decimal | None) -> str:
    return "" if price is None else f"{price.normalize():f}"


@staff_only
@require_POST
def save_prices_view(request: HttpRequest) -> HttpResponse:
    """Each field is named after its unit. They come in the order of the names."""
    written = {
        name: {unit: request.POST.get(f"{unit}-{number}", "") for unit in costs.UNITS}
        for number, name in enumerate(request.POST.getlist("name"))
    }
    try:
        changed = costs.save_prices(request.user.get_username(), written)
    except ValueError as error:
        messages.error(request, f"Nothing was changed. {error}")
    else:
        clear_gateway_route_cache()  # The list of the models gives their prices.
        messages.success(request, "Saved. The next requests use these prices." if changed else "No price changed.")
    return redirect("prices")


@staff_only
@require_POST
def choose_currency_view(request: HttpRequest) -> HttpResponse:
    try:
        costs.choose_currency(request.user.get_username(), request.POST.get("currency", ""))
    except ValueError as error:
        messages.error(request, f"Nothing was changed. {error}")
    else:
        clear_gateway_route_cache()
        messages.success(request, "Currency saved. No amount was converted.")
    return redirect("prices")
