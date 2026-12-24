"""The Usage page and its file (MLX-206)."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlencode

from django.http import HttpRequest, HttpResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from . import people, usage, usage_report
from .settings_views import staff_only

_FILTERS = ("person", "group", "model")


def _choices(names: usage_report.Names, asked: dict[str, str], used: list[str]) -> list[dict[str, Any]]:
    """The menus above the tables. The models: those of now, and those used in the period."""
    models = sorted({*people.model_names(), *used, asked["model"]} - {""}, key=str.casefold)
    persons = [("", "Everybody"), (usage_report.ADMINISTRATOR, "Administrator"), *_by_name(names.people), (usage_report.REMOVED, "Removed people")]
    groups = [("", "All the groups"), *_by_name(names.groups), (usage_report.ADMINISTRATOR, "No group"), (usage_report.REMOVED, "Removed groups")]
    menus = [("person", "Person", persons), ("group", "Group", groups), ("model", "Model", [("", "All the models"), *((name, name) for name in models)])]
    return [{"name": name, "label": label, "choices": choices, "value": asked[name]} for name, label, choices in menus]


def _by_name(rows: dict[int, str]) -> list[tuple[str, str]]:
    return [(str(number), name) for number, name in sorted(rows.items(), key=lambda row: row[1].casefold())]


@staff_only
@require_GET
def usage_view(request: HttpRequest) -> HttpResponse:
    period, names = usage_report.read_period(request.GET), usage_report.Names()
    asked = {name: request.GET.get(name, "") for name in _FILTERS}
    report = usage_report.make_report(usage_report.filtered(period, asked, names), names)
    return render(request, "orchestrator/usage.html", {
        "period": period, "periods": usage_report.PERIODS, "menus": _choices(names, asked, [row.name for row in report.models]), "report": report,
        "waiting": usage.lines_that_cannot_be_written(), "months": usage.months_of_detail(),
        "file_query": urlencode({"period": "dates", "from": period.first, "to": period.last, **asked}),
    })


@staff_only
@require_GET
def usage_file_view(request: HttpRequest) -> HttpResponse:
    period, names = usage_report.read_period(request.GET), usage_report.Names()
    lines = usage_report.filtered(period, request.GET.dict(), names)
    # The mark tells Excel that the names are in UTF-8.
    file = HttpResponse("\ufeff" + usage_report.as_csv(lines, names), content_type="text/csv; charset=utf-8")
    file["Content-Disposition"] = f'attachment; filename="nadir-usage-{period.first}-{period.last}.csv"'
    return file
