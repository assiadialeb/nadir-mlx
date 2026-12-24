"""The chart of the Usage page, and its periods (MLX-222)."""

from __future__ import annotations

import csv
import html
import io
import json
import re
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import pytest
from django.conf import settings as django_settings
from django.utils import timezone

from orchestrator import people, usage, usage_periods
from orchestrator.models import ModelPrice, UsageLine

pytestmark = [pytest.mark.ticket("MLX-222"), pytest.mark.django_db]

NOW = datetime(2026, 12, 24, 15, 30)


@pytest.fixture(autouse=True)
def paris(settings, tmp_path):
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path / "runtime"
    with timezone.override("Europe/Paris"), patch.object(timezone, "now", return_value=timezone.make_aware(NOW)):
        yield


@pytest.fixture()
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


def at(*moment: int) -> datetime:
    return timezone.make_aware(datetime(*moment))


def used(moment: datetime, **values: Any) -> None:
    UsageLine.objects.create(**{"at": moment, "model": "qwen", "tokens_read": 10, "tokens_written": 5, **values})


def shown(page, **asked: str) -> str:
    answer = page.get("/usage/", asked)
    assert answer.status_code == 200
    return html.unescape(answer.content.decode())


def chart(page, **asked: str) -> dict[str, Any]:
    found = re.search(r'<script id="usage-data"[^>]*>(.*?)</script>', page.get("/usage/", asked).content.decode())
    assert found, "The page has no chart"
    return json.loads(found[1])


def steps(**asked: str) -> usage_periods.Steps:
    return usage_periods.steps_of(usage_periods.read_period(asked))


# Periods


@pytest.mark.ac("MLX-222:AC2")
@pytest.mark.parametrize(("asked", "title", "unit", "count"), [
    ({}, "December 2026", "day", 31),
    ({"period": "day"}, "24 December 2026", "hour", 24),
    ({"period": "day", "on": "2026-11-02"}, "2 November 2026", "hour", 24),
    ({"period": "month", "on": "2024-02-10"}, "February 2024", "day", 29),
    ({"period": "calendar", "on": "2025-06-01"}, "2025", "month", 12),
    ({"period": "calendar"}, "2026", "month", 12),
    ({"period": "year"}, "1 January 2026 to 24 December 2026", "month", 12),
    ({"period": "dates", "from": "2026-12-01", "to": "2026-12-02"}, "1 December 2026 to 2 December 2026", "hour", 48),
    ({"period": "dates", "from": "2026-12-20", "to": "2026-12-01"}, "1 December 2026 to 20 December 2026", "day", 20),
    ({"period": "dates", "from": "2026-01-15", "to": "2026-12-20"}, "15 January 2026 to 20 December 2026", "month", 12),
    # A day to come does not exist yet, and a date that is not one gives today.
    ({"period": "day", "on": "2030-01-01"}, "24 December 2026", "hour", 24),
    ({"period": "month", "on": "nonsense"}, "December 2026", "day", 31),
    ({"period": "last-month"}, "November 2026", "day", 30),
])
def test_each_period_has_its_step(asked, title, unit, count) -> None:
    found = steps(**asked)
    assert usage_periods.read_period(asked).title == title
    assert (found.unit, len(found.starts), len(found.names())) == (unit, count, count)


@pytest.mark.ac("MLX-222:AC2")
def test_the_buttons_go_before_and_after(page) -> None:
    for name, on, before, after in (
        ("day", "2026-03-01", date(2026, 2, 28), date(2026, 3, 2)),
        ("month", "2026-01-31", date(2025, 12, 31), date(2026, 2, 1)),
        ("calendar", "2025-05-05", date(2024, 12, 31), date(2026, 1, 1)),
    ):
        period = usage_periods.read_period({"period": name, "on": on})
        assert usage_periods.read_period(period.before).last == before
        assert usage_periods.read_period(period.after).first == after
    assert usage_periods.read_period({}).after is None
    assert usage_periods.read_period({"period": "year"}).before is None
    assert usage_periods.read_period({"period": "day", "on": "1970-01-01"}).before is None
    used(at(2026, 12, 1))
    text = shown(page, measure="requests")
    assert 'aria-label="Before"' in text and 'aria-label="After"' not in text
    assert "period=month" in text and "on=2026-11-30" in text and "measure=requests" in text


@pytest.mark.ac("MLX-222:AC2")
def test_dates_far_apart_start_with_the_first_use(page) -> None:
    used(at(2024, 5, 1))
    used(at(2026, 5, 1))
    asked = {"period": "dates", "from": "1970-01-01", "to": "2026-12-24", "measure": "requests"}
    found = chart(page, **asked)
    assert found["labels"] == ["2024", "2025", "2026"]
    assert found["series"][0]["values"] == [1, 0, 1]
    UsageLine.objects.all().delete()
    assert "No request in this period" in shown(page, **asked)


@pytest.mark.ac("MLX-222:AC7")
@pytest.mark.parametrize(("day", "hours", "labels"), [
    ("2026-03-29", 23, ["00:00", "01:00", "03:00"]), ("2026-10-25", 25, ["00:00", "01:00", "02:00", "02:00", "03:00"]),
])
def test_a_day_has_its_real_hours(page, day, hours, labels) -> None:
    first = at(*map(int, day.split("-"))).astimezone(UTC)
    for hour in range(hours):
        used(first + timedelta(hours=hour))
    found = chart(page, period="day", on=day, measure="requests")
    assert len(found["labels"]) == hours
    assert found["labels"][:len(labels)] == labels
    assert found["series"][0]["values"] == [1] * hours


@pytest.mark.ac("MLX-222:AC7")
def test_a_step_without_use_is_zero_and_one_to_come_is_empty(page) -> None:
    used(at(2026, 12, 1))  # The first moment of the day.
    used(at(2026, 12, 3, 23, 59, 59))
    used(at(2026, 11, 30, 23, 59, 59))
    values = chart(page, measure="requests")["series"][0]["values"]
    assert values[:4] == [1, 0, 1, 0]
    assert values[23:25] == [0, None]


# What is measured


@pytest.mark.ac("MLX-222:AC3")
def test_the_chart_measures_what_was_chosen(page) -> None:
    price = ModelPrice.objects.create(name="qwen", read=Decimal(1), cached=Decimal(1), written=Decimal(2)).pk
    used(at(2026, 12, 2), price=price, tokens_read=1_000_000, tokens_cached=250_000, tokens_written=500_000)
    used(at(2026, 12, 2), model="flux", tokens_read=0, tokens_written=0, images=3)
    used(at(2026, 12, 2), model="voice", tokens_read=0, tokens_written=0, characters=1200)
    used(at(2026, 12, 2), model="ears", tokens_read=0, tokens_written=0, milliseconds=90_000)
    totals = {name: chart(page, measure=name)["totals"][1] for name in ("cost", "tokens", "requests", "images", "characters", "recordings")}
    assert totals == {"cost": "€2.00", "tokens": "1,500,000", "requests": "4", "images": "3", "characters": "1,200", "recordings": "90 s"}
    assert chart(page)["totals"][1] == "€2.00"
    kinds = chart(page, measure="tokens", kinds="yes")
    assert [(one["name"], one["shown"][1]) for one in kinds["series"]] == [
        ("Read, not in the cache", "750,000"), ("From the cache", "250,000"), ("Written", "500,000"),
    ]
    assert kinds["totals"][1] == "1,500,000"


@pytest.mark.ac("MLX-222:AC3")
def test_only_the_measures_in_use_are_offered(page) -> None:
    used(at(2026, 12, 2))
    text = shown(page, measure="cost")
    assert 'value="tokens" class="sr-only" checked' in text
    assert all(f'name="measure" value="{name}"' not in text for name in ("cost", "images", "characters", "recordings"))


@pytest.mark.ac("MLX-222:AC4")
def test_the_largest_are_compared_and_the_others_are_together(page) -> None:
    for number, name in enumerate(("e", "d", "c", "b", "a"), start=1):
        used(at(2026, 12, 2), model=name, requests=number)
    series = chart(page, measure="requests")["series"]
    assert [(one["name"], one["colour"], one["values"][1]) for one in series] == [("a", "1", 5), ("b", "2", 4), ("c", "3", 3), ("2 others", "other", 3)]
    UsageLine.objects.filter(model="e").delete()
    assert chart(page, measure="requests")["series"][-1]["name"] == "d"


@pytest.fixture()
def ana() -> Any:
    sales = people.add_group("boss", "Sales", [])
    return people.add_person("boss", "Ana & co", is_app=False, groups=[sales.pk], main_group=None)


@pytest.mark.ac("MLX-222:AC4")
def test_a_click_on_a_name_shows_it_alone(page, ana) -> None:
    used(at(2026, 12, 2), person=ana.pk, group=ana.main_group_id, model="Qwen/3 & more")
    used(at(2026, 12, 2))
    used(at(2026, 12, 2), person=999, group=999)
    for split, count in (("people", 3), ("groups", 3), ("models", 2)):
        text = shown(page, split=split, measure="requests")
        links = re.findall(r'<td class="break-words"><a href="(\?[^"]*)"[^>]*>([^<]*)</a>', text)
        assert len(links) == count
        for link, name in links:
            answer = page.get(f"/usage/{link}")
            assert answer.context["report"].total.amounts["requests"] == (2 if name == "qwen" else 1)
            assert answer.context["choices"]["measure"] == "requests"
            assert "Show all" in answer.content.decode()


# Budgets


@pytest.mark.ac("MLX-222:AC5")
def test_the_month_adds_up_to_the_budget(page, ana) -> None:
    ana.budget, ana.budget_in_tokens = 100, True
    ana.save()
    used(at(2026, 12, 1), person=ana.pk, tokens_read=20, tokens_written=0)
    used(at(2026, 12, 3), person=ana.pk, tokens_read=30, tokens_written=5)
    alone = {"person": str(ana.pk), "view": "sum", "measure": "tokens"}
    found = chart(page, **alone)
    assert found["series"][0]["values"][:4] == [20, 20, 55, 55]
    assert found["series"][0]["values"][23:25] == [55, None]
    assert found["limit"] == {"value": 100, "shown": "100"}
    assert "Budget of the month: 100" in shown(page, **alone)
    # The line is only drawn where it says something true.
    group = ana.main_group
    for other in (
        {"view": "steps"}, {"measure": "requests"}, {"person": ""}, {"model": "qwen"}, {"period": "calendar"},
        {"person": "", "group": str(group.pk)},
    ):
        used(at(2026, 12, 4), person=ana.pk, group=group.pk)
        assert chart(page, **{**alone, **other})["limit"] is None, other


# The same numbers everywhere


@pytest.mark.ac("MLX-222:AC6")
@pytest.mark.parametrize("asked", [
    {}, {"period": "day"}, {"period": "calendar"}, {"period": "year"}, {"period": "month", "on": "2026-11-05"},
    {"period": "dates", "from": "2026-11-20", "to": "2026-12-05"}, {"model": "qwen"}, {"split": "people"},
])
def test_the_chart_the_table_and_the_file_agree(page, ana, asked) -> None:
    for day in range(60):
        used(timezone.now() - timedelta(days=day, hours=day % 24), person=ana.pk if day % 3 else None, model="qwen" if day % 2 else "gemma")
    answer = page.get("/usage/", {**asked, "measure": "requests"})
    report, context = answer.context["report"], answer.context
    expected = report.total.amounts["requests"]
    assert expected > 0
    drawn = context["chart"]["series"]
    assert sum(value or 0 for one in drawn for value in one["values"]) == expected
    assert sum(row.amounts["requests"] for row in context["rows"]) == expected
    assert sum(int(total) for _name, _values, total in context["chart_table"]) == expected
    file = page.get("/usage/file/?" + context["file_query"]).content.decode("utf-8-sig")
    assert sum(int(row["Requests"]) for row in csv.DictReader(io.StringIO(file))) == expected


# Old days


@pytest.mark.ac("MLX-222:AC8")
def test_an_old_day_has_no_hours(page) -> None:
    used(at(2025, 3, 10, 9), requests=1)
    used(at(2025, 3, 10, 17), requests=1)
    assert usage.make_totals_of_old_lines(timezone.now()) == 1
    text = shown(page, period="day", on="2025-03-10")
    assert "The hours are not known any more" in text
    assert "usage-data" not in text and "usage-chart" not in text
    assert ">2</td>" in text.replace(" ", "").replace("\n", "")
    assert chart(page, period="month", on="2025-03-10", measure="requests")["series"][0]["values"][9] == 2


# The page


@pytest.mark.ac("MLX-222:AC1")
@pytest.mark.ac("MLX-222:AC10")
def test_the_chart_is_above_the_tables_and_its_numbers_are_text(page) -> None:
    used(at(2026, 12, 2), requests=7)
    text = shown(page, measure="requests")
    assert text.index('id="usage-chart"') < text.index("Numbers of the chart") < text.index('aria-label="Table"')
    assert re.search(r'<th scope="row">2 December 2026</th><td class="text-right">7</td>', text)
    assert 'role="img" aria-label="Chart of the period.' in text


@pytest.mark.ac("MLX-222:AC11")
def test_nothing_comes_from_the_internet(page) -> None:
    used(at(2026, 12, 2))
    text = shown(page)
    sources = re.findall(r'<(?:script|link|img)[^>]+(?:src|href)="([^"]+)"', text)
    assert any("chart.umd" in source for source in sources)
    assert all(source.startswith(("/", "data:")) for source in sources)
    script = (django_settings.BASE_DIR / "orchestrator/static/orchestrator/js/usage_chart.js").read_text()
    assert "http" not in script


@pytest.mark.ac("MLX-222:AC4")
def test_a_name_cannot_write_in_the_page(page) -> None:
    used(at(2026, 12, 2), model="</script><script>alert(1)</script>")
    assert "<script>alert(1)" not in page.get("/usage/").content.decode()
