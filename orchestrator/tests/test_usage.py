"""The register of usage and its page (MLX-206)."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import patch

import pytest
from django.db import OperationalError, connection
from django.utils import timezone

from orchestrator import people, usage, usage_periods, usage_report
from orchestrator.models import UsageLine

pytestmark = [pytest.mark.ticket("MLX-206"), pytest.mark.django_db]

_start_writer = usage._start_writer


def line(at: datetime | None = None, **values: Any) -> UsageLine:
    return UsageLine(**{"at": at or timezone.now(), "model": "qwen", "tokens_read": 10, "tokens_written": 5, **values})


@pytest.fixture(autouse=True)
def state_dir(settings, tmp_path) -> None:
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path / "runtime"


@pytest.fixture()
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


# Writing


def test_the_lines_that_wait_are_written_together(usage_lines, django_assert_max_num_queries) -> None:
    for _ in range(100):
        usage.record(line())
    with django_assert_max_num_queries(6):
        usage.write_waiting_lines()
    assert UsageLine.objects.count() == 100
    assert not usage_lines


@pytest.mark.ac("MLX-206:AC3")
def test_a_line_sent_twice_is_written_once(usage_lines) -> None:
    twice = line()
    usage.record(twice)
    usage.write_waiting_lines()
    usage.record(twice)
    usage.write_waiting_lines()
    assert UsageLine.objects.count() == 1


@pytest.mark.ac("MLX-206:AC6")
def test_lines_wait_for_a_database_that_refuses_them(usage_lines, page) -> None:
    lines = [line(), line(), line()]
    for one in lines:
        usage.record(one)
    with patch.object(usage, "_insert", side_effect=OperationalError("locked")):
        usage.write_waiting_lines()
    assert list(usage_lines) == lines
    assert "3 requests could not be written yet" in page.get("/usage/").content.decode()
    usage.write_waiting_lines()
    assert UsageLine.objects.count() == 3
    assert "could not be written yet" not in page.get("/usage/").content.decode()


@pytest.mark.ac("MLX-206:AC6")
def test_a_wrong_line_does_not_stop_the_others(usage_lines, caplog) -> None:
    wrong = line(tokens_read=2**70)
    for one in (line(), wrong, line()):
        usage.record(one)
    usage.write_waiting_lines()
    assert UsageLine.objects.count() == 2
    assert list(usage_lines) == [wrong]
    assert "refused a line" in caplog.text
    waiting = usage.lines_that_cannot_be_written()
    assert (waiting.count, waiting.since) == (1, wrong.at)


@pytest.mark.ac("MLX-206:AC6")
@pytest.mark.ac("MLX-206:AC10")
@pytest.mark.django_db(transaction=True)
def test_a_hundred_requests_at_once_are_all_written(usage_lines, monkeypatch) -> None:
    monkeypatch.setattr(usage, "_start_writer", _start_writer)
    monkeypatch.setattr(usage, "WRITE_EVERY_SECONDS", 0.05)
    threads = [threading.Thread(target=usage.record, args=[line(tokens_read=number)]) for number in range(100)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    limit = time.monotonic() + 10
    while usage_lines and time.monotonic() < limit:
        time.sleep(0.05)
    usage.record(line(tokens_read=100))
    usage.close_register()  # What still waits is written when the gateway stops.
    assert set(UsageLine.objects.values_list("tokens_read", flat=True)) == set(range(101))
    usage.close_register()


def test_the_writer_survives_a_failure(monkeypatch, caplog) -> None:
    turns = iter([False, False, True])
    monkeypatch.setattr(usage._register, "stop", type("Stop", (), {"wait": lambda _self, _seconds: next(turns)})())
    monkeypatch.setattr(usage, "close_old_connections", lambda: None)
    with patch.object(usage, "write_waiting_lines", side_effect=RuntimeError("broken")) as write:
        usage._write_forever()
    assert write.call_count == 2
    assert "tries again" in caplog.text


# Totals of old lines


@pytest.mark.ac("MLX-206:AC8")
@timezone.override("Europe/Paris")
def test_after_some_months_only_the_totals_of_each_day_stay(monkeypatch) -> None:
    now = timezone.make_aware(datetime(2026, 12, 24, 12))
    old, limit = timezone.make_aware(datetime(2025, 10, 26, 0, 30)), timezone.make_aware(datetime(2025, 11, 1))
    UsageLine.objects.bulk_create([
        line(old, person=1), line(old + timedelta(hours=23), person=1, images=2),  # A day of 25 hours.
        line(old, person=2, is_estimate=True), line(old + timedelta(days=2), person=1), line(limit, person=1), line(now),
    ])
    assert usage.make_totals_of_old_lines(now) == 2
    assert usage.make_totals_of_old_lines(now) == 0
    totals = UsageLine.objects.filter(is_total=True).order_by("at", "person")
    assert [(timezone.localtime(row.at).isoformat(), row.person, row.requests, row.tokens_read, row.images) for row in totals] == [
        ("2025-10-26T00:00:00+02:00", 1, 2, 20, 2), ("2025-10-26T00:00:00+02:00", 2, 1, 10, 0),
        ("2025-10-28T00:00:00+01:00", 1, 1, 10, 0),
    ]
    assert UsageLine.objects.filter(is_total=False).count() == 2
    monkeypatch.setenv("NADIR_USAGE_DETAIL_MONTHS", "1")
    assert usage.make_totals_of_old_lines(now) == 1


@pytest.mark.ac("MLX-206:AC8")
def test_the_old_lines_are_looked_at_once_a_day(monkeypatch) -> None:
    monkeypatch.setattr(usage._register, "tidied_at", None)
    with patch.object(usage, "make_totals_of_old_lines") as tidy:
        usage._tidy_once_a_day()
        usage._tidy_once_a_day()
    assert tidy.call_count == 1


# The page


@pytest.fixture()
def company() -> dict[str, int]:
    sales, legal = (people.add_group("boss", name, []) for name in ("Sales", "Legal"))
    ana = people.add_person("boss", "Ana", is_app=False, groups=[sales.pk], main_group=None)
    bob = people.add_person("boss", "=Bob()", is_app=False, groups=[legal.pk], main_group=None)
    people.add_key("boss", ana, "Laptop")
    key, now = ana.keys.get().pk, timezone.now()
    UsageLine.objects.bulk_create([
        line(person=ana.pk, key=key, group=sales.pk, tokens_read=1000, tokens_cached=600, tokens_written=234),
        line(person=ana.pk, group=sales.pk, model="flux", tokens_read=0, tokens_written=0, images=3),
        line(person=bob.pk, group=legal.pk, tokens_read=50, is_estimate=True),
        line(model="voice", tokens_read=0, tokens_written=0, characters=1200, milliseconds=90000),
        line(usage.start_of_month(now) - timedelta(days=3), person=bob.pk, group=legal.pk, tokens_read=7),
    ])
    return {"ana": ana.pk, "bob": bob.pk, "sales": sales.pk, "legal": legal.pk}


def _report(**asked: str) -> usage_report.Report:
    names = usage_report.Names()
    return usage_report.make_report(usage_report.filtered(usage_periods.read_period(asked), asked, names), names)


def _read(rows: list[usage_report.Row]) -> dict[str, int]:
    return {row.name: row.amounts["tokens_read"] for row in rows}


@pytest.mark.ac("MLX-206:AC7")
def test_the_page_shows_who_uses_what(page, company) -> None:
    report = _report()
    assert _read(report.people) == {"Ana": 1000, "=Bob()": 50, "Administrator": 0}
    assert _read(report.groups) == {"Sales": 1000, "Legal": 50, "No group": 0}
    assert _read(report.models) == {"qwen": 1050, "flux": 0, "voice": 0}
    assert (report.total.amounts["requests"], report.total.amounts["images"], report.total.seconds) == (4, 3, 90)
    text = page.get("/usage/").content.decode()
    for shown in ("1,050", "1,200", "90 s", "1 request has an estimated count", "After 13 months"):
        assert shown in text


@pytest.mark.ac("MLX-206:AC7")
def test_the_page_follows_its_menus(page, company) -> None:
    assert _read(_report(person=str(company["bob"])).people) == {"=Bob()": 50}
    assert _read(_report(group=str(company["sales"])).models) == {"qwen": 1000, "flux": 0}
    assert _read(_report(person="administrator").models) == {"voice": 0}
    assert _read(_report(model="flux").people) == {"Ana": 0}
    assert _read(_report(period="last-month").people) == {"=Bob()": 7}
    assert _read(_report(period="year").people)["=Bob()"] == 57
    assert _report(person="999999").total.amounts["requests"] == 4
    today = timezone.localdate().isoformat()
    assert _report(period="dates", **{"from": today, "to": "2000-01-01"}).total.amounts["requests"] == 5
    text = page.get("/usage/", {"period": "dates", "from": today, "to": "nonsense", "model": "flux"}).content.decode()
    assert f'value="{today}"' in text
    assert '<option value="flux" selected>' in text
    assert "No request in this period" in page.get("/usage/", {"period": "dates", "from": "2001-01-01", "to": "2001-01-02"}).content.decode()


@pytest.mark.ac("MLX-206:AC7")
def test_the_file_has_the_same_numbers(page, company) -> None:
    answer = page.get("/usage/file/")
    assert answer["Content-Disposition"].startswith('attachment; filename="nadir-usage-')
    rows = [row.split(",") for row in answer.content.decode("utf-8-sig").splitlines()]
    today = timezone.localdate().isoformat()
    assert [today, "Ana", "Laptop", "Sales", "qwen", "1", "1000", "600", "234", "0", "0", "0.000", "0", "0"] in rows
    assert [today, "Administrator", "", "No group", "voice", "1", "0", "0", "0", "0", "1200", "90.000", "0", "0"] in rows
    # A name cannot become a formula in a spreadsheet.
    assert [today, "'=Bob()", "", "Legal", "qwen", "1", "50", "0", "5", "0", "0", "0.000", "1", "0"] in rows
    assert len(rows) == 5


@pytest.mark.ac("MLX-206:AC9")
def test_a_removed_person_leaves_only_numbers(page, company) -> None:
    from orchestrator.models import PeopleGroup, Person

    for person in Person.objects.all():
        people.remove_person("boss", person)
    people.remove_group("boss", PeopleGroup.objects.get(name="Sales"))
    assert _read(_report().people) == {"Removed person": 1050, "Administrator": 0}
    assert _read(_report().groups) == {"Removed group": 1000, "Legal": 50, "No group": 0}
    assert _read(_report(person="removed").people) == {"Removed person": 1050}
    for path in ("/usage/", "/usage/file/"):
        text = page.get(path).content.decode()
        assert "Ana" not in text
        assert "Bob" not in text
        assert "Laptop" not in text
    # The number of a removed person is never given to another one.
    again = people.add_person("boss", "Carl", is_app=False, groups=[], main_group=None)
    assert again.pk > max(company["ana"], company["bob"])


@pytest.mark.ac("MLX-206:AC8")
def test_the_page_reads_the_register_once(page, company, django_assert_max_num_queries) -> None:
    with django_assert_max_num_queries(12) as queries:
        page.get("/usage/")
    assert sum('FROM "orchestrator_usageline"' in query["sql"] for query in queries.captured_queries) == 1


def test_the_page_is_for_the_administrator(client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("guest"))
    assert client.get("/usage/").status_code == 403
    assert client.get("/usage/file/").status_code == 403


def test_the_copy_to_postgresql_takes_the_lines(monkeypatch) -> None:
    from orchestrator.management.commands import migrate_sqlite_to_postgres as copy

    monkeypatch.setattr(copy, "_LEGACY_ALIAS", "default")
    monkeypatch.setattr(copy, "_LINES_AT_ONCE", 2)
    UsageLine.objects.bulk_create([line() for _ in range(5)])
    copy.Command()._copy_usage()
    assert UsageLine.objects.count() == 5  # They were already there.
    assert connection.vendor in ("sqlite", "postgresql")
