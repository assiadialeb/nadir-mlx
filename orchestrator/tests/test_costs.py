"""Prices, costs and budgets: the amounts and the pages (MLX-207)."""

from __future__ import annotations

import csv
import io
import re
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from django.utils import timezone

from mlx_orchestrator.time_zone import time_zone_of_this_mac
from orchestrator import budgets, costs, people, usage, usage_report
from orchestrator.models import ModelPrice, PeopleChange, PeopleGroup, Person, UsageLine
from orchestrator.tests.company import model

pytestmark = [pytest.mark.ticket("MLX-207"), pytest.mark.django_db]


def used(**values: Any) -> UsageLine:
    return UsageLine.objects.create(**{"at": timezone.now(), "model": "qwen", **values})


def price(name: str = "qwen", **amounts: str) -> int:
    return ModelPrice.objects.create(name=name, **{unit: Decimal(amount) for unit, amount in amounts.items()}).pk


@pytest.fixture()
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


def text(answer) -> str:
    return " ".join(answer.content.decode().split())


# Prices


@pytest.mark.ac("MLX-207:AC1")
@pytest.mark.parametrize(("amounts", "cost"), [
    ({"tokens_read": 1000, "tokens_cached": 400, "tokens_written": 100}, "0.0009400000"),
    ({"images": 3}, "0.12"), ({"characters": 2_000_000}, "30"), ({"milliseconds": 5_400_000}, "0.54"), ({}, "0"),
])
def test_each_unit_has_its_price(amounts, cost) -> None:
    all_prices = ModelPrice(
        read=Decimal(1), cached=Decimal("0.1"), written=Decimal(3), image=Decimal("0.04"), characters=Decimal(15), hour=Decimal("0.36"))
    counted = {**dict.fromkeys(usage.AMOUNTS, 0), **amounts}
    assert costs.cost_of(all_prices, counted) == Decimal(cost)
    assert costs.cost_of(ModelPrice(), counted) == costs.cost_of(None, counted) == 0


@pytest.mark.ac("MLX-207:AC2")
def test_a_specialized_name_has_the_price_of_its_model_or_its_own() -> None:
    assert costs.prices_in_use() == {}
    model("Qwen", specialized=[{"name": "Support", "system_prompt": "x"}, {"name": "legal", "system_prompt": "x"}])
    model("free")
    of_qwen, own = price("qwen", read="1"), price("legal", read="0")
    assert costs.prices_in_use() == {"qwen": of_qwen, "support": of_qwen, "legal": own}
    price("legal")  # All empty: it no longer has its own.
    assert costs.prices_in_use()["legal"] == of_qwen


@pytest.mark.ac("MLX-207:AC1")
def test_the_page_saves_the_prices_that_changed(page) -> None:
    model("Qwen", specialized=[{"name": "support", "system_prompt": "x"}])
    model("flux", "IMAGE")
    shown = text(page.get("/usage/prices/"))
    assert "The page" not in shown and "EUR for 1 image" in shown and "All empty: the prices of Qwen." in shown
    form = {"name": ["Qwen", "support", "flux"], "read-0": "1.5", "cached-0": "0,15", "written-0": "", "image-2": "0.04"}
    page.post("/usage/prices/save/", form)
    assert {name: {unit: str(value) for unit, value in row.amounts().items() if value is not None} for name, row in costs.current_prices().items()} == {
        "qwen": {"read": "1.5000", "cached": "0.1500"}, "flux": {"image": "0.0400"}}
    assert 'value="0.15"' in text(page.get("/usage/prices/"))
    assert "No price changed." in text(page.post("/usage/prices/save/", form, follow=True))
    assert ModelPrice.objects.count() == 2
    assert PeopleChange.objects.filter(who="boss", what="Qwen: price read 1.5 for 1 million tokens, from the cache 0.15 for 1 million tokens.").exists()
    page.post("/usage/prices/save/", {"name": ["Qwen"]})
    assert "qwen" not in costs.current_prices()
    assert PeopleChange.objects.first().what == "Qwen: no price of its own."


@pytest.mark.ticket("MLX-221")
@pytest.mark.ac("MLX-221:AC1", "MLX-221:AC2")
def test_the_prices_are_in_columns_for_each_kind_of_model(page) -> None:
    """The unit is once in each group, and a screen reader hears it with each field."""
    model("a-voice", "TTS")
    model("b-chat", specialized=[{"name": "support", "system_prompt": "x"}])
    model("c-index", "EMBEDDING")
    model("d-sees", "MULTIMODAL")
    shown = text(page.get("/usage/prices/"))
    assert re.findall(r'<h2 class="group-title">(.+?)</h2>', shown) == ["Chat", "Embeddings and reranking", "Voice"]
    assert shown.count("<span class=\"price-name\">EUR for 1 million tokens</span>") == 2
    assert 'aria-label="From the cache, EUR for 1 million tokens"' in shown and 'aria-label="Text to say, EUR for 1 million characters"' in shown
    names = re.findall(r'name="name" value="(.+?)"', shown)
    assert names == ["b-chat", "support", "d-sees", "c-index", "a-voice"]
    # What the page sends goes to the right model, whatever the group.
    fields = re.findall(r'name="((?:read|cached|written|characters)-\d)"', shown)
    assert fields == [f"{unit}-{row}" for row in range(3) for unit in ("read", "cached", "written")] + ["read-3", "characters-4"]
    page.post("/usage/prices/save/", {"name": names, "read-2": "2", "read-3": "3", "characters-4": "4"})
    saved = {name: {unit: int(value) for unit, value in row.amounts().items() if value is not None} for name, row in costs.current_prices().items()}
    assert saved == {"d-sees": {"read": 2}, "c-index": {"read": 3}, "a-voice": {"characters": 4}}


def test_each_kind_of_model_has_its_group() -> None:
    assert {costs._TEXT, *costs._UNITS_OF_MODES.values()} == set(costs.KINDS)
    assert all(len({costs.UNITS[unit].per for unit in units}) == 1 for units in costs.KINDS)


@pytest.mark.ticket("MLX-221")
@pytest.mark.ac("MLX-221:AC4")
def test_the_people_page_leads_to_the_prices(page) -> None:
    PeopleGroup.objects.create(name="Sales")
    assert '<a href="/usage/prices/" class="underline">prices of the models</a>' in text(page.get("/people/"))


@pytest.mark.parametrize("wrong", ["-1", "a lot", "0.00001", "2000000", "NaN", "Infinity"])
def test_a_wrong_price_changes_nothing(page, wrong) -> None:
    model("a")
    model("b")
    shown = text(page.post("/usage/prices/save/", {"name": ["a", "b"], "read-0": "1", "read-1": wrong}, follow=True))
    assert "Nothing was changed. b: a price is a number from 0 to 1,000,000" in shown
    assert not ModelPrice.objects.exists()


def test_the_page_tells_the_names_that_no_model_has_now(page) -> None:
    price("old-name", read="1")
    shown = text(page.get("/usage/prices/"))
    assert "No model yet" in shown
    model("qwen")
    assert "their prices are kept: old-name" in text(page.get("/usage/prices/"))


@pytest.mark.ac("MLX-207:AC1")
def test_the_currency_is_the_euro_until_it_is_changed(page) -> None:
    assert costs.currency() == "EUR"
    shown = text(page.get("/usage/prices/"))
    assert 'data-confirm="No amount is converted' in shown
    used(price=price(read="2"), tokens_read=1_000_000)
    page.post("/usage/prices/currency/", {"currency": "USD"})
    assert costs.currency() == "USD"
    assert "$2.00" in text(page.get("/usage/"))
    assert "Choose a currency of the list" in text(page.post("/usage/prices/currency/", {"currency": "gold"}, follow=True))
    assert costs.currency() == "USD"


def test_the_prices_are_for_the_administrator(client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("guest"))
    answers = [client.get("/usage/prices/"), client.post("/usage/prices/save/"), client.post("/usage/prices/currency/", {"currency": "USD"})]
    assert all(answer.status_code in (302, 403) for answer in answers)
    assert costs.currency() == "EUR"


# Costs


@pytest.mark.ac("MLX-207:AC3")
def test_a_new_price_does_not_change_the_past(page) -> None:
    model("qwen")
    page.post("/usage/prices/save/", {"name": ["qwen"], "read-0": "1"})
    used(price=costs.prices_in_use()["qwen"], tokens_read=1_000_000)
    page.post("/usage/prices/save/", {"name": ["qwen"], "read-0": "5"})
    used(price=costs.prices_in_use()["qwen"], tokens_read=1_000_000)
    used(tokens_read=1_000_000)  # Before the first price.
    assert "€6.00" in text(page.get("/usage/"))


@pytest.mark.ac("MLX-207:AC4")
def test_nothing_is_rounded_for_each_request(page) -> None:
    people.add_group("boss", "Sales", [])
    sales = PeopleGroup.objects.get()
    ana = people.add_person("boss", "Ana", is_app=False, groups=[sales.pk], main_group=None)
    tiny, third = price(read="0.0001"), price("ears", hour="1")
    for _ in range(3):
        used(price=tiny, tokens_read=1, person=ana.pk, group=sales.pk)
        used(price=third, model="ears", milliseconds=1_200_000)
    names = usage_report.Names()
    report = usage_report.make_report(UsageLine.objects.all(), names)
    assert report.total.cost == Decimal("1.0000000003")
    assert {row.name: row.cost for row in report.people} == {"Ana": Decimal("3E-10"), "Administrator": 1}
    assert {row.name: row.cost for row in report.groups} == {"Sales": Decimal("3E-10"), "No group": 1}
    assert {row.name: row.cost for row in report.models} == {"qwen": Decimal("3E-10"), "ears": 1}
    rows = list(csv.DictReader(io.StringIO(usage_report.as_csv(UsageLine.objects.all(), names))))
    assert {row["Person"]: row["Cost (EUR)"] for row in rows} == {"Ana": "0.0000000003", "Administrator": "1"}
    shown = text(page.get("/usage/"))
    assert "under €0.01" in shown and "€1.00" in shown


@pytest.mark.ac("MLX-207:AC3")
def test_the_totals_of_old_days_keep_their_cost(monkeypatch) -> None:
    before = timezone.now() - timedelta(days=500)
    for amount in ("1", "5"):
        number = price(read=amount)
        for _ in range(2):
            used(at=before, price=number, tokens_read=500_000)
    names = usage_report.Names()
    assert usage.make_totals_of_old_lines(timezone.now()) == 1
    assert UsageLine.objects.count() == 2
    assert usage_report.make_report(UsageLine.objects.all(), names).total.cost == 6


def test_without_a_price_the_page_shows_no_cost(page) -> None:
    used(tokens_read=10)
    assert "Cost" not in text(page.get("/usage/"))


# Budgets


@pytest.fixture()
def ana() -> Person:
    group = people.add_group("boss", "Sales", [])
    return people.add_person("boss", "Ana", is_app=False, groups=[group.pk], main_group=None)


def _person_form(ana: Person, **more: Any) -> dict[str, Any]:
    return {"name": "Ana", "kind": "person", "groups": [ana.main_group_id], **more}


@pytest.mark.ac("MLX-207:AC5")
@pytest.mark.ac("MLX-207:AC8")
def test_the_people_page_saves_the_limits(page, ana) -> None:
    form = _person_form(ana, budget="50", budget_unit="money", at_limit="refuse", requests_at_once="2")
    shown = text(page.post(f"/people/{ana.pk}/change/", form, follow=True))
    ana.refresh_from_db()
    assert (ana.budget, ana.budget_in_tokens, ana.budget_refuses, ana.requests_at_once) == (50, False, True, 2)
    assert "budget of 50 a month, then refused, 2 at once" in shown and 'name="budget" value="50.00"' in shown
    group = ana.main_group
    page.post(f"/people/groups/{group.pk}/change/", {"name": "Sales", "budget": "2000000", "budget_unit": "tokens"})
    group.refresh_from_db()
    assert (group.budget, group.budget_in_tokens, group.budget_refuses) == (2_000_000, True, False)
    assert PeopleChange.objects.first().what == "Sales: budget of 2,000,000 tokens a month, then a warning."
    page.post(f"/people/{ana.pk}/change/", _person_form(ana))
    ana.refresh_from_db()
    assert (ana.budget, ana.requests_at_once) == (None, None)


@pytest.mark.ac("MLX-207:AC5")
def test_a_new_person_and_a_new_group_can_have_limits(page, monkeypatch) -> None:
    monkeypatch.setattr("orchestrator.secret_store.is_configured", lambda _name: True)
    page.post("/people/groups/add/", {"name": "Sales", "budget": "10"})
    page.post("/people/add/", {"name": "Bob", "requests_at_once": "1"})
    assert PeopleGroup.objects.get().budget == 10
    assert Person.objects.get().requests_at_once == 1


@pytest.mark.parametrize("wrong", [
    {"budget": "0"}, {"budget": "-5"}, {"budget": "1.234"}, {"budget": "1.5", "budget_unit": "tokens"}, {"budget": "much"},
    {"requests_at_once": "0"}, {"requests_at_once": "1.5"}, {"requests_at_once": "9999"},
])
def test_a_wrong_limit_changes_nothing(page, ana, wrong) -> None:
    shown = text(page.post(f"/people/{ana.pk}/change/", {**_person_form(ana, **wrong), "name": "Other"}, follow=True))
    assert "Nothing was changed." in shown and "Leave it empty for no limit." in shown
    ana.refresh_from_db()
    assert (ana.name, ana.budget, ana.requests_at_once) == ("Ana", None, None)


def _give_budget(owner: Any, amount: str, *, in_tokens: bool = False, refuses: bool = True) -> None:
    owner.budget, owner.budget_in_tokens, owner.budget_refuses = Decimal(amount), in_tokens, refuses
    owner.save()


@pytest.mark.ac("MLX-207:AC5")
def test_a_budget_counts_the_current_month_only(ana) -> None:
    one = price(read="1")
    now = timezone.make_aware(datetime(2026, 12, 24, 15))
    _give_budget(ana, "10")
    _give_budget(ana.main_group, "4000000", in_tokens=True)
    used(at=now, price=one, person=ana.pk, group=ana.main_group_id, tokens_read=2_000_000, tokens_written=500_000)
    used(at=now, price=one, person=999, group=ana.main_group_id, tokens_read=500_000)
    used(at=timezone.make_aware(datetime(2026, 11, 30, 23, 59)), price=one, person=ana.pk, group=ana.main_group_id, tokens_read=9_000_000)
    used(at=now, price=one, tokens_read=9_000_000)
    of_ana, of_sales = budgets.budgets_of_the_month(now)
    assert (of_ana.shown_use, of_ana.shown_limit, of_ana.percent) == ("€2.00", "€10.00", 20)
    assert (of_sales.shown_use, of_sales.shown_limit, of_sales.percent) == ("3,000,000 tokens", "4,000,000 tokens", 75)


@pytest.mark.ac("MLX-207:AC9")
@pytest.mark.parametrize(("tokens", "refuses", "state"), [
    (79, True, "79 %"), (80, True, "80 %: almost used up"), (99, True, "99 %: almost used up"),
    (100, True, "100 %: requests refused"), (150, False, "150 %: budget used up"),
])
def test_the_usage_page_warns(page, ana, tokens, refuses, state) -> None:
    _give_budget(ana, "100", in_tokens=True, refuses=refuses)
    used(person=ana.pk, tokens_read=tokens)
    shown = text(page.get("/usage/"))
    assert state in shown and "The budgets start again on 1 " in shown
    assert ("almost used up" in shown) == (80 <= tokens < 100)
    assert (f'text-rose-600">{tokens} %' in shown) == (tokens >= 100)


def test_the_budgets_are_read_once_a_second(ana, django_assert_num_queries) -> None:
    budgets.read_accounts()
    with django_assert_num_queries(0):
        budgets.read_accounts()


def test_a_reading_that_fails_keeps_the_last_one(ana, monkeypatch, caplog) -> None:
    price(read="1")
    model("qwen")
    before = budgets.read_accounts()
    assert before.prices
    monkeypatch.setattr(budgets, "READ_EVERY_SECONDS", 0)
    monkeypatch.setattr(budgets, "_read", lambda _now: 1 / 0)
    assert budgets.read_accounts() is before
    assert "could not be read" in caplog.text


# The month


@pytest.mark.ac("MLX-207:AC5")
def test_the_month_is_the_one_of_the_mac(tmp_path) -> None:
    chosen = tmp_path / "zoneinfo" / "Asia" / "Tokyo"
    chosen.parent.mkdir(parents=True)
    chosen.touch()
    link = tmp_path / "localtime"
    link.symlink_to(chosen)
    assert time_zone_of_this_mac(link) == "Asia/Tokyo"
    assert time_zone_of_this_mac(Path("/nowhere")) == "Europe/Paris"
    with timezone.override("Asia/Tokyo"):
        now = datetime.fromisoformat("2026-12-31T16:00:00+00:00")  # Already January there.
        assert timezone.localtime(budgets.next_month(now)).isoformat() == "2027-02-01T00:00:00+09:00"
