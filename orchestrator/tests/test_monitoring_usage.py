"""Who uses the models and what it costs, in the monitoring tools that the user chose (MLX-234)."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from orchestrator import monitoring, monitoring_sender, monitoring_usage, usage
from orchestrator.gateway_client_auth import PERSON_HEADER, UNCOUNTED
from orchestrator.models import ModelPrice, PeopleGroup, Person, PersonKey, UsageLine
from orchestrator.monitoring import NAMES, NOBODY, NUMBERS, choose_who
from orchestrator.tests.company import ALL, CHAT, model, person
from orchestrator.tests.monitoring_tool import LANGFUSE, FakeTool, QuietSender, attributes, connect, install_tool
from orchestrator.monitoring_usage import usage_attributes
from orchestrator.usage_report import Names, make_report

pytestmark = [pytest.mark.ticket("MLX-234"), pytest.mark.django_db(transaction=True)]
PAGE = "/settings/monitoring/"
OURS = "nadir."
USAGE = {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 400}}
PRICE = {"read": Decimal("0.3"), "cached": Decimal("0.1"), "written": Decimal("1.7")}


@pytest.fixture()
def tool(monkeypatch, settings, tmp_path) -> FakeTool:
    tool = install_tool(monkeypatch, settings, tmp_path)
    connect()
    return tool


@pytest.fixture()
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


def url() -> str:
    return monitoring.saved_connection().url


def send(who: str) -> None:
    choose_who(who, url())


def ours(span: Any) -> dict[str, Any]:
    return {name: value for name, value in attributes(span).items() if name.startswith(OURS)}


def ask(app: Any, key: dict[str, str], name: str = "acme", path: str = "/v1/chat/completions", **body: Any) -> None:
    body = body or {"messages": CHAT}
    assert app.post(path, headers=key, json={"model": name, **body}).status_code == 200


# AC1, AC3: the choice


@pytest.mark.ac("MLX-234:AC1")
@pytest.mark.parametrize("stored", [{}, {"who": "everything"}, {"who": True}])
def test_a_tool_of_a_former_version_receives_nobody(tool, app, usage_lines, stored) -> None:
    file = monitoring._file()
    [saved] = json.loads(file.read_text(encoding="utf-8"))["tools"]
    del saved["who"]
    file.write_text(json.dumps({"tools": [{**saved, **stored}]}), encoding="utf-8")
    model("acme")
    ask(app, person("Ana", "acme"))
    [span] = tool.spans
    assert ours(span) == {}
    assert b"Ana" not in tool.raw


@pytest.mark.ac("MLX-234:AC1")
def test_each_tool_has_its_choice(tool, app, usage_lines, monkeypatch) -> None:
    other = FakeTool()
    other.sender = QuietSender("2")
    monkeypatch.setitem(monitoring_sender._senders, "2", other.sender)
    monkeypatch.setattr(
        monitoring_sender.httpx, "post", lambda url, **sent: (other if ":6006" in url else tool).post(url, **sent))
    monitoring.save_connection({"tool": "phoenix", "address": "http://localhost:6006"}, "2")
    monitoring.turn(True, "2")
    send(NAMES)
    model("acme")
    ask(app, person("Ana", "acme"))
    assert ours(tool.spans[0])[monitoring_usage.PERSON] == "Ana"
    assert ours(other.spans[0]) == {}
    assert b"Ana" not in other.raw


@pytest.mark.ac("MLX-234:AC3")
def test_another_address_puts_the_choice_back_to_nothing(tool) -> None:
    send(NAMES)
    monitoring.save_connection({**LANGFUSE, "name": "Customers"})
    assert monitoring.saved_connection().who == NAMES
    monitoring.save_connection({**LANGFUSE, "address": "https://langfuse.example.com"})
    assert monitoring.saved_connection().who == NOBODY
    monitoring.save_connection(LANGFUSE)
    assert monitoring.saved_connection().who == NOBODY


@pytest.mark.ac("MLX-234:AC3")
def test_the_page_says_what_leaves_before_the_choice(tool, page) -> None:
    text = page.get(PAGE).content.decode()
    assert "Nothing leaves until you choose it" in text
    for word in ("the name of the group", "the person", "the cost and its currency"):
        assert word in text
    assert text.count(f"the person and the cost will leave this Mac for {url()}") == 2
    page.post(f"{PAGE}who/", {"id": "1", "who": NUMBERS, "url": url()})
    assert monitoring.saved_connection().who == NUMBERS
    page.post(f"{PAGE}who/", {"id": "1", "who": NOBODY})
    assert monitoring.saved_connection().who == NOBODY


@pytest.mark.ac("MLX-234:AC3")
@pytest.mark.parametrize("given", [{"who": NAMES, "url": "https://former.example.com"}, {"who": "all"}, {"who": NAMES, "id": "4"}])
def test_an_agreement_is_for_the_address_of_the_page(tool, page, given) -> None:
    answer = page.post(f"{PAGE}who/", {"id": "1", "url": url(), **given}, follow=True)
    assert "Read the page again" in answer.content.decode()
    assert monitoring.saved_connection().who == NOBODY


@pytest.mark.ac("MLX-234:AC3")
def test_what_waits_follows_a_choice_that_is_withdrawn(tool, app, usage_lines) -> None:
    send(NAMES)
    model("acme")
    ask(app, person("Ana", "acme"))
    tool.sender.prepare()
    send(NOBODY)
    assert ours(tool.spans[0]) == {}
    assert b"Ana" not in tool.raw


# AC2, AC4, AC5: what leaves


@pytest.mark.ac("MLX-234:AC2")
@pytest.mark.ac("MLX-234:AC5")
@pytest.mark.parametrize("who", [NUMBERS, NAMES])
def test_a_request_says_who_and_how_much(tool, app, upstream, usage_lines, who) -> None:
    send(who)
    model("acme")
    ModelPrice.objects.create(name="acme", **PRICE)
    upstream.answer["usage"] = USAGE
    key = person("Ana", "acme")
    ana = Person.objects.get()
    ask(app, key)
    assert ours(tool.spans[0]) == {
        "nadir.group": "group of Ana", "nadir.person": "Ana" if who == NAMES else f"Person {ana.pk}", "nadir.person.id": ana.pk,
        "nadir.usage.requests": 1, "nadir.usage.tokens_read": 1000, "nadir.usage.tokens_cached": 400, "nadir.usage.tokens_written": 200,
        "nadir.usage.is_estimate": False, "nadir.cost": pytest.approx(0.00056), "nadir.currency": "EUR",
    }
    secret, mark = key["Authorization"].removeprefix("Bearer "), PersonKey.objects.get().fingerprint
    assert secret.encode() not in tool.raw and mark.encode() not in tool.raw
    assert (b"Ana" in tool.raw.replace(b"group of Ana", b"")) is (who == NAMES)


@pytest.mark.ac("MLX-234:AC5")
@pytest.mark.parametrize("who", [NUMBERS, NAMES])
def test_the_administrator_is_marked(tool, app, usage_lines, who) -> None:
    send(who)
    model("acme")
    ask(app, ALL)
    sent = ours(tool.spans[0])
    assert (sent["nadir.group"], sent["nadir.person"]) == ("No group", "Administrator")
    assert "nadir.person.id" not in sent


@pytest.mark.ac("MLX-234:AC4")
def test_an_overnight_job_is_for_its_person_and_a_benchmark_for_nobody(tool, app, usage_lines) -> None:
    send(NAMES)
    model("acme")
    person("Ana", "acme")
    ask(app, {**ALL, PERSON_HEADER: str(Person.objects.get().pk)})
    ask(app, ALL, path=f"/v1/chat/completions?{UNCOUNTED}=1")
    job, benchmark = (ours(span) for span in tool.spans)
    assert (job["nadir.group"], job["nadir.person"]) == ("group of Ana", "Ana")
    assert benchmark == {}


@pytest.mark.ac("MLX-234:AC4")
def test_without_a_price_there_is_no_cost_and_a_guess_says_so(tool, app, upstream, usage_lines) -> None:
    send(NAMES)
    model("acme")
    model("gift")
    ModelPrice.objects.create(name="gift", read=0, written=0)
    del upstream.answer["usage"]
    ask(app, ALL)
    ask(app, ALL, "gift")
    without, free = (ours(span) for span in tool.spans)
    assert without["nadir.usage.is_estimate"] is True
    assert not {"nadir.cost", "nadir.currency"} & set(without)
    assert free["nadir.cost"] == 0


@pytest.mark.ac("MLX-234:AC2")
def test_images_words_and_recordings_have_their_amount() -> None:
    lines = [UsageLine(model="x", images=2), UsageLine(model="x", characters=30, milliseconds=1500)]
    sent = usage_attributes(lines)
    assert {name: value for name, value in sent.items() if "usage" in name} == {
        "nadir.usage.requests": 2, "nadir.usage.images": 2, "nadir.usage.characters": 30, "nadir.usage.seconds": 1.5,
        "nadir.usage.is_estimate": False,
    }


@pytest.mark.ac("MLX-234:AC2")
def test_a_failure_keeps_the_measures(tool, app, usage_lines, monkeypatch) -> None:
    send(NAMES)
    model("acme")
    ask(app, person("Ana", "acme"))

    def fail(_lines: Any) -> None:
        raise RuntimeError("no database")

    monkeypatch.setattr("orchestrator.gateway.request_monitoring.usage_attributes", fail)
    [span] = tool.spans
    assert attributes(span)["gen_ai.request.model"] == "acme"
    assert ours(span) == {}


# AC7: the same totals as the Usage page


@pytest.mark.ac("MLX-234:AC4")
@pytest.mark.ac("MLX-234:AC7")
def test_the_sums_are_those_of_the_usage_page(tool, app, upstream, usage_lines) -> None:
    send(NAMES)
    for name in ("acme", "bolt"):
        model(name)
    ModelPrice.objects.create(name="acme", **PRICE)
    ModelPrice.objects.create(name="bolt", read=Decimal("2.5"), written=Decimal("7.25"))
    for number, name in enumerate(("Ana", "Bob")):
        key = person(name, "acme", "bolt")
        for size, wanted in ((1000, "acme"), (333, "bolt"), (77, "acme")):
            upstream.answer["usage"] = {"prompt_tokens": size + number, "completion_tokens": size // 3}
            ask(app, key, wanted)
    usage.write_waiting_lines()
    report = make_report(UsageLine.objects.all(), Names())
    sent = [attributes(span) for span in tool.spans]
    for column, rows in (("nadir.group", report.groups), ("nadir.person", report.people), ("gen_ai.request.model", report.models)):
        for row in rows:
            mine = [each for each in sent if each[column] == row.name]
            assert sum(each["nadir.cost"] for each in mine) == pytest.approx(float(row.cost), rel=1e-12)
            for name in ("requests", "tokens_read", "tokens_written"):
                assert sum(each[f"nadir.usage.{name}"] for each in mine) == row.amounts[name]
    assert report.total.amounts["requests"] == 6 and PeopleGroup.objects.count() == 2


# AC6: the dashboard

DASHBOARD = Path(__file__).parents[2] / "docs" / "assets" / "nadir-grafana-customers.json"


def _queries() -> dict[str, list[str]]:
    panels = json.loads(DASHBOARD.read_text(encoding="utf-8"))["panels"]
    return {panel["title"]: [target["query"] for target in panel["targets"] if "query" in target] for panel in panels}


@pytest.mark.ac("MLX-234:AC6")
def test_the_dashboard_adds_up_each_group_person_and_model() -> None:
    queries = _queries()
    for title, by in (("Groups", "span.nadir.group"), ("People", "span.nadir.group, span.nadir.person"), ("Models", "span.gen_ai.request.model")):
        assert all(f" by ({by}) " in query for query in queries[title])
        for amount in ("nadir.cost", "nadir.usage.requests", "tokens_read", "tokens_cached", "tokens_written", "(duration)"):
            assert any(amount in query.split("|")[-1] for query in queries[title]), (title, amount)


@pytest.mark.ac("MLX-234:AC6")
def test_each_sum_of_the_dashboard_follows_the_filters_and_what_nadir_sends() -> None:
    line = UsageLine(model="x", milliseconds=1, person=1, group=1, **{name: 1 for name in usage.AMOUNTS if name != "milliseconds"})
    line.price = ModelPrice.objects.create(name="x", read=1).pk
    sent = usage_attributes([line])
    for query in (query for some in _queries().values() for query in some):
        for name, field in (("group", "nadir.group"), ("person", "nadir.person"), ("model", "gen_ai.request.model")):
            assert f'span.{field} =~ "${name}"' in query
        [added] = re.findall(r"sum_over_time\((.+?)\)", query)
        assert f"{'span.nadir.usage.requests' if added == 'duration' else added} != nil" in query
        for name in re.findall(r"span\.(nadir[a-z_.]+)", query):
            assert name in sent, name
