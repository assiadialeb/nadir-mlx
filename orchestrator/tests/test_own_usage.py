"""A model knows what its key used and cost, and the Playground shows the cost of each answer (MLX-274)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from orchestrator import budgets, costs, usage
from orchestrator.basic_tools import ENOUGH_USAGE, run_basic_tool
from orchestrator.gateway.caller import ADMINISTRATOR, Caller
from orchestrator.models import Currency, ModelPrice, UsageLine
from orchestrator.own_usage import Asker
from orchestrator.playground_tools import USAGE, after_failures
from orchestrator.specialized_models import SpecializedModel
from orchestrator.tests.test_playground import ask as ask_the_playground
from orchestrator.tests.test_playground import delta, gateway, make_model, page
from orchestrator.tests.test_playground_tools import RUN, folder, free_memory, talker
from orchestrator.tests.test_playground_tools import page as chief
from orchestrator.tests.test_tool_turns import ask, calls, engine, ran, says, tools

__all__ = ["chief", "engine", "folder", "free_memory", "page", "ran", "talker", "tools"]
pytestmark = [pytest.mark.ticket("MLX-274"), pytest.mark.django_db(transaction=True)]

PARIS = ZoneInfo("Europe/Paris")
NOW = datetime(2026, 12, 28, 19, 30, tzinfo=PARIS)
ANA, HER_OTHER_KEY, BOB = Caller(person_id=1, key_id=1), Caller(person_id=1, key_id=2), Caller(person_id=2, key_id=3)
SCRIPT = Path(__file__).resolve().parents[1] / "static/orchestrator/js/answer_measures.js"


@pytest.fixture
def clock(monkeypatch, settings) -> None:
    settings.TIME_ZONE = "Europe/Paris"
    monkeypatch.setattr("django.utils.timezone.now", lambda: NOW)


def price(name: str = "qwen", **amounts: str) -> int:
    amounts = amounts or {"read": "0.2", "cached": "0.02", "written": "0.8"}
    return ModelPrice.objects.create(name=name, **{unit: Decimal(amount) for unit, amount in amounts.items()}).pk


def used(caller: Caller = ANA, *, ago: timedelta = timedelta(minutes=5), **amounts: object) -> UsageLine:
    """A request that read 1,000 tokens, of which 600 from the cache, and wrote 500: the example of the guide."""
    values = {"model": "Qwen", "tokens_read": 1000, "tokens_cached": 600, "tokens_written": 500, **amounts}
    return UsageLine.objects.create(at=NOW - ago, person=caller.person_id, key=caller.key_id, **values)


def told(caller: Caller = ANA, asked_at: datetime | None = None, **values: object) -> dict:
    text, has_failed = run_basic_tool("usage", values, Asker(caller, asked_at))
    assert not has_failed, text
    return json.loads(text)


# --- The tool ---


@pytest.mark.ac("MLX-274:AC1")
def test_the_tokens_and_the_cost(clock) -> None:
    number = price()
    used(price=number)
    used(price=number)
    result = told()
    assert "answer with them" in result.pop("note")
    assert result == {
        "since": "2026-12-28T00:00+01:00", "first_request_at": "2026-12-28T19:25:00+01:00", "requests": 2, "tokens_read": 2000, "tokens_cached": 1200, "tokens_written": 1000,
        "cost": "0.000984", "currency": "EUR",
    }
    Currency.objects.create(pk=1, code="CHF")
    assert told()["currency"] == "CHF"


@pytest.mark.ac("MLX-274:AC2")
def test_only_the_key_that_asks() -> None:
    now = datetime.now(tz=PARIS)
    for caller, count in ((ANA, 1), (HER_OTHER_KEY, 2), (BOB, 3), (ADMINISTRATOR, 4)):
        for _ in range(count):
            UsageLine.objects.create(at=now, person=caller.person_id, key=caller.key_id, model="Qwen")
    since = (now - timedelta(minutes=1)).isoformat()
    assert [told(one, since=since)["requests"] for one in (ANA, HER_OTHER_KEY, BOB, ADMINISTRATOR)] == [1, 2, 3, 4]
    for more in ({"caller": 2}, {"key": 3}, {"person": 2}, {"asker": 2}):
        text, has_failed = run_basic_tool("usage", more, Asker(ANA))
        assert has_failed
        assert "Unexpected" in text


@pytest.mark.ac("MLX-274:AC3")
@pytest.mark.parametrize(("since", "count"), [
    ("today", 2), ("Today", 2), ("00:00", 2), ("19:20", 1), ("19:20:30", 1), ("2026-12-28", 2), ("2026-12-28T19:20", 1),
    ("2026-12-28T18:20:00Z", 1), ("2026-12-27T19:00", 3), ("19:30", 0),
])
def test_since_a_moment(clock, since, count) -> None:
    for ago in (timedelta(minutes=5), timedelta(hours=3), timedelta(hours=20)):
        used(ago=ago)
    assert told(since=since)["requests"] == count


@pytest.mark.ac("MLX-274:AC3")
def test_without_a_moment_it_is_today(clock) -> None:
    used(ago=timedelta(hours=20))
    assert told()["requests"] == told(since=None)["requests"] == 0


@pytest.mark.ac("MLX-274:AC3")
@pytest.mark.parametrize(("since", "reason"), [
    ("19:31", "in the future"), ("2027-01-01", "in the future"), ("yesterday", "2026-12-31T14:30"), ("25:00", "2026-12-31T14:30"),
    ("28/12/2026", "2026-12-31T14:30"), ("", "2026-12-31T14:30"), ("0001-01-01T00:00", "2026-12-31T14:30"),
])
def test_a_wrong_moment_says_what_to_change(clock, since, reason) -> None:
    text, has_failed = run_basic_tool("usage", {"since": since}, Asker(ANA))
    assert has_failed
    assert reason in text


@pytest.mark.ac("MLX-274:AC4")
def test_several_models_add_up_to_the_page(clock) -> None:
    first, second = price(), price("whisper", hour="0.36")
    used(price=first)
    used(price=price(read="10"))  # The price changed since.
    used(model="Whisper", price=second, tokens_read=0, tokens_cached=0, tokens_written=0, milliseconds=60_000)
    used(model="Flux", price=price("flux", image="0.04"), tokens_read=0, tokens_cached=0, tokens_written=0, images=2)
    result = told()
    assert result["requests"] == 4
    assert Decimal(result["cost"]) == costs.cost_of_lines(list(UsageLine.objects.all())) == Decimal("0.090492")
    assert result["models"]["Whisper"] == {
        "requests": 1, "tokens_read": 0, "tokens_cached": 0, "tokens_written": 0, "seconds_of_recording": 60, "cost": "0.006",
    }
    assert result["models"]["Flux"]["images"] == 2
    assert result["models"]["Qwen"]["cost"] == "0.004492"


@pytest.mark.ac("MLX-274:AC5")
def test_a_model_without_a_price(clock) -> None:
    used()
    alone = told()
    assert "cost" not in alone
    assert "currency" not in alone
    assert alone["without_a_price"] == ["Qwen"]
    assert "it is not zero" in alone["note"]
    used(model="Mistral", price=price("mistral"))
    both = told()
    assert (both["cost"], both["without_a_price"]) == ("0.000492", ["Qwen"])
    assert "cost" not in both["models"]["Qwen"]


@pytest.mark.ac("MLX-274:AC5")
def test_a_free_model_costs_zero(clock) -> None:
    used(price=price(read="0", written="0"))
    assert told()["cost"] == "0"


@pytest.mark.ac("MLX-274:AC6")
def test_the_lines_that_wait_are_counted(clock, usage_lines) -> None:
    usage.record(UsageLine(at=NOW, person=1, key=1, model="Qwen", tokens_written=7))
    assert told()["tokens_written"] == 7
    assert not usage_lines


@pytest.mark.ac("MLX-274:AC6")
def test_a_process_without_lines_leaves_the_warning_of_the_gateway(clock, settings, tmp_path) -> None:
    settings.NADIR_RUNTIME_STATE_DIR = tmp_path
    usage._tell_the_administrator(3, since=NOW)
    told()
    assert usage.lines_that_cannot_be_written().count == 3


@pytest.mark.ac("MLX-274:AC6")
def test_the_question_in_progress_is_apart(clock) -> None:
    """In the totals, each call changed them: a model asked ten times, and never answered."""
    number = price()
    used(price=number)
    asked_at = NOW - timedelta(minutes=2)
    first = told(asked_at=asked_at)
    assert "since_this_question" not in first
    for count in (1, 2):
        used(price=number, ago=timedelta(minutes=1), model="Qwen")
        result = told(asked_at=asked_at)
        assert {name: result[name] for name in first if name != "note"} == {name: first[name] for name in first if name != "note"}
        assert result["since_this_question"]["requests"] == count
        assert "not in the totals" in result["note"]
    # An agent that did all its work in one question.
    only = told(asked_at=NOW - timedelta(hours=1))
    assert (only["requests"], only["since_this_question"]["cost"], only["currency"]) == (0, "0.001476", "EUR")


# --- For the apps, and in the Playground ---


@pytest.mark.ac("MLX-274:AC2")
@pytest.mark.ac("MLX-274:AC6")
@pytest.mark.parametrize("stream", [False, True])
def test_an_app_asks_for_its_cost(engine, monkeypatch, stream) -> None:
    monkeypatch.setattr(budgets, "accounts", lambda: budgets.Accounts(prices={"helper": number}))
    number = price("helper")
    UsageLine.objects.create(at=datetime.now(tz=PARIS), person=1, key=1, model="other")
    engine.target = replace(engine.target, special=SpecializedModel("helper", servers=("basic-tools",)))
    engine.turns = [says("First.")]
    ask(stream=stream)
    engine.turns = [calls("basic-tools__usage", arguments="{}"), says("It cost little.")]
    assert "It cost little." in ask(stream=stream).text
    result = json.loads(engine.sent["messages"][-1]["content"])
    assert result["requests"] == result["since_this_question"]["requests"] == 1  # The first question, and the turn that asks.
    assert Decimal(result["cost"]) > 0


@pytest.mark.ac("MLX-274:AC1")
def test_an_app_gets_an_answer_when_the_model_asks_again_and_again(engine) -> None:
    engine.target = replace(engine.target, special=SpecializedModel("helper", servers=("basic-tools",)))
    asks, other = calls(USAGE, arguments="{}"), calls("basic-tools__now", arguments="{}")
    engine.turns = [asks, asks, asks, asks, other, asks, says("It cost little.")]
    assert "It cost little." in ask().text
    results = [message["content"] for message in engine.sent["messages"] if message["role"] == "tool"]
    assert [ENOUGH_USAGE in result for result in results] == [False, False, False, True, False, False]


@pytest.mark.ac("MLX-274:AC1")
def test_the_playground_stops_the_same_question_too() -> None:
    question, asked = {"role": "user", "text": "Cost?"}, {"role": "tool", "name": USAGE, "text": "{}"}
    assert after_failures([question, asked, asked]) == ([question, asked, asked], set())
    told_now, off = after_failures([question, asked, asked, asked])
    assert ENOUGH_USAGE in told_now[-1]["text"]
    assert off == {USAGE}
    for later in (question, {**asked, "name": "notes__read"}):
        assert after_failures([question, asked, asked, asked, later])[1] == set()


@pytest.mark.ac("MLX-274:AC2")
def test_the_playground_asks_for_the_administrator(chief, talker, settings, tmp_path) -> None:
    settings.NADIR_HOME = tmp_path
    now = datetime.now(tz=PARIS)
    UsageLine.objects.create(at=now, model="Qwen", tokens_written=11)
    UsageLine.objects.create(at=now, person=1, key=1, model="Qwen", tokens_written=100)
    UsageLine.objects.create(at=now - timedelta(seconds=30), model="Qwen", tokens_written=5)
    call = {
        "model": talker.pk, "asked_seconds_ago": 10.5, "servers": ["basic-tools"], "name": "basic-tools__usage",
        "arguments": json.dumps({"since": (now - timedelta(minutes=1)).isoformat()}),
    }

    def ask_with(**more: object) -> dict:
        answer = chief.post(RUN, json.dumps({**call, **more}), content_type="application/json").json()
        return json.loads(answer["text"])

    result = ask_with()
    assert (result["tokens_written"], result["since_this_question"]["tokens_written"]) == (5, 11)
    for unknown in (None, -1, "10", True, 1e12):
        assert ask_with(asked_seconds_ago=unknown)["tokens_written"] == 16


@pytest.mark.ac("MLX-274:AC7")
@pytest.mark.parametrize("cost", [{}, {"cost": 0.000492, "currency": "EUR"}, {"cost": 0.0, "currency": "EUR"}])
def test_the_playground_receives_the_cost_of_an_answer(page, cost) -> None:
    counted = {"completion_tokens": 30, "prompt_tokens": 20, **cost}
    with gateway(delta(content="Hi"), delta(finish="stop"), {"choices": [], "usage": counted}, "data: [DONE]"):
        _status, events = ask_the_playground(page, make_model())
    done = events[-1]["done"]
    assert {name: done[name] for name in ("cost", "currency") if name in done} == cost


@pytest.mark.ac("MLX-274:AC7")
def test_the_line_under_an_answer() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed.")
    answers = [
        {"tokens": 30}, *({"tokens": 30, "cost": cost, "currency": "EUR"} for cost in (0, 0.000492, 0.0123, 1.5)),
        {"tokens": 30, "cost": 2, "currency": "USD"},
    ]
    code = f"{SCRIPT.read_text()}\nconsole.log(JSON.stringify({json.dumps(answers)}.map(globalThis.answerMeasures)));"
    shown = json.loads(subprocess.run([node, "-e", code], capture_output=True, text=True, check=True, timeout=30).stdout)
    assert shown == ["30 tokens"] + [f"30 tokens · {money}" for money in ("€0.00", "€0.00049", "€0.01", "€1.50", "$2.00")]
