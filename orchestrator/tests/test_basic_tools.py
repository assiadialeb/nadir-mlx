"""The small tools that Nadir has itself, and the date in the instructions of a specialized model (MLX-273)."""

from __future__ import annotations

import inspect
import json
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from orchestrator import basic_tools, mcp_servers, playground_tools, specialized_models
from orchestrator.basic_tools import BASIC, run_basic_tool
from orchestrator.gateway.caller import ADMINISTRATOR
from orchestrator.models import ToolAction
from orchestrator.own_usage import Asker
from orchestrator.specialized_models import SpecializedModel, checked_specialized
from orchestrator.tests.test_playground_tools import RUN, folder, free_memory, talker
from orchestrator.tests.test_playground_tools import page as chief
from orchestrator.tests.test_specialized_models import APIS, HELP, page, save, server, system_text
from orchestrator.tests.test_tool_turns import ask, boss, calls, engine, offered, ran, says, tools

__all__ = ["boss", "chief", "engine", "folder", "free_memory", "page", "ran", "server", "talker", "tools"]
pytestmark = [pytest.mark.ticket("MLX-273"), pytest.mark.django_db(transaction=True)]

PARIS = ZoneInfo("Europe/Paris")
MONDAY = datetime(2026, 12, 28, 23, 30, tzinfo=PARIS)
TODAY = "Today is Monday 28 December 2026 (Europe/Paris)."


@pytest.fixture(autouse=True)
def clock(monkeypatch, settings):
    """Monday 28 December 2026, 23:30 in Paris."""
    settings.TIME_ZONE = "Europe/Paris"

    class Clock:
        now = MONDAY

    monkeypatch.setattr("django.utils.timezone.now", lambda: Clock.now)
    return Clock


def gives(name: str, **values: object) -> dict:
    text, has_failed = run_basic_tool(name, values, Asker(ADMINISTRATOR))
    assert not has_failed, text
    return json.loads(text)


def refuses(name: str, **values: object) -> str:
    text, has_failed = run_basic_tool(name, values, Asker(ADMINISTRATOR))
    assert has_failed, text
    return text


# --- The date and the time ---


@pytest.mark.ac("MLX-273:AC4")
def test_now_here_and_elsewhere() -> None:
    assert gives("now") == gives("now", time_zone=None) == {
        "date": "2026-12-28", "day": "Monday", "time": "23:30:00", "time_zone": "Europe/Paris", "utc_offset": "+01:00", "week": 53,
    }
    tokyo = gives("now", time_zone="Asia/Tokyo")
    assert (tokyo["date"], tokyo["day"], tokyo["time"], tokyo["utc_offset"]) == ("2026-12-29", "Tuesday", "07:30:00", "+09:00")


@pytest.mark.ac("MLX-273:AC8")
@pytest.mark.parametrize("zone", ["Mars/Base", "Europe", "../../etc/passwd", "/etc/passwd"])
def test_a_time_zone_that_does_not_exist(zone) -> None:
    assert "Europe/Paris" in refuses("now", time_zone=zone)


@pytest.mark.ac("MLX-273:AC5")
@pytest.mark.parametrize(("day", "amount", "unit", "expected"), [
    ("today", 3, "days", ("2026-12-31", "Thursday")),
    ("2026-12-28", -2, "weeks", ("2026-12-14", "Monday")),
    ("2027-01-31", 1, "months", ("2027-02-28", "Sunday")),
    ("2027-03-31", -1, "months", ("2027-02-28", "Sunday")),
    ("2024-02-29", 1, "years", ("2025-02-28", "Friday")),
    ("2026-12-25", 0, "days", ("2026-12-25", "Friday")),
    ("2026-12-28T10:00:00Z", 1, "days", ("2026-12-29", "Tuesday")),
    ("2026-12-31", 1, "working_days", ("2027-01-01", "Friday")),
    ("2027-01-01", 1, "working_days", ("2027-01-04", "Monday")),
    ("2026-12-28", 10, "working_days", ("2027-01-11", "Monday")),
    ("2026-12-28", -1, "working_days", ("2026-12-25", "Friday")),
    ("2026-12-26", 1, "working_days", ("2026-12-28", "Monday")),
    ("2026-12-27", -1, "working_days", ("2026-12-25", "Friday")),
    ("2026-12-26", 0, "working_days", ("2026-12-26", "Saturday")),
])
def test_add_to_a_date(day, amount, unit, expected) -> None:
    result = gives("date_add", date=day, amount=amount, unit=unit)
    assert (result["date"], result["day"]) == expected
    assert ("Public holidays are not removed" in result.get("note", "")) == (unit == "working_days")


@pytest.mark.ac("MLX-273:AC5")
def test_the_time_between_two_dates() -> None:
    result = gives("date_between", start="2026-01-31", end="2027-03-01")
    assert result["days"] == 394
    assert result["weeks_and_days"] == [56, 2]
    assert result["years_months_days"] == [1, 1, 1]
    assert "Public holidays are not removed" in result["note"]
    back = gives("date_between", start="2027-03-01", end="2026-01-31")
    assert back == {**result, "order": "The end is before the start."}
    assert gives("date_between", start="today", end="2026-12-28")["days"] == 0


@pytest.mark.ac("MLX-273:AC5")
def test_the_working_days_are_those_of_a_calendar() -> None:
    """The two tools agree, whatever the days of the week."""
    for start in range(7):
        first = date(2026, 12, 21) + timedelta(days=start)
        for days in range(20):
            last = first + timedelta(days=days)
            counted = sum((first + timedelta(days=day)).weekday() < 5 for day in range(1, days + 1))
            assert gives("date_between", start=str(first), end=str(last))["working_days"] == counted
            if counted and last.weekday() < 5:
                assert gives("date_add", date=str(first), amount=counted, unit="working_days")["date"] == str(last)


@pytest.mark.ac("MLX-273:AC8")
@pytest.mark.parametrize(("values", "reason"), [
    ({"date": "31/12/2026", "amount": 1, "unit": "days"}, "2026-12-31"),
    ({"date": "2026-02-30", "amount": 1, "unit": "days"}, "2026-12-31"),
    ({"date": "9999-12-31", "amount": 1, "unit": "days"}, "out of the calendar"),
    ({"date": "2026-12-31", "amount": -30000, "unit": "months"}, "out of the calendar"),
    ({"date": "2026-12-31", "amount": 10**30, "unit": "working_days"}, "out of the calendar"),
    ({"date": "2026-12-31", "amount": 1, "unit": "hours"}, "'working_days'"),
    ({"date": "2026-12-31", "amount": 1.5, "unit": "days"}, "amount: "),
    ({"date": "2026-12-31", "unit": "days"}, "amount: Missing"),
    ({"date": "2026-12-31", "amount": 1, "unit": "days", "zone": "x"}, "zone: Unexpected"),
])
def test_a_wrong_value_says_what_to_change(values, reason) -> None:
    assert reason in refuses("date_add", **values)


# --- The calculator ---


@pytest.mark.ac("MLX-273:AC6")
@pytest.mark.parametrize(("expression", "result"), [
    ("0.1 + 0.2", "0.3"),
    ("123456789 * 987654321", "121932631112635269"),
    ("(2 + 3) * -4 / 8", "-2.5"),
    ("1250 × 1.2^3 − 60 ÷ 2", "2130"),
    ("1.05 ** 10", "1.62889462677744140625"),
    ("2 ** 200", str(2**200)),
    ("2 ** -2", "0.25"),
    ("4 ** 0.5 + sqrt(9)", "5"),
    ("round(2.5) + round(1.005, 2)", "4.01"),
    ("floor(-3.5) + ceil(3.2)", "0"),
    ("mod(-1, 12) + mod(17, 5)", "13"),
    ("sum(1, 2, 3) + avg([2, 4]) + max(1, 5) - min(4, 2) + abs(-1)", "13"),
    ("1_000 * 1e3", "1000000"),
    ("-0 * 5", "0"),
])
def test_exact_results(expression, result) -> None:
    assert gives("calculate", expression=expression) == {"result": result}


@pytest.mark.ac("MLX-273:AC6")
@pytest.mark.parametrize(("expression", "result"), [
    ("1 / 3", "0.333333333333333333333333333333"),
    ("round(10 / 3, 2)", "3.33"),
    ("round(pi * 2 ** 2, 4)", "12.5664"),
    ("round(exp(ln(5)) + log10(1000), 6)", "8"),
])
def test_a_result_that_is_not_exact_says_so(expression, result) -> None:
    assert gives("calculate", expression=expression) == {"result": result, "rounded": True}


@pytest.mark.ac("MLX-273:AC6")
@pytest.mark.ac("MLX-273:AC8")
@pytest.mark.parametrize(("expression", "reason"), [
    ("__import__('os').system('true')", "Use + -"),
    ("(1).__class__", "Use + -"),
    ("[1, 2]", "Use + -"),
    ("(lambda: 1)()", "Use + -"),
    ("x + 1", "Use + -"),
    ("True + 1", "Use + -"),
    ("'a' * 9", "Use + -"),
    ("7 // 2", "Use + -"),
    ("round(1.5, digits=1)", "Use + -"),
    ("0x10 + 1", "not a decimal number"),
    ("100 + 20% - 5", "15/100"),
    ("1,234.5", "Write 1234.5"),
    ("12 euros", "cannot be read"),
    ("(" * 400 + "1" + ")" * 400, "cannot be read"),
    ("1 / 0", "division by zero"),
    ("sqrt(-1)", "no result"),
    ("round(1, 0.5)", "whole number"),
    ("sqrt(1, 2)", "sqrt takes 1 value, not 2"),
    ("round(1, 2, 3)", "round takes 1 or 2, not 3"),
    ("sum()", "sum takes 1 or more, not 0"),
    ("9 ** 9 ** 9 ** 9", "too large"),
    ("", "1 to 1000"),
    ("1+" * 600 + "1", "1 to 1000"),
])
def test_what_is_not_a_calculation(expression, reason) -> None:
    assert reason in refuses("calculate", expression=expression)


@pytest.mark.ac("MLX-273:AC6")
def test_a_heavy_calculation_ends_soon() -> None:
    started = time.monotonic()
    gives("calculate", expression="+".join(["1.0000001**123456.789"] * 45))
    assert time.monotonic() - started < 2


# --- The text counter ---


@pytest.mark.ac("MLX-273:AC7")
def test_the_count_of_a_text() -> None:
    text = "Strawberry, l'arc-en-ciel.\n\nThe cat, a CAT:\ncategory"
    assert gives("count_text", text=text) == {
        "words": 7, "characters": 52, "characters_without_spaces": 45, "lines": 4, "paragraphs": 2,
    }
    assert gives("count_text", text="Strawberry", find="r")["found"] == 3
    cats = gives("count_text", text=text, find="cat")
    assert (cats["found"], cats["found_as_a_whole_word"]) == (3, 2)
    # The same letter, written with one or two characters.
    assert gives("count_text", text="e\u0301te\u0301", find="é") == {
        "words": 1, "characters": 3, "characters_without_spaces": 3, "lines": 1, "paragraphs": 1, "found": 2, "found_as_a_whole_word": 0,
    }
    assert gives("count_text", text="a.b (c", find=".b (")["found"] == 1
    assert gives("count_text", text="", find="")["words"] == 0


# --- What a model sees ---


@pytest.mark.ac("MLX-273:AC9")
def test_the_descriptions_say_what_the_tools_take() -> None:
    assert [tool.name for tool in BASIC.usable] == list(basic_tools._RUN)
    assert BASIC.tokens < 600  # A model reads them with each message.
    for tool in BASIC.tools:
        assert mcp_servers.only_reads(tool)
        assert not playground_tools.Usable(tool, BASIC).asks
        parameters = {
            # What only Nadir gives, such as who asks, is not for the model.
            name: one for name, one in inspect.signature(basic_tools._RUN[tool.name]).parameters.items()
            if one.kind is not one.POSITIONAL_ONLY
        }
        assert list(tool.inputSchema["properties"]) == list(parameters)
        assert tool.inputSchema["required"] == [name for name, one in parameters.items() if one.default is one.empty]


# --- Where they are chosen ---


@pytest.mark.ac("MLX-273:AC3")
def test_a_specialized_model_chooses_them_without_an_added_server(boss, server, monkeypatch, settings, tmp_path) -> None:
    settings.NADIR_HOME = tmp_path
    monkeypatch.setattr(playground_tools, "uses_tools", lambda _instance: True)
    assert boss.get(f"/models/{server.pk}/specialized/").json()["servers"] == [{"name": "basic-tools", "tools": 6, "changes": []}]
    assert "Used by" not in boss.get("/tools/").content.decode()
    assert save(boss, server, [{"name": "a", "servers": ["basic-tools"]}]).json() == {}
    server.refresh_from_db()
    assert server.server_config["specialized"] == [{"name": "a", "servers": ["basic-tools"]}]
    html = boss.get("/tools/").content.decode()
    assert 'id="basic-tools"' in html
    assert "Used by a" in html
    assert mcp_servers.all_servers() == []


@pytest.mark.ac("MLX-273:AC3")
@pytest.mark.ac("MLX-273:AC9")
def test_the_playground_runs_them_without_a_question(chief, talker, settings, tmp_path) -> None:
    settings.NADIR_HOME = tmp_path
    assert '<input type="checkbox" value="basic-tools">' in chief.get("/playground/").content.decode()
    call = {
        "model": talker.pk, "servers": ["basic-tools"], "name": "basic-tools__calculate",
        "arguments": '{"expression": "0.1 + 0.2"}',
    }
    assert chief.post(RUN, json.dumps(call), content_type="application/json").json() == {"text": '{"result": "0.3"}'}
    wrong = {**call, "arguments": '{"expression": "1 / 0"}'}
    answer = chief.post(RUN, json.dumps(wrong), content_type="application/json").json()
    assert answer["text"] == answer["error"] == "A division by zero has no result."


@pytest.mark.ac("MLX-273:AC10")
def test_the_name_is_taken(tools, settings) -> None:
    with pytest.raises(mcp_servers.ServerError, match="tools of Nadir"):
        mcp_servers.web_server("basic-tools", "https://example.com/mcp")
    # A server added before keeps its name, and its tools.
    old = replace(mcp_servers.get_server("notes"), name="basic-tools")
    mcp_servers._write([old])
    assert playground_tools.ready_servers() == [old]
    assert list(playground_tools.usable_tools(["basic-tools"])) == ["basic-tools__read", "basic-tools__write"]
    mcp_servers.change_server("basic-tools", is_on=False)
    assert playground_tools.ready_servers() == []


# --- For the apps ---


def with_basic(engine, *turns: dict) -> None:
    engine.target = replace(engine.target, special=SpecializedModel("helper", servers=("basic-tools",)))
    engine.turns = [*turns, says("It is 0.3.")]


@pytest.mark.ac("MLX-273:AC9")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api", APIS)
def test_an_app_gets_the_answer(engine, ran, api, stream) -> None:
    with_basic(engine, calls("basic-tools__calculate", arguments='{"expression": "0.1 + 0.2"}'))
    answer = ask(api, stream=stream)
    assert "It is 0.3." in answer.text
    assert "basic-tools" not in answer.text
    assert engine.sent["messages"][-1]["content"] == '{"result": "0.3"}'
    assert offered(engine) == [f"basic-tools__{name}" for name in basic_tools._RUN]
    assert ran == []
    action = ToolAction.objects.get()
    assert (action.server, action.tool, action.has_failed) == ("basic-tools", "calculate", False)


@pytest.mark.ac("MLX-273:AC8")
@pytest.mark.ac("MLX-273:AC9")
def test_the_model_reads_its_mistake(engine) -> None:
    with_basic(engine, calls("basic-tools__calculate", arguments='{"expression": "20%"}'))
    ask()
    assert "15/100" in engine.sent["messages"][-1]["content"]
    assert ToolAction.objects.get().has_failed


# --- The date in the instructions ---


@pytest.mark.ac("MLX-273:AC1")
@pytest.mark.parametrize("api", APIS)
def test_the_date_follows_the_instructions_in_every_api(engine, monkeypatch, api) -> None:
    from orchestrator.gateway.services import tool_turns

    monkeypatch.setattr(tool_turns, "uses_tools", lambda _instance: False)
    engine.turns = [says()]
    engine.target = replace(engine.target, special=SpecializedModel("helper", system_prompt="Be kind.", knows_date=True))
    ask(api)
    assert system_text(engine) == f"Be kind.\n\n{TODAY}"


@pytest.mark.ac("MLX-273:AC1")
@pytest.mark.ac("MLX-273:AC2")
def test_the_date_changes_once_a_day(clock) -> None:
    special = SpecializedModel("a", knows_date=True)
    clock.now = datetime(2026, 12, 28, 0, 0, tzinfo=PARIS)
    assert special.instructions == TODAY
    clock.now = datetime(2026, 12, 28, 23, 59, 59, tzinfo=PARIS)
    assert special.instructions == TODAY
    clock.now += timedelta(seconds=1)
    assert special.instructions == "Today is Tuesday 29 December 2026 (Europe/Paris)."
    assert SpecializedModel("a").instructions == ""


@pytest.mark.ac("MLX-273:AC1")
def test_the_window_keeps_the_choice(page, server) -> None:
    items = [{"name": "dated", "knows_date": True}, {**HELP, "knows_date": False}]
    assert save(page, server, items).json() == {}
    server.refresh_from_db()
    assert server.server_config["specialized"] == [{"name": "dated", "knows_date": True}, HELP]
    assert 'name="knows_date"' in page.get("/models/").content.decode()
    # The other Mac shows the same name with the date.
    assert specialized_models.without_what_stays_here(items[0]) == items[0]
    with pytest.raises(ValueError, match="choose a setting"):
        checked_specialized([{"name": "a", "knows_date": "yes"}], [])
