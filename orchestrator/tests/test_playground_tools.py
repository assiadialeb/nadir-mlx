"""A model uses the tools of Nadir in the Playground (MLX-173)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from django.contrib.auth import get_user_model

from orchestrator import playground_tools as tools
from orchestrator.mcp import services
from orchestrator.tests.test_playground import make_model, one_answer, send

pytestmark = [pytest.mark.ticket("MLX-173"), pytest.mark.django_db(transaction=True)]

RUN = "/playground/tools/run/"
SCRIPT = Path(__file__).resolve().parents[1] / "static/orchestrator/js/playground.js"
HELLO = [{"role": "user", "text": "Hello"}]
TEMPLATE = "{% if tools %}<|tool_call>{% endif %}"


@pytest.fixture(autouse=True)
def folder(settings, tmp_path) -> Path:
    settings.MODELS_DIR = tmp_path / "models"
    tools._chat_template.cache_clear()
    for name in ("talker", "painter", "plain"):
        (settings.MODELS_DIR / name).mkdir(parents=True)
    (settings.MODELS_DIR / "talker" / "chat_template.jinja").write_text(TEMPLATE)
    return settings.MODELS_DIR


@pytest.fixture(autouse=True)
def free_memory(monkeypatch) -> SimpleNamespace:
    memory = SimpleNamespace(free=100, needed=10)
    monkeypatch.setattr(tools, "host_available_bytes", lambda: memory.free)
    monkeypatch.setattr(tools, "estimate_instance_footprint_bytes", lambda *_names, **_mode: memory.needed)
    return memory


@pytest.fixture
def page(client):
    client.force_login(get_user_model().objects.create_superuser("chief"))
    return client


@pytest.fixture
def talker():
    return make_model("talker")


@pytest.fixture
def painter():
    return make_model("painter", mode="IMAGE", port=11401)


@pytest.fixture
def moves(monkeypatch) -> list[tuple[str, int]]:
    """Starts and stops that would have happened."""
    done: list[tuple[str, int]] = []
    monkeypatch.setattr(services, "request_instance_stop", lambda one: done.append(("stop", one.pk)) or True)
    monkeypatch.setattr(services, "restart_instance", lambda one: done.append(("start", one.pk)) or one)
    return done


def asks_for(*calls: tuple[str, str]) -> httpx.Response:
    """The answer of a model that wants tools."""
    lines = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": index, "id": f"c{index}", "function": {"name": name, "arguments": arguments}}
        ]}}]}
        for index, (name, arguments) in enumerate(calls)
    ]
    lines.append({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
    return httpx.Response(200, text="".join(f"data: {json.dumps(line)}\n\n" for line in lines))


def run(page, model, name: str, values: object = None, /, **more) -> tuple[int, dict]:
    question = {"model": model.pk, "servers": ["nadir"], "name": name, "arguments": json.dumps(values or {}), **more}
    response = page.post(RUN, question, content_type="application/json")
    return response.status_code, response.json()


def turns(count: int) -> list[dict]:
    """A message, and the actions that followed."""
    call = {"id": "c", "name": "nadir_memory_get", "arguments": "{}"}
    return HELLO + [
        item for _turn in range(count)
        for item in ({"role": "assistant", "text": "", "calls": [call]}, {"role": "tool", "id": "c", "name": call["name"], "text": "ok"})
    ]


# --- The choice of the user ---


@pytest.mark.ac("MLX-173:AC1")
def test_a_model_has_no_tool_until_the_user_chooses(page, talker) -> None:
    with one_answer(asks_for()) as asked:
        send(page, talker, messages=HELLO)
        send(page, talker, messages=HELLO, servers=["nadir"], system="Be kind.")
    without, with_tools = (json.loads(request.content) for request in asked)
    assert "tools" not in without
    assert [message["role"] for message in without["messages"]] == ["user"]
    names = [tool["function"]["name"] for tool in with_tools["tools"]]
    assert "nadir_instances_list" in names
    assert with_tools["tools"][0]["function"]["parameters"]["type"] == "object"
    assert with_tools["messages"][0]["content"].startswith("Be kind.\n\nYou run in Nadir")
    assert f"the id {talker.pk}." in with_tools["messages"][0]["content"]
    boxes = page.get("/playground/").content.decode().split('id="chat-tools"')[1].split("</fieldset>")[0]
    assert 'value="nadir"' in boxes
    assert "checked" not in boxes.replace("checkbox", "")


def test_the_options_need_the_permission_of_the_settings(page, talker, monkeypatch) -> None:
    def names() -> set[str]:
        return {tool["function"]["name"] for tool in tools.tools_request(["nadir"])}

    monkeypatch.delenv("NADIR_MCP_CAN_CHANGE_OPTIONS", raising=False)
    assert "nadir_options_set" not in names()
    assert "no tool named" in run(page, talker, "nadir_options_set", agreed=True)[1]["error"]
    monkeypatch.setenv("NADIR_MCP_CAN_CHANGE_OPTIONS", "true")
    assert {"nadir_options_set", "nadir_options_undo"} <= names()


@pytest.mark.ac("MLX-173:AC1")
@pytest.mark.parametrize(("servers", "reason"), [("nadir", "unexpected"), (["other"], "no longer there"), ([1], "unexpected")])
def test_an_unknown_server_is_refused(page, talker, servers, reason) -> None:
    status, events = send(page, talker, messages=HELLO, servers=servers)
    assert status == 400
    assert reason in events[0]["error"]


def test_only_an_administrator_uses_the_tools(client, talker, moves) -> None:
    client.force_login(get_user_model().objects.create_user("guest"))
    status, events = send(client, talker, messages=HELLO, servers=["nadir"])
    assert status == 400
    assert "administrator" in events[0]["error"]
    assert run(client, talker, "nadir_instance_stop", {"instance_id": talker.pk}, agreed=True)[0] == 403
    assert 'id="chat-tools"' not in client.get("/playground/").content.decode()
    assert moves == []


# --- The models that can ---


@pytest.mark.ac("MLX-173:AC6")
def test_only_a_model_that_knows_tools_can_use_them(page, talker) -> None:
    plain = make_model("plain", port=11402)
    status, events = send(page, plain, messages=HELLO, servers=["nadir"])
    assert status == 400
    assert "cannot use tools" in events[0]["error"]
    html = page.get("/playground/").content.decode()
    options = {name: html.split(f'data-name="{name}"')[1].split(">")[0] for name in ("talker", "plain")}
    assert "data-tools" in options["talker"]
    assert "data-tools" not in options["plain"]
    assert "This model was not taught to use tools." in html


@pytest.mark.ac("MLX-173:AC6")
@pytest.mark.parametrize(("name", "content", "knows"), [
    ("chat_template.json", {"chat_template": "<tool_call>{{ tool_call.name }}"}, True),
    ("tokenizer_config.json", {"chat_template": [{"name": "tool_use", "template": "[TOOL_CALLS]"}]}, True),
    ("tokenizer_config.json", {"chat_template": "{{ messages }}"}, False),
    ("tokenizer_config.json", {"added_tokens": ["<tool_call>"]}, False),
    ("tokenizer_config.json", ["not an object"], False),
])
def test_the_template_of_a_model_says_what_it_knows(folder, name, content, knows) -> None:
    (folder / "plain" / name).write_text(json.dumps(content))
    assert tools.can_use_tools("plain") is knows
    assert tools.can_use_tools("../plain") is False


# --- What the page is told ---


@pytest.mark.ac("MLX-173:AC2")
@pytest.mark.ac("MLX-173:AC3")
def test_the_page_is_told_what_the_model_asks(page, talker, painter) -> None:
    answer = asks_for(
        ("nadir_instances_list", ""), ("nadir_instance_stop", json.dumps({"instance_id": painter.pk})),
        ("nadir_instance_start", "{broken"), ("made_up", "{}"),
    )
    with one_answer(answer):
        _status, events = send(page, talker, messages=HELLO, servers=["nadir"])
    reads, stops, starts, unknown = events[-1]["calls"]
    assert reads == {
        "id": "c0", "name": "nadir_instances_list", "arguments": "{}", "asks": False,
        "what": "List inference instances (id, alias, status, port, launch mode).",
    }
    assert stops["asks"]
    assert stops["about"] == "painter (port 11401)"
    assert "interrupt" in stops["warning"]
    assert starts["asks"]
    assert "about" not in starts
    assert unknown == {"id": "c3", "name": "made_up", "arguments": "{}", "asks": False}


@pytest.mark.ac("MLX-173:AC2")
def test_a_tool_that_says_nothing_of_itself_asks() -> None:
    assert tools.Usable(SimpleNamespace(annotations=None)).asks
    assert tools.Usable(SimpleNamespace(annotations=SimpleNamespace(readOnlyHint=None))).asks


# --- The agreement ---


@pytest.mark.ac("MLX-173:AC2")
@pytest.mark.parametrize("agreed", [None, False, "true", 1])
def test_a_change_never_runs_without_the_agreement(page, talker, painter, moves, agreed) -> None:
    status, result = run(page, talker, "nadir_instance_stop", {"instance_id": painter.pk}, agreed=agreed)
    assert status == 400
    assert "needs your agreement" in result["error"]
    assert moves == []


@pytest.mark.ac("MLX-173:AC2")
def test_a_change_runs_once_the_user_agrees(page, talker, painter, moves) -> None:
    status, result = run(page, talker, "nadir_instance_stop", {"instance_id": painter.pk}, agreed=True)
    assert status == 200
    assert "error" not in result
    assert moves == [("stop", painter.pk)]
    script = SCRIPT.read_text()
    assert "if (call.asks) {" in script
    assert "'The user refused this action. Do not try it again.'" in script


def test_a_tool_that_reads_runs_at_once(page, talker, painter) -> None:
    status, result = run(page, talker, "nadir_instances_list")
    assert status == 200
    assert "painter" in result["text"]


@pytest.mark.parametrize("question", [{"servers": []}, {"name": 3}, {"arguments": {}}])
def test_an_unexpected_action_is_refused(page, talker, question) -> None:
    status, result = run(page, talker, "nadir_instances_list", **question)
    assert status == 400
    assert "unexpected" in result["error"]


def test_a_message_that_is_not_json_is_refused(page) -> None:
    assert page.post(RUN, "{", content_type="application/json").status_code == 400


# --- The model leaves itself alone ---


@pytest.mark.ac("MLX-173:AC5")
@pytest.mark.parametrize("write", [int, str, float, lambda number: f" {number} "])
def test_a_model_cannot_stop_itself(page, talker, moves, write) -> None:
    _status, result = run(page, talker, "nadir_instance_stop", {"instance_id": write(talker.pk)}, agreed=True)
    assert "cannot stop or restart itself" in result["error"]
    assert moves == []


@pytest.mark.ac("MLX-173:AC5")
@pytest.mark.parametrize("name", ["nadir_options_set", "nadir_options_undo"])
def test_a_model_cannot_restart_itself(page, talker, monkeypatch, name) -> None:
    monkeypatch.setenv("NADIR_MCP_CAN_CHANGE_OPTIONS", "true")
    values = {"instance_id": talker.pk, "changes": {}, "restart": "yes"}
    assert "restart itself" in run(page, talker, name, values, agreed=True)[1]["error"]


@pytest.mark.ac("MLX-173:AC5")
def test_a_model_cannot_start_one_that_takes_its_memory(page, talker, moves, free_memory) -> None:
    asleep = make_model("painter", mode="IMAGE", port=11401, status="STOPPED")
    free_memory.free = 9
    _status, result = run(page, talker, "nadir_instance_start", {"instance_id": asleep.pk}, agreed=True)
    assert "could stop the model of this conversation" in result["error"]
    assert moves == []
    for free_memory.free in (10, None):
        assert "error" not in run(page, talker, "nadir_instance_start", {"instance_id": asleep.pk}, agreed=True)[1]
    assert moves == [("start", asleep.pk)] * 2


@pytest.mark.ac("MLX-173:AC5")
def test_a_restart_uses_the_memory_that_it_frees(painter, free_memory) -> None:
    free_memory.free = 0
    assert tools._memory_problem(painter) is None
    painter.status = "STOPPED"
    assert "needs about" in tools._memory_problem(painter)


# --- The limits ---


@pytest.mark.ac("MLX-173:AC4")
def test_the_model_must_answer_after_ten_actions(page, talker) -> None:
    with one_answer(asks_for(("nadir_memory_get", "{}"), ("nadir_memory_get", "{}"))) as asked:
        results = [
            send(page, talker, messages=turns(count), servers=["nadir"])[1][-1].get("calls", [])
            for count in (8, 9, 10, 12)
        ]
        again = [*turns(10), {"role": "assistant", "text": "Done"}, *HELLO]
        assert send(page, talker, messages=again, servers=["nadir"])[1][-1]["calls"]
    assert [len(calls) for calls in results] == [2, 1, 0, 0]
    assert ["tools" in json.loads(request.content) for request in asked] == [True, True, False, False, True]


@pytest.mark.ticket("MLX-178")
@pytest.mark.ac("MLX-178:AC1")
def test_the_page_knows_the_last_action(page, talker) -> None:
    with one_answer(asks_for(("nadir_memory_get", "{}"), ("nadir_memory_get", "{}"))):
        ends = [send(page, talker, messages=turns(count), servers=["nadir"])[1][-1] for count in (7, 8, 9)]
    assert [end["is_last"] for end in ends] == [False, True, True]
    assert 'data-most-calls="10"' in page.get("/playground/").content.decode()


@pytest.mark.ticket("MLX-178")
@pytest.mark.ac("MLX-178:AC2")
def test_the_model_can_act_again_when_the_user_continues(page, talker) -> None:
    again = [*turns(10), {"role": "user", "text": "Continue."}]
    with one_answer(asks_for(("nadir_memory_get", "{}"))) as asked:
        end = send(page, talker, messages=again, servers=["nadir"])[1][-1]
    assert len(end["calls"]) == 1
    assert not end["is_last"]
    assert "tools" in json.loads(asked[0].content)


@pytest.mark.ac("MLX-173:AC4")
def test_stop_ends_the_actions() -> None:
    script = SCRIPT.read_text()
    assert "return calls.length > 0 && !signal.aborted;" in script
    assert "if (signal.aborted) return stopped();" in script


# --- What the model reads again ---


@pytest.mark.ac("MLX-173:AC3")
def test_the_actions_stay_in_the_conversation(page, talker) -> None:
    call = {"id": "c", "name": "nadir_memory_get", "arguments": "{broken"}
    messages = [
        *HELLO, {"role": "assistant", "text": "I look.", "calls": [call]},
        {"role": "tool", "id": "c", "name": "nadir_memory_get", "text": "9 GB"},
        {"role": "assistant", "text": "9 GB."}, *HELLO,
    ]
    plain = make_model("plain", port=11402)
    with one_answer(asks_for()) as asked:
        send(page, talker, messages=messages)
        send(page, plain, messages=messages)
    knows, does_not = (json.loads(request.content)["messages"] for request in asked)
    assert knows[1:3] == [
        {"role": "assistant", "content": "I look.", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "nadir_memory_get", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c", "name": "nadir_memory_get", "content": "9 GB"},
    ]
    assert [message["content"] for message in does_not] == ["Hello", "I look.\n\n9 GB.", "Hello"]


@pytest.mark.parametrize("item", [
    {"role": "tool", "text": "x"}, {"role": "assistant", "calls": ["x"]}, {"role": "assistant", "calls": [{"id": "c"}]},
])
def test_a_wrong_action_in_the_conversation_is_refused(page, talker, item) -> None:
    status, events = send(page, talker, messages=[*HELLO, item])
    assert status == 400
    assert "unexpected" in events[0]["error"]


# --- Errors ---


@pytest.mark.ac("MLX-173:AC7")
@pytest.mark.parametrize(("name", "arguments", "reason"), [
    ("made_up", "{}", "no tool named made_up"),
    ("nadir_instance_get", "{broken", "cannot be read"),
    ("nadir_instance_get", "[]", "cannot be read"),
    ("nadir_instance_get", '{"instance_id": "abc"}', "valid integer"),
    ("nadir_instance_get", '{"instance_id": 99999}', "not found"),
    ("nadir_instance_get", '{"instance_id": 1e400}', "nstance"),
])
def test_an_error_of_a_tool_is_a_result_that_the_model_reads(page, talker, name, arguments, reason) -> None:
    response = page.post(RUN, {
        "model": talker.pk, "servers": ["nadir"], "name": name, "arguments": arguments,
    }, content_type="application/json")
    result = response.json()
    assert response.status_code == 200
    assert reason in result["error"]
    assert "errors.pydantic.dev" not in result["error"]
    assert result["text"]


def test_a_long_result_is_cut(page, talker, monkeypatch) -> None:
    monkeypatch.setattr(tools, "_LONGEST_RESULT", 30)
    assert run(page, talker, "nadir_instances_list")[1]["text"].endswith("… The rest is too long, and left out.")


# --- The options are kept ---


@pytest.mark.ac("MLX-173:AC1")
def test_the_choices_are_kept_for_each_user_and_shown(page, talker) -> None:
    html = page.get("/playground/").content.decode()
    user = get_user_model().objects.get(username="chief")
    assert f'data-user="{user.pk}"' in html
    assert 'id="chat-tools-used"' in html
    assert "Your options are kept." in html
    script = SCRIPT.read_text()
    # Before the page is first drawn, or the choices would not be seen.
    assert "    restoreOptions();\n    refresh();\n    showSkills();\n" in script
    assert "playgroundOptions(page.dataset.user, " in script
    assert "`nadir-playground-${user}`" in SCRIPT.with_name("playground_options.js").read_text()


# --- A tool that keeps failing (MLX-212) ---


GET, MEMORY = "nadir_options_get", "nadir_memory_get"


def step(name: str = GET, *, failed: bool = True, text: str = "not found") -> list[dict]:
    call = {"id": "c", "name": name, "arguments": "{}"}
    return [
        {"role": "assistant", "text": "", "calls": [call]},
        {"role": "tool", "id": "c", "name": name, "text": text, "failed": failed},
    ]


def asked_with(page, talker, *steps, answer=None) -> tuple[dict, list[dict]]:
    """The request that the model gets after these steps, and the events of the page."""
    items = HELLO + [item for one in steps for item in one]
    with one_answer(answer or asks_for()) as asked:
        _, events = send(page, talker, messages=items, servers=["nadir"])
    return json.loads(asked[0].content), events


def offered(request: dict) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools", [])}


CONTINUE = [{"role": "user", "text": "Continue.", "goes_on": True}]
NEXT = [{"role": "user", "text": "Another question"}]


@pytest.mark.ticket("MLX-212")
@pytest.mark.ac("MLX-212:AC1")
@pytest.mark.ac("MLX-212:AC3")
@pytest.mark.ac("MLX-212:AC4")
@pytest.mark.parametrize(("steps", "is_there"), [
    ([step()] * 2, True),
    ([step()] * 3, False),
    ([step()] * 5, False),
    ([step(), step(), step(failed=False), step(), step()], True),
    ([step(), step(MEMORY), step(), step(MEMORY, failed=False), step()], False),
    ([step()] * 3 + [CONTINUE], False),
    ([step()] * 3 + [NEXT], True),
    ([step(text="The user refused this action.", failed=False)] * 4, True),
])
def test_a_tool_that_fails_three_times_is_off_until_the_next_question(page, talker, steps, is_there) -> None:
    request, _ = asked_with(page, talker, *steps)
    assert (GET in offered(request)) is is_there
    assert MEMORY in offered(request)


@pytest.mark.ticket("MLX-212")
@pytest.mark.ac("MLX-212:AC2")
@pytest.mark.ac("MLX-212:AC6")
def test_the_model_is_told_once_and_the_words_stay(page, talker) -> None:
    request, _ = asked_with(page, talker, *[step()] * 4, NEXT)
    results = [message["content"] for message in request["messages"] if message["role"] == "tool"]
    assert [text == "not found" for text in results] == [True, True, False, True]
    assert "say what you cannot do" in results[2]
    before, _ = asked_with(page, talker, *[step()] * 4)
    assert request["messages"][:len(before["messages"])] == before["messages"]


@pytest.mark.ticket("MLX-212")
@pytest.mark.ac("MLX-212:AC1")
def test_the_page_does_not_run_a_tool_that_is_off(page, talker) -> None:
    calls = asks_for((GET, "{}"), (MEMORY, "{}"), ("unknown", "{}"))
    _, events = asked_with(page, talker, *[step()] * 3, answer=calls)
    assert [call.get("is_off") for call in events[-1]["calls"]] == [True, None, None]
