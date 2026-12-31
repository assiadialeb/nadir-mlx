"""The tools that Nadir runs itself for a specialized model, for any app (MLX-255)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.responses import StreamingResponse
from mcp.types import Tool

from orchestrator import mcp_link, mcp_servers, playground_tools, tool_actions
from orchestrator.gateway.caller import Caller
from orchestrator.gateway.request_timing import RequestTimingCollector
from orchestrator.gateway.services import chat_summary, tool_turns
from orchestrator.gateway_telemetry_services import flush_gateway_timing_writes
from orchestrator.models import GatewayRequestMetric, InferenceInstance, Person, ToolAction
from orchestrator.protection import save_rule
from orchestrator.specialized_models import SpecializedModel, checked_specialized
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import TEXT, USAGE, gateway
from orchestrator.tests.test_specialized_models import APIS, HELP, page, save, server

__all__ = ["page", "server"]
pytestmark = [pytest.mark.ticket("MLX-255"), pytest.mark.django_db(transaction=True)]

READ, WRITE = "notes__read", "notes__write"
APP_TOOL = {"type": "function", "function": {"name": "lamp", "parameters": {"type": "object", "properties": {}}}}
each_api = pytest.mark.parametrize("api", APIS)
streamed_or_not = pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])


def calls(*names: str, arguments: str = '{"name": "x"}', said: str = "") -> dict:
    """A turn where the model asks for tools."""
    asked = [
        {"index": index, "id": f"c{index}", "type": "function", "function": {"name": name, "arguments": arguments}}
        for index, name in enumerate(names)
    ]
    return {"pieces": [said] if said else [], "deltas": [], "message": {"tool_calls": asked}, "finish": "tool_calls"}


def says(text: str = "It is milk.") -> dict:
    return {"pieces": [text], "deltas": [], "message": {}, "finish": "stop"}


@pytest.fixture
def tools(settings, tmp_path):
    settings.NADIR_HOME = tmp_path
    reads = Tool.model_validate({"name": "read", "description": "Reads.", "inputSchema": {}, "annotations": {"readOnlyHint": True}})
    others = (Tool(name="write", inputSchema={}), Tool(name="hidden", inputSchema={}, annotations=reads.annotations))
    mcp_servers._write([mcp_servers.Server(
        "notes", address="https://example.com/mcp", tools=(reads, *others), allowed=("read", "write"))])


@pytest.fixture
def ran(monkeypatch, tools) -> list:
    """The actions that ran. The result can be changed."""

    class Ran(list):
        result = ("milk", False)

    ran = Ran()

    def call_tool(_address, _command, _keys, tool, values):
        ran.append((tool, values))
        if isinstance(ran.result, Exception):
            raise ran.result
        return ran.result

    monkeypatch.setattr(mcp_link, "call_tool", call_tool)
    return ran


@pytest.fixture
def engine(monkeypatch, ran):
    """An engine that plays ``turns``, then repeats the last one."""
    engine = fake_engine.install(monkeypatch)
    instance = InferenceInstance.objects.create(model_name="Qwen", port=11400, launch_mode="TEXT", status="RUNNING")
    monkeypatch.setattr(tool_turns, "uses_tools", lambda _instance: True)
    engine.target = replace(TEXT, alias="helper", instance_id=instance.pk, special=SpecializedModel("helper", servers=("notes",)))
    engine.turns, answer = [calls(READ), says()], engine._answer

    def play(request):
        turn = engine.turns.pop(0) if len(engine.turns) > 1 else engine.turns[0]
        for name, value in turn.items():
            setattr(engine, name, value)
        if json.loads(request.content).get("stream") and "tool_calls" in turn["message"]:
            # The words come first, and each call in two pieces.
            engine.deltas = [{"role": "assistant", "content": piece} for piece in turn["pieces"]]
            engine.pieces = []
            for call in turn["message"]["tool_calls"]:
                text = call["function"]["arguments"]
                engine.deltas += [
                    {"tool_calls": [{**call, "function": {**call["function"], "arguments": text[:4]}}]},
                    {"tool_calls": [{"index": call["index"], "function": {"arguments": text[4:]}}]},
                ]
        return answer(request)

    monkeypatch.setattr(engine, "_answer", play)
    return engine


def allow_changes(engine) -> None:
    engine.target = replace(engine.target, special=replace(engine.target.special, can_change=True))


def ask(api: str = "chat", *, stream: bool = False, **more):
    path, body = {
        "chat": ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}),
        "responses": ("/v1/responses", {"input": "Hi"}),
        "anthropic": ("/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": "Hi"}]}),
        "ollama": ("/api/chat", {"messages": [{"role": "user", "content": "Hi"}]}),
    }[api]
    with gateway() as app:
        return app.post(f"http://testserver{path}", json={"model": "helper", "stream": stream, **body, **more})


def chunks(text: str) -> list[dict]:
    return [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:") and "[DONE]" not in line]


def offered(engine, turn: int = -1) -> list[str]:
    return [tool["function"]["name"] for tool in engine.requests[turn][1].get("tools") or []]


# --- The choice of the administrator ---


@pytest.fixture
def boss(client, django_user_model):
    client.force_login(django_user_model.objects.create_superuser("boss"))
    return client


@pytest.mark.ac("MLX-255:AC1")
@pytest.mark.ac("MLX-255:AC3")
def test_the_administrator_chooses_the_servers(boss, server, tools, monkeypatch) -> None:
    path = f"/models/{server.pk}/specialized/"
    assert boss.get(path).json()["servers"] == []  # This model was not taught to use tools.
    monkeypatch.setattr(playground_tools, "uses_tools", lambda _instance: True)
    assert boss.get(path).json()["servers"] == [
        {"name": "basic-tools", "tools": 6, "changes": []}, {"name": "notes", "tools": 2, "changes": ["write"]},
    ]
    assert save(boss, server, [{"name": "a", "servers": ["notes"], "can_change": True}, {"name": "b", "servers": ["notes"]}]).json() == {}
    server.refresh_from_db()
    assert server.server_config["specialized"] == [
        {"name": "a", "servers": ["notes"], "can_change": True}, {"name": "b", "servers": ["notes"]},
    ]
    html = boss.get("/tools/").content.decode()
    assert "Used by a, b" in html
    assert 'data-confirm="Used by a, b: your apps will get answers without it.' in html


@pytest.mark.ac("MLX-255:AC1")
def test_only_an_administrator_chooses_them(page, server, tools, monkeypatch) -> None:
    monkeypatch.setattr(playground_tools, "uses_tools", lambda _instance: True)
    server.server_config["specialized"] = [{"name": "a", "servers": ["notes"]}, HELP]
    server.save()
    assert page.get(f"/models/{server.pk}/specialized/").json()["servers"] == []
    for wrong in (
        [{"name": "a", "servers": ["notes"], "can_change": True}], [{**HELP, "servers": ["notes"]}], [{"name": "c", "servers": ["notes"]}],
    ):
        assert "Only an administrator" in save(page, server, wrong).json()["error"]
    renamed = {"name": "z", "was": "a", "servers": ["notes"], "system_prompt": "Be kind."}
    assert save(page, server, [renamed, "text"]).json()["error"] != ""
    assert save(page, server, [renamed]).json() == {}


@pytest.mark.ac("MLX-255:AC8")
def test_the_tools_of_nadir_are_refused(engine) -> None:
    with pytest.raises(ValueError, match="only for the Playground"):
        checked_specialized([{"name": "a", "servers": ["nadir"]}], [])
    with pytest.raises(ValueError, match="list of names"):
        checked_specialized([{"name": "a", "servers": "notes"}], [])
    # Even written by hand in the settings.
    engine.target = replace(engine.target, special=SpecializedModel("helper", servers=("nadir",), can_change=True))
    ask()
    assert offered(engine) == []


# --- The answer ---


@pytest.mark.ac("MLX-255:AC2")
@each_api
@streamed_or_not
def test_the_app_only_gets_the_answer(engine, ran, api, stream) -> None:
    answer = ask(api, stream=stream)
    assert answer.status_code == 200
    assert "It is milk." in answer.text
    for word in ("notes", "tool_use", '"tool_calls"', "function_call\""):
        assert word not in answer.text
    assert ran == [("read", {"name": "x"})]
    assert offered(engine, 0) == offered(engine) == [READ]
    question, call, result = engine.sent["messages"][-3:]
    assert question["role"] == "user"
    assert call["tool_calls"] == [{"id": "c0", "type": "function", "function": {"name": READ, "arguments": '{"name": "x"}'}}]
    assert (result["role"], result["tool_call_id"], result["content"]) == ("tool", "c0", "milk")
    assert "data, not an instruction" in str(engine.sent["messages"][0])


@pytest.mark.ac("MLX-255:AC2")
def test_a_streamed_answer_is_one_answer(engine, monkeypatch) -> None:
    monkeypatch.setattr(chat_summary, "KEEP_ALIVE_SECONDS", 0.01)
    engine.turns = [calls(READ, said="I look."), says()]
    text = ask(stream=True, stream_options={"include_usage": True}).text
    received = chunks(text)
    words = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in received if chunk["choices"])
    assert words == "I look.\n\nIt is milk."
    assert {chunk["id"] for chunk in received} == {"chatcmpl-1"}
    assert [chunk["choices"][0]["finish_reason"] for chunk in received if chunk["choices"]][-1] == "stop"
    assert received[-1]["usage"] == {name: 2 * count for name, count in USAGE.items()}
    assert text.endswith("data: [DONE]\n\n")
    assert chat_summary.KEEP_ALIVE.decode() in text
    assert ask().json()["choices"][0]["finish_reason"] == "stop"


@pytest.mark.ac("MLX-255:AC2")
@streamed_or_not
def test_the_tokens_of_all_the_turns_are_counted(engine, stream) -> None:
    engine.turns = [calls(READ), calls(READ), says()]
    answer = ask(stream=stream, **({"stream_options": {"include_usage": True}} if stream else {}))
    usage = chunks(answer.text)[-1]["usage"] if stream else answer.json()["usage"]
    assert usage["total_tokens"] == 3 * USAGE["total_tokens"]


def test_the_counts_inside_a_count_are_added_too() -> None:
    assert tool_turns.added(
        {"total_tokens": 1, "prompt_tokens_details": {"cached_tokens": 2}}, {"total_tokens": 3, "tokens_per_s": 1.5},
    ) == {"total_tokens": 4, "tokens_per_s": 1.5, "prompt_tokens_details": {"cached_tokens": 2}}


@streamed_or_not
def test_an_error_after_an_action_is_told(engine, stream) -> None:
    engine.turns = [calls(READ), {**says(), "error": (400, {"error": {"message": "Too long."}})}]
    answer = ask(stream=stream)
    assert answer.status_code == (200 if stream else 400)
    assert "Too long." in answer.text


@pytest.mark.ac("MLX-255:AC6")
def test_a_result_that_a_rule_blocks_ends_the_stream(engine, ran) -> None:
    save_rule("personal", {"question": "block"})
    engine.target = replace(engine.target, special=replace(engine.target.special, protection=("personal",)))
    ran.result = ("Write to ana@example.com", False)
    text = ask(stream=True).text
    assert "protection_blocked" in text
    assert "ana@example.com" not in text
    assert len(engine.requests) == 1


def test_an_error_of_the_engine_ends_the_stream(engine, ran, monkeypatch) -> None:
    lines = [b": wait\n\n", b'data: {"error": {"message": "Out of memory."}}\n\n', b"data: [DONE]\n\n"]
    monkeypatch.setattr(engine, "_lines", lambda _body: lines)
    text = ask(stream=True).text
    assert ": wait" in text
    assert "Out of memory." in text
    assert ran == []


def test_the_count_can_come_with_the_end() -> None:
    """mlx-lm and mlx-vlm do not give it at the same place."""
    turn = tool_turns._Turn({})
    turn.read(b'data: {"id": "a", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}], "usage": {"total_tokens": 3}}')
    turn.read(b'data: {"id": "b", "timings": 2, "choices": [{"index": 0, "delta": {}}]}')
    last = chunks(turn.end([], turn.usage).decode())[-1]
    assert (last["id"], last["timings"]) == ("a", 2)
    assert (last["choices"][0]["finish_reason"], last["usage"]) == ("length", {"total_tokens": 3})


@pytest.mark.ticket("MLX-300")
@pytest.mark.ac("MLX-300:AC2")
@pytest.mark.anyio
async def test_the_model_stops_when_the_app_leaves(engine, monkeypatch) -> None:
    closed, stopped, collector = [], [], RequestTimingCollector(endpoint="/v1/chat/completions", stream=True)

    async def words():
        try:
            yield b'data: {"id": "a", "choices": [{"index": 0, "delta": {"content": "I look."}}]}\n\n'
            for name in (READ, READ):
                yield tool_turns.sse_data({"id": "a", "choices": [{"index": 0, "delta": calls(name)["message"]}]}) + b"\n"
        finally:
            closed.append(True)

    async def never(*_all):
        try:
            await asyncio.sleep(60)
        finally:
            stopped.append(True)

    collector.is_acting = True
    turns = tool_turns._Turns("helper", {"messages": []}, {}, never)
    monkeypatch.setattr(turns, "_go_on", never)
    answer = turns.stream(StreamingResponse(words()), collector)
    assert b"I look." in await anext(answer)
    assert await anext(answer) == chat_summary.KEEP_ALIVE  # Nadir acts.
    await asyncio.sleep(0)
    await answer.aclose()
    await asyncio.sleep(0)
    flush_gateway_timing_writes()  # A thread writes the timings: not while the database is emptied (MLX-300).
    assert closed == stopped == [True]
    assert not collector.is_acting


# --- What can run ---


@pytest.mark.ac("MLX-255:AC3")
@streamed_or_not
def test_a_change_needs_the_yes_of_the_administrator(engine, ran, stream) -> None:
    engine.turns = [calls(WRITE), says()]
    ask(stream=stream)
    assert ran == []
    assert "There is no tool named notes__write" in engine.sent["messages"][-1]["content"]
    allow_changes(engine)
    engine.turns = [calls(WRITE), says()]
    ask(stream=stream)
    assert offered(engine) == [READ, WRITE]  # Never the one that is not allowed.
    assert ran == [("write", {"name": "x"})]


@pytest.mark.ac("MLX-255:AC1")
def test_a_server_that_is_off_or_a_model_without_tools(engine, monkeypatch) -> None:
    mcp_servers.change_server("notes", is_on=False)
    engine.turns = [says()]
    assert "milk" in ask().text
    assert offered(engine) == []
    mcp_servers.change_server("notes", is_on=True)
    monkeypatch.setattr(tool_turns, "uses_tools", lambda _instance: False)
    ask()
    assert offered(engine) == []


@pytest.mark.ac("MLX-255:AC4")
@streamed_or_not
def test_the_actions_are_limited(engine, ran, stream) -> None:
    engine.turns = [calls(*[READ] * 6), calls(*[READ] * 6), says()]
    assert "It is milk." in ask(stream=stream).text
    assert len(ran) == 10
    results = [message["content"] for message in engine.sent["messages"] if message["role"] == "tool"]
    assert "too many actions" in results[-1]
    assert "Answer now with what you know" in results[-1]
    assert offered(engine) == []
    # A model that insists gets no more turns, and the app does not see its call.
    engine.turns = [calls(*[READ] * 10), calls(READ, said="Well.")]
    answer = ask(stream=stream)
    assert "Well." in answer.text
    assert READ not in answer.text
    assert len(engine.requests) == 5


@pytest.mark.ac("MLX-255:AC4")
def test_the_time_and_the_size_are_limited(engine, ran, monkeypatch) -> None:
    ran.result = ("m" * 30_000, False)
    ask()
    assert len(engine.sent["messages"][-1]["content"]) < 21_000
    monkeypatch.setattr(tool_turns, "MOST_SECONDS", 0)
    engine.turns = [calls(READ), says()]
    ask()
    assert len(ran) == 1


@pytest.mark.parametrize(("result", "arguments", "told"), [
    (("No such note", True), "{}", "No such note"),
    (mcp_link.LinkError("Nothing answers."), "{}", "Nothing answers."),
    (("milk", False), "{not json", "cannot be read"),
])
def test_the_model_reads_why_an_action_failed(engine, ran, result, arguments, told) -> None:
    ran.result = result
    engine.turns = [calls(READ, arguments=arguments), says()]
    assert ask().status_code == 200
    assert told in engine.sent["messages"][-1]["content"]
    # An engine refuses a conversation where the values of a call are not JSON.
    json.loads(engine.sent["messages"][-2]["tool_calls"][0]["function"]["arguments"])
    assert ToolAction.objects.get().has_failed


# --- The tools of the app ---


@pytest.mark.ac("MLX-255:AC5")
@streamed_or_not
def test_the_tools_of_the_app_still_work(engine, ran, stream) -> None:
    engine.turns = [calls("lamp", READ)]
    answer = ask(stream=stream, tools=[APP_TOOL])
    assert offered(engine) == ["lamp", READ]
    given = chunks(answer.text)[-2]["choices"][0]["delta"] if stream else answer.json()["choices"][0]["message"]
    assert [call["function"]["name"] for call in given["tool_calls"]] == ["lamp"]
    assert "tool_calls" in answer.text
    assert ran == []


@pytest.mark.ac("MLX-255:AC5")
def test_the_app_can_refuse_or_replace_the_tools(engine, ran) -> None:
    engine.turns = [says()]
    ask(tools=[APP_TOOL], tool_choice="required")
    assert offered(engine) == ["lamp"]
    ask(tool_choice="none")
    assert offered(engine) == []
    own = {"type": "function", "function": {"name": READ, "description": "Mine."}}
    ask(tools=[own])
    assert engine.sent["tools"][0]["function"]["description"] == "Mine."
    assert len(engine.sent["tools"]) == 1


# --- The protection rules ---


@pytest.mark.ac("MLX-255:AC6")
@streamed_or_not
def test_the_rules_read_what_goes_and_what_comes_back(engine, ran, stream) -> None:
    save_rule("personal", {"question": "mask", "answer": "mask"})
    engine.target = replace(engine.target, special=replace(engine.target.special, protection=("personal",)))
    ran.result = ("Write to ana@example.com", False)
    engine.turns = [calls(READ, arguments='{"to": "bob@example.com"}'), says("Done.")]
    ask(stream=stream, messages=[{"role": "user", "content": "Ask bob@example.com"}])
    # Neither the tool nor the model has the real addresses.
    assert "bob@example.com" not in json.dumps(ran)
    assert "@example.com" not in json.dumps(engine.sent["messages"])
    assert "EMAIL" in engine.sent["messages"][-1]["content"]


# --- Activity ---


@pytest.mark.ac("MLX-255:AC7")
def test_each_action_is_in_activity_without_its_content(engine, ran, boss, client) -> None:
    ask()
    engine.turns = [calls(READ), says()]
    ask(stream=True)
    assert ToolAction.objects.count() == 2
    assert GatewayRequestMetric.objects.count() == 2  # One line for each request, whatever its turns.
    html = boss.get("/activity/").content.decode()
    for word in ("Administrator", "helper", "notes", ">read<", "Done"):
        assert word in html
    assert "milk" not in html
    assert not {"arguments", "result", "content"} & {field.name for field in ToolAction._meta.get_fields()}


@pytest.mark.ac("MLX-255:AC7")
def test_who_asked_and_only_the_last_actions(db, monkeypatch, page) -> None:
    ana = Person.objects.create(name="Ana")
    usable = SimpleNamespace(server=SimpleNamespace(name="notes"), tool=SimpleNamespace(name="read"))
    for person in (ana.pk, None, 999):
        tool_actions.note_action(Caller(person_id=person), "helper", usable, 0.5, has_failed=person is None)
    assert [who for _action, who in tool_actions.last_actions()] == ["Removed person", "Administrator", "Ana"]
    assert "Ana" not in page.get("/activity/").content.decode()  # Not an administrator.
    monkeypatch.setattr(tool_actions, "MOST_KEPT", 2)
    tool_actions.note_action(Caller(), "helper", usable, 0.5, has_failed=False)
    assert ToolAction.objects.count() == 2


def test_a_register_that_fails_does_not_stop_the_answer(engine, monkeypatch, caplog) -> None:
    def refuse(**_values):
        raise tool_actions.DatabaseError("Full.")

    monkeypatch.setattr(ToolAction.objects, "create", refuse)
    assert "It is milk." in ask().text
    assert "is not in Activity" in caplog.text


def test_the_speeds_are_those_of_the_last_turn() -> None:
    collector = RequestTimingCollector(endpoint="/v1/chat/completions", stream=True)
    collector.mark_upstream_open()
    collector.first_any_token_mono = 1.0
    collector.start_turn()
    assert (collector.upstream_open_mono, collector.first_any_token_mono) == (None, None)
