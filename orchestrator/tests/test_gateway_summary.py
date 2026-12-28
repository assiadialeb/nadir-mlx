"""The summary of long conversations in the gateway: the same for the four APIs, streamed or not (MLX-213)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator.conversation_summary import is_summary
from orchestrator.gateway.app import create_app
from orchestrator.gateway.caller import Caller
from orchestrator.gateway.identity import Identity
from orchestrator.gateway.request_timing import RequestTimingCollector
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.gateway.selectors import build_route_snapshot_from_db
from orchestrator.gateway.services import chat_summary
from orchestrator.gateway.services.chat_summary import _Memory, ruler
from orchestrator.instance_changes import change_specialized
from orchestrator.models import GatewayRequestMetric, InferenceInstance
from orchestrator.monitoring import NAMES, choose_who, saved_connection
from orchestrator.monitoring_names import choose_texts
from orchestrator.protection import save_rule
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.specialized_models import SpecializedModel, checked_specialized
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import TEXT
from orchestrator.tests.monitoring_tool import attributes, connect, install_tool

pytestmark = pytest.mark.ticket("MLX-213")

HEADER = "x-nadir-summary"
LIMIT = 1000
SUMMARY = "Paul lives in Nice. He likes red. The file is trip.txt."
ON = replace(TEXT, summarize=True)
CALL = {"name": "weather", "arguments": '{"city":"Nice"}'}
TOOL = {"type": "function", "function": {"name": "weather", "description": "Weather", "parameters": {"type": "object"}}}


def filler(number: int) -> str:
    return " ".join([f"word{number}"] * 50)


def talk(exchanges: int = 10) -> list[tuple[str, str]]:
    """Who speaks, and what they say. The second and the last exchanges use a tool."""
    said = []
    for number in range(exchanges):
        said.append(("user", f"question{number} {filler(number)}"))
        if number in (1, exchanges - 1):
            said += [("call", str(number)), ("result", f"sun{number}")]
        said.append(("assistant", f"answer{number} {filler(number)}"))
    return [*said, ("user", "And now?")]


Said = list[tuple[str, str]]


def as_chat(said: Said) -> dict[str, Any]:
    kinds: dict[str, Callable[[str], dict[str, Any]]] = {
        "user": lambda text: {"role": "user", "content": text},
        "assistant": lambda text: {"role": "assistant", "content": text},
        "call": lambda number: {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{number}", "type": "function", "function": CALL}]},
        "result": lambda text: {"role": "tool", "tool_call_id": f"call_{text[3:]}", "content": text},
    }
    return {"messages": [{"role": "system", "content": "Be brief."}, *(kinds[kind](text) for kind, text in said)], "tools": [TOOL]}


def as_responses(said: Said) -> dict[str, Any]:
    kinds: dict[str, Callable[[str], dict[str, Any]]] = {
        "user": lambda text: {"role": "user", "content": text},
        "assistant": lambda text: {"role": "assistant", "content": text},
        "call": lambda number: {"type": "function_call", "call_id": f"call_{number}", **CALL},
        "result": lambda text: {"type": "function_call_output", "call_id": f"call_{text[3:]}", "output": text},
    }
    return {"instructions": "Be brief.", "input": [kinds[kind](text) for kind, text in said],
            "tools": [{"type": "function", **TOOL["function"]}]}


def as_anthropic(said: Said) -> dict[str, Any]:
    kinds: dict[str, Callable[[str], dict[str, Any]]] = {
        "user": lambda text: {"role": "user", "content": text},
        "assistant": lambda text: {"role": "assistant", "content": text},
        "call": lambda number: {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"call_{number}", "name": "weather", "input": {"city": "Nice"}}]},
        "result": lambda text: {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"call_{text[3:]}", "content": text}]},
    }
    return {"system": "Be brief.", "max_tokens": 50, "messages": [kinds[kind](text) for kind, text in said],
            "tools": [{"name": "weather", "description": "Weather", "input_schema": {"type": "object"}}]}


def as_ollama(said: Said) -> dict[str, Any]:
    kinds: dict[str, Callable[[str], dict[str, Any]]] = {
        "user": lambda text: {"role": "user", "content": text},
        "assistant": lambda text: {"role": "assistant", "content": text},
        "call": lambda _number: {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "weather", "arguments": {"city": "Nice"}}}]},
        "result": lambda text: {"role": "tool", "tool_name": "weather", "content": text},
    }
    return {"messages": [{"role": "system", "content": "Be brief."}, *(kinds[kind](text) for kind, text in said)], "tools": [TOOL]}


APIS: dict[str, tuple[str, Callable[[Said], dict[str, Any]]]] = {
    "chat": ("/v1/chat/completions", as_chat),
    "responses": ("/v1/responses", as_responses),
    "anthropic": ("/v1/messages", as_anthropic),
    "ollama": ("/api/chat", as_ollama),
}
each_api = pytest.mark.parametrize("api", APIS)
streamed_or_not = pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])


class Engine(fake_engine.FakeEngine):
    """It also writes summaries."""

    def __init__(self) -> None:
        super().__init__()
        self.target = ON
        self.summary, self.summary_finish, self.seconds = SUMMARY, "stop", 0.0
        self.summary_error: int | None = None
        self.questions: list[str] = []
        self.raw: list[bytes] = []
        self.left = False

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._reply))

    async def _reply(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if not str(body["messages"][-1]["content"]).startswith("<conversation>"):
            self.raw.append(request.content)
            return self._answer(request)
        assert [message["role"] for message in body["messages"]] == ["user"]
        assert "tools" not in body
        self.questions.append(body["messages"][0]["content"])
        try:
            await asyncio.sleep(self.seconds)
        except asyncio.CancelledError:
            self.left = True
            raise
        if self.summary_error:
            return httpx.Response(self.summary_error, json={"error": "SECRET of the user"})
        message = {"role": "assistant", "content": self.summary}
        return httpx.Response(200, json={
            "choices": [{"index": 0, "message": message, "finish_reason": self.summary_finish}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 40},
        })


@pytest.fixture(autouse=True)
def engine(monkeypatch, settings, tmp_path):
    settings.NADIR_HOME = str(tmp_path)
    settings.NADIR_GATEWAY_TELEMETRY_ENABLED = True
    monkeypatch.setattr(fake_engine, "FakeEngine", Engine)
    monkeypatch.setattr(chat_summary, "ruler", lambda _id: (lambda text: len(text.split()), LIMIT))
    chat_summary._memory.clear()
    yield fake_engine.install(monkeypatch)
    chat_summary._memory.clear()


@pytest.fixture(autouse=True)
def notes(monkeypatch) -> list:
    """What Activity receives."""
    kept: list = []
    monkeypatch.setattr("orchestrator.gateway_telemetry_services.schedule_gateway_request_timing", kept.append)
    return kept


def ask(api: str = "chat", said: Said | None = None, *, stream: bool = False, **more: Any) -> httpx.Response:
    path, write = APIS[api]
    body = {"model": "demo", "stream": stream, **write(talk() if said is None else said), **more}
    return TestClient(create_app(), raise_server_exceptions=False).post(path, json=body)


def sent_texts(engine: Engine) -> str:
    return json.dumps(engine.sent["messages"])


# AC1: off, and on for one name


@pytest.mark.ac("MLX-213:AC1")
@each_api
@streamed_or_not
def test_off_the_request_is_the_same_as_without_this_feature(engine, monkeypatch, api, stream) -> None:
    def never(*_given: Any) -> None:
        raise AssertionError("the summary was used")

    engine.target = TEXT
    monkeypatch.setattr("orchestrator.gateway.services.protected_chat.ask_with_summary", never)
    answer = ask(api, stream=stream)
    assert answer.status_code == 200
    assert HEADER not in answer.headers
    assert engine.questions == []
    if api != "chat":
        return
    # Byte for byte: only the name of the model changes, and the count of tokens that Activity shows.
    expected = {"model": "default_model", "stream": stream, **as_chat(talk())}
    if stream:
        expected["stream_options"] = {"include_usage": True}
    assert engine.raw == [json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode()]


@pytest.mark.ac("MLX-213:AC1")
@each_api
@streamed_or_not
def test_on_a_short_conversation_is_sent_as_it_is(engine, api, stream) -> None:
    said = talk(4)
    engine.target = TEXT
    ask(api, said, stream=stream)
    engine.target = ON
    answer = ask(api, said, stream=stream)
    assert engine.raw[0] == engine.raw[1]
    assert HEADER not in answer.headers
    assert engine.questions == []


@pytest.fixture()
def server(db, settings, tmp_path) -> InferenceInstance:
    settings.MODELS_DIR = str(tmp_path)
    config = {"model_id": "qwen", "specialized": [
        {"name": "qwen-long", "summarize": True}, {"name": "cold", "temperature": 0, "summarize": False},
    ]}
    return InferenceInstance.objects.create(
        model_name="Qwen", port=11400, launch_mode="TEXT", status="RUNNING",
        server_config=validate_and_normalize_server_config("TEXT", config, "Qwen"))


def names_that_summarize(_server: InferenceInstance) -> set[str]:
    return {name for name, target in build_route_snapshot_from_db().running_targets.items() if target.summarizes}


@pytest.mark.ac("MLX-213:AC1")
def test_each_name_has_its_choice(server) -> None:
    assert names_that_summarize(server) == {"qwen-long"}
    server.server_config = validate_and_normalize_server_config("TEXT", {**server.server_config, "summarize": True}, "Qwen")
    server.save()
    assert names_that_summarize(server) == {"qwen", "qwen-long"}
    assert validate_and_normalize_server_config("TEXT", {}, "Qwen")["summarize"] is False


@pytest.mark.ac("MLX-213:AC1")
def test_the_window_of_the_specialized_models_saves_the_choice(server, client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("u"))
    items = client.get(f"/models/{server.pk}/specialized/").json()["items"]
    assert items == [{"name": "qwen-long", "summarize": True}, {"name": "cold", "temperature": 0}]
    change_specialized(server, [{**items[0], "summarize": False, "reasoning": "on"}, {**items[1], "summarize": True}])
    assert names_that_summarize(server) == {"cold"}
    assert 'name="summarize"' in client.get("/servers/").content.decode()


def test_a_name_with_only_this_choice_is_accepted() -> None:
    assert checked_specialized([{"name": "a", "summarize": True}], []) == [{"name": "a", "summarize": True}]
    with pytest.raises(ValueError, match="choose a setting"):
        checked_specialized([{"name": "a", "summarize": False}], [])


# AC2, AC3: what the model receives


@pytest.mark.ac("MLX-213:AC2")
@pytest.mark.ac("MLX-213:AC3")
@pytest.mark.ac("MLX-213:AC5")
@each_api
@streamed_or_not
def test_a_summary_replaces_the_former_messages(engine, notes, api, stream) -> None:
    answer = ask(api, stream=stream)
    assert answer.status_code == 200
    assert "Hello" in answer.text
    assert answer.headers[HEADER] == "written"
    messages = engine.sent["messages"]
    assert messages[0] == {"role": "system", "content": "Be brief."}
    assert is_summary(messages[1])
    assert SUMMARY in messages[1]["content"]
    assert [is_summary(message) for message in messages].count(True) == 1
    assert messages[-1] == {"role": "user", "content": "And now?"}
    # The last exchanges stay, a call with its result.
    roles = [message["role"] for message in messages[2:]]
    assert roles[0] == "user"
    assert roles.count("tool") == sum(bool(message.get("tool_calls")) for message in messages) == 1
    assert "sun9" in sent_texts(engine)
    assert "question0" not in sent_texts(engine)
    assert engine.sent["tools"]
    # The model read the call and the result as a text.
    assert "sun1" in engine.questions[0]
    assert "uses the tool weather" in engine.questions[0]
    assert "Be brief." not in engine.questions[0]
    # The words of the summary are not in the answer.
    assert "trip.txt" not in answer.text
    assert notes[-1].protection == ("summary:written:900:40:0",)
    assert len(notes) == 1


@pytest.mark.ac("MLX-213:AC2")
def test_the_instructions_of_the_name_and_the_tools_count(engine) -> None:
    said = talk(6)
    ask(said=said)
    assert engine.questions == []
    special = SpecializedModel("demo", system_prompt="PRIVATE " * 150, summarize=True)
    engine.target = replace(TEXT, special=special)
    answer = ask(said=said)
    assert answer.headers[HEADER] == "written"
    # They reach the model, not the summary.
    assert "PRIVATE" in sent_texts(engine)
    assert "PRIVATE" not in engine.questions[0]
    assert "PRIVATE" not in answer.text


@pytest.mark.ac("MLX-213:AC2")
def test_one_long_question_is_left_alone(engine) -> None:
    answer = ask(said=[("user", "word " * 900)])
    assert answer.status_code == 200
    assert engine.questions == []
    assert HEADER not in answer.headers


def test_a_very_short_conversation_is_not_even_counted(engine, monkeypatch) -> None:
    def never(_text: str) -> int:
        raise AssertionError("counted")

    monkeypatch.setattr(chat_summary, "ruler", lambda _id: (never, LIMIT))
    monkeypatch.setattr(chat_summary.logger, "warning", never)
    assert ask(said=[("user", "Hi")]).status_code == 200


def test_without_a_known_limit_nothing_changes(engine, monkeypatch) -> None:
    monkeypatch.setattr(chat_summary, "ruler", lambda _id: (len, None))
    assert HEADER not in ask().headers
    assert engine.questions == []


# AC4: one summary for several messages


@pytest.mark.ac("MLX-213:AC4")
@each_api
def test_the_summary_is_used_again(engine, notes, api) -> None:
    said = talk()
    ask(api, said)
    said += [("assistant", "Rain."), ("user", "Thanks.")]
    answer = ask(api, said)
    assert len(engine.questions) == 1
    assert answer.headers[HEADER] == "reused"
    assert SUMMARY in sent_texts(engine)
    assert "question0" not in sent_texts(engine)
    assert "Rain." in sent_texts(engine)
    assert notes[-1].protection == ("summary:reused",)


@pytest.mark.ac("MLX-213:AC4")
def test_a_new_summary_when_the_limit_is_near_again(engine) -> None:
    said = talk()
    ask(said=said)
    engine.summary = "Second summary: Paul, Nice, red, trip.txt, and more."
    said += [("assistant", "Rain.")]
    for number in range(20, 26):
        said += [("user", f"question{number} {filler(number)}"), ("assistant", f"answer{number} {filler(number)}")]
    said += [("user", "And then?")]
    assert ask(said=said).headers[HEADER] == "written"
    assert len(engine.questions) == 2
    # It is made from the first one, not from all the messages again.
    assert f"Earlier summary: {SUMMARY}" in engine.questions[1]
    assert "question0" not in engine.questions[1]
    assert "Second summary" in sent_texts(engine)
    assert "question9" not in sent_texts(engine)
    assert "question25" in sent_texts(engine)
    # And it is found again, in place of the first one.
    said += [("assistant", "Snow."), ("user", "Thanks.")]
    assert ask(said=said).headers[HEADER] == "reused"
    assert "Second summary" in sent_texts(engine)
    assert "Snow." in sent_texts(engine)


@pytest.mark.ac("MLX-213:AC4")
def test_a_changed_former_message_needs_a_new_summary(engine) -> None:
    ask()
    ask(said=[("user", "Another start."), *talk()[1:]])
    assert len(engine.questions) == 2


@pytest.mark.ac("MLX-213:AC4")
def test_the_names_of_the_calls_do_not_matter(engine) -> None:
    body = as_chat(talk())
    ask()
    for message in body["messages"]:
        for call in message.get("tool_calls", []):
            call["id"] = f"new_{call['id']}"
        if "tool_call_id" in message:
            message["tool_call_id"] = f"new_{message['tool_call_id']}"
    assert ask(messages=body["messages"]).headers[HEADER] == "reused"


def test_the_memory_is_small_and_forgets(monkeypatch) -> None:
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)

    async def use() -> None:
        nonlocal now
        memory = _Memory()
        for number in range(chat_summary.MOST_KEPT + 1):
            memory.keep(("me", str(number)), f"summary {number}")
        assert len(memory) == chat_summary.MOST_KEPT
        assert memory.longest(("me",), ["0"]) is None
        now += chat_summary.KEPT_SECONDS - 1
        assert memory.longest(("me",), ["1", "2", "unknown"]) == ("summary 2", 2)
        now += 2
        memory.forget_old()
        assert len(memory) == 1
        assert memory.longest(("me",), ["2"]) == ("summary 2", 1)

    asyncio.run(use())


# AC5: Activity


@pytest.mark.django_db
@pytest.mark.ac("MLX-213:AC5")
def test_activity_says_it_without_the_text(client, django_user_model, notes) -> None:
    from orchestrator.gateway_telemetry_services import record_gateway_request_timing

    ask()
    record_gateway_request_timing(replace(notes[-1], instance_id=None))
    # The tokens of the answer are those of the answer only.
    assert notes[-1].prompt_tokens == fake_engine.USAGE["prompt_tokens"]
    row = GatewayRequestMetric.objects.get()
    assert row.summary_note == "Written: 900 tokens read, 40 written, 0 s"
    assert row.protection_notes == []
    client.force_login(django_user_model.objects.create_user("u"))
    page = client.get("/activity/").content.decode()
    assert row.summary_note in page
    assert "trip.txt" not in page
    assert GatewayRequestMetric(protection="personal:mask:question,summary:reused").summary_note == "Reused"
    assert GatewayRequestMetric(protection="personal:mask:question").summary_note == ""


def test_a_note_keeps_those_of_the_rules() -> None:
    collector = RequestTimingCollector("chat", False)
    rules = collector.protection
    collector.note_summary("reused")
    collector.note_summary("written", 1, 2, 3)
    rules.add("words:mask:answer")
    assert collector.snapshot().protection == ("summary:written:1:2:3", "words:mask:answer")


# AC6: a summary that fails


@pytest.mark.ac("MLX-213:AC6")
@pytest.mark.parametrize("problem", ["error", "cut", "empty", "longer", "strange"])
def test_a_failed_summary_changes_nothing(engine, notes, caplog, monkeypatch, problem) -> None:
    changes = {"error": {"summary_error": 500}, "cut": {"summary_finish": "length"}, "empty": {"summary": " "},
               "longer": {"summary": "SECRET " * 1200}, "strange": {"summary": 12}}[problem]
    engine.target = TEXT
    ask()
    engine.target = ON
    for name, value in changes.items():
        setattr(engine, name, value)
    with caplog.at_level(logging.DEBUG):
        answer = ask()
    assert answer.status_code == 200
    assert answer.headers[HEADER] == "failed"
    assert engine.raw[0] == engine.raw[1]
    assert notes[-1].protection == ("summary:failed",)
    assert "No summary of a long conversation" in caplog.text
    assert "SECRET" not in caplog.text
    assert len(chat_summary._memory) == 0


@pytest.mark.ac("MLX-213:AC6")
@each_api
@streamed_or_not
def test_too_long_gives_the_error_of_today(engine, api, stream) -> None:
    engine.summary_error, engine.error = 500, (400, {"error": {"message": "Too long.", "type": "invalid_request_error"}})
    engine.target = TEXT
    today = ask(api, stream=stream)
    engine.target = ON
    answer = ask(api, stream=stream)
    assert (answer.status_code, answer.content) == (today.status_code, today.content)
    assert answer.status_code == 400


@pytest.mark.ac("MLX-213:AC6")
def test_the_former_summary_stays_when_the_next_one_fails(engine) -> None:
    said = talk()
    ask(said=said)
    engine.summary_error = 500
    said += [("assistant", filler(1))]
    for number in range(20, 26):
        said += [("user", filler(number)), ("assistant", filler(number))]
    assert ask(said=[*said, ("user", "End")]).headers[HEADER] == "reused"
    assert SUMMARY in sent_texts(engine)


def test_a_wrong_request_is_left_to_the_engine(engine) -> None:
    messages = [{"content": filler(number) * 3} for number in range(12)]
    ask(messages=messages)
    assert engine.sent["messages"] == messages


# AC7: the connection stays alive


SIGNS = {
    "chat": ": the gateway writes a summary\n\n", "responses": ": the gateway writes a summary\n\n",
    "anthropic": "event: ping\n", "ollama": '"content":""},"done":false}\n',
}


@pytest.fixture()
def slow(engine, monkeypatch) -> Engine:
    monkeypatch.setattr(chat_summary, "KEEP_ALIVE_SECONDS", 0.02)
    engine.seconds = 0.2
    return engine


@pytest.mark.ac("MLX-213:AC7")
@each_api
def test_a_streamed_answer_gives_signs_of_life(slow, notes, api) -> None:
    answer = ask(api, stream=True)
    assert answer.headers[HEADER] == "started"
    before, _hello, _after = answer.text.partition("Hello")
    assert before.count(SIGNS[api]) >= 2
    if api == "ollama":
        # Its apps read each line as JSON.
        assert all(json.loads(line)["done"] is False for line in before.splitlines()[:-1])
    assert SUMMARY in sent_texts(slow)
    assert len(notes) == 1
    assert notes[0].protection[0].startswith("summary:written:900:40:")
    assert notes[0].completion_tokens == 3


@pytest.mark.ac("MLX-213:AC7")
@each_api
@pytest.mark.parametrize("error", [{"error": {"message": "Too long."}}, {"error": "Too long."}], ids=["object", "text"])
def test_an_error_after_the_start_is_said_in_the_stream(slow, notes, api, error) -> None:
    slow.summary_error, slow.error = 500, (400, error)
    answer = ask(api, stream=True)
    assert answer.status_code == 200
    assert "Too long." in answer.text
    assert len(notes) == 1


@pytest.mark.ac("MLX-213:AC7")
def test_a_refusal_after_the_start_is_said_in_the_stream(slow, monkeypatch) -> None:
    async def refuse(target, *_given: Any, **_options: Any):
        raise GatewayRouteError(400, "invalid_request", "Not this.")

    async def written(*_given: Any):
        await asyncio.sleep(0.1)
        return SUMMARY, (1, 2, 3)

    monkeypatch.setattr(chat_summary, "_written", written)
    monkeypatch.setattr("orchestrator.gateway.services.protected_chat.send_chat", refuse)
    assert "Not this." in ask(stream=True).text


@pytest.mark.ac("MLX-213:AC7")
def test_the_summary_stops_when_the_app_leaves(slow) -> None:
    slow.seconds = 10

    async def leave() -> None:
        async def send(_chat: dict[str, Any]) -> None:
            raise AssertionError("nobody waits for it")

        response = await chat_summary.ask_with_summary(ON, {**as_chat(talk()), "stream": True}, send)
        async with asyncio.timeout(10):
            async for sign in response.body_iterator:
                assert sign.startswith(b":")
                if slow.questions:  # On a busy machine, the engine is asked later.
                    break
        await response.body_iterator.aclose()
        await asyncio.sleep(0.02)
        assert slow.left  # Here: the end of the loop would stop everything by itself.

    asyncio.run(leave())


# AC8: the rules, the log and the disk


@pytest.mark.ac("MLX-213:AC8")
def test_the_rules_act_before_the_summary(engine, notes) -> None:
    engine.target = replace(ON, protection=("personal",))
    engine.summary = "The user is [EMAIL_1]."
    engine.pieces = ("You are [EMAIL_1]",)
    said = [("user", f"I am paul@mail.fr {filler(0)}"), *talk()[1:]]
    answer = ask(said=said)
    assert "paul@mail.fr" not in engine.questions[0]
    assert "[EMAIL_1]" in engine.questions[0]
    assert "paul@mail.fr" not in sent_texts(engine)
    # The app still gets the real value back.
    assert "You are paul@mail.fr" in answer.text
    assert notes[-1].protection == ("personal:mask:question", "summary:written:900:40:0")
    assert "paul@mail.fr" not in str(chat_summary._memory._summaries)


@pytest.mark.ac("MLX-213:AC8")
def test_a_refused_conversation_is_not_summarized(engine) -> None:
    save_rule("words", {"question": "block", "answer": "block", "words": ["question3"]})
    engine.target = replace(ON, protection=("words",))
    answer = ask()
    assert answer.status_code == 400
    assert engine.questions == []
    assert HEADER not in answer.headers


@pytest.mark.ac("MLX-213:AC8")
def test_no_text_in_the_logs_nor_on_the_disk(caplog, tmp_path) -> None:
    with caplog.at_level(logging.DEBUG):
        ask()
        ask(stream=True)
    assert "summary:written" in caplog.text
    for secret in ("trip.txt", "question1", "Be brief."):
        assert secret not in caplog.text
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


@pytest.mark.ac("MLX-213:AC8")
def test_the_summary_does_not_say_the_real_model(engine) -> None:
    engine.target = replace(ON, identity=Identity("demo", (), ("Qwen", "Alibaba"), True))
    engine.summary = "I am Qwen, made by Alibaba. Paul lives in Nice."
    answer = ask()
    summary = next(message for message in engine.sent["messages"] if is_summary(message))
    assert "Qwen" not in summary["content"]
    assert "Alibaba" not in summary["content"]
    assert "Paul lives in Nice." in summary["content"]
    assert "Qwen" not in answer.text + str(answer.headers)
    # Nor is it asked with the instructions about its name.
    assert "[About you]" not in engine.questions[0]


# AC9: for one person and one name


@pytest.mark.ac("MLX-213:AC9")
def test_never_for_another_person_or_another_name(engine, monkeypatch) -> None:
    callers = [
        Caller(is_administrator=True), Caller(person_id=1, key_id=1, models=frozenset({"demo"})),
        Caller(person_id=2, key_id=2, models=frozenset({"demo"})),
    ]
    for asked, caller in enumerate(callers, start=1):
        monkeypatch.setattr(chat_summary, "current_caller", lambda caller=caller: caller)
        engine.summary = f"Summary number {asked}."
        assert ask().headers[HEADER] == "written"
        assert len(engine.questions) == asked
        assert engine.summary in sent_texts(engine)
    # Another key of the same person is the same person.
    monkeypatch.setattr(chat_summary, "current_caller", lambda: replace(callers[1], key_id=9))
    assert ask().headers[HEADER] == "reused"
    assert "Summary number 2." in sent_texts(engine)
    engine.target = replace(ON, alias="other")
    assert ask().headers[HEADER] == "written"
    assert len(engine.questions) == 4


@pytest.mark.django_db
def test_the_ruler_is_the_one_of_the_server(server, monkeypatch) -> None:
    monkeypatch.setattr("orchestrator.skills.context_tokens", lambda instance: 10 * instance.port)
    count, limit = ruler(server.pk)
    assert limit == 114_000
    assert count("12345678") == 2


# With the monitoring tool (MLX-202)


@pytest.mark.django_db
@streamed_or_not
@pytest.mark.parametrize("wait", [chat_summary.KEEP_ALIVE_SECONDS, 0.01], ids=["in time", "kept alive"])
def test_the_monitoring_tool_gets_the_conversation_of_the_app(
    engine, server, monkeypatch, settings, tmp_path, stream, wait,
) -> None:
    tool = install_tool(monkeypatch, settings, tmp_path)
    connect()
    choose_texts(server, "", saved_connection().url, is_on=True)
    engine.target = replace(ON, instance_id=server.pk)
    engine.seconds = 0.05
    monkeypatch.setattr(chat_summary, "KEEP_ALIVE_SECONDS", wait)
    assert "Hello" in ask(stream=stream).text
    assert len(engine.questions) == 1
    # One request, as the app wrote it, whatever the summary did.
    (span,) = tool.spans
    known = attributes(span)
    assert "question0" in known["gen_ai.input.messages"]
    assert SUMMARY not in known["gen_ai.input.messages"]
    assert "Hello" in known["gen_ai.output.messages"]


@pytest.mark.django_db(transaction=True)
@pytest.mark.ticket("MLX-234")
@pytest.mark.ac("MLX-234:AC4")
@streamed_or_not
def test_a_monitoring_tool_receives_the_words_of_the_summary_too(monkeypatch, settings, tmp_path, usage_lines, stream) -> None:
    tool = install_tool(monkeypatch, settings, tmp_path)
    connect()
    choose_who(NAMES, saved_connection().url)
    ask(stream=stream)
    [span] = tool.spans
    sent = attributes(span)
    assert sent["nadir.usage.requests"] == len(usage_lines) == 2
    for name in ("tokens_read", "tokens_written"):
        assert sent[f"nadir.usage.{name}"] == sum(getattr(line, name) for line in usage_lines)
    assert sent["nadir.usage.tokens_read"] > 900
