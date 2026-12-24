"""Nadir sends its measures to the monitoring tool of the user (MLX-201)."""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import replace
from datetime import datetime

import httpx
import pytest
from asgiref.sync import async_to_sync

from orchestrator import monitoring, monitoring_sender, secret_store
from orchestrator.gateway import request_monitoring
from orchestrator.gateway.router import GatewayRouteError
from orchestrator.monitoring import TOOLS, checked_connection
from orchestrator.monitoring_sender import PROBLEMS, Sender
from orchestrator.otlp import Span
from orchestrator.specialized_models import SpecializedModel
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import TEXT, USAGE, gateway
from orchestrator.tests.monitoring_tool import KEYS, LANGFUSE, attributes, connect, install_tool

pytestmark = pytest.mark.ticket("MLX-201")

QUESTION, ANSWER, PROMPT = "What is the plan Aurora?", "It is a secret garden.", "You only speak in verse."
USER = [{"role": "user", "content": QUESTION}]
CHATS = {
    "/v1/chat/completions": {"messages": USER},
    "/v1/responses": {"input": QUESTION},
    "/v1/messages": {"max_tokens": 50, "messages": USER},
    "/api/chat": {"messages": USER},
    "/api/generate": {"prompt": QUESTION},
}
SPAN = Span(b"t" * 16, b"s" * 8, "chat demo", 1, 2)


@pytest.fixture()
def tool(monkeypatch, settings, tmp_path):
    return install_tool(monkeypatch, settings, tmp_path)


@pytest.fixture()
def engine(monkeypatch, tool):
    monkeypatch.setattr("orchestrator.gateway_telemetry_services.schedule_gateway_request_timing", lambda _snapshot: None)
    engine = fake_engine.install(monkeypatch)
    engine.target = replace(TEXT, special=SpecializedModel("translator", system_prompt=PROMPT), upstream_model="Gemma-9-secret")
    engine.pieces = ("It is a secret", " garden.")
    return engine


@pytest.fixture()
def page(client, django_user_model, tool):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


def ask(path: str, body: dict, **headers: str) -> httpx.Response:
    return gateway().post(f"http://testserver{path}", json={"model": "translator", **body}, headers=headers)


# AC1: off by default


@pytest.mark.ac("MLX-201:AC1")
def test_nothing_leaves_before_the_user_turns_it_on(engine, tool) -> None:
    ask("/v1/chat/completions", CHATS["/v1/chat/completions"])
    monitoring.save_connection(LANGFUSE)
    ask("/v1/chat/completions", CHATS["/v1/chat/completions"])
    assert monitoring.saved_connection().is_on is False
    assert tool.spans == []
    monitoring.turn(True)
    ask("/v1/chat/completions", CHATS["/v1/chat/completions"])
    assert len(tool.spans) == 1


@pytest.mark.ac("MLX-201:AC1")
@pytest.mark.parametrize("change", [lambda: monitoring.turn(False), monitoring.forget_connection, lambda: connect(address="http://localhost:3001")])
def test_what_waits_does_not_leave_after_a_change(engine, tool, change) -> None:
    connect()
    ask("/v1/chat/completions", CHATS["/v1/chat/completions"])
    change()
    assert tool.spans == []


@pytest.mark.ac("MLX-201:AC1")
@pytest.mark.parametrize("content", ["{", "[]", "{}", '{"tool": "none", "address": "http://a", "options": {}, "is_on": true}'])
def test_settings_that_cannot_be_read_send_nothing(tool, tmp_path, content: str) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "monitoring.json").write_text(content, encoding="utf-8")
    assert monitoring.active_connection() is None


# AC2: the tools


@pytest.mark.ac("MLX-201:AC2")
@pytest.mark.parametrize(("given", "url", "headers"), [
    (LANGFUSE, "http://localhost:3000/api/public/otel/v1/traces",
     {"Authorization": "Basic " + base64.b64encode(b"pk-lf-example:sk-lf-example").decode(), "x-langfuse-ingestion-version": "4"}),
    ({"tool": "langsmith", "address": "https://eu.api.smith.langchain.com/otel/", "api_key": "k", "project": "p"},
     "https://eu.api.smith.langchain.com/otel/v1/traces", {"x-api-key": "k", "Langsmith-Project": "p"}),
    ({"tool": "phoenix", "address": "http://localhost:6006", "api_key": "k", "project": "p"},
     "http://localhost:6006/v1/traces", {"Authorization": "Bearer k"}),
    ({"tool": "phoenix", "address": "http://localhost:6006/v1/traces"}, "http://localhost:6006/v1/traces", {}),
    ({"tool": "opik", "address": "https://www.comet.com/opik/api", "api_key": "k", "workspace": "w", "project": "p"},
     "https://www.comet.com/opik/api/v1/private/otel/v1/traces", {"Authorization": "k", "Comet-Workspace": "w", "projectName": "p"}),
    ({"tool": "other", "address": "https://otel.example.com", "api_key": "Bearer a:b", "header": "X-Token"},
     "https://otel.example.com/v1/traces", {"X-Token": "Bearer a:b"}),
])
def test_each_tool_has_its_address_and_its_headers(tool, given, url, headers) -> None:
    connection = monitoring.save_connection(given)
    assert connection.url == url
    assert connection.headers(secret_store.secret_value(monitoring.KEYS_NAME)) == headers


@pytest.mark.ac("MLX-201:AC2")
@pytest.mark.parametrize("address", [
    "http://localhost:3000/", "http://localhost:3000/api/public/otel", "http://localhost:3000/api/public/otel/v1/traces",
])
def test_the_address_can_be_the_one_that_the_tool_writes(address: str) -> None:
    assert checked_connection({**LANGFUSE, "address": address}).url == "http://localhost:3000/api/public/otel/v1/traces"


@pytest.mark.ac("MLX-201:AC2")
@pytest.mark.parametrize(("change", "message"), [
    ({"tool": "splunk"}, "Choose a tool"),
    ({"address": "localhost:3000"}, "http://"),
    ({"address": "http://[broken"}, "http://"),
    ({"address": "http://a b"}, "http://"),
    ({"address": "http://me:pass@localhost"}, "must not hold a key"),
    ({"secret_key": ""}, "Secret key: this key is missing"),
    ({"public_key": "a:b"}, "does not hold"),
    ({"secret_key": "a\r\nX-Other: 1"}, "plain letters"),
    ({"tool": "other", "header": "Bad header"}, "name of the header"),
])
def test_a_wrong_field_is_explained(tool, change, message) -> None:
    with pytest.raises(ValueError, match=message):
        monitoring.save_connection({**LANGFUSE, **change})
    assert monitoring.saved_connection() is None


# AC3: the keys


@pytest.mark.ac("MLX-201:AC3")
@pytest.mark.django_db
def test_the_keys_go_to_the_keychain_and_are_never_shown(page, tool, tmp_path, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    page.post("/settings/monitoring/save/", LANGFUSE)
    page.post("/settings/monitoring/turn/", {"is_on": "true"})
    assert list(tool.keychain.values()) == ["pk-lf-example:sk-lf-example"]
    shown = page.get("/settings/monitoring/").content.decode() + page.get("/settings/").content.decode()
    shown += page.post("/settings/monitoring/test/", {**LANGFUSE, "public_key": "", "secret_key": ""}).content.decode()
    files = "".join(path.read_text() for path in tmp_path.rglob("*") if path.is_file())
    for key in KEYS.values():
        assert key not in shown + files + caplog.text
    assert "Nadir never shows it again" in shown


@pytest.mark.ac("MLX-201:AC3")
def test_the_keys_of_an_address_never_go_to_another_one(tool) -> None:
    connect()
    with pytest.raises(ValueError, match="Give the keys"):
        monitoring.save_connection({"tool": "langfuse", "address": "http://elsewhere.example"})
    assert monitoring.active_connection().address == LANGFUSE["address"]
    # This tool can do without a key: those of the former one are forgotten.
    connection = monitoring.save_connection({"tool": "phoenix", "address": "http://localhost:6006"})
    assert (connection.is_on, monitoring.has_keys(), tool.keychain) == (False, False, {})


@pytest.mark.ac("MLX-201:AC3")
def test_the_keychain_refuses_new_keys_and_the_former_ones_do_not_leave(tool, monkeypatch) -> None:
    connect()

    def refuse(_account: str, _value: str) -> None:
        raise secret_store.SecretStoreError("locked")

    monkeypatch.setattr(secret_store, "_keychain_write", refuse)
    with pytest.raises(secret_store.SecretStoreError):
        monitoring.save_connection({**LANGFUSE, "address": "http://elsewhere.example"})
    assert (monitoring.active_connection(), monitoring.has_keys()) == (None, False)


@pytest.mark.ac("MLX-201:AC3")
def test_an_empty_field_keeps_the_keys(tool) -> None:
    connect()
    connection = monitoring.save_connection({"tool": "langfuse", "address": LANGFUSE["address"]})
    assert connection.is_on
    assert secret_store.secret_value(monitoring.KEYS_NAME) == "pk-lf-example:sk-lf-example"


@pytest.mark.ac("MLX-201:AC3")
def test_keys_set_outside_the_app(tool, monkeypatch) -> None:
    monkeypatch.setenv(monitoring.KEYS_NAME, "pk:sk")
    with pytest.raises(ValueError, match="outside this page"):
        monitoring.save_connection(LANGFUSE)
    connection = monitoring.save_connection({"tool": "langfuse", "address": "http://localhost:3000"})
    assert monitoring.usable_keys(connection, {}) == "pk:sk"
    assert tool.keychain == {}


# AC4: the test


@pytest.mark.ac("MLX-201:AC4")
@pytest.mark.django_db
@pytest.mark.parametrize(("answer", "message"), [
    (httpx.Response(200, headers={"content-type": "application/x-protobuf"}), "It works"),
    (httpx.Response(401), PROBLEMS["key"]),
    (httpx.Response(403), PROBLEMS["key"]),
    (httpx.Response(404), PROBLEMS["address"]),
    (httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}), PROBLEMS["address"]),
    (httpx.Response(302, headers={"location": "/login"}), PROBLEMS["address"]),
    (httpx.Response(503), PROBLEMS["busy"]),
    (httpx.Response(422), PROBLEMS["refused"]),
    (httpx.ConnectError("no"), PROBLEMS["no answer"]),
    (httpx.ReadTimeout("no"), PROBLEMS["no answer"]),
])
def test_the_test_says_what_is_wrong(page, tool, answer, message) -> None:
    tool.answer = answer
    said = page.post("/settings/monitoring/test/", LANGFUSE).json()
    assert said["message"].startswith(message)
    assert said["is_right"] is message.startswith("It works")
    # Nothing but an empty message left, and nothing is saved.
    assert [len(group.scope_spans[0].spans) for group in tool.requests[0].resource_spans] == [0]
    assert monitoring.saved_connection() is None


@pytest.mark.ac("MLX-201:AC4")
@pytest.mark.django_db
def test_the_test_asks_for_what_is_missing(page, tool) -> None:
    said = page.post("/settings/monitoring/test/", {"tool": "langfuse", "address": "http://localhost:3000"}).json()
    assert said["message"].startswith("Give the keys")
    assert tool.calls == []


# AC5: the measures, and nothing else


@pytest.mark.ac("MLX-201:AC5")
@pytest.mark.parametrize("path", CHATS)
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
def test_the_measures_of_a_chat(engine, tool, path: str, stream: bool) -> None:
    connect()
    before = time.time_ns()
    answer = ask(path, {**CHATS[path], "stream": stream}, **{"x-request-id": QUESTION})
    assert answer.status_code == 200
    (span,) = tool.spans
    known = attributes(span)
    first = known.pop("gen_ai.response.time_to_first_chunk", None)
    date = known.pop("langfuse.observation.completion_start_time", None)
    kind = "text_completion" if path == "/api/generate" else "chat"
    assert known == {
        "gen_ai.operation.name": kind, "gen_ai.provider.name": "nadir", "gen_ai.request.model": "translator",
        "gen_ai.usage.input_tokens": USAGE["prompt_tokens"], "gen_ai.usage.output_tokens": USAGE["completion_tokens"],
        "http.response.status_code": 200,
    }
    assert (first is not None, date is not None) == (stream, stream)
    if stream:
        assert 0 < first <= (span.end - span.start) / 1e9
        assert datetime.fromisoformat(date).timestamp() * 1e9 >= before - 1e6
    assert (span.name, span.status.code, span.status.message) == (f"{kind} translator", 1, "")
    assert before <= span.start < span.end <= time.time_ns()
    assert (len(span.trace_id), len(span.span_id)) == (16, 8)
    for text in ("Aurora", "secret garden", "verse", "Gemma", "x-request-id"):
        assert text.encode() not in tool.raw


@pytest.mark.ac("MLX-201:AC5")
def test_tokens_reused_and_tools_and_reasoning(engine, tool, monkeypatch) -> None:
    monkeypatch.setitem(USAGE, "prompt_tokens_details", {"cached_tokens": 5})
    call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "find_file", "arguments": '{"file": "salaries.xlsx"}'}}
    engine.deltas = [{"reasoning_content": "Thinking of Aurora"}, {"tool_calls": [call]}]
    connect()
    ask("/v1/chat/completions", {**CHATS["/v1/chat/completions"], "stream": True})
    (span,) = tool.spans
    assert attributes(span)["gen_ai.usage.cache_read.input_tokens"] == 5
    for text in ("Aurora", "find_file", "salaries"):
        assert text.encode() not in tool.raw


@pytest.mark.ac("MLX-201:AC5")
@pytest.mark.parametrize(("path", "mode", "body", "kind"), [
    ("/v1/embeddings", "EMBEDDING", {"input": QUESTION}, "embeddings"),
    ("/api/embed", "EMBEDDING", {"input": QUESTION}, "embeddings"),
    ("/v1/rerank", "RERANKER", {"query": QUESTION, "documents": [ANSWER]}, "rerank"),
    ("/v1/images/generations", "IMAGE", {"prompt": QUESTION}, "image_generation"),
])
def test_the_other_kinds_of_requests(engine, tool, path, mode, body, kind) -> None:
    connect()
    engine.target = replace(TEXT, launch_mode=mode)
    ask(path, body)
    (span,) = tool.spans
    known = attributes(span)
    assert (known["gen_ai.operation.name"], known["gen_ai.request.model"]) == (kind, "translator")
    assert known["gen_ai.usage.input_tokens"] == USAGE["prompt_tokens"]
    assert "gen_ai.response.time_to_first_chunk" not in known
    assert b"Aurora" not in tool.raw


@pytest.mark.ac("MLX-201:AC5")
def test_a_sound_and_the_name_of_its_file(engine, tool) -> None:
    connect()
    engine.target = replace(TEXT, launch_mode="STT")
    files = {"file": ("board-meeting.wav", b"RIFF", "audio/wav")}
    gateway().post("http://testserver/v1/audio/transcriptions", data={"model": "translator", "prompt": QUESTION}, files=files)
    (span,) = tool.spans
    assert attributes(span)["gen_ai.operation.name"] == "speech_to_text"
    assert b"board-meeting" not in tool.raw


@pytest.mark.ac("MLX-201:AC5")
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
def test_an_error_of_the_engine_gives_its_type_only(engine, tool, stream: bool) -> None:
    connect()
    engine.error = (500, {"error": {"message": QUESTION}})
    assert ask("/v1/chat/completions", {**CHATS["/v1/chat/completions"], "stream": stream}).status_code == 500
    (span,) = tool.spans
    expected = "500" if stream else "upstream_error"
    assert (attributes(span)["error.type"], span.status.code, span.status.message) == (expected, 2, expected)
    assert b"Aurora" not in tool.raw


@pytest.mark.ac("MLX-201:AC5")
@pytest.mark.parametrize(("path", "code", "name"), [
    ("/v1/chat/completions", "model_not_found", ""), ("/v1/messages", "model_unavailable", "translator"),
    ("/api/chat", "model_not_found", ""),
])
def test_a_name_is_sent_only_when_nadir_knows_it(engine, tool, monkeypatch, path, code, name) -> None:
    def refuse(_model: str) -> None:
        raise GatewayRouteError(503, code, QUESTION)

    connect()
    monkeypatch.setattr("orchestrator.lifecycle_services.ensure_instance_ready", refuse)
    ask(path, CHATS[path])
    (span,) = tool.spans
    assert (attributes(span)["error.type"], attributes(span).get("gen_ai.request.model", "")) == (code, name)


@pytest.mark.ac("MLX-201:AC5")
def test_an_error_in_the_middle_of_a_stream(engine, tool, monkeypatch) -> None:
    connect()
    monkeypatch.setattr(engine, "_lines", lambda _body: iter([b'data: {"error": {"message": "Aurora"}}\n\n']))
    ask("/v1/chat/completions", {**CHATS["/v1/chat/completions"], "stream": True})
    (span,) = tool.spans
    assert attributes(span)["error.type"] == "upstream_error"
    assert b"Aurora" not in tool.raw


@pytest.mark.ac("MLX-201:AC5")
def test_an_app_that_leaves_before_the_end(tool) -> None:
    async def slow_app(_scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await receive()

    async def leaves() -> dict:
        return {"type": "http.disconnect"}

    async def ignore(_message: dict) -> None:
        """The app is gone."""

    connect()
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
    async_to_sync(request_monitoring.MonitoringMiddleware(slow_app))(scope, leaves, ignore)
    (span,) = tool.spans
    assert attributes(span)["error.type"] == "cancelled"


@pytest.mark.ac("MLX-201:AC5")
def test_a_failure_of_nadir_is_sent_too(engine, tool, monkeypatch) -> None:
    def fail(_model: str) -> None:
        raise RuntimeError(QUESTION)

    connect()
    monkeypatch.setattr("orchestrator.lifecycle_services.ensure_instance_ready", fail)
    assert ask("/v1/chat/completions", CHATS["/v1/chat/completions"]).status_code == 500
    (span,) = tool.spans
    assert attributes(span)["error.type"] == "500"
    assert b"Aurora" not in tool.raw


def test_the_lists_and_the_requests_without_a_key_are_not_followed(engine, tool, monkeypatch) -> None:
    connect()
    gateway().get("http://testserver/health")
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", "expected")
    assert ask("/v1/chat/completions", CHATS["/v1/chat/completions"]).status_code == 401
    assert tool.spans == []


@pytest.mark.parametrize("is_kept", [True, False])
def test_the_history_of_nadir_keeps_its_own_setting(engine, tool, settings, monkeypatch, is_kept: bool) -> None:
    kept: list = []
    monkeypatch.setattr("orchestrator.gateway_telemetry_services.schedule_gateway_request_timing", kept.append)
    settings.NADIR_GATEWAY_TELEMETRY_ENABLED = is_kept
    connect()
    ask("/v1/chat/completions", {**CHATS["/v1/chat/completions"], "stream": True})
    assert len(kept) == int(is_kept)
    assert attributes(tool.spans[0])["gen_ai.usage.output_tokens"] == USAGE["completion_tokens"]


# AC6: after the answer, and never in its way


@pytest.mark.ac("MLX-201:AC6")
def test_a_tool_that_is_down_changes_nothing_for_the_app(engine, tool) -> None:
    connect()
    tool.answer = httpx.ConnectError("down")
    answers = [ask("/v1/chat/completions", CHATS["/v1/chat/completions"]) for _ in range(3)]
    assert [answer.status_code for answer in answers] == [200, 200, 200]
    assert tool.calls == []  # Not during the request.
    assert tool.sender.send_waiting() is False
    status = monitoring.read_status()
    assert (status.waiting, status.sent, status.problem) == (3, 0, "no answer")
    tool.answer = httpx.Response(200)
    assert tool.sender.send_waiting() is True
    status = monitoring.read_status()
    assert (status.waiting, status.sent, status.lost, status.problem) == (0, 3, 0, "")


@pytest.mark.ac("MLX-201:AC6")
@pytest.mark.django_db
def test_the_oldest_measures_are_dropped_and_settings_says_it(page, tool) -> None:
    connect()
    tool.answer = httpx.Response(503)
    connection = monitoring.active_connection()
    for number in range(1003):
        tool.sender.add(connection, lambda number=number: replace(SPAN, name=str(number)))
    tool.sender.send_waiting()
    text = " ".join(page.get("/settings/monitoring/").content.decode().split())
    assert "0 sent, 1000 waiting, 3 lost" in text
    assert PROBLEMS["busy"].replace("'", "&#x27;") in text
    tool.calls.clear()
    tool.answer = httpx.Response(200)
    names = [span.name for span in tool.spans]
    assert (names[0], len(names)) == ("3", 100)
    assert "It works. Last sent" in page.get("/settings/monitoring/").content.decode()


@pytest.mark.ac("MLX-201:AC6")
def test_measures_that_the_tool_refuses_do_not_block_the_next_ones(tool) -> None:
    connect()
    tool.answer = httpx.Response(400)
    tool.sender.add(monitoring.active_connection(), lambda: SPAN)
    tool.sender.send_waiting()
    status = monitoring.read_status()
    assert (status.waiting, status.lost, status.problem) == (0, 1, "refused")


@pytest.mark.ac("MLX-201:AC6")
def test_the_thread_sends_and_survives_a_failure(tool, monkeypatch, caplog) -> None:
    monkeypatch.setattr(monitoring_sender, "_GATHER_SECONDS", 0)
    monkeypatch.setattr(monitoring_sender, "_LONGEST_PAUSE_SECONDS", 0)
    connect()
    sender = Sender()

    def fail() -> Span:
        raise RuntimeError(QUESTION)

    def wait_for(text: str) -> None:
        limit = time.monotonic() + 5
        while text not in caplog.text and time.monotonic() < limit:
            time.sleep(0.01)
        assert text in caplog.text

    sender.add(monitoring.active_connection(), fail)
    wait_for("cannot be made (RuntimeError)")
    monkeypatch.setattr(monitoring_sender, "send", lambda *_args: fail())
    sender.add(monitoring.active_connection(), lambda: SPAN)
    wait_for("cannot be sent to the monitoring tool (RuntimeError)")
    monkeypatch.setattr(monitoring_sender, "send", lambda *_args: "")
    limit = time.monotonic() + 5
    sender.add(monitoring.active_connection(), lambda: SPAN)
    while monitoring.read_status().sent == 0 and time.monotonic() < limit:
        time.sleep(0.01)
    assert monitoring.read_status().sent == 1
    assert "Aurora" not in caplog.text


# AC8 and AC9: the page


@pytest.mark.ac("MLX-201:AC8")
@pytest.mark.django_db
@pytest.mark.parametrize("slug", TOOLS)
def test_the_page_says_which_tools_were_not_tried(page, slug: str) -> None:
    text = page.get(f"/settings/monitoring/?tool={slug}").content.decode()
    assert ("Not tried: Nadir follows" in text) is (slug not in ("langfuse", "phoenix", "grafana"))
    assert "LangSmith — not tried" in text
    assert "Opik — not tried" in text
    assert TOOLS[slug].address in text


@pytest.mark.ac("MLX-201:AC9")
@pytest.mark.parametrize(("address", "is_exposed"), [
    ("http://localhost:3000", False), ("http://127.0.0.1:3000", False), ("http://[::1]:3000", False),
    ("http://192.168.1.4:3000", True), ("http://tool.example.com", True), ("http://localhost.example.com", True),
    ("https://tool.example.com", False),
])
def test_an_address_that_is_not_encrypted(address: str, is_exposed: bool) -> None:
    assert checked_connection({**LANGFUSE, "address": address}).is_exposed is is_exposed


@pytest.mark.ac("MLX-201:AC9")
@pytest.mark.django_db
def test_the_page_warns(page) -> None:
    warning = "Anyone on the way can read the key and all that Nadir sends"
    assert page.post("/settings/monitoring/save/", LANGFUSE, follow=True).content.decode().count(warning) == 1  # Hidden.
    exposed = page.post("/settings/monitoring/save/", {**LANGFUSE, "address": "http://tool.example.com"}, follow=True)
    assert exposed.content.decode().count(warning) == 2


@pytest.mark.django_db
def test_the_page_from_the_start_to_the_end(page, tool) -> None:
    assert "Connect…" in page.get("/settings/").content.decode()
    assert "save it first" in page.post("/settings/monitoring/turn/", {"is_on": "true"}, follow=True).content.decode()
    refused = page.post("/settings/monitoring/save/", {**LANGFUSE, "tool": "opik", "address": "nowhere", "project": "mine"})
    assert refused.status_code == 400
    assert 'value="nowhere"' in refused.content.decode()
    assert 'value="mine"' in refused.content.decode()
    assert "Turn it on" in page.post("/settings/monitoring/save/", LANGFUSE, follow=True).content.decode()
    assert "Langfuse, off" in page.get("/settings/").content.decode()
    assert "Nothing sent yet" in page.post("/settings/monitoring/turn/", {"is_on": "true"}, follow=True).content.decode()
    assert "The next request uses it" in page.post("/settings/monitoring/save/", LANGFUSE, follow=True).content.decode()
    assert "are removed" in page.post("/settings/monitoring/forget/", follow=True).content.decode()
    assert (monitoring.saved_connection(), tool.keychain) == (None, {})


@pytest.mark.django_db
def test_only_an_administrator_opens_the_page(client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("guest"))
    assert client.get("/settings/monitoring/").status_code == 403
