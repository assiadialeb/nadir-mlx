"""After its first start, Nadir checks what a chat model can really do (MLX-195)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse
from django.utils import timezone

from orchestrator import model_check, model_check_runner, server_manager
from orchestrator.gateway.router import GatewayTarget
from orchestrator.gateway.selectors import list_running_gateway_models
from orchestrator.gateway.upstream_concurrency import requests_in_progress, upstream_concurrency_slot
from orchestrator.instance_background import start_instance_in_background
from orchestrator.model_rows import build_rows, list_state
from orchestrator.models import BenchmarkRun, InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-195"), pytest.mark.django_db]

ALL_WORKS = {"text": True, "no_thoughts": True, "tools": True, "json": True, "images": True, "thinks": True}


@pytest.fixture(autouse=True)
def model_folder(tmp_path: Path, settings) -> Path:
    settings.MODELS_DIR, settings.NADIR_HOME = tmp_path / "models", tmp_path / "home"
    folder = tmp_path / "models" / "Chat-4B"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type": "llama", "vision_config": {"depth": 2}}')
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


def _server(mode: str = "MULTIMODAL", **values: Any) -> InferenceInstance:
    config = {"model_id": "chat", "host": "127.0.0.1", **values.pop("config", {})}
    quiet_since = timezone.now() - timedelta(minutes=1)
    fields = {"status": "RUNNING", "pid": 77, "last_used_at": quiet_since, "port": 11440, **values}
    return InferenceInstance.objects.create(model_name="Chat-4B", launch_mode=mode, server_config=config, **fields)


def _entry(server: InferenceInstance) -> dict[str, Any]:
    return model_check.read_checks().get(model_check.check_key(server), {})


def _kind(request: dict[str, Any]) -> str:
    if request.get("tools"):
        return "tools"
    if request.get("response_format"):
        return "json"
    if isinstance(request["messages"][0]["content"], list):
        return "images"
    return "thinks" if request["chat_template_kwargs"]["enable_thinking"] else "text"


GOOD: dict[str, list[dict[str, Any]]] = {
    "text": [{"content": "Pa"}, {"content": "ris."}],
    "tools": [{"tool_calls": [{"index": 0, "id": "1", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]}],
    "json": [{"content": '{"city": "Tokyo", "country": "Japan"}'}],
    "images": [{"content": "Red"}],
    "thinks": [{"reasoning_content": "Let me see"}, {"content": "9.9"}],
}


class Engine:
    """The pretend server of a model."""

    def __init__(self) -> None:
        self.answers = dict(GOOD)
        self.finish = "stop"
        self.asked: list[str] = []
        self.requests: list[httpx.Request] = []
        self.before: Callable[[str], None] = lambda kind: None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        kind = _kind(json.loads(request.content))
        self.asked.append(kind)
        self.requests.append(request)
        self.before(kind)
        answer = self.answers[kind]
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": "no"})
        chunks = [{"choices": [{"delta": delta}]} for delta in answer]
        chunks.append({"choices": [{"delta": {}, "finish_reason": self.finish}]})
        lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
        return httpx.Response(200, text=": wait\n\n" + "".join(lines) + "data: [DONE]\n\n")


@pytest.fixture
def engine(monkeypatch) -> Engine:
    fake = Engine()
    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(fake))
    monkeypatch.setattr(model_check_runner, "httpx", SimpleNamespace(AsyncClient=client, HTTPError=httpx.HTTPError, ConnectError=httpx.ConnectError))
    return fake


def _checked(server: InferenceInstance) -> dict[str, Any]:
    assert model_check.ask_check(server)
    model_check_runner.run_waiting_checks()
    return _entry(server)["results"]


# --- The questions ---


@pytest.mark.ac("MLX-195:AC1")
def test_a_model_that_reads_images_gets_every_question(engine: Engine) -> None:
    server = _server()
    assert _checked(server) == ALL_WORKS
    assert engine.asked == ["text", "tools", "json", "images", "thinks"]
    assert _entry(server)["is_done"] and "waiting" not in _entry(server)
    assert str(engine.requests[0].url) == "http://127.0.0.1:11440/v1/chat/completions"


@pytest.mark.ac("MLX-195:AC1")
@pytest.mark.parametrize(("levels", "sent"), [((), [None, None]), (("low", "high", "max"), ["low", "high"])])
def test_the_reasoning_is_asked_as_the_gateway_does(engine: Engine, levels: tuple, sent: list) -> None:
    """Some models refuse a level that they do not know, and would fail every question."""
    with patch.object(model_check_runner, "reasoning_levels", return_value=levels):
        _checked(_server())
    asked = [json.loads(request.content) for request in engine.requests]
    assert [asked[0].get("reasoning_effort"), asked[-1].get("reasoning_effort")] == sent
    assert [asked[0]["chat_template_kwargs"], asked[-1]["chat_template_kwargs"]] == [
        {"enable_thinking": False}, {"enable_thinking": True},
    ]


@pytest.mark.ac("MLX-195:AC1")
def test_a_text_model_is_not_asked_about_an_image(engine: Engine) -> None:
    assert "images" not in _checked(_server("TEXT"))
    assert "images" not in engine.asked


@pytest.mark.ac("MLX-195:AC1")
@pytest.mark.parametrize(("kind", "answer", "expected"), [
    ("text", [{"content": "London"}], {"text": False, "no_thoughts": True}),
    ("text", [{"content": "<think>Hm</think>Paris"}], {"text": True, "no_thoughts": False}),
    ("text", [], {"text": False}),
    ("tools", [{"content": "It is sunny."}], {"tools": False}),
    ("tools", [{"tool_calls": [{"index": 0, "function": {"name": "get_weather", "arguments": "Paris"}}]}], {"tools": False}),
    ("json", [{"content": "Tokyo"}], {"json": False}),
    ("json", [{"content": '["Tokyo"]'}], {"json": False}),
    ("images", [{"content": "Blue"}], {"images": False}),
    ("thinks", [{"content": "9.9"}], {"thinks": False}),
    ("json", 500, {"json": False}),
])
def test_an_answer_that_is_not_right_does_not_work(engine: Engine, kind: str, answer: Any, expected: dict) -> None:
    engine.answers[kind] = answer
    results = _checked(_server())
    assert {name: results[name] for name in expected} == expected


@pytest.mark.ac("MLX-195:AC1")
def test_an_answer_that_is_cut_tells_nothing(engine: Engine) -> None:
    engine.finish = "length"
    engine.answers |= {kind: [{"content": "Well,"}] for kind in ("text", "tools", "json", "images")}
    results = _checked(_server())
    assert {results[name] for name in ("text", "tools", "json", "images")} == {None}


def test_an_error_inside_the_answer_does_not_work() -> None:
    answer = model_check_runner.Answer()
    model_check_runner._read_line('data: {"error": {"message": "no"}}', answer)
    assert answer.is_refused


@pytest.mark.ac("MLX-195:AC1")
def test_the_json_format_that_the_gateway_refuses_does_not_work(engine: Engine) -> None:
    with patch.object(model_check_runner, "_refuses_json", return_value=True):
        assert _checked(_server())["json"] is False
    assert "json" not in engine.asked


@pytest.mark.ticket("MLX-257")
@pytest.mark.ac("MLX-257:AC1")
def test_a_model_with_an_accelerator_is_asked_for_json_too(engine: Engine) -> None:
    server = _server(config={"advanced": {"draft_model": "Chat-4B", "draft_kind": "mtp"}})
    assert _checked(server)["json"] is True


# --- When ---


@pytest.mark.ac("MLX-195:AC3")
def test_it_waits_for_ten_quiet_seconds(engine: Engine) -> None:
    server = _server(last_used_at=timezone.now() - timedelta(seconds=8))
    assert _checked(server) == {}
    InferenceInstance.objects.update(last_used_at=timezone.now() - timedelta(seconds=11))
    model_check_runner.run_waiting_checks()
    assert _entry(server)["results"] == ALL_WORKS


@pytest.mark.ac("MLX-195:AC3")
def test_it_stops_at_once_for_a_request_and_goes_on_later(engine: Engine) -> None:
    server = _server()
    was = server.last_used_at

    async def hang(self, request):
        kind = _kind(json.loads(request.content))
        if kind == "tools":
            self.handler.asked.append(kind)
            await asyncio.sleep(60)
        return self.handler(request)

    disturbed = iter([False, False, False, True])
    with (
        patch.object(httpx.MockTransport, "handle_async_request", hang),
        patch.object(model_check_runner, "_is_disturbed", side_effect=lambda _server: next(disturbed, True)),
    ):
        started = time.monotonic()
        _checked(server)
        assert time.monotonic() - started < 5
    assert _entry(server)["results"].get("tools") is None
    assert _entry(server)["waiting"] and not _entry(server)["is_done"]

    engine.asked.clear()
    model_check_runner.run_waiting_checks()
    assert _entry(server)["results"] == ALL_WORKS
    server.refresh_from_db()
    # The check is not a use: it never keeps the model awake.
    assert server.last_used_at == was


@pytest.mark.ac("MLX-195:AC3")
def test_what_disturbs_a_check() -> None:
    server = _server()
    assert not model_check_runner._is_disturbed(server)
    InferenceInstance.objects.update(last_used_at=timezone.now())
    assert model_check_runner._is_disturbed(server)
    server.refresh_from_db()
    with patch.object(model_check_runner, "requests_in_progress", return_value=True):
        assert model_check_runner._is_disturbed(server)
        assert not model_check_runner._is_quiet(server)
    with patch.object(model_check_runner, "_is_measuring", return_value=True):
        assert model_check_runner._is_disturbed(server)
    InferenceInstance.objects.update(status="STOPPED", pid=None)
    assert model_check_runner._is_disturbed(server)
    assert not BenchmarkRun.objects.exists()


@pytest.mark.ac("MLX-195:AC3")
def test_the_gateway_tells_that_a_request_is_in_progress() -> None:
    target = GatewayTarget("chat", 4242, "TEXT", "127.0.0.1", 11440, "chat", "/v1/chat/completions")

    async def ask() -> bool:
        async with upstream_concurrency_slot(target):
            return requests_in_progress(4242)

    assert asyncio.run(ask())
    assert not requests_in_progress(4242)


@pytest.mark.ac("MLX-195:AC3")
def test_it_takes_sixty_seconds_at_most(engine: Engine) -> None:
    server = _server()
    model_check.ask_check(server)
    key = model_check.check_key(server)
    model_check.save_check(key, {"text": True}, spent=60, is_done=False)
    model_check_runner.run_waiting_checks()
    assert engine.asked == []
    assert _entry(server)["is_done"] and _entry(server)["results"] == {"text": True}


@pytest.mark.ac("MLX-195:AC3")
def test_a_question_without_an_answer_in_time_is_not_checked(engine: Engine) -> None:
    async def hang(self, request):
        await asyncio.sleep(60)

    question = model_check_runner.Question({"messages": []}, lambda answer: True)
    with patch.object(httpx.MockTransport, "handle_async_request", hang):
        assert model_check_runner._answer_unless(_server(), question, 0.01) is None


@pytest.mark.ac("MLX-195:AC4")
def test_a_server_that_cuts_its_answers_is_left_alone(engine: Engine) -> None:
    def refuse(kind: str) -> None:
        raise httpx.ReadError("no")

    engine.before = refuse
    server = _server()
    before = InferenceInstance.objects.values().get(pk=server.pk)
    assert set(_checked(server).values()) == {None}
    assert InferenceInstance.objects.values().get(pk=server.pk) == before


@pytest.mark.ac("MLX-195:AC4")
def test_a_check_that_fails_changes_nothing(engine: Engine) -> None:
    engine.answers = dict.fromkeys(GOOD, 500)
    server = _server()
    before = InferenceInstance.objects.values().get(pk=server.pk)
    assert not any(_checked(server).values())
    assert InferenceInstance.objects.values().get(pk=server.pk) == before


def test_a_server_that_is_stopping_is_checked_at_its_next_start(engine: Engine) -> None:
    """Its row still says that it runs, but nobody listens."""
    def refuse(kind: str) -> None:
        raise httpx.ConnectError("no")

    engine.before = refuse
    server = _server()
    assert _checked(server) == {}
    assert _entry(server)["waiting"] and not _entry(server).get("is_done")

    InferenceInstance.objects.update(pid=78)
    model_check_runner.run_waiting_checks()
    server.refresh_from_db()
    model_check.ask_after_start(server)
    assert _entry(server)["waiting"]["pid"] == 78


def test_a_server_that_stopped_is_forgotten(engine: Engine) -> None:
    server = _server()
    model_check.ask_check(server)
    InferenceInstance.objects.update(pid=78)
    model_check_runner.run_waiting_checks()
    assert engine.asked == []
    assert "waiting" not in _entry(server)


# --- The first start ---


@pytest.mark.ac("MLX-195:AC1")
def test_a_start_asks_for_a_check_once(engine: Engine) -> None:
    server = _server()
    model_check.ask_after_start(server)
    assert _entry(server)["waiting"] == {"server": server.pk, "pid": 77}
    model_check_runner.run_waiting_checks()
    model_check.ask_after_start(server)
    assert "waiting" not in _entry(server)


@pytest.mark.ac("MLX-195:AC1")
def test_the_start_of_the_page_asks_for_a_check() -> None:
    asked = []
    with (
        patch("orchestrator.instance_background.prepare_instance_launch", return_value=MagicMock(already_active=False)),
        patch("orchestrator.instance_background.launch_prepared_instance", return_value="started"),
        patch("orchestrator.instance_background.ask_after_start", side_effect=asked.append),
        patch("orchestrator.instance_background.run_with_handoff", side_effect=lambda handoff, work, name: work()),
    ):
        start_instance_in_background("Chat-4B", 11440, "TEXT", {})
    assert asked == ["started"]


@pytest.mark.ac("MLX-195:AC1")
@pytest.mark.parametrize(("status", "lifecycle", "is_asked"), [
    ("STOPPED", "on_demand", False), ("STOPPED", "always_on", True), ("FAILED", "on_demand", True),
])
def test_a_model_that_wakes_up_is_not_a_first_start(status: str, lifecycle: str, is_asked: bool) -> None:
    server = _server(status=status, pid=None, config={"ops": {"lifecycle_mode": lifecycle}})
    with (
        patch.object(server_manager, "prepare_instance_launch"),
        patch.object(server_manager, "launch_prepared_instance", return_value=server),
        patch.object(server_manager, "ask_after_start") as ask,
    ):
        server_manager.restart_instance(server)
    assert ask.called == is_asked


def test_an_automatic_restart_does_not_ask_again() -> None:
    """The check could be what stopped the server."""
    server = _server()
    model_check.ask_after_start(server)
    server.pid = 78
    model_check.ask_after_start(server, automatic=True)
    assert _entry(server)["waiting"]["pid"] == 77
    model_check.ask_after_start(server)
    assert _entry(server)["waiting"]["pid"] == 78


@pytest.mark.ac("MLX-195:AC3")
def test_it_can_be_turned_off(monkeypatch) -> None:
    monkeypatch.setenv("NADIR_FIRST_CHECK_ENABLED", "false")
    server = _server()
    model_check.ask_after_start(server)
    assert _entry(server) == {}


def test_other_models_are_not_checked() -> None:
    server = _server("EMBEDDING")
    model_check.ask_after_start(server)
    assert not model_check.ask_check(server)
    assert model_check.check_summary(server, {}) is None
    assert model_check.capabilities(server, {}) is None


@pytest.mark.ac("MLX-195:AC4")
def test_a_problem_with_the_check_never_reaches_the_start() -> None:
    with patch.object(model_check, "read_checks", side_effect=RuntimeError("no")):
        model_check.ask_after_start(_server())


# --- How long a result is kept ---


@pytest.mark.ac("MLX-195:AC2")
def test_a_result_is_kept_until_something_that_matters_changes(engine: Engine, model_folder: Path) -> None:
    server = _server()
    _checked(server)
    server.server_config |= {"model_id": "another-name", "port_note": "x"}
    assert _entry(server)["results"] == ALL_WORKS

    key = model_check.check_key(server)
    with patch.object(model_check, "_engine", return_value="99"):
        assert model_check.check_key(server) != key
    server.server_config["max_kv_size"] = 4096
    assert _entry(server) == {}
    server.server_config.pop("max_kv_size")
    (model_folder / "model.safetensors").write_bytes(b"other weights")
    assert _entry(server) == {}


def test_a_file_that_cannot_be_read_is_no_result(settings) -> None:
    file = Path(settings.NADIR_HOME) / "data" / "model-checks.json"
    file.parent.mkdir(parents=True)
    for text in ("{", "[]", '{"a": 1}'):
        file.write_text(text)
        assert model_check.read_checks() == {}


def test_a_model_that_left_has_no_result() -> None:
    server = _server()
    server.model_name = "Gone"
    assert model_check.check_key(server) == ""
    assert not model_check.ask_check(server)
    model_check.save_check("unknown", {}, spent=0, is_done=True)
    assert model_check.read_checks() == {}


# --- The page and the apps ---


@pytest.fixture
def signed_in(client, monkeypatch):
    client.force_login(get_user_model().objects.create_user("check-user", is_staff=True))
    monkeypatch.setattr("orchestrator.views.list_installed_models", list)
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda instance: None)
    return client


@pytest.mark.ac("MLX-195:AC2")
def test_the_page_says_it_in_plain_words(engine: Engine, signed_in) -> None:
    server = _server()
    assert "Not checked yet." in signed_in.get(reverse("servers")).content.decode()
    engine.answers["json"] = 500
    engine.answers["images"] = [{"content": "Well"}]
    before = list_state()
    _checked(server)
    assert list_state() != before
    row = build_rows([], InferenceInstance.objects.all())["available"][0]
    words = {item["label"]: item["word"] for item in row["check"]["rows"]}
    assert words["Uses tools"] == "Works"
    assert words["Answers in a JSON format"] == "Does not work"
    page = signed_in.get(reverse("servers")).content.decode()
    assert "What it can do" in page and "Does not work" in page and "Check Again" in page


@pytest.mark.ac("MLX-195:AC3")
def test_the_button_checks_again(engine: Engine, signed_in, monkeypatch) -> None:
    monkeypatch.setenv("NADIR_FIRST_CHECK_ENABLED", "false")
    server = _server()
    _checked(server)
    signed_in.post(reverse("check_model", args=[server.pk]))
    assert _entry(server)["waiting"] and _entry(server)["results"] == {}
    assert "when nobody uses it for 10 seconds" in signed_in.get(reverse("servers")).content.decode()

    InferenceInstance.objects.update(status="STOPPED")
    answer = signed_in.post(reverse("check_model", args=[server.pk]))
    assert "Turn this model on first" in str(list(answer.wsgi_request._messages)[0])


@pytest.mark.ac("MLX-195:AC6")
def test_the_apps_know_what_each_name_can_do(engine: Engine) -> None:
    special = [{"name": "chat-code", "system_prompt": "Be short."}]
    server = _server("TEXT", config={"specialized": special})
    unknown = {"tools": None, "json": None, "reasoning": None, "images": False}
    entries = {item["id"]: item["metadata"]["nadir"]["capabilities"] for item in list_running_gateway_models()["data"]}
    assert entries["chat"] == unknown

    _checked(server)
    listed = list_running_gateway_models()
    entries = {item["id"]: item["metadata"]["nadir"]["capabilities"] for item in listed["data"]}
    assert entries == dict.fromkeys(entries, {"tools": True, "json": True, "reasoning": True, "images": False})
    assert "chat-code" in entries
    assert "Chat-4B" not in json.dumps(listed)


# --- The loop ---


def test_the_loop_starts_once_and_never_stops_on_an_error(monkeypatch) -> None:
    class _End(BaseException):
        pass

    with (
        patch.object(model_check_runner, "run_waiting_checks", side_effect=[ValueError("no"), None]) as look,
        patch.object(model_check_runner, "close_old_connections"),
        patch("orchestrator.background_startup.wait_until_apps_ready"),
        patch.object(model_check_runner.time, "sleep", side_effect=[None, _End]),
        pytest.raises(_End),
    ):
        model_check_runner._look_again_and_again()
    assert look.call_count == 2

    monkeypatch.setattr(model_check_runner, "_loop", type(model_check_runner._loop)())
    with patch.object(model_check_runner.threading, "Thread") as thread:
        with patch.object(model_check_runner, "should_skip_watchdog", return_value=True):
            model_check_runner.start_model_checks_if_needed()
        assert not thread.called
        with patch.object(model_check_runner, "should_skip_watchdog", return_value=False):
            model_check_runner.start_model_checks_if_needed()
            model_check_runner.start_model_checks_if_needed()
    thread.assert_called_once()
