"""Normal Anthropic and OpenAI requests are accepted, and the others get a clear answer (MLX-189)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator.gateway.app import create_app
from orchestrator.gateway.router import CHAT_COMPLETIONS_PATH, GatewayTarget
from orchestrator.gateway.selectors import _refuses_json

pytestmark = pytest.mark.ticket("MLX-189")

TARGET = GatewayTarget("demo", 1, "MULTIMODAL", "127.0.0.1", 11400, "demo", CHAT_COMPLETIONS_PATH)
DRAFT = replace(TARGET, refuses_json=True)
QUESTION = [{"role": "user", "content": "Hi"}]
TOOL = {"name": "look", "description": "", "input_schema": {"type": "object"}}
ANSWER = {"choices": [{"message": {"content": "Hello"}, "finish_reason": "stop"}]}


@pytest.fixture()
def engine(monkeypatch):
    """The program of the model: it notes what it receives."""
    async def lines():
        yield b"data: " + json.dumps({"choices": [{"delta": {"content": "Hello"}, "finish_reason": "stop"}]}).encode()
        yield b"\n\ndata: [DONE]\n\n"

    client = MagicMock()
    client.post = AsyncMock(return_value=httpx.Response(200, json=ANSWER))
    client.send = AsyncMock(return_value=SimpleNamespace(status_code=200, headers={}, extensions={}, aiter_bytes=lines, aclose=AsyncMock()))
    client.target = TARGET
    monkeypatch.setattr("orchestrator.gateway.services.http_proxy.get_http_client", lambda: client)
    monkeypatch.setattr("orchestrator.lifecycle_services.ensure_instance_ready", lambda _model: client.target)
    monkeypatch.setattr("orchestrator.lifecycle_services.touch_instance_last_used_at", lambda _id: None)
    return client


def ask(path: str, **body: object) -> httpx.Response:
    return TestClient(create_app(), raise_server_exceptions=False).post(path, json={"model": "demo", **body})


def message(**body: object) -> httpx.Response:
    return ask("/v1/messages", max_tokens=9, messages=QUESTION, tools=[TOOL], **body)


@pytest.mark.ac("MLX-189:AC1")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("choice", "sent"), [
    ({"type": "auto"}, "auto"),
    ({"type": "auto", "disable_parallel_tool_use": True}, "auto"),
    ({"type": "any"}, "required"),
    ({"type": "none"}, "none"),
    ({"type": "tool", "name": "look"}, {"type": "function", "function": {"name": "look"}}),
])
def test_the_four_tool_choices_of_anthropic(engine, choice, sent, stream) -> None:
    response = message(tool_choice=choice, stream=stream)
    assert response.status_code == 200
    assert "Hello" in response.text
    call = engine.build_request if stream else engine.post
    assert call.call_args.kwargs["json"]["tool_choice"] == sent


@pytest.mark.ac("MLX-189:AC1")
def test_no_tool_choice_is_sent_for_null(engine) -> None:
    assert message(tool_choice=None).status_code == 200
    assert "tool_choice" not in engine.post.call_args.kwargs["json"]


@pytest.mark.ac("MLX-189:AC1")
@pytest.mark.parametrize("choice", [{"type": "tool"}, {"type": ["auto"]}, {}, "other", 3])
def test_a_wrong_tool_choice_is_explained(engine, choice) -> None:
    response = message(tool_choice=choice)
    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert "tool_choice must have the type" in response.json()["error"]["message"]


@pytest.mark.ac("MLX-189:AC2")
def test_the_fields_that_ask_for_nothing_are_accepted(engine) -> None:
    response = ask(
        "/v1/responses", input="Hi", background=False, truncation="disabled",
        previous_response_id=None, conversation=None, prompt=None, max_tool_calls=None,
    )
    assert response.status_code == 200
    assert set(engine.post.call_args.kwargs["json"]) == {"model", "messages"}


@pytest.mark.ac("MLX-189:AC2")
@pytest.mark.parametrize(("field", "value"), [
    ("background", True), ("truncation", "auto"), ("previous_response_id", "resp_1"),
    ("conversation", {"id": "conv_1"}), ("prompt", {"id": "pmpt_1"}), ("max_tool_calls", 2),
])
def test_what_nadir_cannot_follow_is_refused(engine, field, value) -> None:
    response = ask("/v1/responses", input="Hi", **{field: value})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == field
    assert field in response.json()["error"]["message"]
    engine.post.assert_not_called()


SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}
FORMATS = [
    ("/v1/chat/completions", {"messages": QUESTION, "response_format": {"type": "json_object"}}),
    ("/v1/chat/completions", {
        "messages": QUESTION, "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}},
    }),
    ("/v1/responses", {"input": "Hi", "text": {"format": {"type": "json_schema", "name": "a", "schema": SCHEMA}}}),
    ("/api/chat", {"messages": QUESTION, "format": "json"}),
    ("/api/generate", {"prompt": "Hi", "format": SCHEMA}),
]


@pytest.mark.ac("MLX-189:AC3")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("path", "body"), FORMATS)
def test_a_json_format_with_a_draft_model_is_explained(engine, path, body, stream) -> None:
    engine.target = DRAFT
    response = ask(path, stream=stream, **body)
    assert response.status_code == 400
    assert "Remove the draft model" in response.text
    engine.post.assert_not_called()
    engine.send.assert_not_called()


@pytest.mark.ac("MLX-189:AC3")
@pytest.mark.parametrize(("target", "response_format"), [
    (TARGET, {"type": "json_object"}), (DRAFT, {"type": "text"}), (DRAFT, None),
])
def test_the_other_formats_still_go_to_the_model(engine, target, response_format) -> None:
    engine.target = target
    assert ask("/v1/chat/completions", messages=QUESTION, response_format=response_format).status_code == 200
    assert engine.post.call_args.kwargs["json"]["response_format"] == response_format


@pytest.mark.ac("MLX-189:AC3")
@pytest.mark.parametrize(("mode", "config", "expected"), [
    ("MULTIMODAL", {"advanced": {"draft_model": "demo", "draft_kind": "mtp"}}, False),
    ("MULTIMODAL", {"advanced": {"draft_model": ""}}, False),
    ("MULTIMODAL", None, False),
    ("TEXT", {"advanced": {"draft_model": "small"}}, True),
    ("TEXT", None, False),
    ("IMAGE", {"advanced": {"draft_model": "small"}}, False),
])
def test_only_a_text_model_with_a_draft_model_cannot_follow_a_format(mode, config, expected) -> None:
    assert _refuses_json(SimpleNamespace(launch_mode=mode, server_config=config)) is expected


@pytest.mark.ac("MLX-189:AC4")
@pytest.mark.parametrize(("path", "is_anthropic"), [("/v1/messages", True), ("/v1/responses", False)])
def test_an_unexpected_error_has_the_shape_of_the_api(monkeypatch, path, is_anthropic) -> None:
    def broken(_body: object) -> None:
        raise TypeError("secret detail")

    monkeypatch.setattr("orchestrator.gateway.services.anthropic_proxy.anthropic_request_to_chat", broken)
    monkeypatch.setattr("orchestrator.gateway.services.responses_proxy.responses_request_to_chat", broken)
    response = ask(path, input="Hi")
    assert response.status_code == 500
    content = response.json()
    assert (content.get("type") == "error") is is_anthropic
    assert content["error"]["type"] == ("api_error" if is_anthropic else "server_error")
    assert "secret" not in response.text
