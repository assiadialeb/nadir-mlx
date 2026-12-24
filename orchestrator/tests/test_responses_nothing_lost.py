"""No part of a Responses request disappears without a word (MLX-190)."""

from __future__ import annotations

import base64
import logging

import pytest

from orchestrator.gateway.protocol.request_checks import warn_ignored
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import gateway

openai = pytest.importorskip("openai")

pytestmark = pytest.mark.ticket("MLX-190")

PATCH = {"type": "custom", "name": "patch", "description": "Changes a file"}
LOOK = {"type": "function", "name": "look", "parameters": {"type": "object", "properties": {}}, "strict": False}
PICTURE = {"type": "input_image", "image_url": "data:image/png;base64,abc", "detail": "auto"}
SENT_PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}


@pytest.fixture()
def engine(monkeypatch):
    warn_ignored.cache_clear()
    return fake_engine.install(monkeypatch)


@pytest.fixture()
def gpt(engine):
    """The official library of OpenAI, plugged to the gateway."""
    return openai.OpenAI(api_key="k", base_url="http://testserver/v1", http_client=gateway(), max_retries=0)


def ask(gpt, content="Hi", **options):
    return gpt.responses.create(**{"model": "demo", "input": content, **options})


def events(gpt, **options) -> list:
    return list(ask(gpt, stream=True, **options))


def call(name: str, arguments: str) -> dict:
    return {"index": 0, "id": "c1", "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.mark.ac("MLX-190:AC1")
def test_a_custom_tool_reaches_the_model_with_its_grammar(gpt, engine, caplog) -> None:
    grammar = {"type": "grammar", "syntax": "lark", "definition": "start: WORD"}
    with caplog.at_level(logging.WARNING):
        ask(gpt, tools=[{**PATCH, "format": grammar}, LOOK], tool_choice={"type": "custom", "name": "patch"})
    custom, function = (tool["function"] for tool in engine.sent["tools"])
    assert custom["name"] == "patch"
    assert custom["description"] == "Changes a file\nThe input must follow this lark grammar:\nstart: WORD"
    assert custom["parameters"]["required"] == ["input"]
    assert function["name"] == "look"
    assert engine.sent["tool_choice"] == {"type": "function", "function": {"name": "patch"}}
    assert "tools.format.grammar" in caplog.text


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize(("written", "expected"), [('{"input":"a\\nb"}', "a\nb"), ("a b", "a b"), ('{"text":"a"}', '{"text":"a"}')])
def test_the_call_of_a_custom_tool_has_its_own_shape(gpt, engine, written, expected) -> None:
    engine.pieces, engine.finish = (), "tool_calls"
    engine.message, engine.deltas = {"tool_calls": [call("patch", written)]}, [{"tool_calls": [call("patch", written)]}]
    item = ask(gpt, tools=[PATCH]).output[0]
    assert (item.type, item.name, item.input, item.call_id) == ("custom_tool_call", "patch", expected, "c1")

    received = events(gpt, tools=[PATCH])
    kinds = [event.type for event in received]
    assert "response.function_call_arguments.delta" not in kinds
    assert next(e for e in received if e.type == "response.custom_tool_call_input.done").input == expected
    assert received[-1].response.output[0].input == expected


@pytest.mark.ac("MLX-190:AC1")
def test_a_function_call_keeps_the_text_of_the_model_in_a_stream(gpt, engine) -> None:
    engine.pieces, engine.finish, engine.deltas = (), "tool_calls", [{"tool_calls": [call("look", '{"b": 1, "a": 2}')]}]
    received = events(gpt, tools=[LOOK])
    pieces = "".join(event.delta for event in received if event.type == "response.function_call_arguments.delta")
    assert pieces == received[-1].response.output[0].arguments == '{"b": 1, "a": 2}'


@pytest.mark.ac("MLX-190:AC1")
def test_a_whole_agent_turn_is_given_back_to_the_model(gpt, engine) -> None:
    ask(gpt, [
        {"role": "user", "content": "Go"},
        {"type": "reasoning", "id": "r1", "summary": [{"type": "summary_text", "text": "I look first"}]},
        {"type": "custom_tool_call", "call_id": "c1", "name": "patch", "input": "a b"},
        {"type": "function_call", "call_id": "c2", "name": "look", "arguments": "{}"},
        {"type": "custom_tool_call_output", "call_id": "c1", "output": "done"},
        {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "Seen"}, PICTURE]},
        {"role": "user", "content": "And now?"},
    ])
    question, calls, first, second, after = engine.sent["messages"]
    assert question == {"role": "user", "content": "Go"}
    assert calls["reasoning_content"] == "I look first"
    assert [item["function"]["arguments"] for item in calls["tool_calls"]] == ['{"input":"a b"}', "{}"]
    assert first == {"role": "tool", "tool_call_id": "c1", "content": "done"}
    assert second == {"role": "tool", "tool_call_id": "c2", "content": "Seen"}
    assert after["content"] == [
        {"type": "text", "text": "Images of the tool result c2:"}, SENT_PICTURE, {"type": "text", "text": "And now?"},
    ]


@pytest.mark.ac("MLX-190:AC1")
def test_the_image_of_a_tool_at_the_end_is_not_lost(gpt, engine) -> None:
    ask(gpt, [
        {"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [PICTURE]},
    ])
    assert "images of the next message" in engine.sent["messages"][1]["content"]
    assert engine.sent["messages"][2]["content"][1] == SENT_PICTURE


@pytest.mark.ac("MLX-190:AC1")
def test_the_parts_of_a_message_keep_their_place(gpt, engine) -> None:
    text = "data:text/plain;base64," + base64.b64encode("Été".encode()).decode()
    ask(gpt, [{"role": "user", "content": [
        PICTURE, {"type": "input_text", "text": "Compare"}, {"type": "input_file", "filename": "a.txt", "file_data": text},
    ]}])
    picture, question, document = engine.sent["messages"][0]["content"]
    assert (picture, question["text"]) == (SENT_PICTURE, "Compare")
    assert document["text"] == "[Start of the document]\na.txt\nÉté\n[End of the document]\n"


@pytest.mark.ac("MLX-190:AC1")
def test_the_allowed_tools_are_the_only_ones_given(gpt, engine) -> None:
    choice = {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "look"}]}
    ask(gpt, tools=[PATCH, LOOK], tool_choice=choice)
    assert [tool["function"]["name"] for tool in engine.sent["tools"]] == ["look"]
    assert engine.sent["tool_choice"] == "required"


def message(part) -> list:
    return [{"role": "user", "content": [part]}]


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize(("options", "field"), [
    ({"content": [{"type": "item_reference", "id": "x"}]}, "input.0"),
    ({"content": [{"type": "function_call", "call_id": "c"}]}, "input.0.name"),
    ({"content": [{"role": "user", "content": 3}]}, "input.0.content"),
    ({"content": message({"type": "input_file", "file_id": "f"})}, "input.0.content.0"),
    ({"content": message({"type": "input_file", "file_data": "data:text/plain;base64,é"})}, "input.0.content.0.file_data"),
    ({"content": message({"type": "input_image", "file_id": "f"})}, "input.0.content.0.image_url"),
    ({"content": message({"type": "video"})}, "input.0.content.0"),
    ({"tools": [LOOK, {"type": "file_search", "vector_store_ids": []}]}, "tools.1.type"),
    ({"tools": [{"type": "web_search"}]}, "tools.0.type"),
    ({"tools": [{"type": "function"}]}, "tools.0.name"),
    ({"tools": [{"type": "custom"}]}, "tools.0.name"),
    ({"extra_body": {"tools": "look"}}, "tools"),
    ({"tools": [LOOK], "tool_choice": {"type": "web_search"}}, "tool_choice"),
    ({"extra_body": {"text": {"format": {"type": "xml"}}}}, "text.format"),
    ({"extra_body": {"instructions": ["a"]}}, "instructions"),
])
def test_what_cannot_be_read_is_named(gpt, engine, options, field) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        ask(gpt, **options)
    assert caught.value.param == field
    assert not engine.requests


@pytest.mark.ac("MLX-190:AC1")
def test_what_does_nothing_is_said_in_the_log(gpt, engine, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        ask(gpt, tools=[LOOK, {"type": "web_search"}], text={"verbosity": "low"}, parallel_tool_calls=False, store=False)
    assert [tool["function"]["name"] for tool in engine.sent["tools"]] == ["look"]
    ignored = [record.args[0] for record in caplog.records if "without effect" in record.msg]
    assert ignored == ["text.verbosity", "tools: web_search", "parallel_tool_calls"]


@pytest.mark.ac("MLX-190:AC4")
@pytest.mark.parametrize(("finish", "status"), [("length", "incomplete"), ("stop", "completed")])
def test_a_cut_answer_says_so(gpt, engine, finish, status) -> None:
    engine.finish = finish
    whole, last = ask(gpt), events(gpt)[-1]
    assert last.type == f"response.{status}"
    for response in (whole, last.response):
        assert response.status == status
        assert response.output[0].status == status
        assert response.output_text == "Hello"
        assert (response.incomplete_details and response.incomplete_details.reason) == (
            "max_output_tokens" if finish == "length" else None
        )


@pytest.mark.ac("MLX-190:AC4")
def test_the_other_apis_say_that_an_answer_is_cut(gpt, engine) -> None:
    engine.finish = "length"
    question = [{"role": "user", "content": "Hi"}]
    assert gpt.chat.completions.create(model="demo", messages=question).choices[0].finish_reason == "length"
    ollama = gateway().post("http://testserver/api/chat", json={"model": "demo", "messages": question, "stream": False})
    assert ollama.json()["done_reason"] == "length"
