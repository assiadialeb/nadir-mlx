"""No part of a request disappears without a word: Anthropic API and stop sequences (MLX-190)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import httpx
import pytest

from orchestrator.gateway.protocol.request_checks import warn_ignored
from orchestrator.gateway.services.chat_stop import StopCutter
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import MULTIMODAL, TEXT, USAGE, gateway

anthropic = pytest.importorskip("anthropic")
openai = pytest.importorskip("openai")

pytestmark = pytest.mark.ticket("MLX-190")

QUESTION = [{"role": "user", "content": "Hi"}]
PICTURE = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc"}}
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


@pytest.fixture()
def engine(monkeypatch):
    warn_ignored.cache_clear()
    return fake_engine.install(monkeypatch)


@pytest.fixture()
def claude(engine):
    """The official library of Anthropic, plugged to the gateway."""
    return anthropic.Anthropic(api_key="k", base_url="http://testserver", http_client=gateway(), max_retries=0)


@pytest.fixture()
def gpt(engine):
    """The official library of OpenAI, plugged to the gateway."""
    return openai.OpenAI(api_key="k", base_url="http://testserver/v1", http_client=gateway(), max_retries=0)


def ask(claude, *blocks, **options):
    messages = options.pop("messages", [{"role": "user", "content": list(blocks)}] if blocks else QUESTION)
    return claude.messages.create(**{"model": "demo", "max_tokens": 50, "messages": messages, **options})


def refusal(claude, *blocks, **options) -> str:
    with pytest.raises(anthropic.BadRequestError) as caught:
        ask(claude, *blocks, **options)
    return caught.value.body["error"]["message"]


@pytest.mark.ac("MLX-190:AC2")
def test_a_text_document_is_read_by_the_model(claude, engine) -> None:
    source = {"type": "text", "media_type": "text/plain", "data": "The code is 42."}
    ask(claude, {"type": "document", "title": "Notes", "source": source}, {"type": "text", "text": "Which code?"})
    content = engine.sent["messages"][0]["content"]
    assert content == "[Start of the document]\nNotes\nThe code is 42.\n[End of the document]\nWhich code?"


@pytest.mark.ac("MLX-190:AC2")
def test_a_document_in_blocks_and_a_search_result_are_read(claude, engine) -> None:
    parts = [{"type": "text", "text": "Page 1"}, PICTURE]
    found = {"type": "search_result", "title": "Site", "source": "https://a.test", "content": [{"type": "text", "text": "Found"}]}
    ask(claude, {"type": "document", "source": {"type": "content", "content": parts}}, found)
    content = engine.sent["messages"][0]["content"]
    texts = "".join(part.get("text", "") for part in content)
    assert "Page 1" in texts
    assert "Site\nhttps://a.test\nFound" in texts
    assert [part["type"] for part in content].count("image_url") == 1


@pytest.mark.ac("MLX-190:AC1")
def test_images_keep_their_place_and_can_be_a_web_address(claude, engine, monkeypatch) -> None:
    async def download(address: str) -> str:
        return f"data:image/png;base64,{address}"

    monkeypatch.setattr("orchestrator.gateway.services.request_media._download", download)
    link = {"type": "image", "source": {"type": "url", "url": "https://a.test/b.png"}}
    ask(claude, link, {"type": "text", "text": "Compare with"}, PICTURE)
    assert engine.sent["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,https://a.test/b.png"}},
        {"type": "text", "text": "Compare with"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
    ]


def tool_turn(*results) -> list[dict]:
    calls = [{"type": "tool_use", "id": result["tool_use_id"], "name": "look", "input": {}} for result in results]
    return [*QUESTION, {"role": "assistant", "content": calls}, {"role": "user", "content": list(results)}]


@pytest.mark.ac("MLX-190:AC2")
def test_the_image_of_a_tool_follows_all_the_results(claude, engine) -> None:
    ask(claude, messages=tool_turn(
        {"type": "tool_result", "tool_use_id": "t1", "content": [PICTURE]},
        {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "done"}]},
    ))
    first, second, after = engine.sent["messages"][2:]
    assert (first["role"], second["role"], after["role"]) == ("tool", "tool", "user")
    assert "images of the next message" in first["content"]
    assert second["content"] == "done"
    assert after["content"] == [
        {"type": "text", "text": "Images of the tool result t1:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
    ]


@pytest.mark.ac("MLX-190:AC1")
def test_a_tool_that_failed_says_it_to_the_model(claude, engine) -> None:
    ask(claude, messages=tool_turn({"type": "tool_result", "tool_use_id": "t1", "content": "no file", "is_error": True}))
    assert engine.sent["messages"][-1]["content"] == "The tool failed: no file"


@pytest.mark.ac("MLX-190:AC1")
def test_an_empty_tool_result_is_accepted(claude, engine) -> None:
    ask(claude, messages=tool_turn({"type": "tool_result", "tool_use_id": "t1"}))
    assert engine.sent["messages"][-1] == {"role": "tool", "tool_call_id": "t1", "content": ""}


PDF = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "abc"}}


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize(("block", "field"), [
    (PDF, "messages.0.content.0.source"),
    ({"type": "document", "source": {"type": "file", "file_id": "f"}}, "messages.0.content.0.source"),
    ({"type": "image", "source": {"type": "file", "file_id": "f"}}, "messages.0.content.0.source"),
    ({"type": "image", "source": {"type": "url", "url": "file:///etc/hosts"}}, "messages.0.content.0.source"),
    ({"type": "container_upload", "file_id": "f"}, "messages.0.content.0"),
    ({"type": "tool_result", "tool_use_id": "t", "content": [PDF]}, "messages.0.content.0.content.0.source"),
])
def test_a_part_that_cannot_be_read_is_named(claude, engine, block, field) -> None:
    assert refusal(claude, block).startswith(f"{field}: ")
    assert not engine.requests


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize(("options", "field"), [
    ({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}, "tools.0.type"),
    ({"tools": ["look"]}, "tools.0.type"),
    ({"extra_body": {"tools": "look"}}, "tools"),
    ({"extra_body": {"mcp_servers": [{"type": "url", "url": "https://a.test"}]}}, "mcp_servers"),
    ({"extra_body": {"output_config": {"format": {"type": "xml"}}}}, "output_config.format"),
    ({"extra_body": {"output_format": {"type": "xml"}}}, "output_format"),
    ({"extra_body": {"stop_sequences": "END"}}, "stop_sequences"),
    ({"system": [PICTURE]}, "system.0"),
    ({"messages": [{"role": "assistant", "content": [PICTURE]}]}, "messages.0.content.0"),
    ({"messages": [{"role": "user", "content": None}]}, "messages.0.content"),
])
def test_a_field_that_cannot_be_followed_is_named(claude, engine, options, field) -> None:
    assert refusal(claude, **options).startswith(f"{field}: ")
    assert not engine.requests


@pytest.mark.ac("MLX-190:AC1")
def test_the_options_of_the_answer_reach_the_model(claude, engine) -> None:
    ask(claude, extra_body={"top_k": 5, "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}})
    assert engine.sent["top_k"] == 5
    assert engine.sent["response_format"]["type"] == "json_schema"
    assert engine.sent["response_format"]["json_schema"]["schema"] == SCHEMA


@pytest.mark.ac("MLX-190:AC1")
def test_an_option_without_effect_is_said_once_in_the_log(claude, engine, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            ask(claude, service_tier="auto", tools=[{"name": "look", "input_schema": SCHEMA, "strict": True}])
    ignored = [record.getMessage() for record in caplog.records if "without effect" in record.getMessage()]
    assert len(ignored) == 2
    assert "service_tier" in ignored[0]
    assert "tools.strict" in ignored[1]


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("thinking", "shown"), [
    ({"type": "enabled", "budget_tokens": 1024}, True),
    ({"type": "adaptive"}, True),
    ({"type": "adaptive", "display": "omitted"}, False),
    ({"type": "disabled"}, False),
])
def test_the_reasoning_is_returned_when_it_is_asked(claude, engine, thinking, shown, stream) -> None:
    engine.message, engine.deltas = {"reasoning": "hmm"}, [{"reasoning": "hmm"}]
    if stream:
        with claude.messages.stream(model="demo", max_tokens=50, messages=QUESTION, thinking=thinking) as events:
            answer = events.get_final_message()
    else:
        answer = ask(claude, thinking=thinking)
    assert engine.sent["chat_template_kwargs"]["enable_thinking"] is (thinking["type"] != "disabled")
    assert [block.type for block in answer.content] == (["thinking", "text"] if shown else ["text"])


@pytest.mark.ac("MLX-190:AC1")
def test_the_effort_goes_with_an_adaptive_reasoning(claude, engine) -> None:
    ask(claude, extra_body={"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}})
    assert engine.sent["chat_template_kwargs"] == {"enable_thinking": True, "thinking_budget": 1024}


@pytest.mark.ac("MLX-190:AC4")
@pytest.mark.parametrize("target", [MULTIMODAL, TEXT])
@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_says_which_stop_sequence_ended_the_answer(claude, engine, target, stream) -> None:
    engine.target, engine.pieces = target, ("One E", "ND two", " three", " four")
    if stream:
        with claude.messages.stream(model="demo", max_tokens=50, messages=QUESTION, stop_sequences=["END"]) as events:
            answer = events.get_final_message()
    else:
        answer = ask(claude, stop_sequences=["END"])
    assert (answer.content[0].text, answer.stop_reason, answer.stop_sequence) == ("One ", "stop_sequence", "END")
    assert answer.usage.output_tokens == 2
    # The model stops there: the rest is not even written.
    assert engine.stream.closed
    assert engine.stream.read == 2
    assert "stop" not in engine.sent


@pytest.mark.ac("MLX-190:AC4")
def test_an_answer_without_the_stop_sequence_is_whole(claude, engine) -> None:
    engine.pieces, engine.finish = ("One E", "N"), "length"
    answer = ask(claude, stop_sequences=["END"])
    assert (answer.content[0].text, answer.stop_reason, answer.stop_sequence) == ("One EN", "max_tokens", None)
    assert (answer.usage.input_tokens, answer.usage.output_tokens) == (USAGE["prompt_tokens"], USAGE["completion_tokens"])


@pytest.mark.ac("MLX-190:AC4")
def test_tools_and_reasoning_survive_a_stop_sequence(claude, engine) -> None:
    call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "look", "arguments": '{"a":"END"}'}}
    engine.deltas, engine.pieces = [{"reasoning": "END?"}, {"content": "I look E"}, {"tool_calls": [call]}], ()
    engine.finish = "tool_calls"
    answer = ask(claude, stop_sequences=["END"], thinking={"type": "adaptive"})
    assert [block.type for block in answer.content] == ["thinking", "text", "tool_use"]
    assert answer.content[1].text == "I look E"
    assert answer.content[2].input == {"a": "END"}
    assert answer.stop_reason == "tool_use"


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize("stop", ["END", ["none", "END"]])
def test_openai_stop_works_on_a_multimodal_server(gpt, engine, stop) -> None:
    engine.pieces = ("One E", "ND two")
    answer = gpt.chat.completions.create(model="demo", messages=QUESTION, stop=stop)
    assert (answer.choices[0].message.content, answer.choices[0].finish_reason) == ("One ", "stop")
    assert answer.usage.completion_tokens == 2


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize("usage", [False, True])
def test_openai_stop_in_a_stream(gpt, engine, usage) -> None:
    engine.pieces = ("One E", "ND two")
    options = {"stream_options": {"include_usage": True}} if usage else {}
    chunks = list(gpt.chat.completions.create(model="demo", messages=QUESTION, stop="END", stream=True, **options))
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "One "
    assert [chunk for chunk in chunks if chunk.choices][-1].choices[0].finish_reason == "stop"
    assert bool(chunks[-1].usage) is usage


@pytest.mark.ac("MLX-190:AC1")
def test_a_text_server_applies_the_stop_itself(gpt, engine) -> None:
    engine.target = TEXT
    gpt.chat.completions.create(model="demo", messages=QUESTION, stop="END")
    assert engine.sent["stop"] == "END"
    assert "stream" not in engine.sent


@pytest.mark.ac("MLX-190:AC1")
@pytest.mark.parametrize(("options", "field"), [
    ({"extra_body": {"stop": 3}}, "stop"), ({"stop": "END", "logprobs": True}, "logprobs"),
])
def test_a_stop_that_cannot_be_followed_is_refused(gpt, engine, options, field) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        gpt.chat.completions.create(model="demo", messages=QUESTION, **options)
    assert caught.value.param == field


@pytest.mark.ac("MLX-190:AC1")
def test_an_engine_error_is_not_hidden_by_a_stop(gpt, claude, engine) -> None:
    engine.error = (500, {"error": {"message": "broken", "type": "server_error"}})
    with pytest.raises(openai.InternalServerError, match="broken"):
        gpt.chat.completions.create(model="demo", messages=QUESTION, stop="END")
    engine.error = (404, {"error": "no such thing"})
    with pytest.raises(anthropic.NotFoundError, match="no such thing"):
        ask(claude)


@pytest.mark.ac("MLX-190:AC1")
def test_an_error_in_the_middle_of_an_answer_is_returned(gpt, engine, monkeypatch) -> None:
    monkeypatch.setattr(engine, "_lines", lambda _body: [b'data: {"error": {"message": "lost"}}\n\n'])
    with pytest.raises(openai.InternalServerError, match="lost"):
        gpt.chat.completions.create(model="demo", messages=QUESTION, stop="END")


@pytest.mark.ac("MLX-190:AC1")
def test_an_image_for_a_text_model_is_explained(claude, engine) -> None:
    engine.target, engine.error = TEXT, (404, {"error": "Only 'text' content type is supported."})
    assert refusal(claude, PICTURE) == "messages: 'demo' reads text only, not images. Use a Multimodal server for them."


@pytest.mark.parametrize(("pieces", "shown"), [
    (("a", "b", "c"), "ab"), (("abcd",), "ab"), (("ab", "x"), "abx"), (("xc", "d"), "xcd"),
])
@pytest.mark.ac("MLX-190:AC4")
def test_the_cut_does_not_depend_on_the_pieces(pieces, shown) -> None:
    cutter = StopCutter(["cde", "bca"] if shown != "ab" else ["c", "cd"])
    text = "".join(cutter.feed(piece, last=index == len(pieces) - 1) for index, piece in enumerate(pieces))
    assert text == shown


TOOL = {"name": "look", "description": "Look at a thing " * 20, "input_schema": SCHEMA}


@pytest.fixture()
def running(engine, monkeypatch):
    snapshot = SimpleNamespace(running_targets={"demo": MULTIMODAL})
    monkeypatch.setattr("orchestrator.gateway.services.anthropic_proxy.get_route_snapshot", lambda: snapshot)
    return snapshot.running_targets


@pytest.mark.ac("MLX-190:AC3")
def test_the_model_counts_the_tokens_with_the_tools(claude, engine, running) -> None:
    engine.counted = httpx.Response(200, json={"input_tokens": 321})
    document = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Long"}}
    counted = claude.messages.count_tokens(model="Demo", tools=[TOOL], messages=[{"role": "user", "content": [document]}])
    assert counted.input_tokens == 321
    path, body = engine.requests[-1]
    assert path == "/v1/messages/count_tokens"
    assert body["tools"] == [TOOL]
    assert body["thinking"] == {"type": "disabled"}
    assert [part["type"] for part in body["messages"][0]["content"]] == ["text", "text", "text"]


@pytest.mark.ac("MLX-190:AC3")
@pytest.mark.parametrize("state", ["stopped", "text", "broken", "wrong"])
def test_the_guess_counts_the_tools_too(claude, engine, running, state) -> None:
    running.update({"demo": TEXT} if state == "text" else {})
    if state == "stopped":
        running.clear()
    engine.counted = httpx.Response(200, text="oops") if state == "broken" else httpx.Response(200, json=[])
    count = claude.messages.count_tokens
    alone = count(model="demo", messages=QUESTION).input_tokens
    with_tools = count(model="demo", messages=QUESTION, tools=[TOOL]).input_tokens
    with_image = count(model="demo", messages=[{"role": "user", "content": [PICTURE]}]).input_tokens
    assert alone == 1
    assert with_tools > 80
    assert with_image >= 1000
    assert len(engine.requests) == (0 if state in ("stopped", "text") else 3)
