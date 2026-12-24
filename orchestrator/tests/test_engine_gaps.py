"""What the engines do not read is done by the gateway, or refused (MLX-190)."""

from __future__ import annotations

import logging
from dataclasses import replace

import pytest

from orchestrator.gateway.protocol.request_checks import warn_ignored
from orchestrator.gateway.services.engine_gaps import apply_tool_choice
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import TEXT, gateway

openai = pytest.importorskip("openai")
anthropic = pytest.importorskip("anthropic")

pytestmark = [pytest.mark.ticket("MLX-190"), pytest.mark.ac("MLX-190:AC5")]

QUESTION = [{"role": "system", "content": "Short"}, {"role": "user", "content": "Hi"}]


def tool(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def named(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


@pytest.fixture()
def engine(monkeypatch):
    warn_ignored.cache_clear()
    engine = fake_engine.install(monkeypatch)
    engine.target = TEXT
    return engine


@pytest.fixture()
def gpt(engine):
    return openai.OpenAI(api_key="k", base_url="http://testserver/v1", http_client=gateway(), max_retries=0)


def ask(gpt, **options):
    return gpt.chat.completions.create(**{"model": "demo", "messages": QUESTION, **options})


def names(engine) -> list[str]:
    return [item["function"]["name"] for item in engine.sent.get("tools", [])]


@pytest.mark.parametrize(("choice", "left", "told"), [
    ("auto", ["a", "b"], ""), ("none", [], ""), ("required", ["a", "b"], "You must call one or more"),
    (named("b"), ["b"], "You must call the 'b' function"),
])
def test_a_text_model_follows_the_choice_of_a_tool(gpt, engine, choice, left, told) -> None:
    ask(gpt, tools=[tool("a"), tool("b")], tool_choice=choice)
    assert names(engine) == left
    assert engine.sent.get("tool_choice") == ("auto" if choice == "auto" else None)
    system, question = engine.sent["messages"]
    assert system == QUESTION[0]
    assert question["content"].startswith("Hi") and told in question["content"]
    assert bool(told) == (question["content"] != "Hi")


def test_a_multimodal_engine_does_it_itself(gpt, engine) -> None:
    engine.target = fake_engine.MULTIMODAL
    ask(gpt, tools=[tool("a")], tool_choice="required")
    assert (engine.sent["tool_choice"], engine.sent["messages"]) == ("required", QUESTION)


def test_the_choice_works_in_the_other_apis(engine) -> None:
    claude = anthropic.Anthropic(api_key="k", base_url="http://testserver", http_client=gateway(), max_retries=0)
    tools = [{"name": name, "input_schema": {"type": "object"}} for name in ("a", "b")]
    claude.messages.create(
        model="demo", max_tokens=9, messages=[{"role": "user", "content": "Hi"}], tools=tools,
        tool_choice={"type": "tool", "name": "a"},
    )
    assert names(engine) == ["a"]


@pytest.mark.parametrize(("messages", "last"), [
    ([{"role": "user", "content": [{"type": "text", "text": "Hi"}]}], [{"type": "text", "text": "Hi"}]),
    ([{"role": "assistant", "content": "Hi"}], None),
    ("not a list", None),
])
def test_the_order_is_added_to_any_conversation(messages, last) -> None:
    sent = apply_tool_choice(TEXT, {"messages": messages, "tools": [tool("a")], "tool_choice": "required"})["messages"]
    if last:
        assert sent[-1]["content"][:-1] == last
    if isinstance(messages, list):
        assert "You must call" in str(sent[-1]["content"])
    else:
        assert sent == messages


@pytest.mark.parametrize(("options", "field"), [
    ({"tool_choice": "required"}, "tool_choice"),
    ({"tools": [tool("a")], "tool_choice": named("c")}, "tool_choice"),
    ({"tools": [tool("a")], "tool_choice": {"type": "custom"}}, "tool_choice"),
    ({"n": 2}, "n"),
    ({"functions": [{"name": "a"}]}, "functions"),
    ({"modalities": ["text", "audio"]}, "modalities"),
])
def test_what_no_engine_can_do_is_refused(gpt, engine, options, field) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        ask(gpt, **options)
    assert caught.value.param == field
    assert not engine.requests


def test_one_answer_too_for_the_old_completions(gpt, engine) -> None:
    with pytest.raises(openai.BadRequestError, match="n: a model"):
        gpt.completions.create(model="demo", prompt="Hi", n=3)


def test_an_option_without_effect_is_in_the_log(gpt, engine, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        ask(gpt, n=1, parallel_tool_calls=False, store=False, service_tier="auto", verbosity="low")
    ignored = [record.args[0] for record in caplog.records if "without effect" in record.msg]
    assert ignored == ["parallel_tool_calls", "verbosity"]


@pytest.mark.parametrize("error", [
    (404, {"error": "response_format: Invalid type: banana"}), (400, {"detail": "response_format: Invalid type: banana"}),
])
def test_a_format_refused_by_the_engine_is_a_clear_400(gpt, engine, error) -> None:
    engine.error = error
    with pytest.raises(openai.BadRequestError, match="response_format: Invalid type: banana"):
        ask(gpt, response_format={"type": "json_object"})


def test_a_draft_model_cannot_follow_a_format(gpt, engine) -> None:
    engine.target = replace(TEXT, has_accelerator=True)
    with pytest.raises(openai.BadRequestError) as caught:
        ask(gpt, response_format={"type": "json_object"})
    assert caught.value.param == "response_format"
