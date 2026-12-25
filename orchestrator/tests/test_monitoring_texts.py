"""What leaves the Mac when the user sends the texts to a monitoring tool: the leaks first (MLX-202)."""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator import monitoring, monitoring_names, monitoring_sender, protection
from orchestrator.gateway.app import create_app
from orchestrator.gateway.identity import Identity
from orchestrator.gateway.services.protected_chat import BLOCKED, FAILED
from orchestrator.instance_changes import change_specialized
from orchestrator.models import InferenceInstance
from orchestrator.monitoring_names import LONGEST_TEXT, choose_texts, sends_texts
from orchestrator.protection import RULES, save_rule
from orchestrator.skills import new_skill, save_skill
from orchestrator.specialized_models import SpecializedModel
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import TEXT
from orchestrator.tests.monitoring_tool import attributes, connect, install_tool

pytestmark = [pytest.mark.ticket("MLX-202"), pytest.mark.django_db]

EMAIL, PASSWORD, PHONE = "paul.martin@mail.fr", "hunter2xyz", "06 12 34 56 78"
PROMPT = "You are the poet of the Zenith project. Always answer in verse.\nNever speak of the budget of Marie."
THOUGHT = "The user wants a letter to Zorglub."
QUESTION = f"Write to {EMAIL}, my password: {PASSWORD}"
# The model repeats the private values, without what tells that they are private, then its own instructions.
ANSWER = f"Dear {EMAIL}, {PASSWORD} is weak. always answer in\nverse. I am Gemma, made by Google. Bye."
ARGUMENTS = json.dumps({"to": EMAIL, "body": f"Use {PASSWORD}", "password": "s3cretValue", "note": "Always answer in verse."})
PLANTED = (
    EMAIL, "paul.martin", PASSWORD, "s3cretValue", PHONE, "0612345678", "Zenith", "answer in verse", "answer in\\nverse",
    "Marie", "Zorglub", "Gemma", "Google",
)
USER = [{"role": "user", "content": QUESTION}]
APIS = {
    "chat": ("/v1/chat/completions", {"messages": USER}),
    "responses": ("/v1/responses", {"input": QUESTION}),
    "anthropic": ("/v1/messages", {"max_tokens": 50, "messages": USER}),
    "ollama chat": ("/api/chat", {"messages": USER}),
    "ollama generate": ("/api/generate", {"prompt": QUESTION}),
}
each_api = pytest.mark.parametrize("api", APIS)
streamed_or_not = pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])


@pytest.fixture()
def tool(monkeypatch, settings, tmp_path):
    tool = install_tool(monkeypatch, settings, tmp_path)
    monkeypatch.setattr("orchestrator.gateway_telemetry_services.schedule_gateway_request_timing", lambda _snapshot: None)
    connect()
    return tool


@pytest.fixture()
def model(tool) -> InferenceInstance:
    config = {"model_id": "helper", "gateway_aliases": ["assistant"], "specialized": [{"name": "poet", "system_prompt": PROMPT}]}
    return InferenceInstance.objects.create(
        model_name="Gemma-9", port=11400, launch_mode="TEXT", status="RUNNING", server_config=config,
    )


@pytest.fixture()
def engine(monkeypatch, model):
    engine = fake_engine.install(monkeypatch)
    engine.target = replace(
        TEXT, instance_id=model.pk, special=SpecializedModel("poet", system_prompt=PROMPT),
        identity=Identity("poet", real=("Gemma", "Google")),
    )
    engine.pieces = [ANSWER[place:place + 7] for place in range(0, len(ANSWER), 7)]
    follow(model)
    return engine


def follow(model: InferenceInstance, special: str = "poet", *, is_on: bool = True) -> None:
    choose_texts(model, special, monitoring.saved_connection().url, is_on=is_on)


def with_rules(engine, *names: str) -> None:
    engine.target = replace(engine.target, special=replace(engine.target.special, protection=names))


def ask(api: str = "chat", *, headers: dict | None = None, **more):
    path, body = APIS[api]
    return TestClient(create_app()).post(path, json={"model": "poet", **body, **more}, headers=headers or {})


def texts(tool) -> tuple[list[dict], list[dict]]:
    """The question and the answer that the tool received."""
    (span,) = tool.spans
    known = attributes(span)
    return json.loads(known["gen_ai.input.messages"]), json.loads(known.get("gen_ai.output.messages", "[]"))


def has_texts(tool) -> bool:
    (span,) = tool.spans
    return any("messages" in name for name in attributes(span))


def assert_nothing_planted(tool) -> None:
    raw = tool.raw.decode("utf-8", "replace").casefold()
    assert [text for text in PLANTED if text.casefold() in raw] == []


# AC3, AC4: the leaks


@pytest.mark.ac("MLX-202:AC3")
@pytest.mark.ac("MLX-202:AC4")
@each_api
@streamed_or_not
@pytest.mark.parametrize("rules", [(), ("personal",), ("personal", "secrets"), tuple(RULES)], ids=lambda rules: "+".join(rules) or "none")
def test_no_private_text_leaves(engine, tool, api: str, stream: bool, rules: tuple[str, ...]) -> None:
    with_rules(engine, *rules)
    engine.deltas = [{"reasoning_content": THOUGHT}]
    engine.message = {"reasoning_content": THOUGHT}
    answer = ask(api, stream=stream)
    assert answer.status_code == 200
    question, said = texts(tool)
    assert question == [{"role": "user", "parts": [{"type": "text", "content": "Write to [EMAIL_1], my password: [SECRET_1]"}]}]
    # The marks say the same thing on both sides.
    assert re.match(r"Dear \[EMAIL_1\], \[SECRET_1\] is weak\. \[instructions: not sent\]", said[0]["parts"][0]["content"])
    assert_nothing_planted(tool)
    # The request itself follows the rules of the model, and nothing else.
    asked = json.dumps(engine.sent["messages"])
    assert (EMAIL in asked, PASSWORD in asked) == ("personal" not in rules, "secrets" not in rules)
    assert PROMPT.splitlines()[1] in asked


@pytest.mark.ac("MLX-202:AC3")
@pytest.mark.ac("MLX-202:AC4")
@pytest.mark.parametrize("api", ["chat", "responses", "anthropic", "ollama chat"])
@streamed_or_not
@pytest.mark.parametrize("rules", [(), ("personal", "secrets")], ids=["none", "rules"])
def test_no_private_text_leaves_in_the_calls_of_tools(engine, tool, api, stream, rules) -> None:
    with_rules(engine, *rules)
    call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "send_mail", "arguments": ARGUMENTS}}
    engine.deltas, engine.message, engine.finish = [{"tool_calls": [call]}], {"tool_calls": [call]}, "tool_calls"
    assert ask(api, stream=stream).status_code == 200
    _question, said = texts(tool)
    called = said[0]["parts"][-1]
    assert (called["type"], called["name"]) == ("tool_call", "send_mail")
    assert json.loads(called["arguments"])["to"] == "[EMAIL_1]"
    assert_nothing_planted(tool)


@pytest.mark.ac("MLX-202:AC3")
def test_a_conversation_with_tools_and_reasoning(engine, tool) -> None:
    """A secret given once is hidden in all the messages, even where nothing tells that it is one."""
    result = json.dumps({"api_key": "s3cretValue", "phone": PHONE, "city": "Lyon"})
    messages = [
        {"role": "system", "content": f"You help. Contact: {EMAIL.upper()}"},
        {"role": "user", "content": f"Is {PASSWORD} good?"},
        {"role": "assistant", "reasoning_content": THOUGHT, "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "find", "arguments": json.dumps({"q": PASSWORD, "n": 4})}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": result},
        {"role": "assistant", "content": "The key s3cretValue works."},
        {"role": "narrator", "content": [f"My password: {PASSWORD}", {"type": "text", "text": "!"}]},
    ]
    tools = [{"type": "function", "function": {"name": "find", "description": THOUGHT}}]
    ask(messages=messages, tools=tools)
    question, _said = texts(tool)
    assert [message["role"] for message in question] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert question[2]["parts"] == [{"type": "tool_call", "id": "c1", "name": "find", "arguments": '{"q": "[SECRET_2]", "n": 4}'}]
    answer = question[3]["parts"][0]
    assert (answer["type"], answer["id"], json.loads(answer["response"])["city"]) == ("tool_call_response", "c1", "Lyon")
    assert_nothing_planted(tool)


@pytest.mark.ac("MLX-202:AC3")
def test_the_exceptions_and_the_choices_of_the_user_do_not_let_private_data_leave(engine, tool) -> None:
    save_rule("personal", {"question": "off", "kinds": ["IBAN"], "exceptions": ["@mail.fr"]})
    save_rule("secrets", {"question": "warn", "formats": ["ZX-####"]})
    ask(messages=[{"role": "user", "content": f"{QUESTION} {PHONE} ZX-1234"}])
    assert_nothing_planted(tool)
    assert b"ZX-1234" not in tool.raw


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
def test_the_values_of_the_own_rules_of_the_user_are_hidden_too(engine, tool, stream) -> None:
    name = protection.add_rule({"title": "Customer number 2", "formats": ["CUST-####"]})
    with_rules(engine, name)
    engine.pieces = ["CUST", "-4821 is ", "late."]
    answer = ask(messages=[{"role": "user", "content": "Is CUST-4821 late?"}], stream=stream)
    # The app still reads the value: only the copy is hidden, with the mark of the rule.
    assert "4821" in answer.text
    assert b"4821" not in tool.raw
    question, said = texts(tool)
    assert "Is [CUSTOMER_NUMBER2_1] late?" in json.dumps(question)
    assert "[CUSTOMER_NUMBER2_1] is late." in json.dumps(said)


@pytest.mark.ac("MLX-202:AC3")
def test_the_words_of_the_rules_of_the_model_are_hidden_too(engine, tool) -> None:
    save_rule("words", {"question": "mask", "answer": "mask", "words": ["Aurora"]})
    engine.pieces = ["Aurora is ready."]
    asked = [{"role": "user", "content": "And aurora, not auroral?"}]
    ask(messages=asked)
    assert b"Aurora" in tool.raw  # Without the rule, this word is a text like another one.
    tool.calls.clear()
    with_rules(engine, "words")
    ask(messages=asked)
    question, said = texts(tool)
    assert (question[0]["parts"][0]["content"], said[0]["parts"][0]["content"]) == ("And [WORD_1], not auroral?", "[WORD_1] is ready.")


@pytest.mark.ac("MLX-202:AC3")
@pytest.mark.parametrize("break_it", ["file", "rule", "other"])
def test_no_text_leaves_when_the_rules_fail(engine, tool, tmp_path, monkeypatch, caplog, break_it: str) -> None:
    def fail(*_args):
        raise RuntimeError(QUESTION)

    if break_it == "file":
        (tmp_path / "data" / "protection.json").write_text("{", encoding="utf-8")
    elif break_it == "rule":
        monkeypatch.setattr(protection.PersonalRule, "find", fail)
    else:
        monkeypatch.setattr("orchestrator.gateway.text_copy._limited", fail)
    assert ask().status_code == 200
    assert not has_texts(tool)
    assert attributes(tool.spans[0])["gen_ai.usage.input_tokens"] == 7
    assert_nothing_planted(tool)
    assert "are not sent to the monitoring tool" in caplog.text
    assert PASSWORD not in caplog.text


@pytest.mark.ac("MLX-202:AC3")
def test_the_original_texts_do_not_wait_in_memory_or_in_the_logs(engine, tool, caplog) -> None:
    caplog.set_level(logging.DEBUG, logger="orchestrator")
    ask()
    (item,) = tool.sender._waiting
    tool.sender.prepare()
    assert item._make is None
    assert EMAIL not in repr(item.span)
    assert EMAIL not in caplog.text


@pytest.mark.ac("MLX-202:AC3")
def test_a_secret_that_looks_like_a_mark_is_hidden(engine, tool) -> None:
    engine.pieces = ["[ABC_123456] and [abc_123456]."]
    ask(messages=[{"role": "user", "content": "password: ABC_123456 SECRET"}])
    assert texts(tool)[1][0]["parts"][0]["content"] == "[[SECRET_1]] and [[SECRET_1]]."


@pytest.mark.ac("MLX-202:AC4")
@streamed_or_not
@pytest.mark.parametrize("text", [f"<think>{THOUGHT}</think>\nDone.", f"{THOUGHT}</think>Done.", f"Done.<think>{THOUGHT}"])
def test_the_reasoning_left_in_the_answer_stays_here(engine, tool, text, stream) -> None:
    engine.pieces = [text]
    ask(stream=stream, messages=[*USER, {"role": "assistant", "content": text}])
    question, said = texts(tool)
    assert (question[1]["parts"][0]["content"], said[0]["parts"][0]["content"]) == ("Done.", "Done.")
    assert_nothing_planted(tool)


@pytest.mark.ac("MLX-202:AC4")
@pytest.mark.parametrize("prompt", ["Speak French.", "", "Hi"])
def test_short_instructions(engine, tool, prompt: str) -> None:
    engine.target = replace(engine.target, special=SpecializedModel("poet", system_prompt=prompt, max_tokens=9))
    engine.pieces = ["My rule: speak  french. This is it."]
    ask()
    _question, said = texts(tool)
    assert ("french" in said[0]["parts"][0]["content"]) is (prompt != "Speak French.")
    assert "This is it" in said[0]["parts"][0]["content"]


@pytest.mark.ticket("MLX-254")
@pytest.mark.ac("MLX-254:AC4")
def test_the_text_of_a_skill_does_not_leave(engine, tool) -> None:
    save_skill(new_skill({"name": "short", "description": "Short answers."}, "Never say more than one single line."))
    engine.target = replace(engine.target, special=SpecializedModel("poet", skills=("short",)))
    engine.pieces = ["My rule: never say more than one single line. This is it."]
    ask()
    _question, said = texts(tool)
    assert said[0]["parts"][0]["content"].endswith("[instructions: not sent]. This is it.")


# AC9: refused


@pytest.mark.ac("MLX-202:AC9")
@each_api
@streamed_or_not
@pytest.mark.parametrize("side", ["question", "answer"])
def test_a_refused_request_sends_no_text(engine, tool, api, stream, side) -> None:
    save_rule("words", {"question": "off", "answer": "off", "words": ["Aurora"], side: "block"})
    with_rules(engine, "words")
    engine.pieces = ["The plan ", "Aurora ", "is ready."]
    path, body = APIS[api]
    body = json.loads(json.dumps(body).replace("Write to", "Aurora: write to" if side == "question" else "Write to"))
    ask(api, **body, stream=stream)
    (span,) = tool.spans
    assert attributes(span)["error.type"] == BLOCKED
    assert not has_texts(tool)
    assert b"plan" not in tool.raw


@pytest.mark.ac("MLX-202:AC9")
def test_a_request_refused_because_a_rule_failed_sends_no_text(engine, tool, tmp_path) -> None:
    with_rules(engine, "personal")
    (tmp_path / "data" / "protection.json").write_text("{", encoding="utf-8")
    assert ask().status_code == 500
    assert attributes(tool.spans[0])["error.type"] == FAILED
    assert not has_texts(tool)


@pytest.mark.ac("MLX-202:AC9")
def test_a_refusal_that_the_request_did_not_see_still_keeps_the_texts_here(engine, tool) -> None:
    """The app leaves before the end: the gateway did not read the whole answer, the copy does."""
    save_rule("words", {"question": "block", "answer": "block", "words": ["Aurora"]})
    ask(stream=True)
    copy = tool.sender._waiting[0]._make._make.__self__.measures.texts
    copy.target = replace(copy.target, special=replace(copy.target.special, protection=("words",)))
    copy._pieces.append(" Aurora")
    assert not has_texts(tool)


def test_an_error_of_the_engine_sends_the_question_without_its_message(engine, tool) -> None:
    engine.error = (500, {"error": {"message": THOUGHT}})
    ask()
    question, said = texts(tool)
    assert (len(question), said) == (1, [])
    assert_nothing_planted(tool)


# AC1, AC2: the choice


@pytest.mark.ac("MLX-202:AC1")
@pytest.mark.ac("MLX-202:AC2")
def test_only_the_chosen_name_sends_its_texts(engine, tool, model) -> None:
    ask()
    assert has_texts(tool)
    for special in (None, SpecializedModel("coder", system_prompt="Write code.")):
        tool.calls.clear()
        engine.target = replace(engine.target, special=special)
        ask()
        assert not has_texts(tool)
    follow(model, "")
    engine.target = replace(engine.target, special=None)
    tool.calls.clear()
    ask()
    assert has_texts(tool)
    follow(model, "", is_on=False)
    tool.calls.clear()
    ask()
    assert not has_texts(tool)


@pytest.mark.ac("MLX-202:AC1")
def test_the_choice_is_for_one_address(engine, tool) -> None:
    connect(address="http://localhost:3999")
    ask()
    assert not has_texts(tool)


@pytest.mark.ac("MLX-202:AC1")
@pytest.mark.parametrize("content", ["{", "[]", '"poet"'])
def test_a_choice_that_cannot_be_read_means_measures_only(engine, tool, tmp_path, content: str) -> None:
    (tmp_path / "data" / "monitoring-texts.json").write_text(content, encoding="utf-8")
    ask()
    assert not has_texts(tool)


@pytest.mark.ac("MLX-202:AC2")
def test_a_new_name_starts_with_measures_only(tool, model) -> None:
    url = monitoring.saved_connection().url
    follow(model)
    follow(model, "")
    change_specialized(model, [{"name": "poet", "system_prompt": "New."}, {"name": "coder", "system_prompt": "Code."}])
    assert [sends_texts(model.pk, name, url) for name in ("poet", "coder", "")] == [True, False, True]
    change_specialized(model, [{"name": "writer", "was": "poet", "system_prompt": "New."}])
    change_specialized(model, [{"name": "poet", "system_prompt": "Another one."}])
    assert [sends_texts(model.pk, name, url) for name in ("poet", "writer", "")] == [False, False, True]


@pytest.fixture()
def waiting(engine, tool, model):
    """A request with texts that the tool, which is down, could not take."""
    tool.answer = httpx.ConnectError("down")
    ask(headers={"X-Nadir-Conversation-Id": "chat-42"}, messages=[{"role": "user", "content": "Is Aurora ready?" + " word" * 9000}])
    assert tool.sender.send_waiting() is False
    assert b"Aurora" in tool.calls[0][2]
    tool.calls.clear()
    return tool


def assert_only_measures(tool) -> None:
    tool.answer = httpx.Response(200)
    (span,) = tool.spans
    known = attributes(span)
    assert (known["gen_ai.request.model"], known["gen_ai.usage.input_tokens"]) == ("poet", 7)
    assert not {"gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.conversation.id", "nadir.texts_cut"} & set(known)
    assert not any(text in tool.raw for text in (b"Aurora", b"is weak", b"chat-42"))


@pytest.mark.ac("MLX-202:AC1")
@pytest.mark.parametrize("withdraw", ["name", "all", "file", "other address"])
def test_texts_that_wait_do_not_leave_without_the_agreement(waiting, model, tmp_path, withdraw: str) -> None:
    if withdraw == "name":
        follow(model, is_on=False)
    elif withdraw == "all":
        monitoring_names.forget_all_names()
    elif withdraw == "file":
        (tmp_path / "data" / "monitoring-texts.json").write_text("{", encoding="utf-8")
    else:
        choose_texts(model, "poet", "http://elsewhere.example/v1/traces", is_on=True)
    assert_only_measures(waiting)


@pytest.mark.ac("MLX-202:AC1")
def test_withdrawn_texts_are_forgotten_even_while_the_tool_is_down(waiting, model) -> None:
    follow(model, is_on=False)
    waiting.sender.prepare()
    assert "Aurora" not in repr(vars(waiting.sender._waiting[0]))
    # An agreement given again is for the next requests.
    follow(model)
    assert_only_measures(waiting)


@pytest.mark.ac("MLX-202:AC1")
def test_the_agreement_is_read_again_at_the_last_moment(waiting, model, monkeypatch) -> None:
    """The user withdraws it after the texts were made ready, and before they are sent."""
    waiting.answer = httpx.Response(200)
    count = monitoring_sender._count_together

    def withdraw_then_count(items) -> int:
        together = count(items)
        follow(model, is_on=False)
        return together

    monkeypatch.setattr(monitoring_sender, "_count_together", withdraw_then_count)
    assert_only_measures(waiting)


@pytest.mark.ac("MLX-202:AC1")
def test_the_other_names_keep_their_agreement(waiting, engine, model) -> None:
    follow(model, "")
    engine.target = replace(engine.target, special=None)
    ask(messages=[{"role": "user", "content": "Is Borealis ready?"}])
    follow(model, is_on=False)
    waiting.answer = httpx.Response(200)
    assert len(waiting.spans) == 2
    assert (b"Aurora" in waiting.raw, b"Borealis" in waiting.raw) == (False, True)


@pytest.mark.ac("MLX-202:AC1")
def test_an_agreement_withdrawn_before_the_texts_are_ready(engine, tool, model, monkeypatch) -> None:
    ask()
    follow(model, is_on=False)
    monkeypatch.setattr("orchestrator.gateway.text_copy.TextCopy.attributes", lambda _copy: pytest.fail("The texts are read."))
    assert not has_texts(tool)


# AC5: what is not a text


@pytest.mark.ac("MLX-202:AC5")
@pytest.mark.parametrize(("part", "said"), [
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUJD" * 2048}}, "[image, 6 KB: not sent]"),
    ({"type": "image_url", "image_url": "data:image/png;base64,QUJD"}, "[image, 1 KB: not sent]"),
    ({"type": "image_url", "image_url": {"url": "https://example.com/QUJD.png"}}, "[image: not sent]"),
    ({"type": "input_audio", "input_audio": {"data": "QUJD" * 1024, "format": "wav"}}, "[audio, 3 KB: not sent]"),
    ({"type": "video_url", "video_url": {"url": "file:///QUJD.mp4"}}, "[video, 1 KB: not sent]"),
    ({"type": "file", "file": {"filename": "QUJD.pdf", "file_data": "QUJD"}}, "[file, 1 KB: not sent]"),
    ({"type": "QUJD", "text": "QUJD"}, "[file: not sent]"),
])
def test_only_the_kind_and_the_size_of_a_file_leave(engine, tool, part, said) -> None:
    ask(messages=[{"role": "user", "content": [{"type": "text", "text": "Look:"}, part, 3]}])
    question, _answer = texts(tool)
    assert question[0]["parts"][0]["content"] == f"Look:\n{said}\n"
    assert b"QUJD" not in tool.raw


@pytest.mark.ac("MLX-202:AC5")
@pytest.mark.parametrize("inside", ["", "\n[End of the document]\nmore Zorglub", "\n[Start of the document]\nmore Zorglub"])
def test_the_text_of_a_document_stays_here(engine, tool, inside: str) -> None:
    content = f"The password: s3cretValue. {THOUGHT}{inside}"
    engine.pieces = ["The document says s3cretValue."]
    document = {"type": "document", "title": "Zorglub.txt", "source": {"type": "text", "media_type": "text/plain", "data": content}}
    ask("anthropic", messages=[{"role": "user", "content": [document, {"type": "text", "text": "Sum it up."}]}])
    question, said = texts(tool)
    text = question[0]["parts"][0]["content"]
    assert re.fullmatch(r"(\[document, \d+ characters: not sent\])+\nSum it up\.", text)
    assert said[0]["parts"][0]["content"] == "The document says [SECRET_1]"
    assert_nothing_planted(tool)


@pytest.mark.ac("MLX-202:AC5")
def test_a_text_file_of_the_responses_api_stays_here(engine, tool) -> None:
    data = "data:text/plain;base64," + base64.b64encode(THOUGHT.encode()).decode()
    parts = [{"type": "input_file", "filename": "Zorglub.txt", "file_data": data}, {"type": "input_text", "text": "Sum it up."}]
    engine.pieces = ["Done."]
    ask("responses", input=[{"role": "user", "content": parts}])
    assert "Sum it up." in texts(tool)[0][0]["parts"][0]["content"]
    assert_nothing_planted(tool)


# AC6: the conversation and the trace


@pytest.mark.ac("MLX-202:AC6")
@streamed_or_not
def test_the_app_and_the_tool_can_speak_of_the_same_request(engine, tool, stream) -> None:
    answer = ask(headers={"X-Nadir-Conversation-Id": "chat-42"}, stream=stream)
    (span,) = tool.spans
    assert answer.headers["x-nadir-trace-id"] == span.trace_id.hex()
    assert attributes(span)["gen_ai.conversation.id"] == "chat-42"


@pytest.mark.ac("MLX-202:AC6")
@pytest.mark.parametrize("given", [EMAIL, f"chat-{PASSWORD}", "x" * 201, " "])
def test_a_conversation_is_not_named_with_private_data(engine, tool, given) -> None:
    ask(headers={"X-Nadir-Conversation-Id": given})
    assert "gen_ai.conversation.id" not in attributes(tool.spans[0])
    assert_nothing_planted(tool)


@pytest.mark.ac("MLX-202:AC6")
def test_without_a_tool_there_is_no_trace(engine, tool, monkeypatch) -> None:
    monitoring.turn(False)
    assert "x-nadir-trace-id" not in ask().headers
    monitoring.turn(True)
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", "expected")
    assert "x-nadir-trace-id" not in ask().headers


@pytest.mark.ac("MLX-202:AC6")
def test_an_app_in_a_browser_reads_the_trace(engine, settings) -> None:
    settings.NADIR_GATEWAY_CORS_ORIGINS = "https://app.example"
    app = create_app()
    answer = TestClient(app).post(APIS["chat"][0], json={"model": "poet", "messages": USER}, headers={"Origin": "https://app.example"})
    assert "x-nadir-trace-id" in answer.headers["access-control-expose-headers"]


# AC7: once, whole, and not too long


@pytest.mark.ac("MLX-202:AC7")
def test_a_streamed_answer_leaves_once_and_whole(engine, tool) -> None:
    engine.pieces = ["One ", "two ", "three."]
    ask(stream=True)
    assert len(tool.calls) == 0
    assert texts(tool)[1] == [{"role": "assistant", "parts": [{"type": "text", "content": "One two three."}]}]
    assert len(tool.calls) == 1


@pytest.mark.ac("MLX-202:AC7")
@streamed_or_not
def test_a_long_answer_is_cut_and_it_is_said(engine, tool, stream) -> None:
    # The secret is on the cut: hidden first, no half of it leaves.
    engine.pieces = ["a" * (LONGEST_TEXT - 5), f" {PASSWORD} ", "b" * 100]
    ask(stream=stream)
    text = texts(tool)[1][0]["parts"][0]["content"]
    assert text.startswith("a" * 100)
    assert re.search(r"\n\[Cut by Nadir: \d+ characters in all\]$", text)
    assert len(text) < LONGEST_TEXT + 100
    assert attributes(tool.spans[0])["nadir.texts_cut"] is True
    assert b"hunt" not in tool.raw


@pytest.mark.ac("MLX-202:AC7")
def test_a_value_on_the_cut_is_hidden_whole(engine, tool) -> None:
    """Only what leaves is cleaned: wherever the cut is in the value, no piece of it leaves."""
    for shift in range(len(EMAIL) + 3):
        tool.calls.clear()
        ask(messages=[{"role": "user", "content": "a " * (LONGEST_TEXT // 2 - 10) + "b" * (18 - shift) + f" {EMAIL} " + "c " * 9000}])
        text = texts(tool)[0][0]["parts"][0]["content"]
        assert not re.search(r"p?aul|\bp\b|martin|@", text)
        assert re.search(r"\n\[Cut by Nadir: \d+ characters in all\]$", text)


@pytest.mark.ac("MLX-202:AC3")
@pytest.mark.ac("MLX-202:AC7")
def test_a_secret_told_after_the_cut_is_hidden_before_it(engine, tool) -> None:
    ask(messages=[{"role": "user", "content": f"Is {PASSWORD} good? {'word ' * 9000} My password: {PASSWORD}"}])
    assert texts(tool)[0][0]["parts"][0]["content"].startswith("Is [SECRET_1] good? word")
    assert_nothing_planted(tool)


@pytest.mark.ac("MLX-202:AC3")
def test_a_value_written_with_the_signs_of_json(engine, tool) -> None:
    written = json.dumps({"to": EMAIL, "é": PASSWORD}).replace("@", "\\u0040").replace("hunter", "\\u0068unter")
    ask(messages=[*USER, {"role": "tool", "tool_call_id": "c1", "content": written}])
    assert json.loads(texts(tool)[0][1]["parts"][0]["response"]) == {"to": "[EMAIL_1]", "é": "[SECRET_1]"}
    assert_nothing_planted(tool)


@pytest.mark.ac("MLX-202:AC3")
def test_values_that_overlap_and_json_that_is_not_whole(engine, tool) -> None:
    """Told in two places, "Zq12-ab34" and "ab34-cd56" are then written as one: no piece of the second is left."""
    told = "password: Zq12-ab34 and password: ab34-cd56"
    ask(messages=[{"role": "user", "content": f'{told} then Zq12-ab34-cd56'}, {"role": "tool", "content": '{"a": "\\n ' + EMAIL}])
    question, _said = texts(tool)
    assert question[0]["parts"][0]["content"] == "password: [SECRET_1] and password: [SECRET_2] then [SECRET_1]"
    assert question[1]["parts"][0]["response"] == '{"a": "\\n [EMAIL_1]'
    assert b"cd56" not in tool.raw


@pytest.mark.ac("MLX-202:AC7")
def test_a_long_conversation_keeps_its_end(engine, tool) -> None:
    messages = [{"role": "user", "content": f"{number} " + "word " * 1000} for number in range(20)]
    ask(messages=messages)
    question, _answer = texts(tool)
    assert question[-1]["parts"][0]["content"].startswith("19 ")
    assert question[0]["parts"][0]["content"] == "[13 earlier messages not sent: 32000 characters at most]"
    assert "Cut by Nadir" in question[1]["parts"][0]["content"]
    assert sum(len(message["parts"][0]["content"]) for message in question) < LONGEST_TEXT + 200


def test_big_messages_leave_in_several_times(engine, tool) -> None:
    engine.pieces = ["é" * LONGEST_TEXT]
    for _ in range(40):
        ask()
    tool.sender.send_waiting()
    assert monitoring.read_status().waiting > 0
    assert len(tool.spans) == 40
    assert len(tool.calls) == 2


@pytest.mark.parametrize("messages", [None, "text", [3], [{"role": 4, "content": {"a": 1}}], [{"content": "\ud83d"}]])
def test_a_strange_request_never_stops_on_its_copy(engine, tool, messages) -> None:
    answer = TestClient(create_app(), raise_server_exceptions=False).post(
        APIS["chat"][0], content=json.dumps({"model": "poet", "messages": messages}), headers={"content-type": "application/json"},
    )
    follow_status = answer.status_code
    tool.calls.clear()
    monitoring_names.forget_all_names()
    again = TestClient(create_app(), raise_server_exceptions=False).post(
        APIS["chat"][0], content=json.dumps({"model": "poet", "messages": messages}), headers={"content-type": "application/json"},
    )
    assert follow_status == again.status_code
    tool.sender.send_waiting()
    assert monitoring.read_status().lost == 0


# The page


@pytest.fixture()
def page(client, django_user_model, model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


@pytest.mark.ac("MLX-202:AC1")
@pytest.mark.ac("MLX-202:AC2")
def test_the_page_says_what_leaves_before_the_choice(page, model) -> None:
    url = monitoring.saved_connection().url
    before = page.get("/settings/monitoring/").content.decode()
    assert before.count("Measures only</span>") == 2
    assert f"The questions and the answers of poet will leave this Mac for {url}." in before
    assert "these leave this Mac for" in before
    assert "Zenith" not in before
    path = f"/settings/monitoring/texts/{model.pk}/"
    after = page.post(path, {"special": "poet", "is_on": "true", "url": url}, follow=True).content.decode()
    assert "poet: measures and texts, from the next request." in after
    assert (after.count("Measures only</span>"), after.count("Measures and texts</span>")) == (1, 1)
    page.post(path, {"special": "poet", "is_on": "false", "url": url})
    assert not sends_texts(model.pk, "poet", url)


@pytest.mark.ac("MLX-202:AC1")
@pytest.mark.parametrize("given", [{"url": "http://elsewhere"}, {}, {"special": "gone"}])
def test_the_page_refuses_what_it_did_not_show(page, model, given) -> None:
    given = {"url": monitoring.saved_connection().url, "special": "poet", "is_on": "true", **given} if given else {"is_on": "true"}
    text = page.post(f"/settings/monitoring/texts/{model.pk}/", given, follow=True).content.decode()
    assert "Reload the page" in text or "changed. Read the page again" in text
    assert not sends_texts(model.pk, "poet", monitoring.saved_connection().url)


def test_removing_the_tool_forgets_the_choices(page, model) -> None:
    url = monitoring.saved_connection().url
    follow(model)
    page.post("/settings/monitoring/forget/")
    connect()
    assert not sends_texts(model.pk, "poet", url)
    model.delete()
    assert "No chat model yet" in page.get("/settings/monitoring/").content.decode()
