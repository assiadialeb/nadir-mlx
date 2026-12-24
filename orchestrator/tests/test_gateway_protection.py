"""The protection rules in the gateway: the same for the four APIs, streamed or not (MLX-186)."""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import pytest

from orchestrator.gateway.selectors import build_route_snapshot_from_db
from orchestrator.instance_changes import change_options, change_specialized
from orchestrator.lifecycle_services import ensure_instance_ready
from orchestrator.models import GatewayRequestMetric, InferenceInstance
from orchestrator.playground import _reason
from orchestrator.protection import RULES, add_rule, forget_rule, keep_names, save_rule
from orchestrator.server_config_schema import validate_and_normalize_server_config
from orchestrator.specialized_models import SpecializedModel
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import MULTIMODAL, TEXT, gateway

pytestmark = pytest.mark.ticket("MLX-186")

EMAIL = "paul@mail.fr"
QUESTION = f"Write to {EMAIL}"
APIS = {
    "chat": ("/v1/chat/completions", {"messages": [{"role": "user", "content": QUESTION}]}),
    "responses": ("/v1/responses", {"input": QUESTION}),
    "anthropic": ("/v1/messages", {"max_tokens": 50, "messages": [{"role": "user", "content": QUESTION}]}),
    "ollama chat": ("/api/chat", {"messages": [{"role": "user", "content": QUESTION}]}),
    "ollama generate": ("/api/generate", {"prompt": QUESTION}),
}
each_api = pytest.mark.parametrize("api", APIS)
streamed_or_not = pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])


@pytest.fixture(autouse=True)
def home(settings, tmp_path):
    settings.NADIR_HOME = str(tmp_path)
    settings.NADIR_GATEWAY_TELEMETRY_ENABLED = True
    return tmp_path


@pytest.fixture()
def engine(monkeypatch):
    engine = fake_engine.install(monkeypatch)
    engine.target = replace(TEXT, protection=tuple(RULES))
    return engine


@pytest.fixture(autouse=True)
def notes(monkeypatch) -> list:
    """What Activity receives."""
    kept: list = []
    monkeypatch.setattr("orchestrator.gateway_telemetry_services.schedule_gateway_request_timing", kept.append)
    return kept


def ask(api: str, *, stream: bool = False, **more):
    path, body = APIS[api]
    return gateway().post(f"http://testserver{path}", json={"model": "demo", "stream": stream, **body, **more})


def said(answer) -> str:
    """The text of the answer, whatever the API."""
    pieces: list[str] = []

    def read(item, key: object = None) -> None:
        if isinstance(item, str) and key in ("content", "text", "response", "delta"):
            pieces.append(item)
        for name, value in item.items() if isinstance(item, dict) else enumerate(item) if isinstance(item, list) else ():
            read(value, name)

    for item in events(answer):
        # The end of the Responses API says the whole text again.
        if not str(item.get("type", "")).endswith((".done", ".completed")):
            read(item)
    return "".join(pieces)


def events(answer) -> list[dict]:
    lines = [line.removeprefix("data:").strip() for line in answer.text.splitlines()]
    return [json.loads(line) for line in lines if line.startswith("{")]


# AC6: the same everywhere


@pytest.mark.ac("MLX-186:AC6")
@each_api
@streamed_or_not
def test_the_model_never_sees_the_value_and_the_app_gets_it_back(engine, notes, api: str, stream: bool) -> None:
    engine.pieces = ("I write to [EM", "AIL", "_1", "], done", ".")
    answer = ask(api, stream=stream)
    assert answer.status_code == 200
    assert EMAIL not in json.dumps(engine.sent)
    assert engine.sent["messages"][-1]["content"] == "Write to [EMAIL_1]"
    assert "replace private values" in engine.sent["messages"][0]["content"]
    assert said(answer) == f"I write to {EMAIL}, done."
    assert notes[-1].protection == ("personal:mask:question",)


@pytest.mark.ac("MLX-186:AC6")
@each_api
@streamed_or_not
def test_a_value_of_the_answer_is_hidden_even_cut_in_two(engine, notes, api: str, stream: bool) -> None:
    save_rule("personal", {"question": "off", "answer": "mask"})
    engine.pieces = ("Ask an", "ne@ma", "il.fr", " or 06 12", " 34 56", " 78", " now")
    answer = ask(api, stream=stream)
    assert said(answer) == "Ask [EMAIL] or [PHONE] now"
    assert "anne@" not in answer.text
    assert engine.sent["messages"][-1]["content"] == QUESTION
    assert notes[-1].protection == ("personal:mask:answer",)


# AC7: a clear refusal, in the shape of the API


def reason(answer, api: str) -> str:
    error = events(answer)[-1]["error"]
    if api.startswith("ollama"):
        return error
    if api == "anthropic":
        assert events(answer)[-1]["type"] == "error"
        assert error["type"] == "invalid_request_error"
    else:
        assert (error["type"], error["code"]) == ("invalid_request_error", "protection_blocked")
    return error["message"]


@pytest.mark.ac("MLX-186:AC7")
@each_api
@streamed_or_not
def test_a_blocked_question_does_not_reach_the_model(engine, notes, api: str, stream: bool) -> None:
    save_rule("personal", {"question": "block"})
    answer = ask(api, stream=stream)
    assert answer.status_code == 400
    assert reason(answer, api) == "Blocked by a protection rule of Nadir: the question holds an email address."
    assert engine.requests == []
    assert (notes[-1].protection, notes[-1].error_code) == (("personal:block:question",), "protection_blocked")


@pytest.mark.ac("MLX-186:AC7")
def test_an_error_of_the_engine_that_is_not_json_stays_as_it_is(engine) -> None:
    from starlette.responses import Response

    from orchestrator.gateway.services.ollama_proxy import _as_ollama_error

    assert _as_ollama_error(Response(b"down", 502)).body == b"down"


@pytest.mark.ac("MLX-186:AC7")
@each_api
def test_a_blocked_answer_is_refused(engine, api: str) -> None:
    save_rule("words", {"words": ["Aurora"], "message": "This project is private."})
    engine.pieces = ("The project Aur", "ora is late",)
    answer = ask(api)
    assert (answer.status_code, reason(answer, api)) == (400, "This project is private.")
    assert "late" not in answer.text


@pytest.mark.ac("MLX-186:AC7")
@each_api
def test_a_blocked_answer_stops_the_stream_and_the_model(engine, notes, api: str) -> None:
    save_rule("words", {"words": ["Aurora"], "message": "This project is private."})
    engine.pieces = ("The project Aur", "ora", " is late", *["again"] * 20)
    answer = ask(api, stream=True)
    assert "This project is private." in answer.text
    assert "The project" in said(answer)
    assert "Aur" not in answer.text
    assert "late" not in answer.text
    assert engine.stream.closed
    assert engine.stream.read < 10
    assert notes[-1].protection == ("personal:mask:question", "words:block:answer")


@pytest.mark.ac("MLX-186:AC1")
def test_a_request_that_is_too_long(engine, notes) -> None:
    save_rule("size", {"limit": 10})
    answer = ask("chat")
    assert answer.json()["error"]["message"].endswith(f"the request has {len(QUESTION)} characters, 10 at most.")
    save_rule("size", {"limit": 10, "question": "warn"})
    assert ask("chat").status_code == 200
    assert "size:warn:question" in notes[-1].protection
    save_rule("size", {"limit": 10, "question": "off"})
    ask("chat")
    assert notes[-1].protection == ("personal:mask:question",)


# Tools


@pytest.mark.ac("MLX-186:AC6")
@pytest.mark.parametrize("api", [api for api in APIS if api != "ollama generate"])
@streamed_or_not
def test_a_tool_never_gets_a_hidden_value(engine, api: str, stream: bool) -> None:
    save_rule("personal", {"answer": "mask"})
    first, second = '{"to": "[EMAIL_1]", ', '"copy": "anne@mail.fr"}'
    call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "send", "arguments": first}}
    engine.finish, engine.pieces = "tool_calls", ()
    if stream:
        engine.deltas = [{"tool_calls": [call]}, {"tool_calls": [{"index": 0, "function": {"arguments": second}}]}]
    else:
        engine.message = {"content": None, "tool_calls": [{**call, "function": {"name": "send", "arguments": first + second}}]}
    answer = ask(api, stream=stream)
    assert answer.status_code == 200
    assert "[EMAIL_1]" in answer.text
    assert "[EMAIL]" in answer.text
    assert EMAIL not in answer.text
    assert "anne@" not in answer.text
    assert "send" in answer.text


@pytest.mark.ac("MLX-186:AC6")
def test_the_result_of_a_tool_is_read(engine) -> None:
    ask("chat", messages=[{"role": "user", "content": "Who?"}, {"role": "tool", "tool_call_id": "1", "content": f'{{"mail": "{EMAIL}"}}'}])
    assert engine.sent["messages"][-1]["content"] == '{"mail": "[EMAIL_1]"}'


# Details of a streamed answer


@pytest.mark.ac("MLX-186:AC6")
def test_the_thoughts_are_read_too_and_come_first(engine) -> None:
    save_rule("personal", {"answer": "mask"})
    engine.deltas = [{"role": "assistant"}, {"reasoning": "Maybe anne@ma"}, {"reasoning": "il.fr"}]
    engine.pieces = ("Yes",)
    deltas = [item["choices"][0]["delta"] for item in events(ask("chat", stream=True))]
    assert deltas[0]["role"] == "assistant"
    # The gateway gives the thoughts under two names.
    thoughts = [{"reasoning_content": text, "reasoning": text, "content": ""} for text in ("Maybe ", "[EMAIL]")]
    assert [delta for delta in deltas[1:] if any(delta.values())] == [*thoughts, {"content": "Yes"}]


@pytest.mark.ac("MLX-186:AC6")
def test_an_answer_without_an_end_still_gives_what_waits(engine, monkeypatch) -> None:
    lines = [{"content": "Hi [EMAIL_1"}, {"content": "]"}, {"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{}"}}]}]
    lines = [fake_engine._data({"choices": [{"index": 0, "delta": delta}]}) for delta in lines]
    monkeypatch.setattr(engine, "_lines", lambda _body: [*lines, b"data: [DONE]\n\n"])
    answer = ask("chat", stream=True)
    assert said(answer) == f"Hi {EMAIL}"
    assert '"name":"f"' in answer.text
    assert answer.text.rstrip().endswith("[DONE]")


@pytest.mark.ac("MLX-186:AC6")
def test_the_count_of_tokens_is_given_once(engine) -> None:
    answer = events(ask("chat", stream=True, stream_options={"include_usage": True}))
    assert [item["usage"] for item in answer if item.get("usage")] == [fake_engine.USAGE]
    assert [item["choices"][0]["finish_reason"] for item in answer if item["choices"]].count("stop") == 1


@pytest.mark.ac("MLX-186:AC6")
def test_the_words_given_with_logprobs_cannot_go_around_the_rules(engine) -> None:
    assert ask("chat", logprobs=True).status_code == 400
    save_rule("words", {"answer": "off"})
    assert ask("chat", logprobs=True).status_code == 200


@pytest.mark.ac("MLX-186:AC6")
def test_the_other_routes_do_not_go_around_the_rules(engine) -> None:
    answer = gateway().post("http://testserver/v1/completions", json={"model": "demo", "prompt": QUESTION})
    assert (answer.status_code, answer.json()["error"]["code"]) == (400, "unsupported_endpoint")
    engine.target = replace(MULTIMODAL, protection=("personal",))
    path, body = APIS["anthropic"]
    with pytest.MonkeyPatch.context() as patch:
        targets = {"demo": engine.target}
        patch.setattr("orchestrator.gateway.services.anthropic_proxy.get_route_snapshot", lambda: type("S", (), {"running_targets": targets}))
        assert gateway().post(f"http://testserver{path}/count_tokens", json={"model": "demo", **body}).json()["input_tokens"] > 0
    assert engine.requests == []


# AC1 and AC9


@pytest.mark.ac("MLX-186:AC1")
@each_api
def test_without_rules_nothing_changes(engine, notes, api: str) -> None:
    engine.target = TEXT
    engine.pieces = ("[EMAIL_1] ", "anne@mail.fr")
    assert said(ask(api, stream=True)) == "[EMAIL_1] anne@mail.fr"
    assert engine.sent["messages"][-1]["content"] == QUESTION
    assert notes[-1].protection == ()


@pytest.mark.ac("MLX-186:AC9")
@pytest.mark.parametrize("target", [replace(TEXT, protection=("personal",)), replace(TEXT, protection=("gone",))])
def test_rules_that_cannot_be_read_refuse_the_request(engine, home, notes, target, caplog) -> None:
    engine.target = target
    if target.protection == ("personal",):
        (home / "data").mkdir()
        (home / "data" / "protection.json").write_text("{")
    answer = ask("chat")
    assert (answer.status_code, answer.json()["error"]["code"]) == (500, "protection_failed")
    assert engine.requests == []
    assert notes[-1].error_code == "protection_failed"
    assert "Protection rules:" in caplog.text


@pytest.mark.ac("MLX-186:AC9")
def test_a_rule_that_fails_on_the_answer_stops_it(engine, monkeypatch) -> None:
    def broken(*_args):
        raise RuntimeError(EMAIL)
        yield

    save_rule("personal", {"question": "off"})
    save_rule("secrets", {"question": "off", "answer": "mask"})
    monkeypatch.setattr("orchestrator.protection_finders.find_secrets", broken)
    assert ask("chat").status_code == 500
    answer = ask("chat", stream=True)
    assert "protection_failed" in answer.text
    assert "Hello" not in answer.text


# AC8: what Nadir writes


@pytest.mark.ac("MLX-186:AC8")
@pytest.mark.parametrize("action", ["warn", "mask", "block"])
def test_the_value_is_never_in_the_logs(engine, caplog, action: str) -> None:
    caplog.set_level(logging.DEBUG)
    save_rule("personal", {"question": action, "answer": action})
    engine.pieces = ("anne@mail.fr",)
    for stream in (False, True):
        ask("chat", stream=stream)
    assert "gateway_request_timing" in caplog.text
    assert "@mail.fr" not in caplog.text


@pytest.mark.django_db
@pytest.mark.ac("MLX-186:AC8")
def test_activity_says_which_rule_acted(client, django_user_model, engine, notes) -> None:
    from orchestrator.gateway_telemetry_services import record_gateway_request_timing

    ask("chat")
    record_gateway_request_timing(replace(notes[-1], instance_id=None))
    assert GatewayRequestMetric.objects.get().protection_notes == ["Personal data hidden in the question"]
    client.force_login(django_user_model.objects.create_user("u"))
    page = client.get("/activity/").content.decode()
    assert "Personal data hidden in the question" in page
    assert EMAIL not in page


def test_the_playground_shows_the_reason() -> None:
    assert _reason({"code": "protection_blocked", "message": "Private."}) == "Private."


# AC3: the rules of each name


@pytest.fixture()
def server(db, settings, tmp_path) -> InferenceInstance:
    settings.MODELS_DIR = str(tmp_path)
    config = {
        "model_id": "qwen", "gateway_aliases": ["other"], "protection": ["secrets", "personal"],
        "specialized": [{"name": "code", "protection": ["size"]}, {"name": "free", "system_prompt": "Be kind."}],
    }
    config = validate_and_normalize_server_config("TEXT", config, "Qwen")
    return InferenceInstance.objects.create(
        model_name="Qwen", port=11400, launch_mode="TEXT", status="RUNNING", server_config=config)


def rules_of(server: InferenceInstance) -> dict[str, tuple[str, ...]]:
    return {name: target.rules for name, target in build_route_snapshot_from_db().running_targets.items()}


OF_THE_MODEL = ("personal", "secrets")


@pytest.mark.ac("MLX-186:AC3")
def test_each_name_has_its_rules(server, monkeypatch) -> None:
    assert rules_of(server) == {"qwen": OF_THE_MODEL, "other": OF_THE_MODEL, "code": ("size",), "free": ()}
    monkeypatch.setattr("orchestrator.lifecycle_services._instance_is_ready", lambda _instance: True)
    assert ensure_instance_ready("code").rules == ("size",)
    assert ensure_instance_ready("other").rules == OF_THE_MODEL


@pytest.mark.ac("MLX-186:AC3")
def test_the_window_of_the_specialized_models_keeps_the_rules(server) -> None:
    change_specialized(server, [
        {"name": "coder", "was": "code", "reasoning": "on"},
        {"name": "free", "system_prompt": "Be kind.", "protection": ["words"]},
        {"name": "new", "system_prompt": "Be short."},
    ])
    # A new name follows the model: it is not a way around its rules.
    assert rules_of(server) == {
        "qwen": OF_THE_MODEL, "other": OF_THE_MODEL, "coder": ("size",), "free": (), "new": OF_THE_MODEL,
    }
    with pytest.raises(ValueError):
        change_specialized(server, ["wrong"])


@pytest.mark.ac("MLX-186:AC3")
def test_other_options_keep_the_rules(server) -> None:
    server.status = "STOPPED"
    server.save()
    change_options(server, port=None, launch_mode=None, server_config={"model_id": "renamed"}, restart=False)
    server.refresh_from_db()
    assert server.server_config["protection"] == list(OF_THE_MODEL)
    assert [item["name"] for item in server.server_config["specialized"]] == ["code", "free"]
    as_images = validate_and_normalize_server_config("EMBEDDING", server.server_config, "Qwen")
    assert as_images["protection"] == list(OF_THE_MODEL)


@pytest.mark.ac("MLX-186:AC3")
def test_a_new_start_of_a_stopped_server_keeps_the_rules() -> None:
    stored = {"protection": ["personal"], "specialized": [{"name": "code"}]}
    assert keep_names({"port": 1}, stored) == {"port": 1, **stored}
    assert keep_names({"protection": [], "specialized": []}, stored) == {"protection": ["personal"], "specialized": []}
    assert keep_names({}, None) == {"specialized": None}


def test_a_specialized_model_does_not_show_its_rules_as_instructions() -> None:
    assert SpecializedModel("a", protection=("size",)).system_prompt == ""


# The rules that the user wrote (MLX-209)

CUSTOMER = "CUST-1234"
own_rules = pytest.mark.ticket("MLX-209")


@pytest.fixture()
def own(engine) -> str:
    """A rule of the user, for a model that follows no other one."""
    name = add_rule({"title": "Customer number", "formats": ["CUST-####"], "words": ["Aurora"]})
    engine.target = replace(TEXT, protection=(name,))
    return name


def ask_customer(api: str, text: str, **more):
    """The question of ``ask``, with another text."""
    path, body = APIS[api]
    changed = json.loads(json.dumps(body).replace(QUESTION, text))
    return gateway().post(f"http://testserver{path}", json={"model": "demo", **changed, **more})


@own_rules
@pytest.mark.ac("MLX-209:AC4")
@pytest.mark.ac("MLX-209:AC7")
@each_api
@streamed_or_not
def test_an_own_value_is_hidden_and_put_back(engine, own, notes, api: str, stream: bool) -> None:
    engine.pieces = ("About [CUSTOMER", "_NUM", "BER_1", "] and [CUSTOMER_NUMBER_2", "], done.")
    answer = ask_customer(api, f"Compare {CUSTOMER} and AURORA", stream=stream)
    assert engine.sent["messages"][-1]["content"] == "Compare [CUSTOMER_NUMBER_1] and [CUSTOMER_NUMBER_2]"
    assert CUSTOMER not in json.dumps(engine.sent)
    assert said(answer) == f"About {CUSTOMER} and AURORA, done."
    assert notes[-1].protection == (f"{own}:mask:question",)


@own_rules
@pytest.mark.ac("MLX-209:AC7")
@each_api
@streamed_or_not
def test_an_own_value_of_the_answer_is_hidden_even_cut_in_two(engine, own, notes, api: str, stream: bool) -> None:
    save_rule(own, {"title": "Customer number", "formats": ["CUST-####"], "words": ["projet été"], "question": "off", "answer": "mask"})
    engine.pieces = ("Call CU", "ST-12", "34", " about projet", " ét", "é", " or CUST-12", " now")
    answer = ask_customer(api, CUSTOMER, stream=stream)
    assert said(answer) == "Call [CUSTOMER_NUMBER] about [CUSTOMER_NUMBER] or CUST-12 now"
    assert CUSTOMER not in answer.text
    assert notes[-1].protection == (f"{own}:mask:answer",)


@own_rules
@pytest.mark.ac("MLX-209:AC1")
@pytest.mark.ac("MLX-209:AC7")
@each_api
@streamed_or_not
def test_an_own_rule_refuses_the_question(engine, own, api: str, stream: bool) -> None:
    save_rule(own, {"title": "Customer number", "formats": ["CUST-####"], "question": "block"})
    answer = ask_customer(api, CUSTOMER, stream=stream)
    assert answer.status_code == 400
    assert reason(answer, api) == (
        "Blocked by a protection rule of Nadir: the question holds a value of the rule 'Customer number'.")
    assert engine.requests == []


@own_rules
@pytest.mark.ac("MLX-209:AC1")
@pytest.mark.ac("MLX-209:AC7")
@each_api
@streamed_or_not
def test_an_own_rule_refuses_the_answer(engine, own, api: str, stream: bool) -> None:
    save_rule(own, {"title": "Customer number", "formats": ["CUST-####"], "answer": "block", "message": "Not here."})
    engine.pieces = ("Call CUST", "-1234", " now")
    answer = ask_customer(api, "Who?", stream=stream)
    assert "Not here." in answer.text
    assert "CUST" not in answer.text
    assert "now" not in answer.text


@own_rules
@pytest.mark.ac("MLX-209:AC7")
@pytest.mark.parametrize("api", [api for api in APIS if api != "ollama generate"])
@streamed_or_not
def test_a_tool_never_gets_an_own_value(engine, own, api: str, stream: bool) -> None:
    save_rule(own, {"title": "Cust", "formats": ["CUST*"], "answer": "mask"})
    call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "find", "arguments": '{"a": "[CUST_1]", "b": "CUST-99"}'}}
    engine.finish, engine.pieces = "tool_calls", ()
    if stream:
        engine.deltas = [{"tool_calls": [call]}]
    else:
        engine.message = {"content": None, "tool_calls": [call]}
    answer = ask_customer(api, CUSTOMER, stream=stream)
    assert "[CUST_1]" in answer.text
    assert "[CUST]" in answer.text
    assert CUSTOMER not in answer.text
    assert "CUST-99" not in answer.text


@own_rules
@pytest.mark.ac("MLX-209:AC5")
@pytest.mark.parametrize("action", ["warn", "mask", "block"])
def test_an_own_value_is_never_in_the_logs(engine, own, caplog, notes, action: str) -> None:
    caplog.set_level(logging.DEBUG)
    save_rule(own, {"title": "Customer number", "formats": ["CUST-####"], "question": action, "answer": action})
    engine.pieces = ("It is CUST-5678",)
    for stream in (False, True):
        ask_customer("chat", CUSTOMER, stream=stream)
    assert own in caplog.text
    assert "CUST-" not in caplog.text
    assert "CUST-" not in str(notes)


@own_rules
@pytest.mark.django_db
@pytest.mark.ac("MLX-209:AC5")
def test_activity_shows_the_present_name_of_the_rule(engine, own, notes, home) -> None:
    from orchestrator.gateway_telemetry_services import record_gateway_request_timing

    ask_customer("chat", CUSTOMER)
    record_gateway_request_timing(replace(notes[-1], instance_id=None))
    row = GatewayRequestMetric.objects.get()
    assert row.protection_notes == ["Customer number hidden in the question"]
    save_rule(own, {"title": "Client", "formats": ["CUST-####"]})
    assert row.protection_notes == ["Client hidden in the question"]
    (home / "data" / "protection.json").write_text("{")
    assert row.protection_notes == ["Your own rule hidden in the question"]
    (home / "data" / "protection.json").write_text("{}")
    assert row.protection_notes == ["Deleted rule hidden in the question"]


@own_rules
@pytest.mark.django_db
@pytest.mark.ac("MLX-209:AC5")
def test_activity_says_when_there_are_more_rules(engine, notes) -> None:
    from orchestrator.gateway_telemetry_services import record_gateway_request_timing

    ask("chat")
    many = tuple(f"own-{number:06x}:mask:question" for number in range(20))
    record_gateway_request_timing(replace(notes[-1], instance_id=None, protection=many))
    row = GatewayRequestMetric.objects.get()
    assert len(row.protection) <= 255
    assert row.protection_notes == ["Deleted rule hidden in the question"] * 10 + ["And other rules"]


@own_rules
@pytest.mark.ac("MLX-209:AC6")
def test_a_rule_that_is_gone_refuses_rather_than_let_through(engine, own) -> None:
    forget_rule(own)
    answer = ask_customer("chat", CUSTOMER)
    assert (answer.status_code, answer.json()["error"]["code"]) == (500, "protection_failed")
    assert engine.requests == []
