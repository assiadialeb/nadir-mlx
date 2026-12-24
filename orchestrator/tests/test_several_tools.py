"""Several monitoring tools, each with its keys, its state and its choice of texts (MLX-218)."""

from __future__ import annotations

import json
import threading
from dataclasses import replace

import httpx
import pytest

from orchestrator import monitoring, monitoring_names, monitoring_sender, secret_store
from orchestrator.instance_changes import change_specialized
from orchestrator.models import InferenceInstance
from orchestrator.monitoring_names import choose_texts, sends_texts
from orchestrator.otlp import Span
from orchestrator.specialized_models import SpecializedModel
from orchestrator.tests import fake_engine
from orchestrator.tests.fake_engine import TEXT, gateway
from orchestrator.tests.monitoring_tool import LANGFUSE, FakeTool, QuietSender, attributes, connect, install_tool

pytestmark = [pytest.mark.ticket("MLX-218"), pytest.mark.django_db]

PHOENIX = {"tool": "phoenix", "address": "http://localhost:6006", "api_key": "operations"}
SECOND = "2"


@pytest.fixture()
def tools(monkeypatch, settings, tmp_path) -> dict[str, FakeTool]:
    """Langfuse and Phoenix, both on."""
    first, second = install_tool(monkeypatch, settings, tmp_path), FakeTool()
    second.sender = QuietSender(SECOND)
    monkeypatch.setitem(monitoring_sender._senders, SECOND, second.sender)

    def post(url: str, **sent) -> httpx.Response:
        return (second if ":6006" in url else first).post(url, **sent)

    monkeypatch.setattr(monitoring_sender.httpx, "post", post)
    connect()
    monitoring.save_connection(PHOENIX, SECOND)
    monitoring.turn(True, SECOND)
    return {"1": first, "2": second}


@pytest.fixture()
def model(tools) -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name="Qwen", port=11440, status="RUNNING",
        server_config={"model_id": "chat", "specialized": [{"name": "poet", "system_prompt": "Verse."}]},
    )


@pytest.fixture()
def ask(monkeypatch, model):
    monkeypatch.setattr("orchestrator.gateway_telemetry_services.schedule_gateway_request_timing", lambda _snapshot: None)
    engine = fake_engine.install(monkeypatch)
    engine.target = replace(TEXT, instance_id=model.pk, special=SpecializedModel("poet", system_prompt="Verse."))

    def send() -> httpx.Response:
        body = {"model": "poet", "messages": [{"role": "user", "content": "Write to paul.martin@mail.fr about Aurora"}]}
        return gateway().post("http://testserver/v1/chat/completions", json=body)

    return send


@pytest.fixture()
def page(client, django_user_model, model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


def allow(model: InferenceInstance, tool_id: str) -> None:
    choose_texts(model, "poet", monitoring.saved_connection(tool_id).url, is_on=True, tool_id=tool_id)


@pytest.mark.ac("MLX-218:AC2")
@pytest.mark.ac("MLX-218:AC3")
@pytest.mark.ac("MLX-218:AC6")
def test_only_the_tool_that_was_chosen_receives_the_texts(tools, model, ask) -> None:
    allow(model, "1")
    ask()
    (first,), (second,) = tools["1"].spans, tools["2"].spans
    assert first.trace_id == second.trace_id != b""
    assert b"Aurora" in tools["1"].raw
    assert b"Aurora" not in tools["2"].raw
    assert attributes(second)["gen_ai.usage.input_tokens"] == 7


@pytest.mark.ac("MLX-218:AC8")
def test_the_private_data_are_hidden_once(tools, model, ask, monkeypatch) -> None:
    from orchestrator.gateway.text_copy import TextCopy

    made, real = [], TextCopy.attributes
    monkeypatch.setattr(TextCopy, "attributes", lambda self: made.append(1) or real(self))
    allow(model, "1")
    allow(model, SECOND)
    ask()
    texts = [attributes(tool.spans[0])["gen_ai.input.messages"] for tool in tools.values()]
    assert made == [1]
    assert texts[0] == texts[1]
    assert "[EMAIL_1]" in texts[0]
    assert "paul.martin" not in texts[0]


def test_measures_that_cannot_be_made_are_lost_for_each_tool(tools) -> None:
    monitoring_sender.add(monitoring.active_connections(), lambda: 1 / 0, ())
    for number, tool in tools.items():
        tool.sender.send_waiting()
        assert monitoring.read_status(number).lost == 1


@pytest.mark.ac("MLX-218:AC5")
def test_a_tool_that_is_down_does_not_touch_the_other(tools, ask) -> None:
    tools["1"].answer = httpx.ConnectError("down")
    assert ask().status_code == 200
    assert tools["1"].sender.send_waiting() is False
    assert tools["2"].sender.send_waiting() is True
    states = [monitoring.read_status(number) for number in tools]
    assert [(state.sent, state.waiting, state.problem) for state in states] == [(0, 1, "no answer"), (1, 0, "")]


@pytest.mark.ac("MLX-218:AC5")
def test_a_slow_tool_does_not_delay_the_other(tools, monkeypatch) -> None:
    release, arrived = threading.Event(), threading.Event()

    def post(url: str, **_sent) -> httpx.Response:
        if ":6006" in url:
            arrived.set()
        else:
            release.wait(5)
        return httpx.Response(200)

    monkeypatch.setattr(monitoring_sender.httpx, "post", post)
    monkeypatch.setattr(monitoring_sender, "_GATHER_SECONDS", 0)
    monkeypatch.setattr(monitoring_sender, "_senders", {})
    monitoring_sender.add(monitoring.active_connections(), lambda: Span(b"t" * 16, b"s" * 8, "chat", 1, 2), ())
    assert arrived.wait(5)
    assert not release.is_set()
    release.set()


@pytest.mark.ac("MLX-218:AC1")
def test_each_tool_has_its_keys(tools) -> None:
    assert secret_store.secret_value(monitoring.KEYS_NAME) == "pk-lf-example:sk-lf-example"
    assert secret_store.secret_value("NADIR_MONITORING_KEYS_2") == "operations"
    monitoring.turn(False, SECOND)
    assert [tool.id for tool in monitoring.active_connections()] == ["1"]
    monitoring.forget_connection("1")
    assert ([tool.id for tool in monitoring.saved_connections()], monitoring.has_keys(), monitoring.has_keys(SECOND)) == (["2"], False, True)


@pytest.mark.ac("MLX-218:AC1")
def test_five_tools_at_most_and_the_same_kind_twice(tools) -> None:
    for number in ("3", "4", "5"):
        assert monitoring.new_id() == number
        monitoring.save_connection({**LANGFUSE, "name": f"Équipe {number}"}, number)
    with pytest.raises(ValueError, match="5 tools at most"):
        monitoring.new_id()
    assert [tool.label for tool in monitoring.saved_connections()] == ["Langfuse", "Phoenix", "Équipe 3", "Équipe 4", "Équipe 5"]
    with pytest.raises(ValueError, match="60 letters"):
        monitoring.save_connection({**LANGFUSE, "name": "a" * 61})


@pytest.mark.ac("MLX-218:AC7")
def test_the_tool_of_the_former_version_stays(monkeypatch, settings, tmp_path) -> None:
    tool = install_tool(monkeypatch, settings, tmp_path)
    connect()
    url = monitoring.saved_connection().url
    model = InferenceInstance.objects.create(model_name="Qwen", port=11440, server_config={"model_id": "chat"})
    (tmp_path / "data" / "monitoring.json").write_text(json.dumps(
        {"tool": "langfuse", "address": "http://localhost:3000", "options": {}, "is_on": True}))
    (tmp_path / "data" / "monitoring-texts.json").write_text(json.dumps({f"{model.pk}/": url}))
    (connection,) = monitoring.active_connections()
    assert (connection.id, connection.url, connection.label) == ("1", url, "Langfuse")
    assert sends_texts(model.pk, "", url)
    monitoring.save_connection(PHOENIX, monitoring.new_id())
    assert monitoring.active_connection() == connection
    assert monitoring.has_keys()
    assert sends_texts(model.pk, "", url)
    assert len(tool.keychain) == 2


@pytest.mark.ac("MLX-218:AC4")
def test_a_new_address_puts_only_this_tool_back(tools, page, model) -> None:
    allow(model, "1")
    allow(model, SECOND)
    former = monitoring.saved_connection(SECOND).url
    page.post("/settings/monitoring/save/", {**PHOENIX, "id": SECOND, "address": "http://localhost:6006/new"})
    page.post("/settings/monitoring/save/", {**PHOENIX, "id": SECOND})
    assert monitoring.saved_connection(SECOND).url == former
    assert not sends_texts(model.pk, "poet", former, SECOND)
    assert sends_texts(model.pk, "poet", monitoring.saved_connection().url)


def test_a_name_that_was_removed_is_forgotten_for_all_the_tools(tools, model) -> None:
    allow(model, "1")
    allow(model, SECOND)
    choose_texts(model, "", monitoring.saved_connection(SECOND).url, is_on=True, tool_id=SECOND)
    change_specialized(model, [])
    assert list(monitoring_names._kept.value()) == [f"2:{model.pk}/"]


@pytest.mark.ac("MLX-218:AC1")
@pytest.mark.ac("MLX-218:AC4")
def test_the_page(tools, page, model) -> None:
    text = page.get("/settings/monitoring/").content.decode()
    assert "Add a tool…" in text
    assert "http://localhost:6006" in text
    assert "New tool" in page.get("/settings/monitoring/?id=new").content.decode()
    added = page.post("/settings/monitoring/save/", {**LANGFUSE, "id": "new", "name": "Quality team"}, follow=True)
    assert added.redirect_chain[0][0].endswith("?id=3")
    assert "Quality team: saved. Turn it on" in added.content.decode()
    page.post("/settings/monitoring/turn/", {"id": "3", "is_on": "true"})
    assert [tool.is_on for tool in monitoring.saved_connections()] == [True] * 3
    url = monitoring.saved_connection(SECOND).url
    shown = page.get("/settings/monitoring/?id=2").content.decode()
    assert f"will leave this Mac for {url}" in shown
    page.post(f"/settings/monitoring/texts/{model.pk}/", {"id": SECOND, "special": "poet", "is_on": "true", "url": url})
    assert [sends_texts(model.pk, "poet", tool.url, tool.id) for tool in monitoring.saved_connections()] == [False, True, False]
    monitoring.write_status(monitoring.Status(problem="key"), SECOND)
    assert "Does not receive the measures now" in page.get("/settings/monitoring/").content.decode()
    page.post("/settings/monitoring/forget/", {"id": SECOND})
    assert [tool.id for tool in monitoring.saved_connections()] == ["1", "3"]
    assert not sends_texts(model.pk, "poet", url, SECOND)
    assert "Langfuse · Quality team" in page.get("/settings/").content.decode()


@pytest.mark.ac("MLX-218:AC1")
def test_the_page_never_changes_another_tool(tools, page) -> None:
    before = monitoring.saved_connections()
    for number in ("3", "9", "new", "../1"):
        page.post("/settings/monitoring/forget/", {"id": number})
        page.post("/settings/monitoring/turn/", {"id": number})
    assert monitoring.saved_connections() == before
    for number in ("3", "4", "5"):
        monitoring.save_connection(PHOENIX, number)
    refused = page.post("/settings/monitoring/save/", {**LANGFUSE, "id": "new"})
    assert "5 tools at most" in refused.content.decode()
    assert "Add a tool…" not in refused.content.decode()
    assert page.post("/settings/monitoring/test/", {**LANGFUSE, "id": "new"}).json()["is_right"]


def test_the_gateway_starts_with_empty_states(tools) -> None:
    monitoring.write_status(monitoring.Status(sent=3), SECOND)
    monitoring.forget_statuses()
    assert monitoring.read_status(SECOND) == monitoring.Status()
