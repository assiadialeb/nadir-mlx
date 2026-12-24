"""An assistant reads, changes and measures the options of the models (MLX-166)."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import httpx
import pytest
from asgiref.sync import async_to_sync
from django.core.management import call_command

from mlx_orchestrator.user_settings import MANAGED_KEYS
from orchestrator.mcp import measures, options, relay
from orchestrator.mcp.server import mcp
from orchestrator.instance_health import probe_http_health
from orchestrator.models import BenchmarkRun, InferenceInstance
from orchestrator.server_config_schema import (
    ALL_LAUNCH_MODES,
    build_default_server_config,
    parse_server_config_from_post,
    read_enable_thinking_from_server_config,
    validate_and_normalize_server_config,
)

pytestmark = [pytest.mark.ticket("MLX-166"), pytest.mark.django_db]

_KEY = "key-of-the-assistant"
_CHANGES_OPTIONS = {
    "nadir_options_set", "nadir_options_undo", "nadir_specialized_set", "nadir_specialized_remove",
}


def call(tool: str, **arguments) -> dict:
    """Call a tool as a client does, and read its answer."""
    content, _structured = async_to_sync(mcp.call_tool)(tool, arguments)
    return json.loads(content[0].text)


def make_server(mode: str = "TEXT", status: str = "STOPPED", port: int = 11400) -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name=f"demo-{mode.lower()}", port=port, status=status, launch_mode=mode,
        server_config=validate_and_normalize_server_config(mode, {}, f"demo-{mode.lower()}"),
    )


@pytest.fixture
def allowed(monkeypatch) -> None:
    monkeypatch.setenv(options.CAN_CHANGE_ENV, "true")


@pytest.fixture(autouse=True)
def not_allowed_by_default(monkeypatch) -> None:
    monkeypatch.delenv(options.CAN_CHANGE_ENV, raising=False)


@pytest.fixture
def server() -> InferenceInstance:
    return make_server()


def value_of(server: InferenceInstance, name: str):
    server.refresh_from_db()
    return options.option_values(server).get(name)


# --- Reading and changing the options ---


@pytest.mark.ac("MLX-166:AC1")
@pytest.mark.parametrize("mode", ALL_LAUNCH_MODES)
def test_options_are_described_for_each_type_of_model(mode) -> None:
    data = call("nadir_options_get", instance_id=make_server(mode).pk)["data"]
    rows = {row["name"]: row for row in data["options"]}
    assert len(rows) == len(data["options"])
    assert all(row["type"] for row in rows.values())
    assert rows["idle_minutes"]["min"] == 5
    assert rows["lifecycle_mode"]["choices"]
    assert ("max_tokens" in rows) == (mode in ("TEXT", "MULTIMODAL"))
    assert data["changes_allowed"] is False


@pytest.mark.ac("MLX-166:AC2")
def test_options_are_changed_and_the_others_are_kept(server, allowed) -> None:
    before = options.option_values(server)
    answer = call("nadir_options_set", instance_id=server.pk, changes={
        "max_tokens": 4096, "idle_minutes": 45, "temp": 0.2, "enable_thinking": True,
    })
    assert answer["error"] is None
    assert answer["data"]["changed"]["max_tokens"] == {"from": None, "to": 4096}
    server.refresh_from_db()
    assert server.server_config["ops"]["idle_minutes"] == 45
    assert server.server_config["advanced"]["temp"] == 0.2
    assert server.server_config["advanced"]["chat_template_args"]["enable_thinking"] is True
    after = options.option_values(server)
    changed = {"max_tokens", "idle_minutes", "temp", "enable_thinking", "chat_template_args"}
    assert {k: v for k, v in after.items() if k not in changed} == {
        k: v for k, v in before.items() if k not in changed
    }


@pytest.mark.ac("MLX-166:AC2")
@pytest.mark.parametrize(("changes", "reason"), [
    ({}, "at least one"),
    ({"max_tokens": 0}, "minimum"),
    ({"temp": 9}, "maximum"),
    ({"lifecycle_mode": "sometimes"}, "invalid value"),
    ({"pinned": "maybe"}, "true or false"),
    ({"top_k": "many"}, "must be a number"),
    ({"max_tokens": True}, "must be a number"),
    ({"lifecycle_mode": ["always_on"]}, "must be a text"),
    ({"voice_id": "af_heart"}, "unknown option for a TEXT model"),
    ({"draft_model": "someone/from-the-internet"}, "downloaded model"),
    ({"max_tokens": 100, "temp": 9}, "maximum"),
])
def test_a_refused_value_changes_nothing(server, allowed, changes, reason) -> None:
    before = server.server_config
    answer = call("nadir_options_set", instance_id=server.pk, changes=changes)
    assert reason in answer["error"]
    server.refresh_from_db()
    assert server.server_config == before
    assert call("nadir_options_get", instance_id=server.pk)["data"]["changes_that_can_be_undone"] == 0


@pytest.mark.ac("MLX-166:AC8")
@pytest.mark.parametrize("change", [
    {"host": "0.0.0.0"}, {"trust_remote_code": True}, {"adapter_path": "/etc"},
    {"model_id": "other"}, {"gateway_aliases": "other"},
])
def test_options_that_open_the_mac_belong_to_the_user(server, allowed, change) -> None:
    before = server.server_config
    answer = call("nadir_options_set", instance_id=server.pk, changes=change)
    assert "only the user can change it" in answer["error"]
    server.refresh_from_db()
    assert server.server_config == before


@pytest.mark.ac("MLX-166:AC2")
def test_a_running_model_needs_an_explicit_restart(allowed) -> None:
    server = make_server(status="RUNNING")
    answer = call("nadir_options_set", instance_id=server.pk, changes={"max_tokens": 100})
    assert "restart=true" in answer["error"]
    changes = "orchestrator.instance_changes"
    with (
        patch(f"{changes}.stop_instance") as stop,
        patch(f"{changes}.restart_instance_in_background") as start,
    ):
        refused = call("nadir_options_set", instance_id=server.pk, changes={"temp": 9}, restart=True)
        assert "maximum" in refused["error"]
        stop.assert_not_called()  # Refused before anything stops.
        stop.side_effect = lambda row, **_: InferenceInstance.objects.filter(pk=row.pk).update(status="STOPPED")
        accepted = call("nadir_options_set", instance_id=server.pk, changes={"max_tokens": 100}, restart=True)
    assert accepted["error"] is None
    assert accepted["data"]["status"] == "LOADING"
    start.assert_called_once()
    assert value_of(server, "max_tokens") == 100


@pytest.mark.ac("MLX-166:AC3")
def test_changes_are_undone_one_by_one_or_together(server, allowed) -> None:
    before = options.option_values(server)
    for tokens in (100, 200, 300):
        call("nadir_options_set", instance_id=server.pk, changes={"max_tokens": tokens})
    call("nadir_options_undo", instance_id=server.pk)
    assert value_of(server, "max_tokens") == 200
    answer = call("nadir_options_undo", instance_id=server.pk, steps=2)
    assert answer["data"]["changes_that_can_be_undone"] == 0
    server.refresh_from_db()
    assert options.option_values(server) == before
    assert "0 change(s)" in call("nadir_options_undo", instance_id=server.pk)["error"]


@pytest.mark.ac("MLX-166:AC3")
def test_undo_keeps_what_the_user_changed_in_the_app(server, allowed) -> None:
    call("nadir_options_set", instance_id=server.pk, changes={"max_tokens": 100})
    server.refresh_from_db()
    server.server_config["ops"]["pinned"] = True
    server.save()
    call("nadir_options_undo", instance_id=server.pk)
    assert value_of(server, "pinned") is True
    assert value_of(server, "max_tokens") is None


@pytest.mark.ac("MLX-166:AC3")
def test_null_goes_back_to_the_default_and_old_servers_are_forgotten(server, allowed) -> None:
    call("nadir_options_set", instance_id=server.pk, changes={"idle_minutes": 45})
    other = make_server(port=11401)
    server_id = server.pk
    server.delete()
    call("nadir_options_set", instance_id=other.pk, changes={"idle_minutes": 45})
    call("nadir_options_set", instance_id=other.pk, changes={"idle_minutes": None})
    assert value_of(other, "idle_minutes") == build_default_server_config("TEXT")["ops"]["idle_minutes"]
    assert str(server_id) not in options._read_history_file()


@pytest.mark.ac("MLX-166:AC2")
@pytest.mark.parametrize("mode", ["TEXT", "MULTIMODAL"])
def test_think_before_answering_is_kept_when_the_app_saves_it(mode) -> None:
    """The form checks the options, then the server checks them again before saving."""
    config = parse_server_config_from_post({"config_enable_thinking": "on"}, mode, "demo")
    for _ in range(2):
        config = validate_and_normalize_server_config(mode, config, "demo")
        assert read_enable_thinking_from_server_config(mode, config) is True


# --- What is allowed ---


@pytest.mark.ac("MLX-166:AC6")
def test_changing_options_is_off_until_the_user_allows_it(server) -> None:
    before = server.server_config
    for tool, arguments in (("nadir_options_set", {"changes": {"max_tokens": 9}}), ("nadir_options_undo", {})):
        assert "turned off" in call(tool, instance_id=server.pk, **arguments)["error"]
    server.refresh_from_db()
    assert server.server_config == before
    assert call("nadir_instances_list")["meta"]["total"] == 1
    assert call("nadir_instance_stop", instance_id=server.pk)["error"] is None


@pytest.mark.ac("MLX-166:AC6")
def test_the_switch_is_in_the_settings(client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("admin", is_staff=True))
    page = client.get("/settings/").content.decode()
    assert 'name="NADIR_MCP_CAN_CHANGE_OPTIONS"' in page
    assert options.CAN_CHANGE_ENV in MANAGED_KEYS
    assert "mcp_relay" in page


@pytest.mark.ac("MLX-166:AC7")
def test_each_tool_says_whether_it_changes_something() -> None:
    hints = {tool.name: tool.annotations for tool in async_to_sync(mcp.list_tools)()}
    changing = {name for name, hint in hints.items() if not hint.readOnlyHint}
    assert changing == {
        "nadir_instance_start", "nadir_instance_stop", "nadir_benchmark_start", *_CHANGES_OPTIONS,
    }
    assert {name for name in changing if hints[name].destructiveHint} == {
        "nadir_instance_stop", *_CHANGES_OPTIONS,
    }


@pytest.mark.ac("MLX-166:AC8")
def test_no_tool_that_reads_returns_a_key(server, monkeypatch) -> None:
    monkeypatch.setenv("NADIR_GATEWAY_API_KEY", _KEY)
    monkeypatch.setenv("NADIR_MCP_API_KEY", _KEY)
    run = make_run(server)
    arguments = {
        "nadir_instance_get": {"instance_id": server.pk}, "nadir_options_get": {"instance_id": server.pk},
        "nadir_specialized_list": {"instance_id": server.pk}, "nadir_benchmark_get": {"run_id": run.pk},
        "nadir_benchmarks_compare": {"first_run_id": run.pk, "second_run_id": run.pk},
    }
    with patch("orchestrator.mcp.services.httpx.Client", side_effect=httpx.ConnectError("closed")):
        for tool in async_to_sync(mcp.list_tools)():
            if tool.annotations.readOnlyHint:
                assert _KEY not in json.dumps(call(tool.name, **arguments.get(tool.name, {})))


# --- Benchmarks and memory ---


def make_run(server: InferenceInstance, status: str = "COMPLETED", speed: float = 50.0, **params) -> BenchmarkRun:
    summary = {"scenario": "medium_conc1", "aggregate_tps": speed}
    return BenchmarkRun.objects.create(
        benchmark_kind="PERF", target_type="INSTANCE", instance=server, status=status,
        endpoint_url="http://127.0.0.1:11380", params=params,
        results={"results": [{"scenario": "medium_conc1", "summary": summary}]},
    )


@pytest.mark.ac("MLX-166:AC4")
def test_a_benchmark_starts_without_waiting_and_is_followed() -> None:
    server = make_server(status="RUNNING")
    with patch("orchestrator.benchmark_service._start_benchmark_thread") as thread:
        started = call("nadir_benchmark_start", instance_id=server.pk)["data"]
        thread.assert_called_once()
        second = call("nadir_benchmark_start", instance_id=server.pk)
    assert started["status"] == "PENDING"
    assert started["preset"] == "Quick"
    assert "in progress" in second["error"]
    assert call("nadir_benchmark_get", run_id=started["run_id"])["data"]["speed"] == []
    BenchmarkRun.objects.filter(pk=started["run_id"]).update(
        status="COMPLETED", results=make_run(server).results
    )
    result = call("nadir_benchmark_get", run_id=started["run_id"])["data"]
    assert result["speed"][0]["aggregate_tps"] == 50.0
    assert result["options"]["idle_minutes"] == value_of(server, "idle_minutes")
    assert call("nadir_benchmarks_list", instance_id=server.pk)["data"][1]["run_id"] == started["run_id"]
    assert call("nadir_benchmarks_list", instance_id=server.pk + 1)["data"] == []


@pytest.mark.ac("MLX-166:AC4")
@pytest.mark.parametrize(("arguments", "reason"), [
    ({"preset": "huge"}, "quick, standard, full"),
    ({"kind": "SPEED"}, "COMPLETE, PERF, QUALITY"),
    ({}, "must be RUNNING"),
])
def test_a_benchmark_that_cannot_start_says_why(server, arguments, reason) -> None:
    assert reason in call("nadir_benchmark_start", instance_id=server.pk, **arguments)["error"]
    assert not BenchmarkRun.objects.exists()


@pytest.mark.ac("MLX-166:AC4")
def test_two_benchmarks_are_compared_with_their_options(server) -> None:
    first = make_run(server, speed=50.0, options={"max_tokens": 512, "pinned": False})
    second = make_run(server, speed=60.0, options={"max_tokens": 1024, "pinned": False})
    result = call("nadir_benchmarks_compare", first_run_id=first.pk, second_run_id=second.pk)["data"]
    assert result["speed"][0]["first"]["aggregate_tps"] == 50.0
    assert result["speed"][0]["second"]["aggregate_tps"] == 60.0
    assert result["different_options"] == {"max_tokens": {"first": 512, "second": 1024}}
    from_the_app = make_run(server)
    assert measures.compare_runs(first.pk, from_the_app.pk)["different_options"] is None
    running = make_run(server, status="RUNNING")
    for pair, reason in (((first.pk, running.pk), "no result"), ((first.pk, 9999), "not found")):
        answer = call("nadir_benchmarks_compare", first_run_id=pair[0], second_run_id=pair[1])
        assert reason in answer["error"]


@pytest.mark.ac("MLX-166:AC5")
def test_the_memory_of_the_mac_is_given_in_gigabytes(server) -> None:
    giga = 1024**3
    module = "orchestrator.mcp.measures"
    with (
        patch(f"{module}.host_total_bytes", return_value=64 * giga),
        patch(f"{module}.host_available_bytes", return_value=20 * giga),
        patch(f"{module}.memory_reserve_bytes", return_value=4 * giga),
        patch(f"{module}.estimate_instance_footprint_bytes", return_value=8 * giga),
    ):
        data = call("nadir_memory_get")["data"]
    assert (data["total"], data["in_use"], data["to_keep_free"]) == (64.0, 40.0, 4.0)
    assert data["available_for_models"] == 20.0
    assert data["models"][0]["estimated_need"] == 8.0
    with patch(f"{module}.host_available_bytes", return_value=None):
        assert call("nadir_memory_get")["data"]["in_use"] is None


@pytest.mark.ac("MLX-166:AC4")
@pytest.mark.parametrize(("answer", "ready"), [
    (httpx.Response(200, json={"preload_in_progress": True}), False),
    (httpx.Response(200, json={"preload_in_progress": False}), True),
    (httpx.Response(200, json={"status": "ok"}), True),
    (httpx.Response(200, text="ok"), True),
    (httpx.Response(503), False),
])
def test_a_model_is_ready_once_it_is_loaded(server, answer, ready) -> None:
    """Else a benchmark started at once gets refusals instead of answers."""
    with patch("orchestrator.instance_health.httpx.get", return_value=answer):
        assert probe_http_health(server) is ready


def test_an_unknown_server_is_explained() -> None:
    assert "nadir_instances_list" in call("nadir_options_get", instance_id=9999)["error"]


# --- The relay for the Claude app ---


def through_the_relay(handler, *messages: dict | str) -> list[dict]:
    source = io.StringIO("".join(
        (item if isinstance(item, str) else json.dumps(item)) + "\n" for item in messages
    ))
    target = io.StringIO()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        relay.relay(source, target, client, "http://127.0.0.1:11381/mcp")
    return [json.loads(line) for line in target.getvalue().splitlines()]


REQUEST = {"jsonrpc": "2.0", "id": 7, "method": "tools/list"}
NOTIFICATION = {"jsonrpc": "2.0", "method": "notifications/initialized"}


@pytest.mark.ac("MLX-166:AC9")
def test_the_relay_adds_the_key_and_passes_the_answers(monkeypatch) -> None:
    monkeypatch.setenv("NADIR_MCP_API_KEY", _KEY)
    seen = []

    def nadir(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        message = json.loads(request.content)
        if "id" not in message:
            return httpx.Response(202)
        answer = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {"text": "é"}})
        if message["id"] == 7:
            events = f"event: message\r\ndata: {answer}\r\n\r\n"
            return httpx.Response(200, text=events, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, text=answer, headers={"content-type": "application/json"})

    answers = through_the_relay(nadir, REQUEST, NOTIFICATION, "", {**REQUEST, "id": 8})
    assert sorted(answer["id"] for answer in answers) == [7, 8]
    assert all(answer["result"]["text"] == "é" for answer in answers)
    assert seen == [f"Bearer {_KEY}"] * 3


@pytest.mark.ac("MLX-166:AC9")
@pytest.mark.parametrize(("failure", "reason"), [
    (httpx.ConnectError("refused"), "Nadir does not answer"),
    (httpx.Response(401), "refused the key"),
    (httpx.Response(500), "code 500"),
])
def test_the_relay_explains_a_failure(failure, reason) -> None:
    def nadir(_request: httpx.Request) -> httpx.Response:
        if isinstance(failure, Exception):
            raise failure
        return failure

    answers = through_the_relay(nadir, REQUEST, NOTIFICATION, "not json")
    assert [answer["id"] for answer in answers] == [7]
    assert reason in answers[0]["error"]["message"]


@pytest.mark.ac("MLX-166:AC9")
def test_the_configuration_for_claude_holds_no_key(monkeypatch) -> None:
    monkeypatch.setenv("NADIR_MCP_API_KEY", _KEY)
    monkeypatch.setenv("NADIR_HOME", "/Users/me/Library/Application Support/Nadir")
    text = relay.claude_configuration()
    server = json.loads(text)["mcpServers"]["nadir"]
    assert server["args"][1] == "mcp_relay"
    assert server["env"]["NADIR_HOME"].endswith("Application Support/Nadir")
    assert _KEY not in text


@pytest.mark.ac("MLX-166:AC9")
def test_the_relay_stays_on_this_mac(monkeypatch) -> None:
    monkeypatch.setenv("NADIR_MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("NADIR_MCP_PORT", "12001")
    monkeypatch.delenv("NADIR_MCP_PATH", raising=False)
    assert relay.server_url() == "http://127.0.0.1:12001/mcp"


@pytest.mark.ac("MLX-166:AC9")
def test_the_command_reads_and_writes_the_messages_of_claude(monkeypatch) -> None:
    """Nothing listens on this port: the only output is the answer that says so."""
    monkeypatch.setenv("NADIR_MCP_PORT", "1")
    source = io.TextIOWrapper(io.BytesIO(json.dumps(REQUEST).encode() + b"\n"))
    output = io.BytesIO()
    monkeypatch.setattr("sys.stdin", source)
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(output))
    call_command("mcp_relay")
    lines = output.getvalue().decode().splitlines()
    assert len(lines) == 1
    assert "Nadir does not answer" in json.loads(lines[0])["error"]["message"]
