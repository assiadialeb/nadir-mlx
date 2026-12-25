"""The Models page: one list of models, with a switch, details and options (MLX-159)."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

import pytest
from django.contrib.auth import get_user_model
from django.contrib.messages import get_messages
from django.urls import reverse

from orchestrator import instance_changes, model_rows
from orchestrator.models import InferenceInstance, ModelDownload
from orchestrator.model_rows import KINDS, build_rows, memory_summary

pytestmark = [pytest.mark.ticket("MLX-159"), pytest.mark.django_db]

CSS = (Path(__file__).resolve().parents[1] / "static/orchestrator/css/nadir.min.css").read_text()
GB = 1024**3


def _model(name: str, *modes: str, size: int = GB) -> dict:
    model = {"name": name, "disk_size_bytes": size, "disk_size_label": "1.0 GB", "has_launch_mode": bool(modes)}
    return model | {model_rows.LAUNCH_MODE_CAPABILITY_KEYS[mode]: True for mode in modes}


def _server(name: str = "Chat-4B", port: int = 11440, status: str = "STOPPED", **values) -> InferenceInstance:
    config = {"model_id": values.pop("alias", name), "host": values.pop("host", "127.0.0.1"),
              "ops": {"lifecycle_mode": values.pop("lifecycle", "always_on")}}
    return InferenceInstance.objects.create(
        model_name=name, port=port, status=status, server_config=config, **{"launch_mode": "TEXT", **values},
    )


@pytest.fixture
def page(client, monkeypatch):
    """The page as a signed-in user sees it, with the given models on the disk."""
    client.force_login(get_user_model().objects.create_user("models-user", is_staff=True))
    models: list[dict] = []
    monkeypatch.setattr("orchestrator.views.list_installed_models", lambda: models)
    monkeypatch.setattr("orchestrator.views.refresh_instance_health", lambda instance: None)

    def get(*installed: dict, query: str = "") -> str:
        models[:] = installed
        response = client.get(reverse("servers") + query)
        assert response.status_code == 200
        return response.content.decode()

    get.client = client
    return get


def _names(rows: list[dict]) -> list[str]:
    return [row["name"] for row in rows]


# The list


@pytest.mark.ac("MLX-159:AC4")
def test_each_model_is_in_the_list_of_its_state() -> None:
    for number, (name, status, lifecycle) in enumerate([
        ("Running", "RUNNING", "always_on"), ("Starting", "LOADING", "always_on"),
        ("Asleep", "STOPPED", "on_demand"), ("Stopped", "STOPPED", "manual"), ("Broken", "FAILED", "on_demand"),
    ]):
        _server(name, 11440 + number, status, lifecycle=lifecycle)
    installed = [_model(name, "TEXT") for name in ("Running", "Starting", "Asleep", "Stopped", "Broken", "New")]
    rows = build_rows([*installed, _model("Unknown")], InferenceInstance.objects.all())

    assert _names(rows["available"]) == ["Asleep", "Running", "Starting"]
    assert _names(rows["off"]) == ["Broken", "New", "Stopped"]
    assert _names(rows["unsupported"]) == ["Unknown"]
    states = {row["name"]: (row["state"], row["is_enabled"]) for row in [*rows["available"], *rows["off"]]}
    assert states == {
        "Running": ("Running", True), "Starting": ("Starting…", True), "Asleep": ("Asleep", True),
        "Stopped": ("Stopped", False), "Broken": ("Did not start", False), "New": ("Stopped", False),
    }


@pytest.mark.ac("MLX-159:AC4")
def test_a_busy_server_says_so() -> None:
    _server(status="RUNNING")
    with patch("orchestrator.instance_locks.is_slot_lock_held_elsewhere", return_value=True):
        rows = build_rows([_model("Chat-4B", "TEXT")], InferenceInstance.objects.all())
    assert rows["available"][0]["state"] == "Working…"


@pytest.mark.ac("MLX-159:AC4")
def test_two_servers_of_a_model_have_their_own_row() -> None:
    _server(alias="fast")
    _server(port=11441, alias="slow")
    rows = build_rows([_model("Chat-4B", "TEXT")], InferenceInstance.objects.all())
    assert sorted(row["alias"] for row in rows["off"]) == ["fast", "slow"]
    assert len({row["key"] for row in rows["off"]}) == 2


@pytest.mark.ac("MLX-159:AC4")
def test_a_server_without_its_files_can_still_be_removed(page) -> None:
    server = _server("Gone-7B")
    html = page()
    assert "files not found" in html
    assert reverse("delete_instance", args=[server.pk]) in html
    assert re.search(r'data-delete data-model="Gone-7B"[^>]*data-no-files', html)


@pytest.mark.ac("MLX-159:AC4")
def test_search_kind_and_sort_apply_to_the_list(page) -> None:
    installed = [_model("Alpha", "TEXT", size=1), _model("Beta", "TTS", size=3), _model("Gamma", "TEXT", size=2)]

    def rows(query: str) -> list[str]:
        return re.findall(r'data-row="model-(\w+)"', page(*installed, query=query))

    assert rows("") == ["Alpha", "Beta", "Gamma"]
    assert rows("?q=bet") == ["Beta"]
    assert rows("?cap=TEXT") == ["Alpha", "Gamma"]
    assert rows("?sort=size_desc") == ["Beta", "Gamma", "Alpha"]
    assert "No model matches" in page(*installed, query="?q=zzz")


@pytest.mark.ac("MLX-159:AC4")
def test_both_addresses_show_the_same_page(page) -> None:
    page(_model("Chat-4B", "TEXT"))
    html = page.client.get(reverse("models") + "?tab=installed").content.decode()
    assert 'data-row="model-Chat-4B"' in html


def test_the_first_start_leads_to_the_models_for_this_mac(page) -> None:
    html = page()
    assert "Welcome to Nadir-MLX" in html
    assert 'id="models-filter"' not in html


def test_downloads_are_shown(page) -> None:
    ModelDownload.objects.create(repo_id="maker/New-8B", local_path="/nowhere/New-8B", status="DOWNLOADING")
    with patch("orchestrator.views.ensure_downloads_reconciled"), \
            patch("orchestrator.views.sync_model_download_status"):
        assert "maker/New-8B" in page(_model("Chat-4B", "TEXT"))


def test_every_colour_of_the_rows_exists() -> None:
    dots = {dot for _state, dot in model_rows.STATES.values()}
    for name in [*(f"tile--{mode.lower()}" for mode in KINDS), *(f"dot--{dot}" for dot in dots)]:
        assert f".{name}{{" in CSS, name


# Memory


def test_memory_counts_running_models_only(monkeypatch) -> None:
    _server("Big", 11440, "RUNNING")
    _server("Small", 11441, "RUNNING")
    _server("Off", 11442, "STOPPED")
    _server("Gone", 11443, "RUNNING")
    monkeypatch.setattr(model_rows, "host_available_bytes", lambda: 40 * GB)
    profile = type("Mac", (), {"total_ram_bytes": 64 * GB})
    monkeypatch.setattr(model_rows, "load_mac_hardware_profile", lambda: profile)
    models = [_model("Big", "TEXT", size=16 * GB), _model("Small", "TEXT", size=8 * GB), _model("Off", "TEXT")]

    summary = memory_summary(models, InferenceInstance.objects.all())

    assert [(part["name"], part["gb"], part["percent"]) for part in summary["parts"]] == [
        ("Big", 16.0, 25.0), ("Small", 8.0, 12.5),
    ]
    assert (summary["used_gb"], summary["total_gb"], summary["free_gb"]) == (24.0, 64, 40)


def test_memory_is_hidden_when_the_mac_does_not_tell_it(page, monkeypatch) -> None:
    monkeypatch.setattr(model_rows, "host_available_bytes", lambda: None)
    monkeypatch.setattr(
        model_rows, "load_mac_hardware_profile", lambda: type("Mac", (), {"total_ram_bytes": None})
    )
    assert 'aria-label="Memory"' not in page(_model("Chat-4B", "TEXT"))


# Switch and details


@pytest.mark.ac("MLX-159:AC4")
def test_the_switch_does_what_the_state_needs(page) -> None:
    running = _server("A", 11440, "RUNNING")
    asleep = _server("B", 11441, "STOPPED", lifecycle="on_demand")
    stopped = _server("C", 11442, "STOPPED")
    html = page(*[_model(name, "TEXT") for name in "ABCD"])

    def switch(name: str) -> str:
        return re.search(rf'<button[^>]*aria-label="Run {name}"[^>]*>', html)[0]

    assert f'data-stop="{reverse("stop_instance", args=[running.pk])}"' in switch("A")
    # Stopping a server that sleeps would change nothing: it must no longer wake up.
    assert f'data-stop="{reverse("lifecycle", args=[asleep.pk])}"' in switch("B")
    assert 'type="submit"' in switch("C") and "data-stop" not in switch("C")
    assert reverse("restart_instance", args=[stopped.pk]) in html
    assert 'data-start="D"' in switch("D")


@pytest.mark.ac("MLX-159:AC4")
def test_the_details_keep_what_the_former_screen_showed(page) -> None:
    server = _server(status="RUNNING", alias="chat", host="0.0.0.0", pid=4242)
    html = page(_model("Chat-4B", "TEXT"))
    for expected in (
        'data-copy="chat"', "/v1/chat/completions", "LAN-exposed", "4242", "0.0.0.0:11440",
        reverse("view_logs", args=["Chat-4B", 11440]), f"?instance_id={server.pk}",
        "?model=Chat-4B", reverse("edit_instance", args=[server.pk]), "data-on",
    ):
        assert expected in html, expected


@pytest.mark.ac("MLX-159:AC4")
def test_a_failed_model_points_to_its_log(page) -> None:
    _server(status="FAILED")
    html = page(_model("Chat-4B", "TEXT"))
    assert "This model could not start" in html
    assert "Try Again" in html


class _Ids(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        self.ids += [value for name, value in attrs if name == "id"]


def test_ids_are_unique(page) -> None:
    _server(status="RUNNING")
    _server(port=11441, status="FAILED")
    parser = _Ids()
    parser.feed(page(_model("Chat-4B", "TEXT"), _model("Voice", "TTS"), _model("Unknown")))
    assert len(parser.ids) == len(set(parser.ids))


def test_activity_shows_the_logs_of_each_server(page) -> None:
    _server()
    html = page.client.get(reverse("activity")).content.decode()
    assert reverse("view_logs", args=["Chat-4B", 11440]) in html
    assert "No request yet" in html


# Changes


@pytest.mark.ac("MLX-159:AC4")
def test_the_lifecycle_changes_without_a_restart(page) -> None:
    server = _server(status="RUNNING", alias="chat")
    url = reverse("lifecycle", args=[server.pk])
    page.client.post(url, {"lifecycle_mode": "on_demand", "idle_minutes": "45"})
    server.refresh_from_db()
    assert server.server_config["ops"]["lifecycle_mode"] == "on_demand"
    assert server.server_config["ops"]["idle_minutes"] == 45
    assert server.server_config["model_id"] == "chat"
    assert server.status == "RUNNING"


@pytest.mark.parametrize("values", [
    {"lifecycle_mode": "sometimes"}, {"lifecycle_mode": "on_demand", "idle_minutes": "2"},
])
def test_a_wrong_lifecycle_is_refused(page, values) -> None:
    server = _server()
    response = page.client.post(reverse("lifecycle", args=[server.pk]), values)
    assert [message.tags for message in get_messages(response.wsgi_request)] == ["error"]
    server.refresh_from_db()
    assert server.server_config["ops"] == {"lifecycle_mode": "always_on"}


def test_the_lifecycle_needs_a_post(page) -> None:
    assert page.client.get(reverse("lifecycle", args=[_server().pk])).status_code == 405


@pytest.fixture
def steps(monkeypatch) -> list[str]:
    """The order of the actions on the server."""
    done: list[str] = []

    def stop(instance, **_options) -> None:
        done.append("stop")
        InferenceInstance.objects.filter(pk=instance.pk).update(status="STOPPED")
        instance.refresh_from_db()

    monkeypatch.setattr(instance_changes, "stop_instance", stop)
    monkeypatch.setattr(instance_changes, "restart_instance_in_background", lambda instance: done.append("start"))
    return done


def _change(server: InferenceInstance, *, name: str = "new-name", restart: bool = True) -> None:
    instance_changes.change_options(
        server, port=None, launch_mode="TEXT", server_config={"model_id": name}, restart=restart
    )


@pytest.mark.ac("MLX-159:AC4")
def test_a_running_server_stops_then_restarts_with_its_new_options(steps) -> None:
    server = _server(status="RUNNING")
    _change(server)
    assert steps == ["stop", "start"]
    assert server.server_config["model_id"] == "new-name"


def test_refused_options_bring_the_server_back(steps) -> None:
    _server("Other", 11441, alias="taken")
    server = _server(status="RUNNING", alias="chat")
    with pytest.raises(ValueError):
        _change(server, name="taken")
    assert steps == ["stop", "start"]
    server.refresh_from_db()
    assert server.server_config["model_id"] == "chat"


def test_a_running_server_is_not_changed_without_a_restart(steps) -> None:
    with pytest.raises(ValueError, match="Stop the server"):
        _change(_server(status="RUNNING"), restart=False)
    assert steps == []


@pytest.mark.parametrize(("restart", "expected"), [(False, []), (True, ["start"])])
def test_a_stopped_server_is_saved_and_started_on_demand(steps, restart, expected) -> None:
    server = _server()
    _change(server, restart=restart)
    assert steps == expected
    assert server.server_config["model_id"] == "new-name"


# Address for applications


@pytest.mark.parametrize(("host", "network", "expected"), [
    ("127.0.0.1", "192.168.1.5, mac.local", "http://127.0.0.1:11380/v1"),
    ("0.0.0.0", "192.168.1.5, mac.local", "http://192.168.1.5:11380/v1"),
    ("0.0.0.0", "", "http://127.0.0.1:11380/v1"),
])
def test_the_sidebar_gives_the_address_for_applications(page, settings, monkeypatch, host, network, expected) -> None:
    settings.NADIR_GATEWAY_HOST = host
    settings.NADIR_GATEWAY_PORT = 11380
    monkeypatch.setattr("orchestrator.templatetags.models_folder.network_addresses", lambda: network)
    assert f'data-copy="{expected}"' in page()


@pytest.mark.ticket("MLX-239")
@pytest.mark.ac("MLX-239:AC1")
@pytest.mark.ac("MLX-239:AC2")
def test_a_model_that_reads_images_starts_as_vision(page) -> None:
    model = _model("Qwen3-VL-4B", "TEXT", "MULTIMODAL", "EMBEDDING")

    assert 'data-start="Qwen3-VL-4B" data-mode="MULTIMODAL"' in page(model)
    assert model_rows.model_modes(model) == ["MULTIMODAL", "TEXT", "EMBEDDING"]


@pytest.mark.ticket("MLX-239")
@pytest.mark.ac("MLX-239:AC3")
def test_one_kind_or_a_server_that_exists_do_not_change(page) -> None:
    _server("Old-VL", launch_mode="TEXT")
    html = page(_model("Only-text", "TEXT"), _model("Old-VL", "TEXT", "MULTIMODAL"))

    assert 'data-start="Only-text" data-mode="TEXT"' in html
    assert 'data-options="Old-VL" data-mode="TEXT"' in html


@pytest.mark.ticket("MLX-251")
@pytest.mark.ac("MLX-251:AC1")
def test_the_embedding_models_have_their_usual_name() -> None:
    assert ("EMBEDDING", "Embedding") in model_rows.kind_choices()
    assert model_rows.model_kind("EMBEDDING")["use"] == "Search in documents"
