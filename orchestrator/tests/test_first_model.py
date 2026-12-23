"""The first start: three choices, a visible download, and a model that starts by itself (MLX-159)."""

from __future__ import annotations

import re
from unittest.mock import MagicMock

import pytest
from django.contrib.auth import get_user_model

from orchestrator import downloader, first_model, views
from orchestrator.first_model import first_choices, start_if_first
from orchestrator.mac_model_fit import MacHardwareProfile
from orchestrator.model_rows import download_progress
from orchestrator.models import InferenceInstance, ModelDownload

pytestmark = [pytest.mark.ticket("MLX-159"), pytest.mark.django_db]

SPEECH = {"name": "whisper", "supports_stt": True}


@pytest.fixture
def mac(monkeypatch):
    def with_memory(gigabytes: int) -> None:
        profile = MacHardwareProfile(gigabytes * 1024**3, "Apple M4", "medium", True)
        monkeypatch.setattr(first_model, "load_mac_hardware_profile", lambda: profile)
    monkeypatch.setattr(first_model, "find_spec", lambda name: True)
    with_memory(64)
    return with_memory


@pytest.fixture
def started(monkeypatch) -> MagicMock:
    start = MagicMock()
    monkeypatch.setattr(first_model, "start_instance_in_background", start)
    monkeypatch.setattr(first_model, "list_installed_models", lambda: [SPEECH])
    return start


@pytest.fixture
def page(client, monkeypatch):
    monkeypatch.setattr(views, "list_installed_models", list)
    monkeypatch.setattr(views, "ensure_downloads_reconciled", lambda: None)
    client.force_login(get_user_model().objects.create_user("first-user"))
    return lambda: client.get("/servers/").content.decode()


def test_the_model_for_chat_depends_on_the_memory(mac) -> None:
    names = []
    for memory in (8, 16, 64):
        mac(memory)
        names.append(first_choices()[0]["repo_id"].split("/")[1])
    assert names[0] == "gemma-4-e2b-it-4bit"
    assert names[2] == "gemma-4-12B-it-4bit"
    assert len(first_choices()) == 3


def test_images_need_their_library(mac, monkeypatch) -> None:
    monkeypatch.setattr(first_model, "find_spec", lambda name: None)
    assert [choice["mode"] for choice in first_choices()] == ["MULTIMODAL", "STT"]


def test_the_welcome_page_downloads_in_one_click(mac, page) -> None:
    html = page()
    assert "Welcome to Nadir-MLX" in html
    assert len(re.findall(r'name="repo_id" value="mlx-community/', html)) == 3
    assert "See all the models for this Mac" in html


def test_a_stopped_download_can_be_tried_again(mac, page) -> None:
    repo_id = first_choices()[1]["repo_id"]
    ModelDownload.objects.create(repo_id=repo_id, local_path="/x", status="FAILED", error_message="No network")
    html = page()
    assert "The download stopped. No network" in html
    assert "Retry: Turn speech into text" in html


def test_the_welcome_page_follows_the_download(mac, page, tmp_path, client) -> None:
    (tmp_path / "part").write_bytes(b"x" * 3 * 1024**2)
    download = ModelDownload.objects.create(repo_id="maker/New", local_path=str(tmp_path), status="DOWNLOADING")
    html = page()
    assert "Your first model is on its way." in html
    assert html.count(f'data-download="{download.pk}"') == 1
    assert "Turn speech into text" not in html
    assert client.get("/servers/state/").json()["downloads"] == {str(download.pk): "3.0 MB so far"}


def test_progress_is_empty_without_a_download() -> None:
    assert download_progress() == {}


def test_the_first_model_starts_with_its_usual_settings(started) -> None:
    start_if_first("whisper")
    name, port, mode, config = started.call_args.args
    assert (name, port, mode) == ("whisper", None, "STT")
    assert config["host"] == "127.0.0.1"


def test_only_the_first_model_starts_by_itself(started, monkeypatch) -> None:
    monkeypatch.setattr(first_model, "list_installed_models", lambda: [SPEECH, {"name": "older"}])
    start_if_first("whisper")
    monkeypatch.setattr(first_model, "list_installed_models", lambda: [SPEECH])
    InferenceInstance.objects.create(model_name="older", port=11440, launch_mode="TEXT")
    start_if_first("whisper")
    started.assert_not_called()


def test_a_model_that_cannot_run_is_left_alone(started, monkeypatch) -> None:
    monkeypatch.setattr(first_model, "list_installed_models", lambda: [{"name": "unknown"}])
    start_if_first("unknown")
    started.assert_not_called()


@pytest.mark.parametrize("complete", [True, False])
def test_a_finished_download_asks_for_the_start(complete, monkeypatch, tmp_path, settings) -> None:
    settings.MODELS_DIR = tmp_path
    asked = MagicMock()
    monkeypatch.setattr(downloader, "assert_available", lambda: None)
    monkeypatch.setattr(downloader, "snapshot_download", lambda **options: None)
    monkeypatch.setattr(downloader, "is_model_complete", lambda path: complete)
    monkeypatch.setattr(downloader, "start_if_first", asked)
    record = ModelDownload.objects.create(repo_id="maker/New", local_path=str(tmp_path / "New"), status="DOWNLOADING")
    downloader._download_thread("maker/New", record.pk)
    assert asked.call_args_list == ([(("New",),)] if complete else [])


def test_a_refused_start_keeps_the_download(started, caplog) -> None:
    started.side_effect = ValueError("busy")
    start_if_first("whisper")
    assert "The first model could not be started" in caplog.text
