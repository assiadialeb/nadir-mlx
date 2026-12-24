"""A start that failed says why, and what to do (MLX-195)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from orchestrator import server_manager, start_failure
from orchestrator.model_utils import resolve_log_file_path
from orchestrator.models import InferenceInstance

pytestmark = pytest.mark.ticket("MLX-195")

_STEPS = 'Traceback (most recent call last):\n  File "/opt/app/server.py", line 3, in main\n    load()\n    ^^^^^^\n'


def _explain(tmp_path: Path, text: str) -> start_failure.Failure:
    log = tmp_path / "model.log"
    log.write_text(text, encoding="utf-8")
    return start_failure.explain(log)


@pytest.mark.ac("MLX-195:AC5")
@pytest.mark.parametrize(("line", "kind"), [
    ("RuntimeError: [metal::malloc] Attempting to allocate 90000000000 bytes", "memory"),
    ("libc++abi: terminating: [METAL] Command buffer execution failed: Insufficient Memory", "memory"),
    ("Nadir: macOS stopped the server (signal 9).", "memory"),
    ("ValueError: Model type mystery_nine not supported.", "architecture"),
    ("ModuleNotFoundError: No module named 'mlx_lm.models.mystery'", "architecture"),
    ("Nadir: The installed mlx-lm does not support model type 'mystery', so it cannot run.", "architecture"),
    ("FileNotFoundError: No safetensors found in model", "files"),
    ("ValueError: Missing 12 parameters:", "files"),
    ("Nadir: Model 'Chat-4B' is incomplete. Wait for the download to finish.", "files"),
    ("ModuleNotFoundError: No module named 'tiktoken'", "package"),
])
def test_each_known_reason_has_its_line_and_its_advice(tmp_path: Path, line: str, kind: str) -> None:
    failure = _explain(tmp_path, f"INFO: starting\n{_STEPS}{line}\n")
    assert (failure.kind, failure.line) == (kind, line)
    assert failure.title and failure.advice


@pytest.mark.ac("MLX-195:AC5")
@pytest.mark.parametrize(("text", "line"), [
    (f"Loading\n{_STEPS}ValueError: rope is wrong\nFetching: 50%|####\nINFO: bye\n", "ValueError: rope is wrong"),
    ("It cannot go on\n  File x\n127.0.0.1 - \"GET /health HTTP/1.1\" 503 -\n", "It cannot go on"),
    ("ValueError: the real one\nBrokenPipeError: [Errno 32] Broken pipe\n" + "-" * 40, "ValueError: the real one"),
    ("", ""),
])
def test_another_reason_shows_the_last_useful_line(tmp_path: Path, text: str, line: str) -> None:
    failure = _explain(tmp_path, text)
    assert (failure.kind, failure.line) == ("other", line)


def test_no_log_is_not_an_error(tmp_path: Path) -> None:
    assert start_failure.explain(tmp_path / "nothing.log").line == ""
    start_failure.note_in_log(tmp_path / "no-folder" / "x.log", "nothing happens")


@pytest.mark.ac("MLX-195:AC7")
def test_the_line_has_no_personal_folder_and_no_key(tmp_path: Path, settings) -> None:
    settings.MODELS_DIR = "/Users/marie/My Models"
    key = "hf_" + "aB3dE5gH7jK9mN1pQ3sT5vX7zA9cE1gH3"
    lines = {
        "FileNotFoundError: [Errno 2] No such file or directory: '/Users/marie/My Models/Chat/tokenizer.json'": "tokenizer.json",
        "OSError: /Users/marie/My Models/Chat/config.json is bad": "config.json is bad",
        'OSError: "/Volumes/Disk of Marie/a b/c.bin" is bad': '"c.bin" is bad',
        "OSError: ~/secret/place/x.bin is bad": "x.bin is bad",
        f"OSError: 401 for the key {key}": "[hidden]",
        f"OSError: {Path.home()}": "…",
        "OSError: see https://example.test/docs/page": "https://example.test/docs/page",
    }
    for line, kept in lines.items():
        shown = start_failure.without_private_parts(line)
        assert kept in shown
        for private in ("marie", "Marie", "My Models", "secret", key, str(Path.home())):
            assert private not in shown
    assert len(start_failure.without_private_parts("x" * 999)) == 301


@pytest.mark.ac("MLX-195:AC5")
@pytest.mark.parametrize(("code", "message", "in_log"), [
    (-9, "Server failed to start: Not enough memory.", "signal 9"),
    (1, "Server failed to start: Process exited unexpectedly. Its log tells why.", "secret-name"),
])
def test_an_app_gets_the_reason_but_never_the_line(tmp_path: Path, code: int, message: str, in_log: str) -> None:
    log = tmp_path / "x.log"
    log.write_text("ValueError: secret-name is wrong\n")
    assert server_manager._exit_message(code, log) == message
    assert in_log in log.read_text()


@pytest.fixture
def failed(db, tmp_path: Path, settings) -> InferenceInstance:
    settings.LOGS_DIR, settings.MODELS_DIR = tmp_path / "logs", tmp_path / "models"
    (tmp_path / "models").mkdir()
    return InferenceInstance.objects.create(
        model_name="Chat-4B", port=11440, launch_mode="TEXT", status="FAILED", server_config={"model_id": "chat"},
    )


@pytest.mark.ac("MLX-195:AC5")
def test_a_refused_start_is_explained_on_the_page(failed: InferenceInstance, client, monkeypatch) -> None:
    folder = Path(start_failure.settings.MODELS_DIR) / "Chat-4B"
    folder.mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        server_manager.restart_instance(failed)
    failed.refresh_from_db()
    assert failed.status == "FAILED"

    client.force_login(get_user_model().objects.create_user("failure-user", is_staff=True))
    monkeypatch.setattr("orchestrator.views.list_installed_models", list)
    page = client.get(reverse("servers")).content.decode()
    assert "Some files of this model are missing or damaged." in page
    assert "get it again in Discover" in page
    assert "is incomplete." in page
    assert "Show Log" in page


def test_an_automatic_restart_keeps_the_log_of_the_failure(failed: InferenceInstance) -> None:
    log = resolve_log_file_path(failed.model_name, failed.port)
    log.parent.mkdir()
    log.write_text("ValueError: the first reason\n")
    with pytest.raises(ValueError):
        server_manager.restart_instance(failed, automatic=True)
    assert log.read_text() == "ValueError: the first reason\n"


@pytest.mark.ac("MLX-195:AC5")
def test_a_first_start_that_is_refused_says_what_to_do(failed: InferenceInstance, client) -> None:
    client.force_login(get_user_model().objects.create_user("refused-user", is_staff=True))
    refused = ValueError("The installed mlx-lm does not support model type 'mystery'.")
    with (
        patch("orchestrator.views.start_instance_in_background", side_effect=refused),
        patch("orchestrator.views.resolve_server_config_from_request", return_value={}),
    ):
        answer = client.post(reverse("start_instance"), {"model_name": "Chat-4B", "launch_mode": "TEXT"})
    shown = [str(message) for message in answer.wsgi_request._messages]
    assert shown == [f"{refused} A new version of Nadir may know it. Or get another version of this model in Discover."]


@pytest.mark.ac("MLX-195:AC5")
def test_a_port_in_use_replaces_the_former_log(failed: InferenceInstance) -> None:
    log = resolve_log_file_path(failed.model_name, failed.port)
    log.parent.mkdir()
    log.write_text("MemoryError\n")
    with (
        patch.object(server_manager, "is_port_free", return_value=False),
        patch.object(server_manager, "_terminate_launchers_on_port"),
        pytest.raises(ValueError, match="already in use"),
    ):
        server_manager._launch_locked(failed, MagicMock(port=11440))
    assert start_failure.explain(log).line == "Nadir: Port 11440 is already in use by another program."


@pytest.mark.ac("MLX-195:AC5")
def test_a_server_that_never_answers_is_noted(failed: InferenceInstance, tmp_path: Path) -> None:
    log = tmp_path / "slow.log"
    log.write_text("Loading\n")
    with (
        patch("orchestrator.instance_health.probe_http_health", return_value=False),
        patch.object(server_manager, "_stop_requested", return_value=False),
        patch.object(server_manager, "instance_ready_timeout_seconds", return_value=0),
        pytest.raises(RuntimeError, match="did not answer"),
    ):
        server_manager._wait_until_healthy(failed, MagicMock(poll=lambda: None), str(log))
    assert "did not answer" in start_failure.explain(log).line
