"""The logs keep a limited size while the models and Nadir run (MLX-167)."""

from __future__ import annotations

import fcntl
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from django.conf import settings

from orchestrator import log_limit
from orchestrator.log_limit import LogLimiter, shorten_log, shorten_logs
from orchestrator.models import InferenceInstance
from orchestrator.serve_supervisor import wait_for_exit
from orchestrator.server_manager import (
    _detect_log_failure,
    get_instance_logs,
    start_instance,
    update_stopped_instance,
)

pytestmark = pytest.mark.ticket("MLX-167")

_LIMIT = 200_000
_FAILURE = "ValueError: Model type demo_moe not supported."
_WRITER = """
import os, sys
descriptor = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_APPEND)
number = 0
while not os.path.exists(sys.argv[2]):
    os.write(descriptor, b"line %09d\\n" % number)
    number += 1
print(number)
"""


@pytest.fixture(autouse=True)
def small_limit(monkeypatch):
    monkeypatch.setattr(log_limit, "MAX_LOG_BYTES", _LIMIT)
    monkeypatch.setattr(log_limit, "KEPT_LOG_BYTES", _LIMIT // 2)
    monkeypatch.delenv(log_limit.APP_LOG_ENV, raising=False)


@pytest.fixture
def logs() -> Path:
    folder = Path(settings.LOGS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _fill(path: Path, last_line: str = "the end") -> None:
    path.write_text("an old line\n" * (_LIMIT // 10) + last_line + "\n", encoding="utf-8")


@pytest.mark.ac("MLX-167:AC2")
def test_a_program_keeps_writing_while_its_log_is_shortened(tmp_path) -> None:
    """A real program writes without a pause: no hole, no line out of order, the end is there."""
    log, stop = tmp_path / "demo.log", tmp_path / "stop"
    writer = subprocess.Popen(
        [sys.executable, "-c", _WRITER, str(log), str(stop)], stdout=subprocess.PIPE, text=True
    )
    try:
        cuts = 0
        deadline = time.monotonic() + 30
        while cuts < 5 and time.monotonic() < deadline:
            cuts += log.exists() and shorten_log(log)
    finally:
        stop.touch()
        written = int(writer.communicate(timeout=30)[0])
    assert cuts == 5
    lines = log.read_text(encoding="utf-8").splitlines()
    assert all(re.fullmatch(r"line \d{9}", line) for line in lines)
    numbers = [int(line.split()[1]) for line in lines]
    assert numbers == sorted(numbers)
    assert numbers[-1] == written - 1


@pytest.mark.ac("MLX-167:AC1")
def test_only_the_logs_that_are_too_large_are_shortened(logs) -> None:
    _fill(logs / "busy_11400.log")
    (logs / "calm_11401.log").write_text("one line\n", encoding="utf-8")
    shorten_logs()
    shortened = (logs / "busy_11400.log").read_text(encoding="utf-8")
    assert len(shortened) <= _LIMIT // 2
    assert shortened.startswith("an old line\n")
    assert shortened.endswith("the end\n")
    assert (logs / "calm_11401.log").read_text(encoding="utf-8") == "one line\n"


@pytest.mark.ac("MLX-167:AC2")
def test_a_log_without_line_breaks_keeps_its_end(logs) -> None:
    log = logs / "progress_11400.log"
    log.write_text("50%\r" * _LIMIT + "100%\n", encoding="utf-8")
    assert shorten_log(log)
    assert log.stat().st_size == _LIMIT // 2


@pytest.mark.ac("MLX-167:AC2")
def test_the_hole_of_a_model_started_by_a_former_version_is_removed(logs) -> None:
    log = logs / "former_11400.log"
    with open(log, "wb") as handle:
        handle.seek(_LIMIT * 2)
        handle.write(b"new line\n")
    assert shorten_log(log)
    assert log.read_bytes() == b"new line\n"


@pytest.mark.ac("MLX-167:AC3")
def test_the_log_of_the_app_has_the_same_limit(tmp_path, monkeypatch) -> None:
    app_log = tmp_path / "nadir.log"
    _fill(app_log)
    monkeypatch.setenv(log_limit.APP_LOG_ENV, str(app_log))
    shorten_logs()
    assert app_log.stat().st_size <= _LIMIT // 2


@pytest.mark.ac("MLX-167:AC4")
def test_the_log_page_and_the_failure_reason_survive_a_cut(logs) -> None:
    log = logs / "demo_11400.log"
    _fill(log, last_line=_FAILURE)
    before = _detect_log_failure(str(log))
    assert before
    shorten_logs()
    assert _detect_log_failure(str(log)) == before
    assert get_instance_logs("demo", 11400).endswith(f"an old line\n{_FAILURE}\n")


@pytest.mark.ac("MLX-167:AC5")
def test_a_log_that_cannot_be_shortened_does_not_stop_the_others(logs, tmp_path, monkeypatch) -> None:
    outside = tmp_path / "outside.txt"
    _fill(outside)
    size = outside.stat().st_size
    (logs / "a_link.log").symlink_to(outside)
    (logs / "b_folder.log").mkdir()
    os.mkfifo(logs / "c_pipe.log")
    monkeypatch.setenv(log_limit.APP_LOG_ENV, str(tmp_path / "missing.log"))
    _fill(logs / "z_11400.log")
    shorten_logs()
    assert outside.stat().st_size == size
    assert (logs / "z_11400.log").stat().st_size <= _LIMIT // 2


@pytest.mark.ac("MLX-167:AC1")
def test_serve_checks_the_logs_while_it_waits() -> None:
    child = MagicMock(poll=MagicMock(side_effect=[None, None, None, 0]))
    with patch.object(log_limit, "shorten_logs") as check, patch("orchestrator.serve_supervisor.time.sleep"):
        assert wait_for_exit([child], on_turn=[LogLimiter()]) == 0
    # Three turns of the loop, one check: the next one is due 30 seconds later.
    check.assert_called_once_with()


@pytest.mark.ac("MLX-167:AC1")
def test_the_logs_are_checked_again_after_the_interval() -> None:
    limiter = LogLimiter()
    with patch.object(log_limit, "shorten_logs") as check, patch.object(log_limit.time, "monotonic") as clock:
        for clock.return_value in (100.0, 110.0, 130.0, 131.0):
            limiter()
    assert check.call_count == 2


@pytest.mark.django_db
@pytest.mark.ac("MLX-167:AC2")
@pytest.mark.usefixtures("no_mlx_lm_option_probe")
def test_a_model_starts_with_an_empty_log_in_append_mode(logs, tmp_path) -> None:
    log = logs / "demo-model_11454.log"
    log.write_text("former run\n", encoding="utf-8")
    seen = {}

    def launch(_command, *, stdout, **_options):
        seen["append"] = bool(fcntl.fcntl(stdout, fcntl.F_GETFL) & os.O_APPEND)
        seen["text"] = log.read_text(encoding="utf-8")
        return MagicMock(pid=9001, poll=MagicMock(return_value=None))

    manager = "orchestrator.server_manager"
    with (
        patch(f"{manager}.resolve_model_dir", return_value=tmp_path),
        patch(f"{manager}.is_model_complete", return_value=True),
        patch(f"{manager}._prepare_model_for_launch"),
        patch(f"{manager}._build_launch_command", return_value=["python"]),
        patch(f"{manager}._terminate_launchers_on_port"),
        patch(f"{manager}.is_port_free", return_value=True),
        patch("orchestrator.instance_eviction.ensure_headroom_for_load"),
        patch("orchestrator.instance_health.probe_http_health", return_value=True),
        patch("orchestrator.instance_warmup.maybe_run_load_warmup"),
        patch(f"{manager}.subprocess.Popen", side_effect=launch),
    ):
        start_instance("demo-model", port=11454, launch_mode="TEXT")
    assert seen == {"append": True, "text": ""}


@pytest.fixture
def stopped_server(db) -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name="demo", port=11400, status="STOPPED", launch_mode="TEXT"
    )


@pytest.mark.ac("MLX-167:AC4")
def test_the_log_follows_a_server_that_changes_port(stopped_server, logs) -> None:
    (logs / "demo_11400.log").write_text("why it failed\n", encoding="utf-8")
    with patch("orchestrator.server_manager.is_port_free", return_value=True):
        update_stopped_instance(stopped_server, port=11401)
    assert get_instance_logs("demo", 11401) == "why it failed\n"
    assert not (logs / "demo_11400.log").exists()


@pytest.mark.ac("MLX-167:AC5")
def test_a_log_that_cannot_be_moved_does_not_block_the_port_change(stopped_server) -> None:
    with (
        patch("orchestrator.server_manager.is_port_free", return_value=True),
        patch("pathlib.Path.replace", side_effect=PermissionError("read-only")),
    ):
        update_stopped_instance(stopped_server, port=11401)
    stopped_server.refresh_from_db()
    assert stopped_server.port == 11401
