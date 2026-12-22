"""Tests for ``manage.py stop``: the whole stack, model servers included (MLX-149 AC4)."""

from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from orchestrator import serve_supervisor
from orchestrator.models import InferenceInstance
from orchestrator.startup_reconcile import _should_restore_on_startup

pytestmark = [pytest.mark.ticket("MLX-149"), pytest.mark.ac("MLX-149:AC4")]

_STOP = "orchestrator.management.commands.stop"
_SUPERVISOR = "orchestrator.serve_supervisor"
_MANAGER = "orchestrator.server_manager"
ROOT = Path("/srv/nadir")
SERVE, GATEWAY, UI = 100, 101, 102


def _spec() -> serve_supervisor.ServeSpec:
    return replace(serve_supervisor.default_serve_spec(), project_root=ROOT)


class FakeProcesses:
    """In-memory process table replacing ps, lsof and kill."""

    def __init__(self, *, ignores_term: bool = False, immortal: bool = False) -> None:
        manage = f"{ROOT}/manage.py"
        self.commands = {
            SERVE: "python manage.py serve",
            GATEWAY: f"python {manage} run_gateway",
            UI: f"python {manage} runserver 127.0.0.1:8000 --noreload",
        }
        self.parents = {SERVE: 50, GATEWAY: SERVE, UI: SERVE}
        self.cwds = {SERVE: ROOT}
        self.listeners = {11380: [GATEWAY], 8000: [UI]}
        self.signals: list[tuple[int, signal.Signals]] = []
        self.dead: set[int] = set()
        self.ignores_term = ignores_term
        self.immortal = immortal

    def kill(self, pid: int, sig: signal.Signals) -> bool:
        self.signals.append((pid, sig))
        if self.immortal or (self.ignores_term and sig == signal.SIGTERM):
            return True
        self.dead.add(pid)
        if sig == signal.SIGTERM:
            self.dead.update(child for child, parent in self.parents.items() if parent == pid)
        return True


@pytest.fixture
def install(monkeypatch):
    def _install(table: FakeProcesses) -> FakeProcesses:
        monkeypatch.setenv("NADIR_GATEWAY_PORT", "11380")
        monkeypatch.setenv("DJANGO_HTTP_PORT", "8000")
        monkeypatch.setattr(f"{_SUPERVISOR}._listener_pids", lambda port: table.listeners.get(port, []))
        monkeypatch.setattr(f"{_SUPERVISOR}._process_command", lambda pid: table.commands.get(pid, "").lower())
        monkeypatch.setattr(
            f"{_SUPERVISOR}._is_python_process",
            lambda pid: table.commands.get(pid, "").startswith("python"),
        )
        monkeypatch.setattr(f"{_SUPERVISOR}._process_ppid", lambda pid: table.parents.get(pid))
        monkeypatch.setattr(f"{_SUPERVISOR}._process_cwd", lambda pid: table.cwds.get(pid))
        monkeypatch.setattr(f"{_SUPERVISOR}._pid_is_alive", lambda pid: pid not in table.dead)
        monkeypatch.setattr(f"{_SUPERVISOR}._safe_signal_pid", table.kill)
        monkeypatch.setattr(f"{_SUPERVISOR}.time.sleep", lambda _seconds: None)
        return table

    return _install


def test_only_the_supervisor_gets_sigterm(install) -> None:
    table = install(FakeProcesses())
    assert serve_supervisor.stop_running_stack(_spec()) is True
    assert table.signals == [(SERVE, signal.SIGTERM)]
    assert {SERVE, GATEWAY, UI} <= table.dead


def test_separate_terminals_are_stopped_one_by_one(install) -> None:
    table = FakeProcesses()
    table.commands.update({GATEWAY: "python -m orchestrator.gateway", UI: "python manage.py runserver"})
    table.parents.update({GATEWAY: 60, UI: 61})
    table.cwds = {GATEWAY: ROOT, UI: ROOT}
    install(table)
    assert serve_supervisor.stop_running_stack(_spec()) is True
    assert sorted(table.signals) == [(GATEWAY, signal.SIGTERM), (UI, signal.SIGTERM)]


def test_shell_that_launched_serve_is_not_stopped(install) -> None:
    table = FakeProcesses()
    table.commands[50] = "/bin/zsh -c python manage.py serve > nadir.log"
    table.cwds[50] = ROOT
    install(table)
    assert serve_supervisor.stop_running_stack(_spec()) is True
    assert table.signals == [(SERVE, signal.SIGTERM)]


def test_python_detection_uses_the_executable() -> None:
    shell = subprocess.Popen(["/bin/sh", "-c", "sleep 30; : python manage.py serve"])
    try:
        assert serve_supervisor._is_python_process(os.getpid())
        assert not serve_supervisor._is_python_process(shell.pid)
    finally:
        shell.kill()
        shell.wait()


def test_python_is_detected_when_the_process_has_the_name_of_its_script(monkeypatch) -> None:
    monkeypatch.setattr(
        f"{_SUPERVISOR}.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="pytest\n"),
    )
    monkeypatch.setattr(f"{_SUPERVISOR}._process_command", lambda pid: "/opt/bin/python3.12 pytest")
    assert serve_supervisor._is_python_process(1234)
    monkeypatch.setattr(f"{_SUPERVISOR}._process_command", lambda pid: "/bin/sh -c python")
    assert not serve_supervisor._is_python_process(1234)


def test_stuck_processes_get_sigkill(install) -> None:
    table = install(FakeProcesses(ignores_term=True))
    assert serve_supervisor.stop_running_stack(_spec(), grace_seconds=0) is True
    killed = {pid for pid, sig in table.signals if sig == signal.SIGKILL}
    assert killed == {SERVE, GATEWAY, UI}


def test_unstoppable_process_is_reported(install) -> None:
    install(FakeProcesses(immortal=True))
    clock = iter(range(0, 1000, 10))
    with patch(f"{_SUPERVISOR}.time.monotonic", lambda: next(clock)):
        with pytest.raises(RuntimeError, match="could not be stopped"):
            serve_supervisor.stop_running_stack(_spec(), grace_seconds=0)


@pytest.mark.parametrize(
    "command",
    [
        "python manage.py runserver",  # another Django project, or another checkout
        "python /srv/other/manage.py runserver 8000",
        "node server.js",
    ],
)
def test_foreign_listener_is_never_signalled(install, command: str) -> None:
    table = FakeProcesses()
    table.commands = {UI: command}
    table.parents = {UI: 60}
    table.cwds = {UI: Path("/srv/other")}
    table.listeners = {8000: [UI]}
    install(table)
    assert serve_supervisor.stop_running_stack(_spec()) is False
    assert table.signals == []


def _instance(port: int, status: str = "RUNNING", mode: str = "always_on", **extra) -> InferenceInstance:
    return InferenceInstance.objects.create(
        model_name=f"model-{port}",
        port=port,
        status=status,
        server_config={"ops": {"lifecycle_mode": mode}},
        **extra,
    )


@pytest.fixture
def no_processes(monkeypatch):
    """No real process may be looked up or signalled by the model server part."""
    monkeypatch.setattr(f"{_MANAGER}._collect_stop_targets", lambda _instance: set())
    monkeypatch.setattr(f"{_MANAGER}._ensure_port_released", lambda _port, _timeout: [])


@pytest.mark.django_db
def test_models_stop_after_the_gateway_and_keep_their_intent(no_processes) -> None:
    running = _instance(11401)
    stopped = _instance(11402, "STOPPED", desired_state=InferenceInstance.DESIRED_STATE_STOPPED)

    def _stack_goes_first(_spec) -> bool:
        running.refresh_from_db()
        assert running.status == "RUNNING"
        return True

    out = StringIO()
    with patch(f"{_STOP}.stop_running_stack", side_effect=_stack_goes_first):
        call_command("stop", stdout=out)

    running.refresh_from_db()
    stopped.refresh_from_db()
    assert running.status == "STOPPED"
    assert _should_restore_on_startup(running)
    assert not _should_restore_on_startup(stopped)
    assert "Nadir is stopped (1 model server(s))." in out.getvalue()


@pytest.mark.django_db
def test_leftover_process_of_a_stopped_row_is_stopped(monkeypatch, no_processes) -> None:
    _instance(11403, "FAILED")
    monkeypatch.setattr(f"{_MANAGER}._collect_stop_targets", lambda _instance: {999})
    with (
        patch(f"{_STOP}.stop_running_stack", return_value=False),
        patch(f"{_MANAGER}._force_stop_pids") as force_stop,
    ):
        call_command("stop", stdout=StringIO())
    assert force_stop.call_args.args[0] == {999}


@pytest.mark.django_db
def test_one_failure_does_not_prevent_the_others_and_is_reported(monkeypatch, no_processes) -> None:
    _instance(11404)
    other = _instance(11405)
    monkeypatch.setattr(
        f"{_MANAGER}._ensure_port_released", lambda port, _timeout: [777] if port == 11404 else []
    )
    with patch(f"{_STOP}.stop_running_stack", return_value=True):
        with pytest.raises(CommandError, match="model-11404"):
            call_command("stop", stdout=StringIO())
    other.refresh_from_db()
    assert other.status == "STOPPED"


@pytest.mark.django_db
def test_models_are_left_alone_when_the_gateway_survives(no_processes) -> None:
    running = _instance(11406)
    with patch(f"{_STOP}.stop_running_stack", side_effect=RuntimeError("still alive")):
        with pytest.raises(CommandError, match="still alive"):
            call_command("stop", stdout=StringIO())
    running.refresh_from_db()
    assert running.status == "RUNNING"
