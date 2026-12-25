"""A model comes back soon after its engine ended (MLX-258)."""

from __future__ import annotations

import subprocess
import sys
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import psutil
import pytest
from django.utils import timezone

from orchestrator import instance_watchdog, mlx_launcher
from orchestrator.models import InferenceInstance

pytestmark = [pytest.mark.ticket("MLX-258"), pytest.mark.django_db]


def _model(**values: Any) -> InferenceInstance:
    ops = {"auto_restart": True, "auto_restart_max_retries": 2, **values.pop("ops", {})}
    fields = {"status": "RUNNING", "pid": 77, "port": 11440, "launch_mode": "TEXT", **values}
    return InferenceInstance.objects.create(model_name="Chat-4B", server_config={"model_id": "chat", "ops": ops}, **fields)


@pytest.fixture()
def clock(monkeypatch) -> SimpleNamespace:
    """The time only passes when the watchdog sleeps."""
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda seconds: setattr(clock, "now", clock.now + seconds)
    monkeypatch.setattr(instance_watchdog, "time", clock)
    return clock


@pytest.mark.ac("AC2")
@pytest.mark.parametrize(("status", "is_gone", "expected"), [("RUNNING", True, 2), ("RUNNING", False, 30), ("FAILED", True, 30)])
def test_ac2_an_engine_that_ended_does_not_wait_for_the_next_check(clock, monkeypatch, status, is_gone, expected) -> None:
    _model(status=status)
    monkeypatch.setattr(instance_watchdog, "_has_ended", lambda _pid: is_gone)
    instance_watchdog._wait_for_next_cycle(30)
    assert clock.now == expected


@pytest.mark.ac("AC2")
def test_ac2_a_process_that_ended_is_seen_even_before_it_is_cleaned(monkeypatch) -> None:
    process = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        assert not instance_watchdog._has_ended(process.pid)
        process.kill()
        while psutil.pid_exists(process.pid) and psutil.Process(process.pid).status() != psutil.STATUS_ZOMBIE:
            pass
        assert instance_watchdog._has_ended(process.pid)
    finally:
        process.stdin.close()
        process.wait()
    assert instance_watchdog._has_ended(process.pid)

    def refuse(_pid):
        raise psutil.AccessDenied

    monkeypatch.setattr(psutil, "Process", refuse)
    assert not instance_watchdog._has_ended(1)


@pytest.mark.ac("AC3")
@pytest.mark.parametrize(("worked", "tries"), [(timedelta(minutes=59), 2), (timedelta(hours=1), 0)])
def test_ac3_the_tries_come_back_only_after_one_good_hour(worked, tries) -> None:
    now = timezone.now()
    model = _model(status="FAILED", stopped_at=now, ops={"restart_attempts": 2, "last_restart_at": (now - worked).isoformat()})
    assert instance_watchdog._restart_attempts(model) == tries


@pytest.mark.ac("AC3")
def test_ac3_a_model_that_cannot_start_is_not_tried_without_end(monkeypatch) -> None:
    now, tried = timezone.now(), []
    model = _model(status="FAILED", stopped_at=now, ops={"restart_attempts": 1, "last_restart_at": (now - timedelta(days=3)).isoformat()})

    def fail(row, **_options):
        tried.append(row.pk)
        InferenceInstance.objects.filter(pk=row.pk).update(stopped_at=timezone.now())
        raise RuntimeError("boom")

    monkeypatch.setattr(instance_watchdog, "restart_instance", fail)
    monkeypatch.setattr(instance_watchdog, "_is_restart_frozen", lambda _row: False)
    for _ in range(5):
        model.refresh_from_db()
        instance_watchdog._attempt_auto_restart(model)
    assert len(tried) == 2


@pytest.mark.ac("AC4")
def test_ac4_a_model_that_the_user_stops_is_not_started_again(monkeypatch) -> None:
    monkeypatch.setattr(instance_watchdog, "restart_instance", lambda *_given, **_options: pytest.fail("started again"))
    model = _model(status="FAILED", desired_state=InferenceInstance.DESIRED_STATE_STOPPED)
    instance_watchdog._attempt_auto_restart(model)


@pytest.mark.parametrize("fails", [True, False])
def test_the_text_engine_ends_when_it_cannot_write_answers_any_more(monkeypatch, fails) -> None:
    class ResponseGenerator:
        _generation_failed = False

        def _run_generate(self):
            self._generation_failed = fails

    ended: list[int] = []
    monkeypatch.setattr(mlx_launcher.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(mlx_launcher.os, "_exit", ended.append)
    mlx_launcher._end_with_its_worker(SimpleNamespace(ResponseGenerator=ResponseGenerator))
    ResponseGenerator()._run_generate()
    assert ended == ([1] if fails else [])


def test_the_loop_goes_on_when_the_engines_cannot_be_watched(monkeypatch) -> None:
    class Enough(BaseException):
        pass

    waits: list[float] = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            raise Enough

    def fail(_seconds):
        raise RuntimeError("database is locked")

    monkeypatch.setattr("orchestrator.background_startup.wait_until_apps_ready", lambda: None)
    monkeypatch.setattr(instance_watchdog, "run_watchdog_cycle", lambda: None)
    monkeypatch.setattr(instance_watchdog, "_wait_for_next_cycle", fail)
    monkeypatch.setattr(instance_watchdog, "time", SimpleNamespace(sleep=sleep))
    with pytest.raises(Enough):
        instance_watchdog._watchdog_loop()
    assert waits == [30, 30]
