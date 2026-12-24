"""Background tasks start once per process; cached state can be dropped."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from orchestrator import gateway_batch_worker, mac_model_fit, serve_supervisor
from orchestrator.process_state import OncePerProcess

pytestmark = [pytest.mark.ticket("MLX-155"), pytest.mark.ac("MLX-155:AC2")]


def test_batch_worker_starts_only_one_thread(monkeypatch) -> None:
    monkeypatch.setattr(gateway_batch_worker, "_worker", OncePerProcess())
    monkeypatch.setattr(gateway_batch_worker, "should_skip_watchdog", lambda: False)
    monkeypatch.setattr("sys.argv", ["manage.py", "run_gateway"])
    with patch("orchestrator.gateway_batch_worker.threading.Thread") as thread:
        gateway_batch_worker.start_gateway_batch_worker_if_needed()
        gateway_batch_worker.start_gateway_batch_worker_if_needed()

    thread.assert_called_once()
    thread.return_value.start.assert_called_once_with()


def test_parent_death_watch_starts_only_one_thread(monkeypatch) -> None:
    monkeypatch.setattr(serve_supervisor, "_parent_watch", OncePerProcess())
    monkeypatch.setenv(serve_supervisor.SERVE_PARENT_PID_ENV, str(os.getpid() + 1))
    with patch("orchestrator.serve_supervisor.threading.Thread") as thread:
        serve_supervisor.start_parent_death_watch_if_needed()
        serve_supervisor.start_parent_death_watch_if_needed()

    thread.assert_called_once()
    thread.return_value.start.assert_called_once_with()


@pytest.mark.parametrize("parent", ["", "not-a-pid", "0", pytest.param(str(os.getpid()), id="itself")])
def test_parent_death_watch_needs_another_process(monkeypatch, parent: str) -> None:
    monkeypatch.setattr(serve_supervisor, "_parent_watch", OncePerProcess())
    monkeypatch.setenv(serve_supervisor.SERVE_PARENT_PID_ENV, parent)
    with patch("orchestrator.serve_supervisor.threading.Thread") as thread:
        serve_supervisor.start_parent_death_watch_if_needed()

    thread.assert_not_called()


def test_mac_profile_is_read_again_after_a_clear(monkeypatch) -> None:
    monkeypatch.setattr(mac_model_fit, "_profile_cache", mac_model_fit._ProfileCache())
    with patch.object(mac_model_fit, "_detect_mac_hardware_profile") as detect:
        mac_model_fit.load_mac_hardware_profile()
        mac_model_fit.load_mac_hardware_profile()
        assert detect.call_count == 1

        mac_model_fit.clear_mac_hardware_profile_cache()
        mac_model_fit.load_mac_hardware_profile()
        assert detect.call_count == 2
