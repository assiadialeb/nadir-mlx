"""Tests for manage.py serve bootstrap (migrate + collectstatic)."""

from __future__ import annotations

from contextlib import contextmanager
from io import StringIO
from typing import Iterator
from unittest.mock import MagicMock, call, patch

import pytest
from django.core.management import call_command

pytestmark = [pytest.mark.ticket("MLX-STATICS"), pytest.mark.django_db]

_SERVE = "orchestrator.management.commands.serve"


@contextmanager
def _patched_serve_runtime() -> Iterator[dict[str, MagicMock]]:
    """Patch serve side effects; return mocks keyed by role."""
    with (
        patch(f"{_SERVE}.call_command") as mock_call_command,
        patch(f"{_SERVE}.use_default_on_new_install", return_value=None),
        patch(f"{_SERVE}.reclaim_stale_serve_ports", return_value=[]),
        patch(f"{_SERVE}.assert_serve_ports_free"),
        patch(
            f"{_SERVE}.build_child_commands",
            return_value=[["python", "manage.py", "run_gateway"]],
        ),
        patch(f"{_SERVE}.start_children", return_value=[]) as mock_start,
        patch(f"{_SERVE}.wait_for_exit", return_value=0),
        patch(f"{_SERVE}.stop_children"),
        patch(f"{_SERVE}.signal.signal"),
    ):
        yield {"call_command": mock_call_command, "start": mock_start}


@pytest.mark.ac("MLX-STATICS:AC1")
def test_serve_runs_migrate_and_collectstatic_before_children() -> None:
    """Fresh installs need STATIC_ROOT populated when DJANGO_DEBUG=false."""
    out = StringIO()
    with _patched_serve_runtime() as mocks:
        call_command("serve", stdout=out)

    mocks["call_command"].assert_has_calls(
        [
            call("migrate", interactive=False, verbosity=1),
            call("collectstatic", interactive=False, verbosity=1, clear=False),
        ]
    )
    mocks["start"].assert_called_once()
    assert "Collecting static files" in out.getvalue()


@pytest.mark.ac("MLX-STATICS:AC2")
def test_serve_skip_flags_omit_bootstrap_commands() -> None:
    out = StringIO()
    with _patched_serve_runtime() as mocks:
        call_command(
            "serve",
            skip_migrate=True,
            skip_collectstatic=True,
            stdout=out,
        )

    mocks["call_command"].assert_not_called()
