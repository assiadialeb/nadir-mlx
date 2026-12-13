"""Tests for manage.py serve bootstrap (migrate + collectstatic)."""

from __future__ import annotations

from io import StringIO
from unittest.mock import call, patch

import pytest
from django.core.management import call_command

pytestmark = [pytest.mark.ticket("MLX-STATICS")]


@pytest.mark.ac("MLX-STATICS:AC1")
def test_serve_runs_migrate_and_collectstatic_before_children() -> None:
    """Fresh installs need STATIC_ROOT populated when DJANGO_DEBUG=false."""
    out = StringIO()
    with (
        patch(
            "orchestrator.management.commands.serve.call_command"
        ) as mock_call_command,
        patch(
            "orchestrator.management.commands.serve.reclaim_stale_serve_ports",
            return_value=[],
        ),
        patch("orchestrator.management.commands.serve.assert_serve_ports_free"),
        patch(
            "orchestrator.management.commands.serve.build_child_commands",
            return_value=[["python", "manage.py", "run_gateway"]],
        ),
        patch(
            "orchestrator.management.commands.serve.start_children",
            return_value=[],
        ) as mock_start,
        patch(
            "orchestrator.management.commands.serve.wait_for_exit",
            return_value=0,
        ),
        patch("orchestrator.management.commands.serve.stop_children"),
        patch("orchestrator.management.commands.serve.signal.signal"),
    ):
        call_command("serve", stdout=out)

    mock_call_command.assert_has_calls(
        [
            call("migrate", interactive=False, verbosity=1),
            call("collectstatic", interactive=False, verbosity=1, clear=False),
        ]
    )
    mock_start.assert_called_once()
    assert "Collecting static files" in out.getvalue()


@pytest.mark.ac("MLX-STATICS:AC2")
def test_serve_skip_flags_omit_bootstrap_commands() -> None:
    out = StringIO()
    with (
        patch(
            "orchestrator.management.commands.serve.call_command"
        ) as mock_call_command,
        patch(
            "orchestrator.management.commands.serve.reclaim_stale_serve_ports",
            return_value=[],
        ),
        patch("orchestrator.management.commands.serve.assert_serve_ports_free"),
        patch(
            "orchestrator.management.commands.serve.build_child_commands",
            return_value=[["python", "manage.py", "run_gateway"]],
        ),
        patch(
            "orchestrator.management.commands.serve.start_children",
            return_value=[],
        ),
        patch(
            "orchestrator.management.commands.serve.wait_for_exit",
            return_value=0,
        ),
        patch("orchestrator.management.commands.serve.stop_children"),
        patch("orchestrator.management.commands.serve.signal.signal"),
    ):
        call_command(
            "serve",
            skip_migrate=True,
            skip_collectstatic=True,
            stdout=out,
        )

    mock_call_command.assert_not_called()
