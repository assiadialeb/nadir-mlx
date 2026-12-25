"""Start the full local Nadir stack (UI + gateway, optional MCP) in one command."""

from __future__ import annotations

import os
import signal
import sys
from dataclasses import replace
from typing import Any

from django.core.management import call_command
from django.core.management.base import BaseCommand
from django.db import connection

from mlx_orchestrator.database import back_up_before_migrations, enable_sqlite_wal
from orchestrator.app_access import refuse_on_network
from orchestrator.backup_import import finish_import
from orchestrator.log_limit import LogLimiter
from orchestrator.macs.server import LinkKeeper
from orchestrator.models_folder import use_default_on_new_install
from orchestrator.serve_supervisor import (
    RESTART_SIGNAL,
    ServeSpec,
    assert_serve_ports_free,
    build_child_commands,
    default_serve_spec,
    forget_running_stack,
    gateway_bind_from_env,
    reclaim_stale_serve_ports,
    record_running_stack,
    start_children,
    stop_children,
    wait_for_exit,
)


class Command(BaseCommand):
    help = (
        "Start Django UI + Nadir Gateway together (optional MCP). "
        "Ctrl+C stops all supervised processes."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--with-mcp",
            action="store_true",
            help="Also start manage.py run_mcp (loopback Streamable HTTP MCP).",
        )
        parser.add_argument(
            "--ui-host",
            default=None,
            help="Django bind host (default DJANGO_BIND_HOST or 127.0.0.1).",
        )
        parser.add_argument(
            "--ui-port",
            type=int,
            default=None,
            help="Django bind port (default DJANGO_HTTP_PORT or 8000).",
        )
        parser.add_argument(
            "--skip-migrate",
            action="store_true",
            help="Skip automatic migrate before starting children.",
        )
        parser.add_argument(
            "--skip-collectstatic",
            action="store_true",
            help="Skip collectstatic (UI icons/vendor JS need STATIC_ROOT when DEBUG=false).",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        spec = default_serve_spec(with_mcp=bool(options["with_mcp"]))
        if options["ui_host"]:
            spec = replace(spec, ui_host=str(options["ui_host"]).strip() or spec.ui_host)
        if options["ui_port"] is not None:
            spec = replace(spec, ui_port=int(options["ui_port"]))

        if refuse_on_network(spec.ui_host):
            self.stdout.write(
                self.style.WARNING(
                    "The dashboard is open to the network: sign in with an account "
                    "(create one with manage.py createsuperuser)."
                )
            )

        # Before anything opens the database. The settings of the backup are read by a new start.
        if finish_import():
            self._start_again()

        # Once, before the children open the database at the same time.
        enable_sqlite_wal(connection)

        if not options["skip_migrate"]:
            backup = back_up_before_migrations(connection)
            if backup:
                self.stdout.write(f"The database was copied to {backup}")
            self.stdout.write("Running migrate…")
            self.stdout.flush()
            call_command("migrate", interactive=False, verbosity=1)
            default_folder = use_default_on_new_install()
            if default_folder:
                self.stdout.write(f"Models will be stored in {default_folder}")

        if not options["skip_collectstatic"]:
            self.stdout.write("Collecting static files…")
            self.stdout.flush()
            call_command("collectstatic", interactive=False, verbosity=1, clear=False)

        reclaimed = reclaim_stale_serve_ports(spec)
        if reclaimed:
            self.stdout.write(
                self.style.WARNING(
                    f"Reclaimed stale serve listener(s): pids {', '.join(map(str, reclaimed))}"
                )
            )
            self.stdout.flush()
        assert_serve_ports_free(spec)
        commands = build_child_commands(spec)
        gateway_host, gateway_port = gateway_bind_from_env()
        self.stdout.write(self.style.SUCCESS("Starting Nadir stack…"))
        self.stdout.write(f"  UI:      http://{spec.ui_host}:{spec.ui_port}/")
        self.stdout.write(f"  Gateway: http://{gateway_host}:{gateway_port}/v1")
        if spec.with_mcp:
            self.stdout.write(
                f"  MCP:     http://{spec.mcp_host}:{spec.mcp_port}/mcp"
            )
        else:
            self.stdout.write("  MCP:     skipped (pass --with-mcp to enable)")
        # LaunchAgent / redirected logs must see the banner immediately.
        self.stdout.flush()
        sys.stdout.flush()

        self._supervise(spec, commands)

    @staticmethod
    def _start_again() -> None:
        """Same PID: whoever started serve keeps following it."""
        os.execv(sys.executable, [sys.executable, *sys.argv])

    def _supervise(self, spec: ServeSpec, commands: list[list[str]]) -> None:
        """Run the children until one exits, or a stop or a restart is asked."""
        # Flag-only signal handlers: do not stop children inside the handler
        # (unsafe / can leave UI:8000 listening after Ctrl+C on macOS).
        stop_requested = False

        def _request_stop(signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            if stop_requested:
                return
            stop_requested = True
            self.stdout.write(self.style.WARNING(f"\nSignal {signum}: stopping children…"))
            self.stdout.flush()

        signal.signal(signal.SIGINT, _request_stop)
        signal.signal(signal.SIGTERM, _request_stop)

        restart_requested = False

        def _request_restart(_signum: int, _frame: Any) -> None:
            nonlocal restart_requested
            restart_requested = True

        signal.signal(RESTART_SIGNAL, _request_restart)

        processes = start_children(commands)
        link_keeper = LinkKeeper()
        record_running_stack(spec)
        try:
            exit_code = wait_for_exit(
                processes,
                should_stop=lambda: stop_requested or restart_requested,
                on_turn=(LogLimiter(), link_keeper),
            )
            link_keeper.stop()
            if restart_requested and not stop_requested:
                self.stdout.write("Restarting to apply the settings…")
                self.stdout.flush()
                # Ignored until the new program is ready: by default it would end it.
                signal.signal(RESTART_SIGNAL, signal.SIG_IGN)
                stop_children(processes, spec=spec)
            if restart_requested and not stop_requested:
                self._start_again()
            if stop_requested:
                stop_children(processes, spec=spec)
                return
            self.stdout.write(
                self.style.ERROR(
                    f"A supervised process exited (code {exit_code}); shutting down."
                )
            )
            self.stdout.flush()
            stop_children(processes, spec=spec)
            if exit_code not in (0, None):
                raise SystemExit(exit_code)
        finally:
            forget_running_stack()
            link_keeper.stop()
            stop_children(processes, spec=spec)
