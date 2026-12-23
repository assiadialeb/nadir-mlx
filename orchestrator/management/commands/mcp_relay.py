"""Program that the Claude app starts to talk to Nadir."""

from __future__ import annotations

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Connect the Claude app to the MCP server of Nadir. Claude starts it by itself."
    # Its output belongs to the protocol: nothing else may write to it.
    requires_system_checks: list[str] = []

    def handle(self, *_args, **_options) -> None:
        from orchestrator.mcp.relay import run

        run()
