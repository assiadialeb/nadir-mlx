"""Answer the main Nadir, when this Mac is a helper (MLX-225). ``serve`` starts it."""

from __future__ import annotations

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Answer the main Nadir of this Mac. It does nothing without a link."

    def handle(self, *args, **options) -> None:
        from orchestrator.macs.links import main_link
        from orchestrator.macs.server import serve

        link = main_link()
        if link is not None:
            serve(link)
