"""Stop the whole local Nadir stack, model servers included."""

from __future__ import annotations

from typing import Any

from django.core.management.base import BaseCommand, CommandError

from orchestrator.models import InferenceInstance
from orchestrator.serve_supervisor import default_serve_spec, stop_running_stack
from orchestrator.server_manager import instance_needs_stop, stop_instance

SLOT_WAIT_SECONDS = 15.0


class Command(BaseCommand):
    help = (
        "Stop the UI, the gateway, MCP and every model server of this checkout. "
        "always_on instances that were running start again with the next serve."
    )

    def handle(self, *args: Any, **options: Any) -> None:
        # The gateway goes first: it could wake a model that was just stopped.
        try:
            stack_stopped = stop_running_stack(default_serve_spec())
        except RuntimeError as exc:
            raise CommandError(str(exc)) from exc
        self.stdout.write("UI and gateway stopped." if stack_stopped else "UI and gateway were not running.")

        stopped = 0
        failures: list[str] = []
        for instance in InferenceInstance.objects.order_by("id"):
            if not instance_needs_stop(instance):
                continue
            label = f"{instance.model_name} (port {instance.port})"
            try:
                # No desired_state: the intent to run is kept for the next start.
                stop_instance(instance, timeout_seconds=SLOT_WAIT_SECONDS)
            except RuntimeError as exc:
                failures.append(f"{label}: {exc}")
                continue
            stopped += 1
            self.stdout.write(f"Model server stopped: {label}")

        if failures:
            raise CommandError("Some model servers are still running. " + " ".join(failures))
        self.stdout.write(self.style.SUCCESS(f"Nadir is stopped ({stopped} model server(s))."))
