"""Models shown in the menu bar of the desktop app, each with its switch (MLX-160)."""

from __future__ import annotations

from typing import Any

from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from orchestrator.app_access_views import for_the_app
from orchestrator.instance_background import restart_instance_in_background
from orchestrator.instance_changes import change_lifecycle
from orchestrator.instance_health import refresh_instance_health
from orchestrator.instance_locks import InstanceSlotBusy
from orchestrator.lifecycle_selectors import LIFECYCLE_MODE_MANUAL
from orchestrator.model_rows import build_rows, memory_summary
from orchestrator.models import InferenceInstance
from orchestrator.server_manager import request_instance_stop
from orchestrator.templatetags.models_folder import gateway_address
from orchestrator.ui_selectors import list_installed_models

# What turning a model off means for the apps that use it.
_OFF_NOTES = {
    "asleep": "It no longer wakes up for your apps: “When not in use” becomes Manual.",
    "on_demand": "It leaves memory now, and wakes up at the next request. To keep it off, choose Manual.",
    "other": "Your apps can no longer use it. It stays off until you turn it on.",
}


def _entry(row: dict[str, Any]) -> dict[str, Any]:
    instance = row["instance"]
    when = "asleep" if row["dot"] == "asleep" else "on_demand" if instance.lifecycle_on_demand else "other"
    return {
        "id": instance.pk,
        "name": row["name"],
        "detail": f"{row['kind']}, {row['state'].lower()}",
        "is_on": row["is_enabled"],
        "off_note": _OFF_NOTES[when],
    }


@never_cache
@require_GET
@for_the_app
def menu_view(request: HttpRequest) -> HttpResponse:
    models = list_installed_models()
    instances = list(InferenceInstance.objects.order_by("model_name", "port"))
    for instance in instances:
        refresh_instance_health(instance)
    rows = build_rows(models, instances)
    memory = memory_summary(models, instances)
    return JsonResponse({
        "address": gateway_address(),
        "memory": {"used_gb": memory["used_gb"], "total_gb": memory["total_gb"]},
        "models": [_entry(row) for row in (*rows["available"], *rows["off"]) if row["instance"]],
    })


@never_cache
@require_POST
@for_the_app
def switch_model_view(request: HttpRequest, instance_id: int) -> HttpResponse:
    """Turn a model on or off, like its switch on the Models page."""
    instance = get_object_or_404(InferenceInstance, pk=instance_id)
    try:
        _switch(instance, turn_on=request.POST.get("on") == "1")
    except (ValueError, InstanceSlotBusy, RuntimeError) as exc:
        return JsonResponse({"error": str(exc)}, status=409)
    return JsonResponse({"ok": True})


def _switch(instance: InferenceInstance, *, turn_on: bool) -> None:
    is_active = instance.status in ("RUNNING", "LOADING")
    if turn_on:
        # The menu may be late: a model that already runs must not restart.
        if not is_active:
            restart_instance_in_background(instance)
    elif is_active:
        request_instance_stop(instance)
    else:
        change_lifecycle(instance, LIFECYCLE_MODE_MANUAL, "")
