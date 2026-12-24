"""The window of the specialized models, in the Models page (MLX-185)."""

from __future__ import annotations

import json

from django.contrib.auth.decorators import login_required
from django.http import HttpRequest, JsonResponse
from django.shortcuts import get_object_or_404
from django.views.decorators.http import require_http_methods

from .instance_changes import change_specialized
from .instance_locks import InstanceSlotBusy
from .models import InferenceInstance
from .reasoning_levels import reasoning_levels


@login_required
@require_http_methods(["GET", "POST"])
def specialized_view(request: HttpRequest, instance_id: int) -> JsonResponse:
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    if request.method == "GET":
        levels = reasoning_levels(instance.model_name) if instance.launch_mode == "MULTIMODAL" else ()
        return JsonResponse({
            "items": (instance.server_config or {}).get("specialized") or [],
            "reasoning": levels or ("off", "on"),
        })
    try:
        change_specialized(instance, json.loads(request.body))
    except json.JSONDecodeError:
        return JsonResponse({"error": "The page sent an unexpected message. Reload it."}, status=400)
    except (ValueError, InstanceSlotBusy) as error:
        return JsonResponse({"error": str(error)}, status=400)
    return JsonResponse({})
