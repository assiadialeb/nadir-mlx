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
from .reasoning_levels import reasoning_choices, reasoning_in_use
from .playground_tools import servers_to_choose
from .skills import skills_to_choose
from .translation import instance_languages, menu_of


@login_required
@require_http_methods(["GET", "POST"])
def specialized_view(request: HttpRequest, instance_id: int) -> JsonResponse:
    instance = get_object_or_404(InferenceInstance, id=instance_id)
    if request.method == "GET":
        return JsonResponse({
            "items": (instance.server_config or {}).get("specialized") or [],
            "reasoning": reasoning_choices(instance),
            "reasoning_in_use": reasoning_in_use(instance),
            "languages": menu_of(instance_languages(instance)),
            **skills_to_choose(instance),
            "servers": servers_to_choose(instance) if request.user.is_staff else [],
        })
    try:
        change_specialized(instance, json.loads(request.body), can_choose_tools=request.user.is_staff)
    except json.JSONDecodeError:
        return JsonResponse({"error": "The page sent an unexpected message. Reload it."}, status=400)
    except (ValueError, InstanceSlotBusy) as error:
        return JsonResponse({"error": str(error)}, status=400)
    return JsonResponse({})
