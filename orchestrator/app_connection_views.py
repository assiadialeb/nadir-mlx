"""The “Connect an app” window of the Models page (MLX-203)."""

from __future__ import annotations

from django.contrib.auth.decorators import login_required
from django.http import Http404, HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_POST

from .answer_defaults import CHAT_MODES
from .app_connections import (
    APPS,
    KEY_PLACEHOLDER,
    AddressError,
    address_for,
    connection_for,
    is_open_to_network,
    network_hosts,
    text_for_colleague,
    warnings_for,
)
from .gateway_aliases import instance_gateway_aliases
from .models import InferenceInstance
from .server_manager import get_downloaded_models


def _instance(request: HttpRequest) -> InferenceInstance:
    """The server of the model. A model that never ran has none yet: it will get these names."""
    server = request.POST.get("server", "")
    if server.isdigit():
        return get_object_or_404(InferenceInstance.named(), pk=int(server), launch_mode__in=CHAT_MODES)
    model, mode = request.POST.get("model", ""), request.POST.get("mode", "")
    if mode not in CHAT_MODES or model not in get_downloaded_models():
        raise Http404
    return InferenceInstance(model_name=model, status="STOPPED", launch_mode=mode, server_config={})


@login_required
@require_POST
def connect_view(request: HttpRequest) -> HttpResponse:
    """The settings for one app, one model and one place, as a piece of page."""
    instance = _instance(request)
    name = request.POST.get("name", "")
    app = next((app for app in APPS if app.key == request.POST.get("app")), None)
    if app is None or name not in instance_gateway_aliases(instance):
        raise Http404
    place = request.POST.get("place", "")
    context = {"app": app, "place": place, "hosts": network_hosts() if is_open_to_network() else []}
    try:
        address = address_for(place, request.POST.get("host", ""), request.POST.get("typed", ""))
    except AddressError as error:
        context["problem"] = str(error)
    else:
        connection = connection_for(instance, name, address)
        settings = app.settings(connection)
        context |= {
            "address": address,
            "text" if isinstance(settings, str) else "fields": settings,
            "needs_key": connection.key == KEY_PLACEHOLDER,
            "key": connection.key,
            "warnings": warnings_for(app, instance, connection),
            "colleague_text": text_for_colleague(app, connection) if place in ("network", "typed") else "",
        }
    return render(request, "orchestrator/partials/connect_app_settings.html", context)
