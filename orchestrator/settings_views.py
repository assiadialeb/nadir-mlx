"""Settings page: options, API keys and restart."""

from __future__ import annotations

import threading
from functools import wraps

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.http import Http404, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_POST

from mlx_orchestrator.user_settings import read_settings_file

from . import app_settings, secret_store
from .serve_supervisor import request_stack_restart, supervising_serve_pid

_KEYS = {
    "gateway": (secret_store.GATEWAY_KEY_NAME, "Gateway API key"),
    "mcp": (secret_store.MCP_KEY_NAME, "MCP API key"),
}
_KEY_HELP = {
    "gateway": "Your applications send it to use the models. A new key applies to the next request.",
    "mcp": "Optional. Without it, the MCP server accepts the gateway API key.",
}
# Leaves time to answer the browser before the interface stops.
_RESTART_DELAY_SECONDS = 0.3


def staff_only(view):
    """Signed-in administrators only: this page shows keys and opens the network."""

    @login_required
    @never_cache
    @wraps(view)
    def wrapper(request, *args, **kwargs):
        if not request.user.is_staff:
            raise PermissionDenied
        return view(request, *args, **kwargs)

    return wrapper


def _key_rows() -> list[dict]:
    available = secret_store.keychain_available()
    return [
        {
            "slug": slug, "label": label, "help": _KEY_HELP[slug],
            "configured": secret_store.is_configured(name),
            "locked_by": app_settings.locked_by(name),
            "available": available,
        }
        for slug, (name, label) in _KEYS.items()
    ]


def _render(request, *, submitted=None, errors=None, status=200):
    keys = _key_rows()
    return render(request, "orchestrator/settings.html", {
        "gateway_key": keys[0],
        "mcp_key": keys[1],
        "main_fields": app_settings.form_fields("main", submitted, errors),
        "advanced_fields": app_settings.form_fields("advanced", submitted, errors),
        "advanced_open": any(
            row["error"] for row in app_settings.form_fields("advanced", submitted, errors)
        ),
        "restart_needed": app_settings.restart_needed(),
        "can_restart": supervising_serve_pid() is not None,
    }, status=status)


@staff_only
def settings_view(request):
    if request.method != "POST":
        return _render(request)
    errors = app_settings.save_settings(request.POST)
    if errors:
        messages.error(request, "Nothing was saved. Check the fields marked in red.")
        return _render(request, submitted=request.POST, errors=errors, status=400)
    messages.success(request, "Settings saved.")
    return redirect("settings")


def _key_name(slug: str) -> tuple[str, str]:
    if slug not in _KEYS:
        raise Http404
    return _KEYS[slug]


@staff_only
@require_POST
def generate_key_view(request, slug: str):
    name, label = _key_name(slug)
    if app_settings.locked_by(name):
        messages.error(request, f"{label}: change it where it is set.")
    elif not secret_store.keychain_available():
        messages.error(request, f"{label}: set {name} in the .env file on this system.")
    else:
        try:
            secret_store.replace_secret(name)
            messages.success(request, f"{label} created. Copy it into your applications.")
        except secret_store.SecretStoreError as exc:
            messages.error(request, f"{label}: {exc}")
    return redirect("settings")


@staff_only
@require_POST
def remove_key_view(request, slug: str):
    name, label = _key_name(slug)
    if app_settings.locked_by(name):
        messages.error(request, f"{label}: change it where it is set.")
    elif slug == "gateway" and app_settings.gateway_is_open_to_network():
        messages.error(request, "Limit the gateway to this Mac and restart before removing its key.")
    else:
        secret_store.remove_secret(name)
        messages.success(request, f"{label} removed.")
    return redirect("settings")


@staff_only
@require_POST
def reveal_key_view(request, slug: str):
    name, _ = _key_name(slug)
    value = secret_store.secret_value(name)
    if not value:
        return JsonResponse({"error": "The key cannot be read. Is the Keychain unlocked?"}, status=409)
    return JsonResponse({"key": value})


@staff_only
@require_POST
def restart_view(request):
    if supervising_serve_pid() is None:
        return JsonResponse(
            {"error": "Nadir was not started with “manage.py serve”. Restart it yourself."}, status=409
        )
    port = app_settings.saved_dashboard_port(read_settings_file()["values"])
    threading.Timer(_RESTART_DELAY_SECONDS, request_stack_restart).start()
    return JsonResponse({"port": port})
