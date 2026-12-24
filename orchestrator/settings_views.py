"""Settings page: options, API keys and restart."""

from __future__ import annotations

import contextlib
import shutil
import threading
from functools import wraps

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.http import Http404, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_POST

from mlx_orchestrator.user_settings import MODELS_DIR_KEY, read_settings_file

from . import app_settings, models_folder, monitoring, secret_store
from .gpu_memory import limit_summary
from .huggingface_client import save_huggingface_key
from .mcp.relay import claude_configuration
from .model_utils import get_model_folder_size_bytes
from .people import people_exist
from .serve_supervisor import request_stack_restart, supervising_serve_pid
from .server_manager import get_downloaded_models
from .ui_selectors import format_disk_size
from .views import ensure_downloads_reconciled

_KEYS = {
    "gateway": (secret_store.GATEWAY_KEY_NAME, "Key for your apps"),
    "mcp": (secret_store.MCP_KEY_NAME, "Key for the assistant"),
}
_KEY_HELP = {
    "gateway": "Kept in the Keychain of this Mac. A new key works at once.",
    "mcp": "Optional. Without it, the assistant uses the key of your apps.",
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


def _hugging_face_context() -> dict:
    name = secret_store.HUGGING_FACE_KEY_NAME
    return {
        "configured": secret_store.is_configured(name),
        "locked_by": app_settings.locked_by(name),
        "available": secret_store.keychain_available(),
    }


def _models_folder_context(submitted: str = "", error: str = "") -> dict:
    folder = models_folder.current_folder()
    context = {
        "path": folder, "submitted": submitted, "error": error,
        "locked_by": app_settings.locked_by(MODELS_DIR_KEY),
        "problem": models_folder.folder_problem(),
        "pending": models_folder.restart_pending(),
        "change": models_folder.move_state(),
    }
    if not context["problem"]:
        names = get_downloaded_models()
        context["count"] = len(names)
        context["size"] = format_disk_size(sum(get_model_folder_size_bytes(name) for name in names))
        with contextlib.suppress(OSError):
            context["free"] = format_disk_size(shutil.disk_usage(folder).free)
    return context


def _render(request, *, submitted=None, errors=None, status=200, models=None):
    keys = _key_rows()
    advanced = app_settings.form_fields("advanced", submitted, errors)
    return render(request, "orchestrator/settings.html", {
        "gateway_key": keys[0],
        "mcp_key": keys[1],
        "hugging_face": _hugging_face_context(),
        "monitoring": monitoring.saved_connections(),
        "claude_configuration": claude_configuration(),
        "models": models or _models_folder_context(),
        "access_fields": app_settings.form_fields("access", submitted, errors),
        "memory_fields": app_settings.form_fields("memory", submitted, errors),
        "gpu_memory": limit_summary(),
        "advanced_fields": advanced,
        "advanced_open": any(row["error"] for row in advanced),
        "is_unsaved": submitted is not None,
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


def _back_to_key(slug: str):
    """The key of the assistant is in the part that is folded."""
    return redirect(reverse("settings") + ("#advanced" if slug == "mcp" else ""))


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
            messages.success(request, f"{label} created. Copy it into your apps.")
        except secret_store.SecretStoreError as exc:
            messages.error(request, f"{label}: {exc}")
    return _back_to_key(slug)


@staff_only
@require_POST
def remove_key_view(request, slug: str):
    name, label = _key_name(slug)
    if app_settings.locked_by(name):
        messages.error(request, f"{label}: change it where it is set.")
    elif slug == "gateway" and app_settings.gateway_is_open_to_network():
        messages.error(request, "Choose “This Mac only” and restart before removing the key.")
    elif slug == "gateway" and people_exist():
        messages.error(request, "Remove the people first. Without this key, Nadir could not tell them apart.")
    else:
        secret_store.remove_secret(name)
        messages.success(request, f"{label} removed.")
    return _back_to_key(slug)


@staff_only
@require_POST
def reveal_key_view(request, slug: str):
    name, _ = _key_name(slug)
    value = secret_store.secret_value(name)
    if not value:
        return JsonResponse({"error": "The key cannot be read. Is the Keychain unlocked?"}, status=409)
    return JsonResponse({"key": value})


def _hugging_face_problem() -> str:
    """Why the page cannot change the Hugging Face key, if it cannot."""
    name = secret_store.HUGGING_FACE_KEY_NAME
    if app_settings.locked_by(name):
        return "Hugging Face key: change it where it is set."
    if not secret_store.keychain_available():
        return f"Hugging Face key: set {name} in the .env file on this system."
    return ""


@staff_only
@require_POST
def save_hugging_face_key_view(request):
    """The key is written here, and never sent back to the browser."""
    problem = _hugging_face_problem()
    if not problem:
        try:
            save_huggingface_key(request.POST.get("key", "").strip())
        except (ValueError, secret_store.SecretStoreError) as exc:
            problem = str(exc)
    if problem:
        messages.error(request, problem)
    else:
        messages.success(request, "Hugging Face key saved.")
    return redirect("settings")


@staff_only
@require_POST
def remove_hugging_face_key_view(request):
    problem = _hugging_face_problem()
    if problem:
        messages.error(request, problem)
    else:
        secret_store.remove_secret(secret_store.HUGGING_FACE_KEY_NAME)
        messages.success(request, "Hugging Face key removed.")
    return redirect("settings")


@staff_only
@require_POST
def change_models_folder_view(request):
    folder = request.POST.get("folder", "")
    ensure_downloads_reconciled()
    try:
        models_folder.start_change(folder, move=request.POST.get("existing") != "leave")
    except ValueError as exc:
        messages.error(request, "The models folder was not changed.")
        return _render(request, models=_models_folder_context(folder, str(exc)), status=400)
    return redirect("settings")


@staff_only
def models_folder_status_view(request):
    """Progress of a change, polled by the page."""
    return JsonResponse({
        **models_folder.move_state(),
        "restarting": models_folder.restart_pending() and supervising_serve_pid() is not None,
        "port": app_settings.saved_dashboard_port(read_settings_file()["values"]),
    })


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
