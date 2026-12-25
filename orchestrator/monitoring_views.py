"""The page that connects Nadir to the monitoring tools of the user (MLX-201, MLX-218)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from . import monitoring, monitoring_names, monitoring_sender, secret_store
from .answer_defaults import CHAT_MODES
from .app_settings import locked_by
from .gateway_aliases import instance_gateway_alias, specialized_names
from .models import InferenceInstance
from .monitoring import TOOLS, Connection, Tool
from .monitoring_names import LONGEST_TEXT
from .secret_store import SecretStoreError
from .settings_views import staff_only


def _entries(tool: Tool, saved: Connection | None) -> list[dict[str, Any]]:
    """The fields that are not secret, with what the user saved."""
    values = saved.options if saved else {}
    return [{"entry": entry, "value": values.get(entry.name, entry.default)} for entry in tool.options]


def _model_rows(connection: Connection | None) -> list[dict[str, Any]]:
    """Each name of the models that chat, and what it sends."""
    if connection is None:
        return []
    return [
        {
            "id": instance.pk, "special": special, "name": special or instance_gateway_alias(instance),
            "has_texts": monitoring_names.sends_texts(instance.pk, special, connection.url, connection.id),
        }
        for instance in InferenceInstance.named().filter(launch_mode__in=CHAT_MODES).order_by("model_name", "port")
        for special in ("", *specialized_names(instance.server_config))
    ]


NEW = "new"

# The choices of what a tool receives on who uses the models: the name, then the button.
_WHO = {
    monitoring.NOBODY: ("Nothing", "Send Nothing on Them"),
    monitoring.NUMBERS: ("Groups by name, people by number", "Send Groups and Numbers…"),
    monitoring.NAMES: ("Groups and people by name", "Send Groups and Names…"),
}


def _who(connection: Connection | None) -> dict[str, Any]:
    """The choice of this tool, and the other ones."""
    current = connection.who if connection else monitoring.NOBODY
    return {
        "is_on": bool(current), "label": _WHO[current][0],
        "others": [{"value": value, "label": label, "button": button} for value, (label, button) in _WHO.items() if value != current],
    }


def _tool_id(sent: Mapping[str, Any]) -> str:
    """The tool that the page shows or changes: the first one when the request names none."""
    saved = [connection.id for connection in monitoring.saved_connections()]
    asked = sent.get("id") or (saved[0] if saved else monitoring.FIRST)
    # Never another tool than the one asked for: this number can be the one to remove.
    return asked if asked in map(str, range(1, monitoring.MOST_TOOLS + 1)) else NEW


def _number(tool_id: str, *, is_strict: bool = False) -> str:
    """The number of a saved tool, or the one that a new tool will have.

    Raises:
        ValueError: there is no room for a new tool, and ``is_strict``.
    """
    if tool_id != NEW:
        return tool_id
    try:
        return monitoring.new_id()
    except ValueError:
        if is_strict:
            raise
        return NEW


def _show(tool_id: str) -> HttpResponse:
    return redirect(f"{reverse('settings_monitoring')}?id={tool_id}")


def _state(connection: Connection) -> str:
    if not connection.is_on:
        return "Off"
    return "Does not receive the measures now" if monitoring.read_status(connection.id).problem else "On"


def _page(request: HttpRequest, *, submitted: Mapping[str, Any] | None = None, error: str = "") -> HttpResponse:
    tool_id = _tool_id(submitted or request.GET)
    saved = monitoring.saved_connection(tool_id)
    slug = (submitted or request.GET).get("tool", "")
    tool = TOOLS.get(slug) or (saved.kind if saved else TOOLS["langfuse"])
    same = saved if saved and saved.tool == tool.slug else None
    entries = _entries(tool, same)
    address, name = same.address if same else tool.address, saved.name if saved else ""
    if submitted is not None:
        address, name = submitted.get("address", ""), submitted.get("name", "")
        entries = [{**row, "value": submitted.get(row["entry"].name, "")} for row in entries]
    status = monitoring.read_status(tool_id)
    keys_name = monitoring.keys_name(_number(tool_id))
    return render(request, "orchestrator/monitoring.html", {
        "all_saved": [{"tool": each, "state": _state(each)} for each in monitoring.saved_connections()],
        "tool_id": tool_id, "is_new": saved is None, "most_tools": monitoring.MOST_TOOLS, "name": name,
        "tools": TOOLS.values(), "tool": tool, "entries": entries, "address": address, "error": error,
        "saved": saved, "is_same": same is not None, "has_keys": same is not None and monitoring.has_keys(tool_id),
        "locked_by": locked_by(keys_name), "keychain": secret_store.keychain_available(),
        "keys_name": keys_name, "status": status, "problem": monitoring_sender.PROBLEMS.get(status.problem, ""),
        "last": datetime.fromtimestamp(status.last, timezone.utc) if status.last else None,
        "who": _who(saved), "models": _model_rows(saved), "longest_text": LONGEST_TEXT,
        "most_waiting": monitoring_sender.MOST_WAITING,
    }, status=400 if error else 200)


@staff_only
@require_GET
def monitoring_view(request: HttpRequest) -> HttpResponse:
    return _page(request)


@staff_only
@require_POST
def save_view(request: HttpRequest) -> HttpResponse:
    try:
        tool_id = _number(_tool_id(request.POST), is_strict=True)
        before = monitoring.saved_connection(tool_id)
        connection = monitoring.save_connection(request.POST, tool_id)
    except (ValueError, SecretStoreError) as error:
        return _page(request, submitted=request.POST, error=f"Nothing was saved. {error}")
    if before is None or before.url != connection.url:
        monitoring_names.forget_all_names(tool_id)
    then = "The next request uses it." if connection.is_on else "Turn it on when you are ready."
    messages.success(request, f"{connection.label}: saved. {then}")
    return _show(connection.id)


@staff_only
@require_POST
def test_view(request: HttpRequest) -> JsonResponse:
    """Try what is in the form, saved or not. The answer never holds a key."""
    try:
        connection = monitoring.checked_connection(request.POST, _number(_tool_id(request.POST)))
        problem = monitoring_sender.test_connection(connection, monitoring.usable_keys(connection, request.POST))
    except ValueError as error:
        return JsonResponse({"is_right": False, "message": str(error)})
    message = monitoring_sender.PROBLEMS.get(problem) or f"It works: {connection.kind.label} accepts the address and the key."
    return JsonResponse({"is_right": not problem, "message": message})


@staff_only
@require_POST
def turn_view(request: HttpRequest) -> HttpResponse:
    tool_id = _tool_id(request.POST)
    try:
        monitoring.turn(request.POST.get("is_on") == "true", tool_id)
    except ValueError as error:
        messages.error(request, str(error))
    return _show(tool_id)


@staff_only
@require_POST
def texts_view(request: HttpRequest, instance_id: int) -> HttpResponse:
    """Send the texts of one name, or only its measures. It applies to the next request."""
    instance = get_object_or_404(InferenceInstance.named(), id=instance_id)
    tool_id = _tool_id(request.POST)
    connection, is_on = monitoring.saved_connection(tool_id), request.POST.get("is_on") == "true"
    special = request.POST.get("special", "")
    try:
        # The user agrees for the address that the page showed, and no other one.
        if connection is None or (is_on and request.POST.get("url") != connection.url):
            raise ValueError("The tool or its address changed. Read the page again, then choose.")
        monitoring_names.choose_texts(instance, special, connection.url, is_on=is_on, tool_id=tool_id)
    except ValueError as error:
        messages.error(request, str(error))
    else:
        what = "measures and texts, from the next request" if is_on else "measures only. The texts that wait are not sent"
        messages.success(request, f"{special or instance_gateway_alias(instance)}: {what}.")
    return _show(tool_id)


@staff_only
@require_POST
def who_view(request: HttpRequest) -> HttpResponse:
    """Choose what a tool receives on who uses the models. It applies to the next request."""
    tool_id, who = _tool_id(request.POST), request.POST.get("who", "")
    try:
        connection = monitoring.choose_who(who, request.POST.get("url", ""), tool_id)
    except ValueError as error:
        messages.error(request, str(error))
    else:
        then = "from the next request" if who else "what waits leaves without them"
        messages.success(request, f"{connection.label}, who uses the models: {_WHO[who][0].lower()}, {then}.")
    return _show(tool_id)


@staff_only
@require_POST
def forget_view(request: HttpRequest) -> HttpResponse:
    tool_id = _tool_id(request.POST)
    monitoring_names.forget_all_names(tool_id)
    monitoring.forget_connection(tool_id)
    messages.success(request, "The monitoring tool and its keys are removed from Nadir.")
    return redirect("settings_monitoring")
