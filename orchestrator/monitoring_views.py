"""The page that connects Nadir to the monitoring tool of the user (MLX-201)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_GET, require_POST

from . import monitoring, monitoring_sender, secret_store
from .app_settings import locked_by
from .monitoring import TOOLS, Connection, Tool
from .secret_store import SecretStoreError
from .settings_views import staff_only


def _entries(tool: Tool, saved: Connection | None) -> list[dict[str, Any]]:
    """The fields that are not secret, with what the user saved."""
    values = saved.options if saved else {}
    return [{"entry": entry, "value": values.get(entry.name, entry.default)} for entry in tool.options]


def _page(request: HttpRequest, *, submitted: Mapping[str, Any] | None = None, error: str = "") -> HttpResponse:
    saved = monitoring.saved_connection()
    slug = (submitted or request.GET).get("tool", "")
    tool = TOOLS.get(slug) or (saved.kind if saved else TOOLS["langfuse"])
    same = saved if saved and saved.tool == tool.slug else None
    entries = _entries(tool, same)
    address = same.address if same else tool.address
    if submitted is not None:
        address = submitted.get("address", "")
        entries = [{**row, "value": submitted.get(row["entry"].name, "")} for row in entries]
    status = monitoring.read_status()
    return render(request, "orchestrator/monitoring.html", {
        "tools": TOOLS.values(), "tool": tool, "entries": entries, "address": address, "error": error,
        "saved": saved, "is_same": same is not None, "has_keys": same is not None and monitoring.has_keys(),
        "locked_by": locked_by(monitoring.KEYS_NAME), "keychain": secret_store.keychain_available(),
        "keys_name": monitoring.KEYS_NAME, "status": status, "problem": monitoring_sender.PROBLEMS.get(status.problem, ""),
        "last": datetime.fromtimestamp(status.last, timezone.utc) if status.last else None,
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
        connection = monitoring.save_connection(request.POST)
    except (ValueError, SecretStoreError) as error:
        return _page(request, submitted=request.POST, error=f"Nothing was saved. {error}")
    then = "The next request uses it." if connection.is_on else "Turn it on when you are ready."
    messages.success(request, f"{connection.kind.label}: saved. {then}")
    return redirect("settings_monitoring")


@staff_only
@require_POST
def test_view(request: HttpRequest) -> JsonResponse:
    """Try what is in the form, saved or not. The answer never holds a key."""
    try:
        connection = monitoring.checked_connection(request.POST)
        problem = monitoring_sender.test_connection(connection, monitoring.usable_keys(connection, request.POST))
    except ValueError as error:
        return JsonResponse({"is_right": False, "message": str(error)})
    message = monitoring_sender.PROBLEMS.get(problem) or f"It works: {connection.kind.label} accepts the address and the key."
    return JsonResponse({"is_right": not problem, "message": message})


@staff_only
@require_POST
def turn_view(request: HttpRequest) -> HttpResponse:
    try:
        monitoring.turn(request.POST.get("is_on") == "true")
    except ValueError as error:
        messages.error(request, str(error))
    return redirect("settings_monitoring")


@staff_only
@require_POST
def forget_view(request: HttpRequest) -> HttpResponse:
    monitoring.forget_connection()
    messages.success(request, "The monitoring tool and its keys are removed from Nadir.")
    return redirect("settings_monitoring")
