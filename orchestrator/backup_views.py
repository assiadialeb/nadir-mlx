"""The Backups page: the schedule, the backups of the folder, and the import (MLX-230)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from django.contrib import messages
from django.http import HttpRequest, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_GET, require_POST

from . import backup_import, backups
from .backups import BackupError
from .models_folder import FolderError
from .settings_views import staff_only
from .ui_selectors import format_disk_size


def _rows(choice: backups.Choice) -> tuple[list[dict[str, Any]], str]:
    """The backups of the folder, and why it cannot be read."""
    try:
        found = backups.list_backups(choice.folder)
    except FileNotFoundError:
        # The one of Nadir is made with the first backup.
        is_new = choice.folder == str(backups.default_folder())
        return [], "" if is_new else "This folder is not there. Connect its disk, or choose another one."
    except OSError as error:
        return [], f"This folder cannot be read: {error.strerror or error}."
    return [
        {"backup": backup, "size": format_disk_size(backup.size), "is_mine": backup.mac == choice.mac} for backup in found
    ], ""


def _waiting() -> dict[str, Any] | None:
    """The backup to accept or refuse, with its dates."""
    found = backup_import.summary()
    if found is None:
        return None
    last = found.last_request
    return {
        "summary": found, "made_at": datetime.fromisoformat(found.made_at),
        "last_request": datetime.fromisoformat(last) if last else None,
    }


def _result() -> dict[str, Any] | None:
    result = backup_import.last_result()
    if not result:
        return None
    if result.get("problem"):
        return {"problem": result["problem"]}
    return {
        "made_at": datetime.fromisoformat(result["made_at"]),
        "models": backup_import.missing_models(), "keys": backup_import.missing_keys(),
    }


def _page(request: HttpRequest, *, submitted: Mapping[str, Any] | None = None, error: str = "") -> HttpResponse:
    if not backups.is_available():
        return render(request, "orchestrator/backups.html", {"is_available": False})
    choice = backups.saved_choice()
    rows, folder_problem = _rows(choice)
    return render(request, "orchestrator/backups.html", {
        "is_available": True, "choice": submitted or choice, "saved": choice, "frequencies": backups.FREQUENCIES.items(),
        "is_on_this_disk": choice.folder == str(backups.default_folder()), "most_kept": backups.MOST_KEPT,
        "rows": rows, "folder_problem": folder_problem, "error": error, "waiting": _waiting(), "result": _result(),
        "is_working": backup_import.working(),
    }, status=400 if error else 200)


@staff_only
@require_GET
def backups_view(request: HttpRequest) -> HttpResponse:
    return _page(request)


@staff_only
@require_POST
def save_view(request: HttpRequest) -> HttpResponse:
    try:
        backups.save_choice(request.POST)
    except (BackupError, FolderError) as error:
        return _page(request, submitted=request.POST, error=f"Nothing was saved. {error}")
    messages.success(request, "Saved.")
    return redirect("settings_backups")


@staff_only
@require_POST
def now_view(request: HttpRequest) -> HttpResponse:
    try:
        backups.make_backup()
    except BackupError as error:
        messages.error(request, str(error))
    else:
        messages.success(request, "The backup is made, and checked.")
    return redirect("settings_backups")


@staff_only
@require_POST
def read_view(request: HttpRequest) -> HttpResponse:
    """Read a backup of the folder, or a file of the user. Nothing changes yet."""
    try:
        backup_import.read_backup(request.FILES.get("file") or _listed(request.POST.get("name", "")))
    except BackupError as error:
        messages.error(request, str(error))
    return redirect("settings_backups")


def _listed(name: str):
    """Only a file that the page shows: a name from the browser is never a path."""
    rows, _problem = _rows(backups.saved_choice())
    path = next((row["backup"].path for row in rows if row["backup"].name == name), None)
    if path is None:
        raise BackupError("Choose a backup in the list, or a file.")
    return path


@staff_only
@require_POST
def import_view(request: HttpRequest) -> HttpResponse:
    is_app = getattr(request.user, "is_desktop_app", False)
    try:
        backup_import.start_import(request.POST.get("made_at", ""), request.session.session_key if is_app else "")
    except BackupError as error:
        messages.error(request, str(error))
    return redirect("settings_backups")


@staff_only
@require_POST
def forget_view(request: HttpRequest) -> HttpResponse:
    if not backup_import.working():
        backup_import.forget_import()
    return redirect("settings_backups")


@staff_only
@require_GET
def state_view(request: HttpRequest) -> JsonResponse:
    return JsonResponse({"is_working": backup_import.working()})
