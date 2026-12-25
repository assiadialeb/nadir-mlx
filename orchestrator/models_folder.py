"""The folder that holds the models: default, checks, change and move."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import close_old_connections, transaction

from mlx_orchestrator.user_settings import (
    MODELS_DIR_KEY,
    SETTINGS_LOCK,
    read_settings_file,
    write_settings_file,
)
from orchestrator.model_utils import SAFE_MODEL_FOLDER_PATTERN
from orchestrator.models import InferenceInstance, ModelDownload

logger = logging.getLogger(__name__)

NEW_INSTALL_FOLDER = Path.home() / "Nadir" / "Models"
_TEMPORARY_PREFIX = ".nadir-moving-"
# Paths of models are saved in a column of 512 characters.
_MAX_PATH_LENGTH = 350
_STOP_WAIT_SECONDS = 30.0
_PRIVACY_HELP = (
    "Check its permissions in the Finder, and allow Nadir in System Settings > "
    "Privacy & Security > Files and Folders."
)


class FolderError(ValueError):
    """A folder that cannot be used; the message says what to do."""


# --- State


def current_folder() -> Path:
    return Path(settings.MODELS_DIR)


def _is_chosen() -> bool:
    """False for the folder inside the checkout, which Nadir creates by itself."""
    return bool(os.environ.get(MODELS_DIR_KEY, "").strip())


def folder_problem() -> str:
    """Why the models cannot be read now, for example an unplugged disk."""
    if not _is_chosen():
        return ""
    folder = current_folder()
    try:
        with os.scandir(folder):
            return ""
    except PermissionError:
        return f"Nadir is not allowed to read the models folder, {folder}. {_PRIVACY_HELP}"
    except OSError:
        return (
            f"The models folder is not available: {folder}. Connect its disk, or choose another "
            "folder in Settings. Your models and servers are kept."
        )


def restart_pending() -> bool:
    """True when another folder is saved than the one in use."""
    from orchestrator.app_settings import locked_by

    if locked_by(MODELS_DIR_KEY):
        return False
    saved = read_settings_file()["values"].get(MODELS_DIR_KEY, "")
    return saved != os.environ.get(MODELS_DIR_KEY, "").strip()


def unavailable_reason() -> str:
    """Why models cannot be started, downloaded or deleted now; empty when they can."""
    if move_state().get("state") == "running":
        return "The models folder is being changed. Try again when it is done."
    if restart_pending():
        return "Restart Nadir to use the new models folder."
    return folder_problem()


def free_bytes() -> int | None:
    """Free space of the disk of the models."""
    try:
        return shutil.disk_usage(settings.MODELS_DIR).free
    except OSError:
        return None


def assert_available() -> None:
    reason = unavailable_reason()
    if reason:
        raise ValueError(reason)


# --- Default of a new installation


def use_default_on_new_install() -> Path | None:
    """Put the models of a new installation in the home folder of the user.

    An installation that has a model, a download or a server keeps its folder.
    """
    if _is_chosen() or MODELS_DIR_KEY in read_settings_file()["values"]:
        return None
    folder = current_folder()
    if folder.is_dir() and any(not entry.name.startswith(".") for entry in folder.iterdir()):
        return None
    if ModelDownload.objects.exists() or InferenceInstance.objects.exists():
        return None
    try:
        NEW_INSTALL_FOLDER.mkdir(parents=True, exist_ok=True)
        check_access(NEW_INSTALL_FOLDER)
    except (OSError, FolderError) as exc:
        logger.warning("Models stay in %s: %s", folder, exc)
        return None
    _save_choice(NEW_INSTALL_FOLDER)
    return NEW_INSTALL_FOLDER


def _save_choice(folder: Path) -> None:
    with SETTINGS_LOCK:
        data = read_settings_file()
        data["values"][MODELS_DIR_KEY] = str(folder)
        write_settings_file(data)


# --- Checks


def check_access(folder: Path) -> None:
    """Check that the folder exists and that Nadir can read and write in it."""
    if not folder.exists():
        raise FolderError("This folder does not exist. Create it in the Finder, or connect its disk.")
    if not folder.is_dir():
        raise FolderError("This is a file. Choose a folder.")
    try:
        with os.scandir(folder):
            pass
        with tempfile.TemporaryFile(dir=folder) as probe:
            probe.write(b"nadir")
            probe.seek(0)
            if probe.read() != b"nadir":
                raise OSError("read back failed")
    except PermissionError as exc:
        raise FolderError(f"Nadir cannot read and write in this folder. {_PRIVACY_HELP}") from exc
    except OSError as exc:
        raise FolderError(f"Nadir cannot write in this folder: {exc.strerror or exc}.") from exc


def clean_new_folder(raw: str) -> Path:
    """Check the folder typed or picked by the user, and return its real path."""
    text = raw.strip()
    if not text:
        raise FolderError("Choose a folder.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise FolderError("Enter the full path of the folder, starting with / or ~.")
    try:
        path = path.resolve()
        check_access(path)
    except PermissionError as exc:
        raise FolderError(f"Nadir cannot read this folder. {_PRIVACY_HELP}") from exc
    if len(str(path)) > _MAX_PATH_LENGTH:
        raise FolderError("This path is too long. Choose a folder closer to the top of the disk.")
    current = current_folder().resolve()
    if path == current or (path.is_dir() and current.is_dir() and path.samefile(current)):
        raise FolderError("Nadir already uses this folder.")
    if path.is_relative_to(current) or current.is_relative_to(path):
        raise FolderError("Choose a folder that is not inside the current one, and does not contain it.")
    return path


# --- Change


_WORKER_NAME = "nadir-models-folder"
_worker_lock = threading.Lock()


def _state_file() -> Path:
    return Path(settings.NADIR_RUNTIME_STATE_DIR) / "models-move.json"


def _write_state(**values: Any) -> None:
    path = _state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"pid": os.getpid(), **values}), encoding="utf-8")
    os.replace(temporary, path)


def move_state() -> dict[str, Any]:
    """Progress or result of the last change: running, done or failed."""
    try:
        state = json.loads(_state_file().read_text(encoding="utf-8"))
        pid = int(state["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if state.get("state") == "running" and not _is_working(pid):
        return {
            "state": "failed",
            "message": "The change was interrupted. No model was lost. Start it again to finish it.",
        }
    return state


def _is_working(pid: int) -> bool:
    if pid == os.getpid():
        return any(thread.name == _WORKER_NAME for thread in threading.enumerate())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def start_change(raw_folder: str, *, move: bool) -> None:
    """Check the request, then change the folder in the background."""
    from orchestrator.app_settings import locked_by

    if locked_by(MODELS_DIR_KEY):
        raise FolderError("Change the models folder where it is set.")
    folder = clean_new_folder(raw_folder)
    with _worker_lock:
        if move_state().get("state") == "running":
            raise FolderError("The models folder is already being changed.")
        if restart_pending():
            raise FolderError("Restart Nadir to finish the previous change first.")
        if ModelDownload.objects.filter(status="DOWNLOADING").exists():
            raise FolderError("Wait for the end of the current downloads.")
        if move:
            if folder_problem():
                raise FolderError("The current folder is not available, so its models cannot be moved.")
            _plan(current_folder().resolve(), folder)
        worker = threading.Thread(target=_run_change, args=(folder, move), name=_WORKER_NAME, daemon=True)
        _write_state(state="running", copied=0, total=0)
        worker.start()


def _run_change(folder: Path, move: bool) -> None:
    from orchestrator.serve_supervisor import request_stack_restart
    from orchestrator.startup_reconcile import reconcile_instances_on_startup

    try:
        stop_model_servers()
        note = _move_models(folder) if move else _switch(folder)
    except Exception as exc:
        logger.exception("The models folder could not be changed")
        _write_state(state="failed", message=f"The models folder was not changed. {exc}")
        reconcile_instances_on_startup()  # Always-on servers were stopped for the change.
        return
    finally:
        close_old_connections()
    _write_state(state="done", message=note)
    request_stack_restart()


def _switch(folder: Path) -> str:
    _save_choice(folder)
    return ""


def stop_model_servers() -> None:
    from orchestrator.server_manager import instance_needs_stop, stop_instance

    for instance in InferenceInstance.every.order_by("id"):
        if instance_needs_stop(instance):
            # No desired_state: always-on servers start again after the change.
            stop_instance(instance, timeout_seconds=_STOP_WAIT_SECONDS)


def _model_folders(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    with os.scandir(root) as entries:
        return sorted(
            entry.name for entry in entries
            if entry.is_dir(follow_symlinks=False) and SAFE_MODEL_FOLDER_PATTERN.fullmatch(entry.name)
        )


def _file_sizes(folder: Path) -> dict[str, int]:
    def fail(error: OSError) -> None:
        raise error

    return {
        str((Path(root) / name).relative_to(folder)): (Path(root) / name).stat().st_size
        for root, _, names in os.walk(folder, onerror=fail)
        for name in names
    }


def _plan(source: Path, target: Path) -> tuple[list[str], list[str]]:
    """Return the models to move, and those already complete in the new folder."""
    todo, present, conflicts = [], [], []
    for name in _model_folders(source):
        if not os.path.lexists(target / name):
            todo.append(name)
        elif (target / name).is_dir() and _file_sizes(source / name) == _file_sizes(target / name):
            present.append(name)  # Left by an interrupted move.
        else:
            conflicts.append(name)
    if conflicts:
        raise FolderError(f"The new folder already has other files named {', '.join(conflicts)}.")
    if source.stat().st_dev != target.stat().st_dev:
        needed = sum(sum(_file_sizes(source / name).values()) for name in todo)
        if needed > shutil.disk_usage(target).free:
            raise FolderError(f"This disk is too small: the models need {needed / 1e9:.1f} GB.")
    return todo, present


def _move_models(target: Path) -> str:
    source = current_folder().resolve()
    todo, present = _plan(source, target)
    if source.exists() and source.stat().st_dev == target.stat().st_dev:
        _rename_models(source, target, todo)
        kept: list[str] = []
    else:
        _copy_models(source, target, todo)
        kept = _delete_sources(source, todo)
    notes = []
    if present:
        notes.append(f"Already in the new folder, so their former copy was left in {source}: {', '.join(present)}.")
    if kept:
        notes.append(f"Copied, but the former copy could not be deleted from {source}: {', '.join(kept)}.")
    return " ".join(notes)


def _rename_models(source: Path, target: Path, names: list[str]) -> None:
    moved: list[str] = []
    try:
        for name in names:
            os.rename(source / name, target / name)
            moved.append(name)
        _record_move(source, target)
    except BaseException:
        for name in moved:
            os.rename(target / name, source / name)
        raise


def _copy_models(source: Path, target: Path, names: list[str]) -> None:
    """Copy everything, switch to the new folder, and only then let the sources go."""
    total = sum(sum(_file_sizes(source / name).values()) for name in names)
    copied = 0

    def copy(origin: str, destination: str) -> str:
        nonlocal copied
        shutil.copy2(origin, destination)
        copied += os.path.getsize(destination)
        _write_state(state="running", copied=copied, total=total)
        return destination

    _write_state(state="running", copied=0, total=total)
    done: list[str] = []
    try:
        for name in names:
            temporary = target / f"{_TEMPORARY_PREFIX}{name}"
            shutil.rmtree(temporary, ignore_errors=True)
            shutil.copytree(source / name, temporary, copy_function=copy)
            if _file_sizes(source / name) != _file_sizes(temporary):
                raise OSError(f"The copy of {name} is not complete.")
            os.rename(temporary, target / name)
            done.append(name)
        os.sync()
        _record_move(source, target)
    except BaseException:
        for name in names:
            shutil.rmtree(target / f"{_TEMPORARY_PREFIX}{name}", ignore_errors=True)
        for name in done:
            shutil.rmtree(target / name, ignore_errors=True)
        raise


def _delete_sources(source: Path, names: list[str]) -> list[str]:
    kept = []
    for name in names:
        try:
            shutil.rmtree(source / name)
        except OSError as exc:
            logger.warning("Former copy of %s not deleted: %s", name, exc)
            kept.append(name)
    return kept


def with_moved_paths(value: Any, roots: set[str], target: Path) -> Any:
    """Return the value with each path inside a former root pointing into the target."""
    if isinstance(value, dict):
        return {key: with_moved_paths(item, roots, target) for key, item in value.items()}
    if isinstance(value, list):
        return [with_moved_paths(item, roots, target) for item in value]
    if isinstance(value, str):
        root = next((root for root in roots if value.startswith(f"{root}/")), None)
        return value if root is None else f"{target}{value[len(root):]}"
    return value


def _record_move(source: Path, target: Path) -> None:
    """Save the new folder, and the paths that point into the former one."""
    roots = {str(source), str(current_folder())}
    with transaction.atomic():
        for download in ModelDownload.objects.all():
            path = with_moved_paths(download.local_path, roots, target)
            if path != download.local_path:
                download.local_path = path
                download.save(update_fields=["local_path"])
        for instance in InferenceInstance.objects.select_for_update():
            config = with_moved_paths(instance.server_config, roots, target)
            if config != instance.server_config:
                instance.server_config = config
                instance.save(update_fields=["server_config"])
        # Last: if it fails, the paths go back too.
        _save_choice(target)
