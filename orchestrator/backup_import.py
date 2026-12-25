"""Import of a backup: all of it, or nothing (MLX-230).

1. ``read_backup`` copies the backup to ``data/import/new``, laid out like the folder of Nadir, and checks it.
2. ``start_import`` brings this copy up to date, saves the present state, then asks Nadir to restart.
3. ``finish_import`` puts the files in place when Nadir starts, before anything opens the database. It can be
   interrupted at any point: the next start goes on.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import zipfile
import zlib
from collections.abc import Iterable
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from django.conf import settings
from django.db import close_old_connections
from django.db.migrations.loader import MigrationLoader

from mlx_orchestrator.user_settings import (
    APPLIED_ENV,
    MODELS_DIR_KEY,
    SETTINGS_FILE_ENV,
    read_settings_file,
    settings_file,
    write_settings_file,
)
from orchestrator import secret_store
from orchestrator.backups import (
    DATABASE,
    FILES,
    FORMAT,
    MANIFEST,
    SETTINGS,
    SKILLS,
    BackupError,
    check_database,
    copy_with_hash,
    is_available,
    make_backup,
)
from orchestrator.models import InferenceInstance
from orchestrator.models_folder import stop_model_servers, with_moved_paths
from orchestrator.serve_supervisor import (
    SERVE_PARENT_PID_ENV,
    port_in_use,
    request_stack_restart,
    supervising_serve_pid,
)
from orchestrator.server_manager import get_downloaded_models

logger = logging.getLogger(__name__)

# The keys of the user of this Mac stay his own.
_OWN_KEYS = (secret_store.GATEWAY_KEY_NAME, secret_store.MCP_KEY_NAME, secret_store.HUGGING_FACE_KEY_NAME, secret_store.LINK_KEY_NAME)
_KEY_LABELS = dict(zip(_OWN_KEYS, ("Key for your apps", "Key for the assistant", "Hugging Face key", "Key for the other Macs"), strict=True))
# These depend on the Mac, not on what is imported.
_OWN_SETTINGS = (MODELS_DIR_KEY, "DJANGO_HTTP_PORT")
_REPLACED = (f"{DATABASE}-wal", f"{DATABASE}-shm", DATABASE, *FILES, SKILLS)
_MIGRATE_SECONDS = 600
_DAMAGED = "This file is damaged, or is not a backup of Nadir."


@dataclass(frozen=True)
class Summary:
    """What a backup holds, shown before anything changes."""

    made_at: str
    version: str
    models_folder: str
    people: int
    keys: int
    models: int
    accounts: int
    last_request: str


def _home() -> Path:
    return Path(settings.NADIR_HOME)


def _stage() -> Path:
    return _home() / "data" / "import"


def _new() -> Path:
    return _stage() / "new"


def _live(name: str) -> Path:
    return settings_file() if name == SETTINGS else _home() / name


def _read_json(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


# --- 1. Read ---


def read_backup(source: Path | BinaryIO) -> Summary:
    """Copy a backup beside the present state, and say what it holds.

    Raises:
        BackupError: with the reason for the user.
    """
    if not is_available():
        raise BackupError("Nadir uses PostgreSQL: import with its tools.")
    if working():
        raise BackupError("A backup is already being imported.")
    forget_import()
    try:
        manifest = _extract(source)
        summary = _summary(manifest)
    except BackupError:
        forget_import()
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, EOFError, zlib.error,
            zipfile.BadZipFile, sqlite3.Error) as error:
        logger.warning("A backup was refused: %s", error)
        forget_import()
        raise BackupError(_DAMAGED) from error
    write_settings_file(asdict(summary), _stage() / "summary.json")
    return summary


def _extract(source: Path | BinaryIO) -> dict[str, Any]:
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read(MANIFEST))
        if manifest["format"] > FORMAT:
            raise BackupError("This backup was made by a newer version of Nadir. Update Nadir first.")
        hashes = manifest["files"]
        if DATABASE not in hashes or not all(map(_is_expected, hashes)):
            raise ValueError("unexpected files")
        _stage().mkdir(parents=True, exist_ok=True)
        if 2 * sum(archive.getinfo(name).file_size for name in hashes) > shutil.disk_usage(_stage()).free:
            raise BackupError("There is not enough room on the disk of Nadir to import this backup.")
        for name, expected in hashes.items():
            target = _new() / name
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with archive.open(name) as kept, target.open("xb") as copy:
                target.chmod(0o600)
                if copy_with_hash(kept, copy) != expected:
                    raise ValueError(f"{name} is damaged")
    return manifest


def _is_expected(name: str) -> bool:
    """Nothing is written outside of the folder of the import."""
    path = PurePosixPath(name)
    is_skill = name.startswith(f"{SKILLS}/") and ".." not in path.parts and str(path) == name
    return name == DATABASE or name in FILES or is_skill


def _summary(manifest: dict[str, Any]) -> Summary:
    database = _new() / DATABASE
    check_database(database)
    with closing(sqlite3.connect(database)) as opened:
        tables = {name for name, kind in opened.execute("SELECT name, type FROM sqlite_master") if kind == "table"}
        if opened.execute("SELECT count(*) FROM sqlite_master WHERE type IN ('trigger', 'view')").fetchone()[0]:
            raise ValueError("Nadir makes no trigger and no view")
        applied = set(opened.execute("SELECT app, name FROM django_migrations"))
        if not any(app == "orchestrator" for app, _name in applied):
            raise ValueError("not a database of Nadir")
        if applied - set(MigrationLoader(None).disk_migrations):
            raise BackupError("This backup was made by a newer version of Nadir. Update Nadir first.")

        def count(table: str) -> int:
            return opened.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0] if table in tables else 0

        last = opened.execute("SELECT max(at) FROM orchestrator_usageline").fetchone()[0] if "orchestrator_usageline" in tables else None
        return Summary(
            made_at=str(manifest["made_at"]), version=str(manifest["version"]),
            models_folder=str(manifest["models_folder"]), people=count("orchestrator_person"),
            keys=count("orchestrator_personkey"), models=count("orchestrator_inferenceinstance"),
            accounts=count("auth_user"), last_request=f"{last}+00:00" if last else "",
        )


def summary() -> Summary | None:
    """The backup that waits for the agreement of the user."""
    try:
        return Summary(**_read_json(_stage() / "summary.json"))
    except TypeError:
        return None


def forget_import() -> None:
    """Remove the copy, and the result of the former import. Nothing else changed."""
    shutil.rmtree(_stage(), ignore_errors=True)


# --- 2. Prepare ---

_starting = threading.Lock()
_THREAD = "nadir-import"


def working() -> bool:
    return any(thread.name == _THREAD for thread in threading.enumerate()) or (_stage() / "go.json").exists()


def start_import(made_at: str, session: str = "") -> None:
    """Import the backup that the user has seen. ``session``: the one of the Mac app, that has no account.

    Raises:
        BackupError: nothing starts.
    """
    if supervising_serve_pid() is None:
        raise BackupError("Nadir was not started with “manage.py serve”, so it cannot restart by itself. Start it this way first.")
    with _starting:
        if working():
            raise BackupError("A backup is already being imported.")
        found = summary()
        if found is None or found.made_at != made_at:
            raise BackupError("The backup to import changed. Choose it again.")
        threading.Thread(target=_run, args=(found, session), name=_THREAD, daemon=True).start()


def _run(found: Summary, session: str) -> None:
    from orchestrator.startup_reconcile import reconcile_instances_on_startup

    try:
        _update_tables()
        _adapt_settings()
        _adapt_database(found, session)
        check_database(_new() / DATABASE)
        stop_model_servers()
        try:
            make_backup()  # The last thing: it keeps all that was recorded until now.
            _commit()
        except Exception:
            reconcile_instances_on_startup()
            raise
    except Exception as error:
        logger.exception("The backup was not imported")
        forget_import()
        _keep_result(problem=f"Nothing was imported. {error}")
    else:
        request_stack_restart()
    finally:
        close_old_connections()


def _update_tables() -> None:
    """Bring the copy up to date, in another program: this one uses the present database."""
    environment = {
        name: value for name, value in os.environ.items() if name not in (APPLIED_ENV, SERVE_PARENT_PID_ENV)
    } | {
        "NADIR_HOME": str(_new()), SETTINGS_FILE_ENV: str(_new() / SETTINGS),
        # Nothing is signed: this only keeps it from making a key.
        "DJANGO_SECRET_KEY": secrets.token_hex(32),
    }
    done = subprocess.run(
        [sys.executable, str(Path(settings.BASE_DIR) / "manage.py"), "migrate", "--no-input"],
        env=environment, capture_output=True, text=True, check=False, timeout=_MIGRATE_SECONDS,
    )
    if done.returncode:
        logger.error("The backup could not be brought up to date: %s", done.stderr[-2000:])
        raise BackupError("It could not be brought up to date: see the log of Nadir.")


def _adapt_settings() -> None:
    path = _new() / SETTINGS
    data, present = read_settings_file(path), read_settings_file()
    values, keys = data["values"], data["secrets"]
    for name in _OWN_SETTINGS:
        values.pop(name, None)
        if name in present["values"]:
            values[name] = present["values"][name]
    keys.update({name: present["secrets"][name] for name in _OWN_KEYS if name in present["secrets"]})
    if not keys.get(secret_store.GATEWAY_KEY_NAME) and not secret_store.environment_value(secret_store.GATEWAY_KEY_NAME):
        # The gateway refuses to start on the network without a key.
        values.pop("NADIR_GATEWAY_HOST", None)
    for name in ("NADIR_GATEWAY_PORT", "NADIR_MCP_PORT"):
        port = values.get(name, "")
        if port.isdigit() and port != present["values"].get(name) and port_in_use("127.0.0.1", int(port)):
            raise BackupError(f"Another program of this Mac uses the port {port}, that this backup needs.")
    write_settings_file(data, path)


def _adapt_database(found: Summary, session: str) -> None:
    """The programs, the paths and the sessions of the backup do not exist any more."""
    folder = Path(settings.MODELS_DIR)
    with closing(sqlite3.connect(_new() / DATABASE)) as database, database:
        database.execute("UPDATE orchestrator_inferenceinstance SET pid = NULL, stopping_since = NULL, status = 'STOPPED'")
        # Otherwise the jobs that ended after the backup would run again.
        database.execute(
            "UPDATE orchestrator_gatewaybatchjob SET status = 'cancelled'"
            " WHERE status IN ('validating', 'in_progress', 'cancelling')"
        )
        for table, column in (("inferenceinstance", "server_config"), ("modeldownload", "local_path")):
            for number, text in database.execute(f"SELECT id, {column} FROM orchestrator_{table}").fetchall():
                value = json.loads(text) if column == "server_config" else text
                moved = with_moved_paths(value, {found.models_folder}, folder)
                database.execute(
                    f"UPDATE orchestrator_{table} SET {column} = ? WHERE id = ?",
                    (json.dumps(moved) if column == "server_config" else moved, number),
                )
        # A link that was ended after the backup must not come back.
        database.execute("DELETE FROM orchestrator_maclink")
        database.execute("DELETE FROM django_session")
        if session:
            database.execute("INSERT INTO django_session VALUES (?, ?, ?)", _session_row(session))


def _session_row(key: str) -> tuple[str, str, str]:
    from django.contrib.sessions.models import Session

    kept = Session.objects.get(session_key=key)
    return kept.session_key, kept.session_data, f"{kept.expire_date:%Y-%m-%d %H:%M:%S}"


def _commit() -> None:
    names = [name for name in _REPLACED if (_new() / name).exists()]
    _to_disk(_new(), *_new().rglob("*"))
    write_settings_file({"names": names}, _stage() / "go.json")
    _to_disk(_stage() / "go.json", _stage())


def _to_disk(*paths: Path) -> None:
    """A power cut keeps what was written before this."""
    for path in paths:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


# --- 3. Put in place ---


def finish_import() -> bool:
    """Replace the present state by the one that was prepared. True when Nadir must read its settings again."""
    order = _stage() / "go.json"
    if not order.exists():
        return False
    found = summary()
    try:
        _replace_files(_read_json(order)["names"])
    except (OSError, KeyError) as error:
        logger.exception("The backup could not be put in place")
        _put_back()
        problem = f"Nothing was imported. The files could not be replaced: {error}"
    else:
        problem = ""
    _to_disk(_home(), _home() / "data")
    order.unlink()
    forget_import()
    _keep_result(problem=problem, made_at=found.made_at if found else "")
    return True


def _replace_files(names: Iterable[str]) -> None:
    """Each file is moved once, whatever was done before an interruption."""
    names = set(names)
    for name in _REPLACED:
        live, new, former = _live(name), _new() / name, _stage() / "former" / name
        if name in names and not new.exists():
            continue  # Already in place.
        former.parent.mkdir(parents=True, exist_ok=True)
        if live.exists():
            live.replace(former)
        if name in names:
            live.parent.mkdir(parents=True, exist_ok=True)
            new.replace(live)


def _put_back() -> None:
    for name in _REPLACED:
        live, new, former = _live(name), _new() / name, _stage() / "former" / name
        if name in _read_json(_stage() / "go.json").get("names", ()) and live.exists() and not new.exists():
            live.replace(new)
        if former.exists():
            former.replace(live)


# --- The result, for the page ---


def _keep_result(**result: str) -> None:
    write_settings_file(result, _stage() / "result.json")


def last_result() -> dict[str, str]:
    return _read_json(_stage() / "result.json")


def missing_models() -> list[str]:
    present = set(get_downloaded_models())
    names = InferenceInstance.objects.order_by("model_name").values_list("model_name", flat=True)
    return [name for name in dict.fromkeys(names) if name not in present]


def missing_keys() -> list[str]:
    """The keys that the settings expect, and that the Keychain of this Mac does not have."""
    return [_label(name) for name in sorted(read_settings_file()["secrets"]) if not secret_store.secret_value(name)]


def _label(name: str) -> str:
    server = name.removeprefix("NADIR_MCP_SERVER_")
    if server != name:
        return f"Key of the server {server} of the Playground"
    return _KEY_LABELS.get(name, "Keys of the monitoring tool")
