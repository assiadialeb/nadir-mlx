"""Backups of Nadir: the database and the settings in one file, on a schedule (MLX-230).

``data/backups.json`` holds the choice of the user. It stays on its Mac: a backup does not contain it. The import is
in ``orchestrator.backup_import``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import secrets
import sqlite3
import sys
import tempfile
import threading
import time
import zipfile
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

from django.conf import settings
from django.db import close_old_connections, connection
from django.utils.timezone import localtime

from mlx_orchestrator.database import copy_database
from mlx_orchestrator.user_settings import settings_file, write_settings_file
from mlx_orchestrator.version import nadir_version
from orchestrator.background_startup import wait_until_apps_ready
from orchestrator.models_folder import FolderError, check_access

logger = logging.getLogger(__name__)

FORMAT = 1
SUFFIX = ".nadirbackup"
DATABASE = "db.sqlite3"
SETTINGS = "data/settings.json"
SKILLS = "data/skills"
MANIFEST = "manifest.json"
FILES = (SETTINGS, *(
    f"data/{name}.json"
    for name in ("protection", "monitoring", "monitoring-texts", "mcp-servers", "model-checks", "hidden-advice")
))
FREQUENCIES = {"never": "Never", "hour": "Every hour", "day": "Every day", "week": "Every Sunday"}
MOST_KEPT = 1000
_NAME = re.compile(r"nadir-(\d{8}T\d{6})Z-([0-9a-f]{8})" + re.escape(SUFFIX))
_AT = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
_CHUNK = 1024 * 1024
_TICK_SECONDS = 60.0
_RETRY_AFTER = timedelta(minutes=10)
_LATE_AFTER = timedelta(hours=1)


class BackupError(ValueError):
    """The message says to the user what to do."""


# --- The choice of the user ---


@dataclass(frozen=True)
class Choice:
    folder: str
    # What makes the names of this Mac its own: another one can use the same folder.
    mac: str
    every: str = "day"
    at: str = "03:00"
    keep: int = 14


def _data() -> Path:
    return Path(settings.NADIR_HOME) / "data"


def default_folder() -> Path:
    return _data() / "backups"


def saved_choice() -> Choice:
    """The choice of the user, or the first values, which are kept with the name of this Mac."""
    path = _data() / "backups.json"
    try:
        return Choice(**json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError) as error:
        logger.error("%s cannot be read (%s): the first values are used.", path.name, type(error).__name__)
    choice = Choice(str(default_folder()), secrets.token_hex(4))
    write_settings_file(asdict(choice), path)
    return choice


def save_choice(given: Mapping[str, str]) -> None:
    """
    Raises:
        BackupError, FolderError: nothing is saved.
    """
    every, at, keep = given.get("every", ""), given.get("at", ""), given.get("keep", "")
    if every not in FREQUENCIES:
        raise BackupError("Choose how often in the list.")
    if not _AT.fullmatch(at):
        raise BackupError("Give the time as hours and minutes, for example 03:00.")
    if not keep.isascii() or not keep.isdigit() or not 1 <= int(keep) <= MOST_KEPT:
        raise BackupError(f"Keep between 1 and {MOST_KEPT} backups.")
    folder = Path(given.get("folder", "").strip() or default_folder()).expanduser()
    if not folder.is_absolute():
        raise BackupError("Give the full path of the folder, starting with / or ~.")
    _check_folder(folder)
    choice = replace(saved_choice(), folder=str(folder), every=every, at=at, keep=int(keep))
    write_settings_file(asdict(choice), _data() / "backups.json")
    _state.problem = ""
    _state.retry_at = None


def _check_folder(folder: Path) -> None:
    # Only this one: making the folder of a missing disk would fill the disk of the Mac.
    if folder == default_folder():
        folder.mkdir(parents=True, exist_ok=True)
    check_access(folder)


def is_available() -> bool:
    """False with PostgreSQL: it has its own tools."""
    return connection.vendor == "sqlite"


# --- The files ---


@dataclass(frozen=True)
class Backup:
    path: Path
    made_at: datetime
    mac: str
    size: int

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def version(self) -> str:
        return _version_in(self.path, self.size)


@lru_cache(maxsize=MOST_KEPT)
def _version_in(path: Path, _size: int) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            return str(json.loads(archive.read(MANIFEST))["version"])
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return ""


def list_backups(folder: str) -> list[Backup]:
    """The backups of a folder, the last one first.

    Raises:
        OSError: the folder cannot be read.
    """
    found = []
    with os.scandir(folder) as entries:
        for entry in entries:
            match = _NAME.fullmatch(entry.name)
            if match and entry.is_file(follow_symlinks=False):
                made_at = datetime.strptime(match[1], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
                found.append(Backup(Path(entry.path), made_at, match[2], entry.stat().st_size))
    return sorted(found, key=lambda backup: (backup.made_at, backup.name), reverse=True)


def _settings_files() -> Iterator[tuple[str, Path]]:
    """What is saved with the database: the name in the backup, and the file."""
    for name in FILES:
        path = settings_file() if name == SETTINGS else Path(settings.NADIR_HOME) / name
        if path.is_file():
            yield name, path
    skills = Path(settings.NADIR_HOME) / SKILLS
    for path in sorted(skills.rglob("*")):
        if path.is_file() and not path.is_symlink():
            yield f"{SKILLS}/{path.relative_to(skills)}", path


def check_database(path: Path) -> None:
    """
    Raises:
        sqlite3.Error: the content is damaged.
    """
    with closing(sqlite3.connect(path)) as database:
        if database.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise sqlite3.DatabaseError("The content of the database is damaged.")


def copy_with_hash(source: BinaryIO, target: BinaryIO | None = None) -> str:
    """The SHA-256 of a file, copied to another one on the way."""
    seen = hashlib.sha256()
    while chunk := source.read(_CHUNK):
        seen.update(chunk)
        if target is not None:
            target.write(chunk)
    return seen.hexdigest()


def _write_archive(target: BinaryIO, database: Path) -> dict[str, str]:
    hashes = {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, path in ((DATABASE, database), *_settings_files()):
            with path.open("rb") as source, archive.open(name, "w", force_zip64=True) as copy:
                hashes[name] = copy_with_hash(source, copy)
        archive.writestr(MANIFEST, json.dumps({
            "format": FORMAT, "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "version": nadir_version(), "models_folder": str(settings.MODELS_DIR), "files": hashes,
        }))
    return hashes


def _check_archive(path: Path, hashes: Mapping[str, str]) -> None:
    """Read again what the disk really kept."""
    with zipfile.ZipFile(path) as archive:
        for name, expected in hashes.items():
            with archive.open(name) as kept:
                if copy_with_hash(kept) != expected:
                    raise OSError("The disk did not keep the backup intact.")


def make_backup() -> Path:
    """Save Nadir now, then remove the oldest backups of this Mac.

    Raises:
        BackupError: nothing changed in the folder.
    """
    if not is_available():
        raise BackupError("Nadir uses PostgreSQL: make the backups with its tools.")
    choice = saved_choice()
    folder = Path(choice.folder)
    with _working:
        try:
            _check_folder(folder)
            made = _write_backup(folder, choice.mac)
            _remove_oldest(choice)
        except FolderError as error:
            raise BackupError(f"{folder}: {error}") from error
        except (OSError, sqlite3.Error, zipfile.BadZipFile) as error:
            is_full = isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)
            raise BackupError("The disk is full." if is_full else f"The backup failed: {error}") from error
    return made


def _write_backup(folder: Path, mac: str) -> Path:
    moment = datetime.now(UTC)
    while (path := folder / f"nadir-{moment:%Y%m%dT%H%M%S}Z-{mac}{SUFFIX}").exists():
        moment += timedelta(seconds=1)
    for left in folder.glob(f".nadir-*-{mac}.partial"):  # By a Nadir that was interrupted.
        left.unlink(missing_ok=True)
    unfinished = folder / f".nadir-{moment:%Y%m%dT%H%M%S}Z-{mac}.partial"
    try:
        with tempfile.TemporaryDirectory(prefix=".backup-", dir=_data()) as work:
            copy = Path(work) / DATABASE
            copy_database(connection, copy)
            check_database(copy)
            with os.fdopen(os.open(unfinished, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600), "wb") as target:
                hashes = _write_archive(target, copy)
                target.flush()
                os.fsync(target.fileno())
        _check_archive(unfinished, hashes)
        unfinished.replace(path)
    finally:
        unfinished.unlink(missing_ok=True)
    return path


def _remove_oldest(choice: Choice) -> None:
    mine = [backup for backup in list_backups(choice.folder) if backup.mac == choice.mac]
    for backup in mine[choice.keep:]:
        backup.path.unlink(missing_ok=True)


# --- The schedule ---


@dataclass
class _State:
    """What the last turn found, for the pages: they never wait for a disk that does not answer."""

    problem: str = ""
    newest: datetime | None = None
    retry_at: datetime | None = None


_state = _State()
_working = threading.Lock()


def last_moment(choice: Choice, now: datetime) -> datetime | None:
    """When the last backup had to be made. None: never. ``now`` is on the clock of the Mac."""
    if choice.every == "never":
        return None
    if choice.every == "hour":
        return now.replace(minute=0, second=0, microsecond=0)
    hour, minute = map(int, choice.at.split(":"))
    moment = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    days = (now.weekday() + 1) % 7 if choice.every == "week" else 0
    moment -= timedelta(days=days)
    return moment if moment <= now else moment - timedelta(days=7 if choice.every == "week" else 1)


def turn(now: datetime | None = None) -> None:
    """Make a backup when it is time, also one missed while the Mac was off."""
    choice, now = saved_choice(), now or localtime()
    due = last_moment(choice, now)
    if due is None:
        _state.problem = ""
        return
    if _state.retry_at and now < _state.retry_at:
        return
    try:
        _check_folder(Path(choice.folder))
        mine = [backup.made_at for backup in list_backups(choice.folder) if backup.mac == choice.mac]
        _state.newest = mine[0] if mine else None
        if not mine or mine[0] < due:
            make_backup()
            _state.newest = now
    except (BackupError, FolderError, OSError) as error:
        logger.warning("No backup was made: %s", error)
        _state.problem, _state.retry_at = str(error), now + _RETRY_AFTER
    else:
        _state.problem, _state.retry_at = "", None


def problem() -> str:
    """Why the user cannot count on the backups now. Empty when all is well."""
    if _state.problem:
        return f"Backups: {_state.problem}"
    if _state.newest is None or not is_available():
        return ""
    now = localtime()
    due = last_moment(saved_choice(), now)
    if due is None or _state.newest >= due or now - due < _LATE_AFTER:
        return ""
    return f"Backups: the last one was made on {_state.newest.astimezone(now.tzinfo):%Y-%m-%d at %H:%M}."


def _loop() -> None:
    wait_until_apps_ready()
    while True:
        try:
            if is_available():
                turn()
        except Exception:
            logger.exception("The schedule of the backups failed")
        finally:
            close_old_connections()
        time.sleep(_TICK_SECONDS)


def start_backups_if_needed() -> None:
    """In the interface only: the gateway keeps its time for the requests."""
    is_reloader = "--noreload" not in sys.argv and os.environ.get("RUN_MAIN") != "true"
    if "runserver" in sys.argv and not is_reloader:
        threading.Thread(target=_loop, name="nadir-backups", daemon=True).start()
