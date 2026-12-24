"""Database configuration for Nadir (SQLite local dev or external PostgreSQL)."""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse


logger = logging.getLogger(__name__)

SQLITE_LOCK_TIMEOUT_SECONDS = 20
BACKUP_SUFFIX = ".before-update"


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _postgres_from_url(url: str) -> dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme not in ("postgres", "postgresql"):
        raise ValueError("NADIR_DATABASE_URL must use postgres:// or postgresql://")
    database = (parsed.path or "").lstrip("/") or "nadir_db"
    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": database,
        "USER": unquote(parsed.username or ""),
        "PASSWORD": unquote(parsed.password or ""),
        "HOST": parsed.hostname or "127.0.0.1",
        "PORT": str(parsed.port or 5432),
        "CONN_MAX_AGE": int(os.environ.get("NADIR_DB_CONN_MAX_AGE", "60")),
        "OPTIONS": _postgres_ssl_options(),
    }


def _postgres_from_env() -> dict[str, Any] | None:
    url = os.environ.get("NADIR_DATABASE_URL", "").strip()
    if url:
        return _postgres_from_url(url)

    host = os.environ.get("NADIR_DB_HOST", "").strip()
    if not host:
        return None

    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.environ.get("NADIR_DB_NAME", "nadir_db"),
        "USER": os.environ.get("NADIR_DB_USER", "nadir_user"),
        "PASSWORD": os.environ.get("NADIR_DB_PASSWORD", ""),
        "HOST": host,
        "PORT": os.environ.get("NADIR_DB_PORT", "5432"),
        "CONN_MAX_AGE": int(os.environ.get("NADIR_DB_CONN_MAX_AGE", "60")),
        "OPTIONS": _postgres_ssl_options(),
    }


def _postgres_ssl_options() -> dict[str, str]:
    if _env_bool("NADIR_DB_SSL"):
        return {"sslmode": os.environ.get("NADIR_DB_SSLMODE", "prefer")}
    return {}


def build_database_config(base_dir: Path) -> dict[str, dict[str, Any]]:
    """Return Django DATABASES with SQLite fallback when Postgres is not configured."""
    postgres = _postgres_from_env()
    if postgres is not None:
        return {"default": postgres}
    return {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": base_dir / "db.sqlite3",
            "OPTIONS": {
                # The UI, the gateway and MCP write from separate processes: wait
                # for the lock, and take it at BEGIN so that waiting works.
                "timeout": SQLITE_LOCK_TIMEOUT_SECONDS,
                "transaction_mode": "IMMEDIATE",
                # Safe against corruption with the WAL journal, and much faster.
                "init_command": "PRAGMA synchronous=NORMAL",
            },
        }
    }


def enable_sqlite_wal(connection: Any, *, timeout_seconds: float = 5.0) -> bool:
    """Let readers work during a write. Return True when the WAL journal is active.

    The journal mode is stored in the file, so this changes it once. SQLite does not
    wait for its lock timeout here: retry while another process uses the database.
    """
    from django.db import OperationalError

    if connection.vendor != "sqlite" or connection.is_in_memory_db():
        return False
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            with connection.cursor() as cursor:
                cursor.execute("PRAGMA journal_mode")
                mode = cursor.fetchone()[0]
                if mode != "wal":
                    cursor.execute("PRAGMA journal_mode=WAL")
                    mode = cursor.fetchone()[0]
            break
        except OperationalError as exc:
            if time.monotonic() >= deadline:
                logger.warning("SQLite stays without the WAL journal: %s", exc)
                return False
            time.sleep(0.05)
    if mode != "wal":
        logger.warning("SQLite cannot use the WAL journal here (journal mode: %s)", mode)
    return mode == "wal"


def copy_database(connection: Any, target: Path) -> None:
    """Copy an open SQLite database, while other processes use it.

    Raises:
        OSError, sqlite3.Error: the copy is not complete.
    """
    # Only this user can read it: it holds the same data as the database.
    os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    connection.ensure_connection()
    with closing(sqlite3.connect(target)) as copy:
        connection.connection.backup(copy)


def back_up_before_migrations(connection: Any) -> Path | None:
    """Copy the SQLite database when an update is about to change its tables.

    Only the last copy is kept, next to the database. A copy that fails does not
    keep Nadir from starting.
    """
    from django.db.migrations.executor import MigrationExecutor

    if connection.vendor != "sqlite" or connection.is_in_memory_db():
        return None
    executor = MigrationExecutor(connection)
    if not executor.loader.applied_migrations:
        return None  # A new database: nothing to keep.
    if not executor.migration_plan(executor.loader.graph.leaf_nodes()):
        return None
    database = Path(connection.settings_dict["NAME"])
    copy = database.with_name(database.name + BACKUP_SUFFIX)
    unfinished = copy.with_name(copy.name + ".tmp")
    try:
        unfinished.unlink(missing_ok=True)
        copy_database(connection, unfinished)
        unfinished.replace(copy)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("The database was not copied before its update: %s", exc)
        unfinished.unlink(missing_ok=True)
        return None
    return copy
