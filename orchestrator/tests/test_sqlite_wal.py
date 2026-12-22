"""SQLite with the WAL journal: UI, gateway and MCP share one file (MLX-151)."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
from django.core.management import call_command
from django.db.backends.sqlite3.base import DatabaseWrapper

from mlx_orchestrator.database import build_database_config, enable_sqlite_wal

pytestmark = pytest.mark.ticket("MLX-151")

_REPO = Path(__file__).resolve().parents[2]

# Each process enables WAL at the same moment as the others, then works on the table.
_WORKER = """
import sys, time
from pathlib import Path
import django
from django.conf import settings
from mlx_orchestrator.database import build_database_config, enable_sqlite_wal
settings.configure(DATABASES=build_database_config(Path(sys.argv[1])), USE_TZ=True)
django.setup()
from django.db import connection, transaction
role, start = sys.argv[2], float(sys.argv[3])
time.sleep(max(0, start - time.time()))
assert enable_sqlite_wal(connection)
for _ in range(150):
    with connection.cursor() as cursor:
        if role == "write":
            with transaction.atomic():
                cursor.execute("SELECT total FROM counter")
                total = cursor.fetchone()[0]
                cursor.execute("UPDATE counter SET total = %s", [total + 1])
        else:
            cursor.execute("SELECT total FROM counter")
            cursor.fetchone()
"""


@pytest.fixture
def sqlite_env(monkeypatch, django_db_blocker):
    """Use SQLite files of our own; the project's test database is not involved."""
    for name in ("NADIR_DATABASE_URL", "NADIR_DB_HOST"):
        monkeypatch.delenv(name, raising=False)
    with django_db_blocker.unblock():
        yield


def _connection(folder: Path) -> DatabaseWrapper:
    defaults = {
        "ATOMIC_REQUESTS": False, "AUTOCOMMIT": True, "CONN_MAX_AGE": 0,
        "CONN_HEALTH_CHECKS": False, "TIME_ZONE": None, "TEST": {"NAME": None},
    }
    return DatabaseWrapper({**defaults, **build_database_config(folder)["default"]}, "wal_test")


def _journal_mode(path: Path) -> str:
    database = sqlite3.connect(path)
    try:
        return database.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        database.close()


def _existing_database(folder: Path) -> Path:
    path = folder / "db.sqlite3"
    database = sqlite3.connect(path)
    database.execute("CREATE TABLE counter (total INTEGER)")
    database.execute("INSERT INTO counter VALUES (0)")
    database.commit()
    database.close()
    return path


@pytest.mark.ac("MLX-151:AC1")
def test_new_database_uses_wal(tmp_path, sqlite_env) -> None:
    connection = _connection(tmp_path)
    assert enable_sqlite_wal(connection)
    connection.close()
    assert _journal_mode(tmp_path / "db.sqlite3") == "wal"


@pytest.mark.ac("MLX-151:AC1")
def test_existing_database_is_switched_and_keeps_its_data(tmp_path, sqlite_env) -> None:
    path = _existing_database(tmp_path)
    assert _journal_mode(path) == "delete"
    connection = _connection(tmp_path)
    assert enable_sqlite_wal(connection)
    assert enable_sqlite_wal(connection)
    with connection.cursor() as cursor:
        cursor.execute("SELECT total FROM counter")
        assert cursor.fetchone() == (0,)
        cursor.execute("PRAGMA synchronous")
        assert cursor.fetchone() == (1,)
    connection.close()
    assert _journal_mode(path) == "wal"


@pytest.mark.ac("MLX-151:AC1")
@pytest.mark.parametrize("command", ["serve", "run_gateway"])
def test_commands_enable_wal_before_they_start(command) -> None:
    order: list[str] = []
    module = "orchestrator.management.commands.serve"
    with (
        patch("mlx_orchestrator.database.enable_sqlite_wal", lambda _: order.append("wal")),
        patch(f"{module}.enable_sqlite_wal", lambda _: order.append("wal")),
        patch(f"{module}.call_command", lambda name, **_: order.append(name)),
        patch(f"{module}.use_default_on_new_install", return_value=None),
        patch(f"{module}.reclaim_stale_serve_ports", return_value=[]),
        patch(f"{module}.assert_serve_ports_free"),
        patch(f"{module}.start_children", lambda _: order.append("start") or []),
        patch(f"{module}.wait_for_exit", return_value=0),
        patch(f"{module}.stop_children"),
        patch(f"{module}.signal.signal"),
        patch("orchestrator.gateway.__main__.main", lambda: order.append("start")),
    ):
        call_command(command, stdout=StringIO())
    assert order[0] == "wal"
    assert order[-1] == "start"


@pytest.mark.ac("MLX-151:AC2")
@pytest.mark.ac("MLX-151:AC3")
def test_processes_started_together_never_find_the_database_locked(tmp_path, sqlite_env) -> None:
    path = _existing_database(tmp_path)
    start = str(time.time() + 1.5)
    env = {**os.environ, "PYTHONPATH": str(_REPO)}
    roles = ["write", "write", "write", "read", "read"]
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(tmp_path), role, start],
            env=env, cwd=tmp_path, stderr=subprocess.PIPE, text=True,
        )
        for role in roles
    ]
    errors = [process.communicate(timeout=60)[1] for process in processes]
    assert [process.returncode for process in processes] == [0] * len(roles), errors
    database = sqlite3.connect(path)
    assert database.execute("SELECT total FROM counter").fetchone() == (450,)
    database.close()


def test_locked_database_does_not_prevent_the_start(tmp_path, sqlite_env, caplog) -> None:
    path = _existing_database(tmp_path)
    other = sqlite3.connect(path, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    connection = _connection(tmp_path)
    connection.settings_dict["OPTIONS"]["timeout"] = 0.05
    assert not enable_sqlite_wal(connection, timeout_seconds=0.2)
    assert "without the WAL journal" in caplog.text
    other.execute("COMMIT")
    assert enable_sqlite_wal(connection)
    connection.close()
    other.close()


@pytest.mark.ac("MLX-151:AC4")
def test_postgres_is_left_alone(tmp_path) -> None:
    with patch.dict(os.environ, {"NADIR_DB_HOST": "127.0.0.1"}, clear=True):
        config = build_database_config(tmp_path)["default"]
    assert config["OPTIONS"] == {}

    class Postgres:
        vendor = "postgresql"

    assert not enable_sqlite_wal(Postgres())
