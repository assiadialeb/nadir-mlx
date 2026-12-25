"""Backups of Nadir, and their import (MLX-230)."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from django.conf import settings as django_settings
from django.contrib.sessions.models import Session
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from django.utils.timezone import now

from mlx_orchestrator import version
from mlx_orchestrator.user_settings import read_settings_file, settings_file, write_settings_file
from orchestrator import backup_import, backups, secret_store
from orchestrator.backups import BackupError, Choice
from orchestrator.models import GatewayBatchFile, GatewayBatchJob, InferenceInstance, MacLink, ModelDownload, Person, PersonKey, UsageLine
from orchestrator.people import fingerprint

pytestmark = [pytest.mark.ticket("MLX-230"), pytest.mark.django_db(transaction=True)]

KEY = "nadir-p-the-key-of-a-customer"
PARIS = ZoneInfo("Europe/Paris")
GATEWAY = secret_store.GATEWAY_KEY_NAME


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path, settings):
    settings.MODELS_DIR = tmp_path / "models"
    monkeypatch.setattr(backups, "_state", backups._State())
    monkeypatch.setattr(backup_import, "request_stack_restart", lambda: True)
    monkeypatch.setattr(backup_import, "supervising_serve_pid", lambda: 1)
    monkeypatch.setattr(secret_store, "secret_value", lambda _name: "")


@pytest.fixture
def folder(tmp_path) -> Path:
    disk = tmp_path / "disk"
    disk.mkdir()
    choose(folder=str(disk))
    return disk


@pytest.fixture
def page(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("boss", is_staff=True))
    return client


def choose(**changes: str) -> None:
    backups.save_choice({"folder": "", "every": "day", "at": "03:00", "keep": "14", **changes})


def content(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def rewrite(path: Path, changes: dict[str, bytes], *, hashes: bool = True) -> Path:
    """The same backup with other files in it."""
    files = {**content(path), **changes}
    manifest = json.loads(files.pop("manifest.json")) if "manifest.json" not in changes else json.loads(changes["manifest.json"])
    files.pop("manifest.json", None)
    if hashes:
        import hashlib

        manifest["files"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    other = path.with_name(f"changed{backups.SUFFIX}")
    with zipfile.ZipFile(other, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest))
    return other


def customer() -> Person:
    person = Person.objects.create(name="Ada")
    PersonKey.objects.create(person=person, name="Laptop", fingerprint=fingerprint(KEY))
    UsageLine.objects.create(at=now(), person=person.pk, model="large")
    return person


@pytest.fixture
def other_mac(tmp_path, settings, monkeypatch):
    """Another installation, with something of its own."""

    def move() -> Path:
        home = tmp_path / "other-mac"
        (home / "data").mkdir(parents=True)
        (home / "db.sqlite3").write_bytes(b"former database")
        (home / "db.sqlite3-wal").write_bytes(b"former journal")
        (home / "data" / "protection.json").write_text('{"former": true}')
        settings.NADIR_HOME = home
        settings.MODELS_DIR = tmp_path / "other-models"
        monkeypatch.setenv("NADIR_SETTINGS_FILE", str(home / "data" / "settings.json"))
        choose(folder=str(tmp_path / "disk"))
        return home

    return move


def bring_in(path: Path, session: str = "") -> None:
    """The import, up to the restart."""
    found = backup_import.read_backup(path)
    backup_import.start_import(found.made_at, session)


@pytest.fixture(autouse=True)
def _same_thread(monkeypatch):
    """The test database is only seen by its own thread."""

    class Now:
        def __init__(self, target, args=(), **_options) -> None:
            self._run = lambda: target(*args)

        def start(self) -> None:
            self._run()

    monkeypatch.setattr(backup_import.threading, "Thread", Now)
    monkeypatch.setattr(backup_import, "close_old_connections", lambda: None)


def rows(home: Path, query: str) -> list[tuple]:
    with closing(sqlite3.connect(home / "db.sqlite3")) as database:
        return database.execute(query).fetchall()


# --- Save ---


@pytest.mark.ac("MLX-230:AC1")
def test_the_first_values_are_daily_and_the_user_changes_them(page, tmp_path) -> None:
    first = backups.saved_choice()
    assert (first.every, first.at, first.keep, first.folder) == ("day", "03:00", 14, str(backups.default_folder()))
    assert backups.saved_choice() == first
    given = {"folder": str(tmp_path), "every": "week", "at": "22:30", "keep": "5"}
    assert page.post(reverse("settings_backups_save"), given).status_code == 302
    assert backups.saved_choice() == Choice(str(tmp_path), first.mac, "week", "22:30", 5)
    assert "choose another disk" not in page.get(reverse("settings_backups")).content.decode()


@pytest.mark.ac("MLX-230:AC1")
@pytest.mark.parametrize("wrong", [
    {"every": "minute"}, {"at": "25:00"}, {"keep": "0"}, {"keep": "many"}, {"folder": "disk"}, {"folder": "/nowhere/at/all"},
])
def test_a_wrong_choice_is_not_saved(page, wrong) -> None:
    before = backups.saved_choice()
    given = {"folder": "", "every": "day", "at": "03:00", "keep": "14", **wrong}
    answer = page.post(reverse("settings_backups_save"), given)
    assert answer.status_code == 400
    assert "Nothing was saved." in answer.content.decode()
    assert backups.saved_choice() == before


@pytest.mark.ac("MLX-230:AC2")
@pytest.mark.ac("MLX-230:AC13")
def test_a_backup_is_one_private_file_with_the_database_and_the_settings(folder, page) -> None:
    customer()
    write_settings_file({"values": {"NADIR_MEMORY_RESERVE_GB": "9"}, "secrets": {}})
    skill = Path(django_settings.NADIR_HOME) / "data" / "skills" / "poet" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("Speak in verse.")
    page.post(reverse("settings_backups_now"))
    (made,) = folder.iterdir()
    assert made.stat().st_mode & 0o777 == 0o600
    files = content(made)
    assert set(files) == {"db.sqlite3", "data/settings.json", "data/skills/poet/SKILL.md", "manifest.json"}
    assert json.loads(files["data/settings.json"])["values"] == {"NADIR_MEMORY_RESERVE_GB": "9"}
    assert not list((Path(django_settings.NADIR_HOME) / "data").glob(".backup-*"))


@pytest.mark.ac("MLX-230:AC2")
@pytest.mark.parametrize(("every", "expected"), [
    ("hour", datetime(2026, 12, 24, 2, 0, tzinfo=PARIS)),
    ("day", datetime(2026, 12, 23, 3, 0, tzinfo=PARIS)),
    ("week", datetime(2026, 12, 20, 3, 0, tzinfo=PARIS)),
    ("never", None),
])
def test_when_the_last_backup_was_due(every, expected) -> None:
    thursday = datetime(2026, 12, 24, 2, 30, tzinfo=PARIS)
    assert backups.last_moment(Choice("/", "a", every), thursday) == expected


@pytest.mark.ac("MLX-230:AC2")
def test_sunday_before_and_after_the_time() -> None:
    choice = Choice("/", "a", "week")
    assert backups.last_moment(choice, datetime(2026, 12, 20, 2, 0, tzinfo=PARIS)).day == 13
    assert backups.last_moment(choice, datetime(2026, 12, 20, 4, 0, tzinfo=PARIS)).day == 20


@pytest.mark.ac("MLX-230:AC2")
def test_a_missed_backup_is_made_when_nadir_is_back_and_only_once(folder) -> None:
    today = now().astimezone(PARIS)
    backups.turn(today)
    backups.turn(today + timedelta(minutes=1))
    assert len(list(folder.iterdir())) == 1
    backups.turn(today + timedelta(days=3))
    assert len(list(folder.iterdir())) == 2


@pytest.mark.ac("MLX-230:AC2")
def test_nothing_is_made_when_the_user_chose_never(folder) -> None:
    choose(folder=str(folder), every="never")
    backups.turn()
    assert not list(folder.iterdir())
    assert not backups.problem()


@pytest.mark.ac("MLX-230:AC3")
@pytest.mark.parametrize("broken", ["check_database", "_check_archive", "_write_archive"])
def test_a_backup_that_fails_leaves_the_good_ones(folder, monkeypatch, broken) -> None:
    choose(folder=str(folder), keep="1")
    good = backups.make_backup()

    def fail(*_args) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(backups, broken, fail)
    with pytest.raises(BackupError, match="The disk is full"):
        backups.make_backup()
    assert list(folder.iterdir()) == [good]


@pytest.mark.ac("MLX-230:AC3")
def test_a_disk_that_changes_the_file_is_noticed(folder) -> None:
    made = backups.make_backup()
    with pytest.raises(OSError, match="intact"):
        backups._check_archive(made, {"db.sqlite3": "another"})


@pytest.mark.ac("MLX-230:AC3")
def test_what_an_interruption_left_is_removed(folder) -> None:
    left = folder / f".nadir-20260101T000000Z-{backups.saved_choice().mac}.partial"
    left.write_bytes(b"half")
    backups.make_backup()
    assert not left.exists()


@pytest.mark.ac("MLX-230:AC4")
def test_only_the_oldest_backups_of_this_mac_are_removed(folder) -> None:
    mac = backups.saved_choice().mac
    mine = [folder / f"nadir-2026010{day}T000000Z-{mac}{backups.SUFFIX}" for day in range(1, 5)]
    others = [folder / f"nadir-20250101T000000Z-0a0a0a0a{backups.SUFFIX}", folder / "holidays.zip"]
    for path in (*mine, *others):
        path.write_bytes(b"x")
    choose(folder=str(folder), keep="3")
    made = backups.make_backup()
    assert set(folder.iterdir()) == {made, *mine[2:], *others}


@pytest.mark.ac("MLX-230:AC5")
def test_the_page_lists_the_backups(folder, page, monkeypatch) -> None:
    monkeypatch.setattr(backups, "nadir_version", lambda: "0.7.2")
    backups.make_backup()
    (folder / f"nadir-20250101T000000Z-0a0a0a0a{backups.SUFFIX}").write_bytes(b"not a zip")
    html = page.get(reverse("settings_backups")).content.decode()
    assert "Nadir 0.7.2" in html
    assert html.count("from another Mac") == 1


@pytest.mark.ac("MLX-230:AC5")
def test_every_page_says_that_the_folder_is_not_there(folder, page) -> None:
    folder.rmdir()
    backups.turn()
    for name in ("servers", "settings", "settings_backups"):
        assert "This folder does not exist" in page.get(reverse(name)).content.decode()
    assert "Connect its disk" in page.get(reverse("settings_backups")).content.decode()
    folder.mkdir()
    backups.turn()  # Too early: it waits for some minutes.
    assert backups.problem()
    backups.turn(now().astimezone(PARIS) + timedelta(minutes=11))
    assert not backups.problem()


@pytest.mark.ac("MLX-230:AC5")
def test_a_last_backup_that_is_too_old_is_said(monkeypatch) -> None:
    clock = datetime(2026, 12, 24, 9, 0, tzinfo=PARIS)
    monkeypatch.setattr(backups, "localtime", lambda: clock)
    backups.saved_choice()
    backups._state.newest = clock - timedelta(hours=2)
    assert not backups.problem()
    backups._state.newest = clock - timedelta(days=2)
    assert "the last one was made on 2026-12-22 at 09:00" in backups.problem()


# --- Import ---


@pytest.mark.ac("MLX-230:AC12")
@pytest.mark.ac("MLX-230:AC11")
@pytest.mark.ac("MLX-230:AC10")
def test_from_one_mac_to_another_the_key_of_a_customer_works(folder, other_mac) -> None:
    customer()
    made = backups.make_backup()
    home = other_mac()
    bring_in(made)
    assert backup_import.finish_import()
    assert not (home / "db.sqlite3-wal").exists()
    assert not (home / "data" / "protection.json").exists()
    script = (
        "from orchestrator.gateway.auth import SentKeys, find_callers;"
        f"found = find_callers([SentKeys('Bearer {KEY}', None), SentKeys('Bearer wrong', None)]);"
        "print('callers:', [getattr(one, 'name', one) for one in found])"
    )
    environment = {**os.environ, "NADIR_HOME": str(home), "DJANGO_SECRET_KEY": "test", "NADIR_GATEWAY_API_KEY": "of-the-boss"}
    done = subprocess.run(
        [sys.executable, "manage.py", "shell", "-c", script],
        cwd=django_settings.BASE_DIR, env=environment, capture_output=True, text=True, check=True, timeout=60,
    )
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("callers:")]
    assert line.endswith(", None]") and not line.startswith("callers: [None")


@pytest.mark.ac("MLX-230:AC6")
@pytest.mark.ac("MLX-230:AC7")
@pytest.mark.parametrize("from_list", [True, False])
def test_the_user_sees_what_the_backup_holds_before_anything_changes(folder, page, from_list) -> None:
    customer()
    made = backups.make_backup()
    given = {"name": made.name} if from_list else {"file": SimpleUploadedFile("mine", made.read_bytes())}
    html = page.post(reverse("settings_backups_read"), given, follow=True).content.decode()
    assert "1 person, 1 key, 0 models" in html
    assert "will be lost" in html
    assert "Import and Restart" in html
    assert not (backup_import._stage() / "go.json").exists()
    assert "will be lost" not in page.post(reverse("settings_backups_forget"), follow=True).content.decode()


@pytest.mark.ac("MLX-230:AC6")
def test_only_a_backup_of_the_list_can_be_named(folder, page) -> None:
    html = page.post(reverse("settings_backups_read"), {"name": "../../etc/passwd"}, follow=True).content.decode()
    assert "Choose a backup in the list" in html


@pytest.mark.ac("MLX-230:AC7")
def test_the_import_page_starts_only_what_the_user_has_seen(folder, page) -> None:
    backup_import.read_backup(backups.make_backup())
    html = page.post(reverse("settings_backups_import"), {"made_at": "another"}, follow=True).content.decode()
    assert "Choose it again" in html
    page.post(reverse("settings_backups_import"), {"made_at": backup_import.summary().made_at})
    assert "Importing the backup" in page.get(reverse("settings_backups")).content.decode()
    assert page.get(reverse("settings_backups_state")).json() == {"is_working": True}
    page.post(reverse("settings_backups_forget"))
    assert backup_import.working()
    with pytest.raises(BackupError, match="already"):
        backup_import.read_backup(folder / "any")


@pytest.mark.ac("MLX-230:AC8")
def test_the_import_can_be_undone(folder, other_mac) -> None:
    customer()
    made = backups.make_backup()
    home = other_mac()
    Person.objects.create(name="Of the present state")
    bring_in(made)
    backup_import.finish_import()
    assert rows(home, "SELECT name FROM orchestrator_person") == [("Ada",)]
    (before,) = [backup for backup in backups.list_backups(str(folder)) if backup.mac == backups.saved_choice().mac]
    bring_in(before.path)
    backup_import.finish_import()
    assert ("Of the present state",) in rows(home, "SELECT name FROM orchestrator_person")


@pytest.mark.ac("MLX-230:AC8")
@pytest.mark.ac("MLX-230:AC9")
def test_nothing_is_imported_without_a_backup_of_the_present_state(folder, other_mac, monkeypatch) -> None:
    restored = []
    monkeypatch.setattr("orchestrator.startup_reconcile.reconcile_instances_on_startup", lambda: restored.append(1))
    made = backups.make_backup()
    home = other_mac()
    found = backup_import.read_backup(made)
    monkeypatch.setattr(backup_import, "make_backup", lambda: (_ for _ in ()).throw(BackupError("The disk is full.")))
    backup_import.start_import(found.made_at)
    assert not backup_import.finish_import()
    assert (home / "db.sqlite3").read_bytes() == b"former database"
    assert "The disk is full." in backup_import.last_result()["problem"]
    assert restored == [1]


class PowerCut(BaseException):
    """Nothing after it runs."""


@pytest.mark.ac("MLX-230:AC9")
@pytest.mark.parametrize("moves", range(5))
def test_after_a_power_cut_the_next_start_finishes_the_import(folder, other_mac, monkeypatch, moves) -> None:
    customer()
    write_settings_file({"values": {}, "secrets": {}})
    made = backups.make_backup()
    home = other_mac()
    bring_in(made)
    real, left = Path.replace, [moves]

    def replace(self, target):
        if left[0] == 0:
            raise PowerCut
        left[0] -= 1
        return real(self, target)

    with monkeypatch.context() as cut:
        cut.setattr(Path, "replace", replace)
        with pytest.raises(PowerCut):
            backup_import.finish_import()
    assert backup_import.finish_import()
    assert rows(home, "SELECT name FROM orchestrator_person") == [("Ada",)]
    assert not (home / "data" / "protection.json").exists()
    assert not (home / "db.sqlite3-wal").exists()
    assert not backup_import.finish_import()


@pytest.mark.ac("MLX-230:AC9")
@pytest.mark.parametrize("refused", ["db.sqlite3", "settings.json", "protection.json"])
def test_a_file_that_cannot_be_replaced_brings_the_former_state_back(folder, other_mac, monkeypatch, refused) -> None:
    write_settings_file({"values": {}, "secrets": {}})
    made = backups.make_backup()
    home = other_mac()
    write_settings_file({"values": {"NADIR_MEMORY_RESERVE_GB": "7"}, "secrets": {}})
    names = ("db.sqlite3", "db.sqlite3-wal", "data/protection.json", "data/settings.json")
    before = {name: (home / name).read_bytes() for name in names}
    bring_in(made)
    real = Path.replace

    def replace(self, target):
        if self.name == refused and "import" not in self.parts:
            raise PermissionError("locked")
        return real(self, target)

    with monkeypatch.context() as locked:
        locked.setattr(Path, "replace", replace)
        assert backup_import.finish_import()
    assert {name: (home / name).read_bytes() for name in names} == before
    assert "locked" in backup_import.last_result()["problem"]
    assert not backup_import.finish_import()


@pytest.mark.ac("MLX-230:AC10")
def test_a_backup_of_a_newer_version_is_refused(folder, tmp_path) -> None:
    made = backups.make_backup()
    path = tmp_path / "newer.sqlite3"
    path.write_bytes(content(made)["db.sqlite3"])
    with closing(sqlite3.connect(path)) as database, database:
        database.execute("INSERT INTO django_migrations (app, name, applied) VALUES ('orchestrator', '9999_later', '2030-01-01')")
    with pytest.raises(BackupError, match="newer version"):
        backup_import.read_backup(rewrite(made, {"db.sqlite3": path.read_bytes()}))
    manifest = {**json.loads(content(made)["manifest.json"]), "format": 2}
    with pytest.raises(BackupError, match="newer version"):
        backup_import.read_backup(rewrite(made, {"manifest.json": json.dumps(manifest).encode()}))


@pytest.mark.ac("MLX-230:AC10")
@pytest.mark.parametrize("change", [
    {"db.sqlite3": b"nothing"}, {"data/skills/../../db.sqlite3": b"x"}, {"/etc/hosts": b"x"}, {"data/django_secret_key": b"x"},
])
def test_a_damaged_or_strange_file_is_refused(folder, change) -> None:
    made = backups.make_backup()
    with pytest.raises(BackupError, match="damaged"):
        backup_import.read_backup(rewrite(made, change))
    assert not backup_import._stage().exists()


@pytest.mark.ac("MLX-230:AC10")
def test_a_changed_content_or_another_file_is_refused(folder, tmp_path) -> None:
    made = backups.make_backup()
    with pytest.raises(BackupError, match="damaged"):
        backup_import.read_backup(rewrite(made, {"db.sqlite3": content(made)["db.sqlite3"] + b"x"}, hashes=False))
    text = tmp_path / "letter.txt"
    text.write_text("Dear all")
    with pytest.raises(BackupError, match="damaged"):
        backup_import.read_backup(text)
    empty = tmp_path / "empty.sqlite3"
    for script in ("CREATE TABLE django_migrations (app, name)", "CREATE VIEW all_of_it AS SELECT 1"):
        with closing(sqlite3.connect(empty)) as database:
            database.executescript(script)
        with pytest.raises(BackupError, match="damaged"):
            backup_import.read_backup(rewrite(made, {"db.sqlite3": empty.read_bytes()}))


@pytest.mark.ac("MLX-230:AC10")
def test_a_disk_without_room_is_said(folder, monkeypatch) -> None:
    made = backups.make_backup()
    monkeypatch.setattr(backup_import.shutil, "disk_usage", lambda _path: type("Usage", (), {"free": 10}))
    with pytest.raises(BackupError, match="not enough room"):
        backup_import.read_backup(made)


@pytest.mark.ac("MLX-230:AC10")
def test_a_database_that_cannot_be_updated_changes_nothing(folder, other_mac, monkeypatch) -> None:
    made = backups.make_backup()
    home = other_mac()
    failed = subprocess.CompletedProcess([], 1, "", "no such column")
    monkeypatch.setattr(backup_import.subprocess, "run", lambda *_args, **_options: failed)
    bring_in(made)
    assert "could not be brought up to date" in backup_import.last_result()["problem"]
    assert (home / "db.sqlite3").read_bytes() == b"former database"


@pytest.mark.ac("MLX-230:AC11")
def test_what_belongs_to_the_former_mac_is_adapted(folder, other_mac, page, settings) -> None:
    models = settings.MODELS_DIR
    config = {"draft_model": f"{models}/small"}
    InferenceInstance.objects.create(model_name="big", port=8100, status="RUNNING", pid=1, server_config=config)
    ModelDownload.objects.create(repo_id="a/big", local_path=f"{models}/big")
    sent = GatewayBatchFile.objects.create(file_id="f", purpose="batch", filename="f", bytes=1, storage_name="f")
    GatewayBatchJob.objects.create(batch_id="b", input_file=sent, endpoint="/v1/chat/completions", status="in_progress")
    MacLink.objects.create(role=MacLink.MAIN, name="Studio", address="a", port=1, certificate="x")
    kept = page.session.session_key
    write_settings_file({
        "values": {"NADIR_MODELS_DIR": str(models), "DJANGO_HTTP_PORT": "9000", "NADIR_MEMORY_RESERVE_GB": "9"},
        "secrets": {GATEWAY: "former-gateway", "NADIR_MONITORING_KEYS": "former-tool"},
    })
    made = backups.make_backup()
    home = other_mac()
    write_settings_file({"values": {"DJANGO_HTTP_PORT": "9500"}, "secrets": {GATEWAY: "present"}})
    bring_in(made, kept)
    backup_import.finish_import()
    present = f"{home.parent}/other-models"
    assert rows(home, "SELECT pid, status, server_config FROM orchestrator_inferenceinstance") == [
        (None, "STOPPED", json.dumps({"draft_model": f"{present}/small"})),
    ]
    assert rows(home, "SELECT local_path FROM orchestrator_modeldownload") == [(f"{present}/big",)]
    assert rows(home, "SELECT status FROM orchestrator_gatewaybatchjob") == [("cancelled",)]
    assert rows(home, "SELECT session_key FROM django_session") == [(kept,)]
    assert rows(home, "SELECT name FROM orchestrator_maclink") == []
    assert Session.objects.count() == 1
    data = read_settings_file()
    assert data["values"] == {"DJANGO_HTTP_PORT": "9500", "NADIR_MEMORY_RESERVE_GB": "9"}
    assert data["secrets"] == {GATEWAY: "present", "NADIR_MONITORING_KEYS": "former-tool"}
    html = page.get(reverse("settings_backups")).content.decode()
    assert "is imported" in html
    assert ">big<" in html
    assert "Keys of the monitoring tool" in html


@pytest.mark.ac("MLX-230:AC11")
def test_nadir_can_always_start_after_the_import(folder, other_mac, monkeypatch) -> None:
    write_settings_file({"values": {"NADIR_GATEWAY_HOST": "0.0.0.0", "NADIR_GATEWAY_PORT": "12345"}, "secrets": {}})
    made = backups.make_backup()
    home = other_mac()
    monkeypatch.setattr(backup_import, "port_in_use", lambda _host, _port: True)
    bring_in(made)
    assert "uses the port 12345" in backup_import.last_result()["problem"]
    monkeypatch.setattr(backup_import, "port_in_use", lambda _host, _port: False)
    bring_in(made)
    backup_import.finish_import()
    assert settings_file() == home / "data" / "settings.json"
    assert read_settings_file()["values"] == {"NADIR_GATEWAY_PORT": "12345"}


def test_the_missing_keys_have_a_name() -> None:
    write_settings_file({"values": {}, "secrets": {GATEWAY: "a", "NADIR_MCP_SERVER_files": "b"}})
    assert backup_import.missing_keys() == ["Key for your apps", "Key of the server files of the Playground"]


def test_an_import_needs_a_nadir_that_can_restart(folder, monkeypatch) -> None:
    found = backup_import.read_backup(backups.make_backup())
    monkeypatch.setattr(backup_import, "supervising_serve_pid", lambda: None)
    with pytest.raises(BackupError, match="cannot restart by itself"):
        backup_import.start_import(found.made_at)


# --- Safety ---


@pytest.mark.ac("MLX-230:AC13")
@pytest.mark.parametrize("name", ["", "_save", "_now", "_read", "_import", "_forget", "_state"])
def test_only_the_administrator_reaches_the_page(client, django_user_model, name) -> None:
    address = reverse(f"settings_backups{name}")
    send = client.get if name in ("", "_state") else client.post
    assert send(address).status_code == 302
    client.force_login(django_user_model.objects.create_user("guest"))
    assert send(address).status_code == 403


@pytest.mark.ac("MLX-230:AC13")
def test_the_page_says_what_a_backup_contains(page) -> None:
    html = page.get(reverse("settings_backups")).content.decode()
    assert "the keys that are in the Keychain" in html
    assert "not encrypted" in html


@pytest.mark.ac("MLX-230:AC14")
def test_with_postgresql_nadir_makes_none(page, monkeypatch) -> None:
    monkeypatch.setattr(backups, "is_available", lambda: False)
    monkeypatch.setattr(backup_import, "is_available", lambda: False)
    html = page.get(reverse("settings_backups")).content.decode()
    assert "pg_dump" in html
    assert "Back Up Now" not in html
    assert "PostgreSQL" in page.post(reverse("settings_backups_now"), follow=True).content.decode()
    with pytest.raises(BackupError, match="PostgreSQL"):
        backup_import.read_backup(Path("any"))


# --- The version, and the thread ---


def test_the_version_of_the_app_and_of_a_checkout(tmp_path, monkeypatch) -> None:
    code = tmp_path / "Contents" / "Resources" / "nadir"
    code.mkdir(parents=True)
    monkeypatch.setattr(version, "CODE_DIR", code)
    assert version.nadir_version.__wrapped__() == ""
    (tmp_path / "Contents" / "Info.plist").write_bytes(
        b'<plist version="1.0"><dict><key>CFBundleShortVersionString</key><string>0.7.2</string></dict></plist>'
    )
    assert version.nadir_version.__wrapped__() == "0.7.2"
    monkeypatch.setattr(version, "CODE_DIR", tmp_path)
    monkeypatch.setattr(version.subprocess, "run", lambda *_args, **_options: subprocess.CompletedProcess([], 0, "v0.7.1-3-gabc\n"))
    assert version.nadir_version.__wrapped__() == "0.7.1-3-gabc"


@pytest.mark.parametrize(("arguments", "starts"), [
    (["manage.py", "runserver", "--noreload"], True), (["manage.py", "runserver"], False), (["manage.py", "run_gateway"], False),
])
def test_only_the_interface_makes_the_backups(monkeypatch, arguments, starts) -> None:
    started = []
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.delenv("RUN_MAIN", raising=False)
    monkeypatch.setattr(backups.threading, "Thread", lambda **_options: type("Thread", (), {"start": lambda _self: started.append(1)})())
    backups.start_backups_if_needed()
    assert bool(started) is starts


def test_the_loop_goes_on_after_an_error(monkeypatch) -> None:
    class Stop(BaseException):
        pass

    turns = []

    def turn() -> None:
        turns.append(1)
        raise RuntimeError("once")

    def sleep(_seconds) -> None:
        if len(turns) == 2:
            raise Stop

    monkeypatch.setattr(backups, "wait_until_apps_ready", lambda: None)
    monkeypatch.setattr(backups, "close_old_connections", lambda: None)
    monkeypatch.setattr(backups, "turn", turn)
    monkeypatch.setattr(backups.time, "sleep", sleep)
    with pytest.raises(Stop):
        backups._loop()
    assert len(turns) == 2
