"""Updates of the Mac app: the signed appcast and the copy of the database (MLX-161)."""

from __future__ import annotations

import base64
import importlib.util
import shutil
import sqlite3
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import pytest
from django.db import connections
from django.db.backends.sqlite3.base import DatabaseWrapper
from django.db.migrations.executor import MigrationExecutor

from mlx_orchestrator.database import back_up_before_migrations, build_database_config
from mlx_orchestrator.paths import CODE_DIR

pytestmark = pytest.mark.ticket("MLX-161")

_SCRIPT = CODE_DIR / "desktop" / "scripts" / "appcast.py"
_SPEC = importlib.util.spec_from_file_location("appcast", _SCRIPT)
appcast = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(appcast)

SPARKLE = f"{{{appcast.SPARKLE}}}"
# First test key of RFC 8032: public knowledge, used nowhere.
SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
PUBLIC = base64.b64encode(
    bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
).decode()
KEY = base64.b64encode(SEED).decode()


def _openssl() -> str | None:
    """macOS has a LibreSSL that does not know Ed25519; the CI has OpenSSL."""
    for path in ("openssl", "/opt/homebrew/bin/openssl", "/usr/local/bin/openssl"):
        found = shutil.which(path)
        if found and b"OpenSSL" in subprocess.run([found, "version"], capture_output=True, check=False).stdout[:7]:
            return found
    return None


needs_openssl = pytest.mark.skipif(_openssl() is None, reason="needs OpenSSL 3 or later")


@pytest.fixture
def dmg(tmp_path, monkeypatch) -> Path:
    public = tmp_path / "update-public-key.txt"
    public.write_text(PUBLIC + "\n")
    monkeypatch.setattr(appcast, "PUBLIC_KEY", public)
    monkeypatch.delenv("NADIR_UPDATE_KEY", raising=False)
    file = tmp_path / "Nadir-MLX-1.2.3.dmg"
    file.write_bytes(b"new version")
    return file


@needs_openssl
@pytest.mark.ac("MLX-161:AC5")
def test_the_signature_is_the_one_of_the_file(dmg, tmp_path) -> None:
    signature = appcast.sign(dmg, key=KEY, openssl=_openssl())

    public = tmp_path / "public.der"
    public.write_bytes(bytes.fromhex("302a300506032b6570032100") + base64.b64decode(PUBLIC))
    (tmp_path / "signature").write_bytes(base64.b64decode(signature))

    def accepted() -> bool:
        command = [_openssl(), "pkeyutl", "-verify", "-pubin", "-inkey", public, "-keyform", "DER",
                   "-rawin", "-in", dmg, "-sigfile", tmp_path / "signature"]
        return subprocess.run(command, capture_output=True, check=False).returncode == 0

    assert accepted()
    dmg.write_bytes(b"changed on the way")
    assert not accepted()


@needs_openssl
@pytest.mark.ac("MLX-161:AC5")
def test_a_key_the_apps_do_not_know_is_refused(dmg) -> None:
    other = base64.b64encode(bytes(32)).decode()
    with pytest.raises(appcast.AppcastError, match="not the key"):
        appcast.sign(dmg, key=other, openssl=_openssl())


@pytest.mark.parametrize("key", ["not base64!", base64.b64encode(b"short").decode()])
def test_a_damaged_key_is_refused_without_showing_it(dmg, key) -> None:
    with pytest.raises(appcast.AppcastError) as error:
        appcast.sign(dmg, key=key)
    assert key not in str(error.value)


@pytest.mark.parametrize("public", [PUBLIC, "another key"])
def test_this_mac_signs_with_its_keychain(dmg, tmp_path, monkeypatch, public) -> None:
    tools = tmp_path / "tools"
    monkeypatch.setattr(appcast, "SPARKLE_TOOLS", tools)
    with pytest.raises(appcast.AppcastError, match="Sparkle is missing"):
        appcast.sign(dmg)

    tools.mkdir()
    for name, answer in (("generate_keys", public), ("sign_update", "c2lnbmF0dXJl")):
        (tools / name).write_text(f"#!/bin/sh\necho '{answer}'\n")
        (tools / name).chmod(0o755)
    if public == PUBLIC:
        assert appcast.sign(dmg) == "c2lnbmF0dXJl"
    else:
        with pytest.raises(appcast.AppcastError, match="not the key"):
            appcast.sign(dmg)


@pytest.mark.ac("MLX-161:AC1")
def test_the_app_reads_the_version_the_notes_and_the_file(dmg) -> None:
    notes = "## New\r\n\r\n- Models & <b>speed</b>"
    item = ElementTree.fromstring(appcast.appcast("v1.2.3", dmg, "sig", notes)).find("channel/item")

    assert item.findtext(f"{SPARKLE}version") == "1.2.3"
    assert item.findtext(f"{SPARKLE}shortVersionString") == "1.2.3"
    assert item.findtext(f"{SPARKLE}minimumSystemVersion") == "15.0"
    assert item.findtext("description") == "## New\n\n- Models & <b>speed</b>"
    assert item.find("description").get(f"{SPARKLE}format") == "markdown"
    file = item.find("enclosure")
    assert file.get("url").endswith("/releases/download/v1.2.3/Nadir-MLX-1.2.3.dmg")
    assert (file.get("length"), file.get(f"{SPARKLE}edSignature")) == ("11", "sig")


@pytest.mark.ticket("MLX-311")
@pytest.mark.ac("MLX-311:AC1", "MLX-311:AC2", "MLX-311:AC3")
@pytest.mark.parametrize(("version", "number"), [
    ("1.2.3-beta.1", "1.2.3b1"), ("1.2.3-rc.12", "1.2.3b1"), ("1.2.3", "1.2.3"),
])
def test_a_pre_release_comes_before_its_release(dmg, version, number) -> None:
    item = ElementTree.fromstring(appcast.appcast(f"v{version}", dmg, "sig", "")).find("channel/item")
    assert item.findtext(f"{SPARKLE}version") == number
    assert item.findtext(f"{SPARKLE}shortVersionString") == version

    build = (CODE_DIR / "desktop" / "scripts" / "build.sh").read_text()
    rule = next(line for line in build.splitlines() if "-replace CFBundleVersion" in line)
    in_the_app = subprocess.run(
        ["bash", "-c", f'plutil() {{ echo "$4"; }}; app=.; {rule}'],
        env={"NADIR_VERSION": version}, capture_output=True, text=True, check=True,
    )
    assert in_the_app.stdout.strip() == number


def test_the_command_writes_the_file_or_says_why_not(dmg, tmp_path, monkeypatch, capsys) -> None:
    notes, output = tmp_path / "notes.md", tmp_path / "appcast.xml"
    notes.write_text("Notes")
    arguments = [str(dmg), "--notes", str(notes), "--output", str(output)]
    monkeypatch.setattr(appcast, "sign", lambda file, key: f"signed with {key}")
    monkeypatch.setenv("NADIR_UPDATE_KEY", "the key")

    assert appcast.main(["latest", *arguments]) == 1
    assert "not a version" in capsys.readouterr().err
    assert not output.exists()
    assert appcast.main(["v1.2.3", *arguments]) == 0
    assert "signed with the key" in output.read_text()


@pytest.fixture
def database(tmp_path, monkeypatch, django_db_blocker):
    """A Nadir database of its own, one migration behind the code."""
    for name in ("NADIR_DATABASE_URL", "NADIR_DB_HOST"):
        monkeypatch.delenv(name, raising=False)
    defaults = {
        "ATOMIC_REQUESTS": False, "AUTOCOMMIT": True, "CONN_MAX_AGE": 0,
        "CONN_HEALTH_CHECKS": False, "TIME_ZONE": None, "TEST": {"NAME": None},
    }
    with django_db_blocker.unblock():
        connection = DatabaseWrapper({**defaults, **build_database_config(tmp_path)["default"]}, "update_test")
        connections["update_test"] = connection  # Django finds the applied migrations by this name.
        yield connection
        connection.close()
        del connections["update_test"]


def _set_applied(connection: DatabaseWrapper, *, missing: int) -> None:
    executor = MigrationExecutor(connection)
    executor.recorder.ensure_schema()
    plan = executor.migration_plan(executor.loader.graph.leaf_nodes())
    for migration, _ in plan[: len(plan) - missing]:
        executor.recorder.record_applied(migration.app_label, migration.name)


@pytest.mark.ac("MLX-161:AC4")
def test_the_database_is_copied_before_its_tables_change(database, tmp_path) -> None:
    _set_applied(database, missing=1)
    with database.cursor() as cursor:
        cursor.execute("CREATE TABLE kept (value TEXT)")
        cursor.execute("INSERT INTO kept VALUES ('my settings')")

    copy = back_up_before_migrations(database)

    assert copy == tmp_path / "db.sqlite3.before-update"
    assert copy.stat().st_mode & 0o777 == 0o600
    content = sqlite3.connect(copy)
    assert content.execute("SELECT value FROM kept").fetchone() == ("my settings",)
    content.close()
    assert sorted(p.name for p in tmp_path.glob("*.tmp*")) == []


def test_nothing_is_copied_without_a_change(database, tmp_path) -> None:
    assert back_up_before_migrations(database) is None  # A new database.
    _set_applied(database, missing=0)
    assert back_up_before_migrations(database) is None
    assert not list(tmp_path.glob("*.before-update*"))


@pytest.mark.ac("MLX-161:AC5")
def test_a_failed_copy_keeps_the_former_one_and_lets_nadir_start(database, tmp_path, monkeypatch) -> None:
    _set_applied(database, missing=1)
    former = tmp_path / "db.sqlite3.before-update"
    former.write_text("former copy")

    def full_disk(_path):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr("mlx_orchestrator.database.sqlite3.connect", full_disk)
    assert back_up_before_migrations(database) is None
    assert former.read_text() == "former copy"
    assert not list(tmp_path.glob("*.tmp"))


# Keeps its key in $FAKE like the Keychain does; prints and exports it like Sparkle.
_GENERATE_KEYS = """#!/bin/bash
shift 2  # --account nadir-mlx
case "$1" in
  -p) cat "$FAKE/public" 2>/dev/null ;;
  -x) echo "private" > "$2" ;;
  "") echo "new key" > "$FAKE/public" ;;
esac
"""


@pytest.fixture
def create_key(tmp_path, monkeypatch):
    desktop, fake = tmp_path / "desktop", tmp_path / "fake"
    tools = desktop / ".build/artifacts/sparkle/Sparkle/bin"
    for folder in (desktop / "scripts", tools, fake):
        folder.mkdir(parents=True)
    script = Path(shutil.copy2(CODE_DIR / "desktop/scripts/create-update-key.sh", desktop / "scripts"))
    gh = '#!/bin/bash\n[ "$1" = auth ] || cat > "$FAKE/$3"\n'
    for path, text in ((tools / "generate_keys", _GENERATE_KEYS), (fake / "gh", gh)):
        path.write_text(text)
        path.chmod(0o755)
    monkeypatch.setenv("FAKE", str(fake))
    monkeypatch.setenv("PATH", str(fake), prepend=":")

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(script)], capture_output=True, text=True, check=False)

    run.public, run.fake = desktop / "update-public-key.txt", fake
    return run


def test_the_key_is_created_once_and_given_to_github(create_key) -> None:
    result = create_key()
    assert result.returncode == 0, result.stderr
    assert create_key.public.read_text() == "new key\n"
    assert (create_key.fake / "NADIR_UPDATE_KEY").read_text() == "private\n"
    assert "private\n" not in result.stdout

    assert create_key().returncode == 0
    assert create_key.public.read_text() == "new key\n"


@pytest.mark.parametrize("keychain", [None, "another key"])
def test_a_key_that_installed_apps_do_not_know_never_replaces_theirs(create_key, keychain) -> None:
    create_key.public.write_text("their key\n")
    if keychain:
        (create_key.fake / "public").write_text(keychain)
    assert create_key().returncode == 1
    assert create_key.public.read_text() == "their key\n"
    assert not (create_key.fake / "NADIR_UPDATE_KEY").exists()
