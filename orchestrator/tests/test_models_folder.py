"""Choice of the models folder: default, checks, move and unplugged disk (MLX-153)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from django.conf import settings
from django.test import override_settings
from django.urls import reverse

from mlx_orchestrator import user_settings
from orchestrator import app_settings, downloader, instance_watchdog, models_folder, startup_reconcile
from orchestrator.model_lifecycle import delete_installed_model
from orchestrator.model_utils import reconcile_stale_downloads, resolve_model_dir
from orchestrator.models import InferenceInstance, ModelDownload
from orchestrator.server_manager import get_downloaded_models, prepare_instance_launch

pytestmark = [pytest.mark.ticket("MLX-153"), pytest.mark.django_db]

KEY = user_settings.MODELS_DIR_KEY


def add_model(root: Path, name: str = "tiny-model") -> Path:
    folder = root / name
    (folder / "sub").mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type": "llama"}')
    (folder / "model.safetensors").write_bytes(b"weights" * 100)
    (folder / "sub" / "extra.bin").write_bytes(b"x" * 10)
    return folder


@pytest.fixture
def old(tmp_path, monkeypatch):
    """The folder in use, chosen earlier by the user."""
    folder = (tmp_path / "old").resolve()
    folder.mkdir()
    user_settings.write_settings_file({"values": {KEY: str(folder)}})
    monkeypatch.setenv(KEY, str(folder))
    monkeypatch.setenv(user_settings.APPLIED_ENV, KEY)
    monkeypatch.setattr(instance_watchdog, "_models_were_unavailable", threading.Event())
    with override_settings(MODELS_DIR=folder):
        yield folder


@pytest.fixture
def new(tmp_path) -> Path:
    folder = (tmp_path / "new").resolve()
    folder.mkdir()
    return folder


@pytest.fixture
def other_disk():
    """Rename is impossible between two disks: models must be copied."""
    real = Path.stat

    def stat(self, **kwargs):
        info = real(self, **kwargs)
        if self.name == "new":
            return os.stat_result([*info[:2], info.st_dev + 1, *info[3:]])
        return info

    with patch.object(Path, "stat", stat):
        yield


@pytest.fixture
def admin(client, django_user_model):
    client.force_login(django_user_model.objects.create_user("admin", is_staff=True))
    return client


def saved_folder() -> str:
    return user_settings.read_settings_file()["values"].get(KEY, "")


def change(target: Path, *, move: bool = True) -> dict:
    """Run the change in this thread, as the worker does."""
    with patch.object(threading.Thread, "start"):
        models_folder.start_change(str(target), move=move)
    with (
        patch("orchestrator.serve_supervisor.request_stack_restart") as restart,
        patch.object(startup_reconcile, "reconcile_instances_on_startup") as resume,
        patch.object(models_folder, "close_old_connections"),
    ):
        models_folder._run_change(target, move)
    state = models_folder.move_state()
    assert restart.called == (state["state"] == "done")
    assert resume.called == (state["state"] == "failed")
    return state


# --- Default


@pytest.mark.ac("MLX-153:AC6")
def test_new_installation_uses_the_home_folder(tmp_path) -> None:
    with override_settings(MODELS_DIR=tmp_path / "models"):
        assert models_folder.use_default_on_new_install() == models_folder.NEW_INSTALL_FOLDER
        assert models_folder.NEW_INSTALL_FOLDER.is_dir()
        assert saved_folder() == str(models_folder.NEW_INSTALL_FOLDER)


@pytest.mark.ac("MLX-153:AC6")
@pytest.mark.parametrize("trace", ["model", "download", "server", "environment"])
def test_existing_installation_keeps_its_folder(tmp_path, monkeypatch, trace) -> None:
    root = tmp_path / "models"
    root.mkdir()
    if trace == "model":
        add_model(root)
    elif trace == "download":
        ModelDownload.objects.create(repo_id="a/b", local_path=str(root / "b"))
    elif trace == "server":
        InferenceInstance.objects.create(model_name="b", port=11400)
    else:
        monkeypatch.setenv(KEY, str(root))
    with override_settings(MODELS_DIR=root):
        assert models_folder.use_default_on_new_install() is None
    assert saved_folder() == "" and not models_folder.NEW_INSTALL_FOLDER.exists()


@pytest.mark.ac("MLX-153:AC3")
@pytest.mark.parametrize(("value", "expected"), [("", "{base}/models"), ("/data/m", "/data/m"), ("~/m", "{home}/m")])
def test_django_reads_the_folder(value, expected) -> None:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("NADIR_", "DJANGO_", "PYTEST"))}
    result = subprocess.run(
        [sys.executable, "-c", "from django.conf import settings; print(settings.MODELS_DIR)"],
        cwd=settings.BASE_DIR, capture_output=True, text=True, timeout=60, check=False,
        env={**clean, "DJANGO_SETTINGS_MODULE": "mlx_orchestrator.settings", "DJANGO_SECRET_KEY": "test-only",
             "NADIR_SETTINGS_FILE": "/nonexistent/settings.json", KEY: value},
    )
    assert result.stdout.strip() == expected.format(base=settings.BASE_DIR, home=Path.home()), result.stderr


# --- Checks


@pytest.mark.ac("MLX-153:AC2")
def test_wrong_folders_are_explained(old, tmp_path) -> None:
    (tmp_path / "file").write_text("")
    (old / "inside").mkdir()
    cases = {
        "": "Choose a folder",
        "relative/path": "full path",
        str(tmp_path / "missing"): "does not exist",
        str(tmp_path / "file"): "This is a file",
        str(old): "already uses",
        str(old / "inside"): "not inside",
        str(tmp_path): "not inside",
    }
    for path, message in cases.items():
        with pytest.raises(models_folder.FolderError, match=message):
            models_folder.clean_new_folder(path)


@pytest.mark.ac("MLX-153:AC2")
@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
@pytest.mark.parametrize("mode", [0o500, 0o000])
def test_folder_without_permission_points_to_the_privacy_settings(old, new, mode) -> None:
    new.chmod(mode)
    try:
        with pytest.raises(models_folder.FolderError, match="Privacy & Security"):
            models_folder.clean_new_folder(str(new))
    finally:
        new.chmod(0o700)


# --- Move


@pytest.mark.ac("MLX-153:AC4")
@pytest.mark.ac("MLX-153:AC3")
@pytest.mark.parametrize("disk", ["same", "other"])
def test_move_takes_models_and_their_paths(old, new, request, disk) -> None:
    if disk == "other":
        request.getfixturevalue("other_disk")
    before = models_folder._file_sizes(add_model(old))
    download = ModelDownload.objects.create(repo_id="a/tiny-model", local_path=str(old / "tiny-model"), status="COMPLETED")
    config = {"advanced": {"draft_model": str(old / "tiny-model"), "temperature": 1}}
    server = InferenceInstance.objects.create(model_name="tiny-model", port=11400, status="STOPPED", server_config=config)

    assert change(new)["state"] == "done"

    assert models_folder._file_sizes(new / "tiny-model") == before
    assert not (old / "tiny-model").exists()
    assert saved_folder() == str(new)
    download.refresh_from_db()
    server.refresh_from_db()
    assert download.local_path == str(new / "tiny-model")
    assert server.server_config == {"advanced": {"draft_model": str(new / "tiny-model"), "temperature": 1}}
    with override_settings(MODELS_DIR=new), patch.dict(os.environ, {KEY: str(new)}):
        assert get_downloaded_models() == ["tiny-model"]


@pytest.mark.ac("MLX-153:AC4")
def test_leave_moves_nothing(old, new) -> None:
    add_model(old)
    assert change(new, move=False)["state"] == "done"
    assert (old / "tiny-model" / "config.json").is_file()
    assert list(new.iterdir()) == [] and saved_folder() == str(new)


@pytest.mark.ac("MLX-153:AC4")
@pytest.mark.parametrize("disk", ["same", "other"])
@pytest.mark.parametrize("failure", ["files", "settings"])
def test_failed_move_puts_everything_back(old, new, request, disk, failure) -> None:
    if disk == "other":
        request.getfixturevalue("other_disk")
    models = [add_model(old, name) for name in ("first", "second")]
    before = [models_folder._file_sizes(model) for model in models]
    ModelDownload.objects.create(repo_id="a/first", local_path=str(old / "first"))
    ModelDownload.objects.update(status="COMPLETED")
    if failure == "settings":
        broken = patch.object(models_folder, "write_settings_file", side_effect=OSError("disk full"))
    elif disk == "same":
        real_rename = os.rename

        def rename(origin, target):
            if Path(origin) == old / "second":
                raise OSError("disk full")
            real_rename(origin, target)

        broken = patch.object(models_folder.os, "rename", rename)
    else:
        real_copy = shutil.copy2

        def copy(origin, target):
            if "second" in origin:
                raise OSError("disk full")
            return real_copy(origin, target)

        broken = patch.object(models_folder.shutil, "copy2", copy)
    with broken:
        state = change(new)
    assert state["state"] == "failed" and "disk full" in state["message"]
    assert [models_folder._file_sizes(model) for model in models] == before
    assert list(new.iterdir()) == []
    assert saved_folder() == str(old)
    assert ModelDownload.objects.get().local_path == str(old / "first")


@pytest.mark.ac("MLX-153:AC4")
def test_interrupted_copy_can_be_finished(old, new, other_disk) -> None:
    """The Mac stopped after one model: nothing is lost, and a new try completes it."""
    add_model(old, "first")
    add_model(old, "second")
    shutil.copytree(old / "first", new / "first")
    (new / ".nadir-moving-second").mkdir()
    (new / ".nadir-moving-second" / "partial").write_text("x")
    models_folder._state_file().parent.mkdir(parents=True, exist_ok=True)
    models_folder._state_file().write_text(json.dumps({"pid": 99999999, "state": "running"}))
    assert "interrupted" in models_folder.move_state()["message"]

    state = change(new)
    assert state["state"] == "done" and "first" in state["message"]
    assert sorted(path.name for path in new.iterdir()) == ["first", "second"]
    assert not (new / "second" / "partial").exists()
    assert (old / "first").is_dir() and not (old / "second").exists()


@pytest.mark.ac("MLX-153:AC4")
def test_other_files_with_the_same_name_are_never_replaced(old, new) -> None:
    add_model(old)
    (new / "tiny-model").mkdir()
    (new / "tiny-model" / "mine").write_text("keep")
    with pytest.raises(models_folder.FolderError, match="tiny-model"):
        models_folder.start_change(str(new), move=True)
    assert (new / "tiny-model" / "mine").read_text() == "keep"


@pytest.mark.ac("MLX-153:AC4")
def test_small_disk_is_refused(old, new, other_disk) -> None:
    add_model(old)
    with (
        patch.object(models_folder.shutil, "disk_usage", return_value=shutil._ntuple_diskusage(10, 9, 1)),
        pytest.raises(models_folder.FolderError, match="too small"),
    ):
        models_folder.start_change(str(new), move=True)


@pytest.mark.ac("MLX-153:AC4")
def test_running_servers_are_stopped_and_keep_their_intent(old, new) -> None:
    server = InferenceInstance.objects.create(model_name="m", port=11400, status="RUNNING")
    with patch("orchestrator.server_manager.stop_instance") as stop:
        change(new)
    stop.assert_called_once()
    assert stop.call_args.args == (server,) and "desired_state" not in stop.call_args.kwargs


@pytest.mark.ac("MLX-153:AC4")
def test_change_waits_for_downloads(old, new) -> None:
    ModelDownload.objects.create(repo_id="a/b", local_path=str(old / "b"), status="DOWNLOADING")
    with pytest.raises(models_folder.FolderError, match="downloads"):
        models_folder.start_change(str(new), move=True)


# --- Unavailable folder


@pytest.mark.ac("MLX-153:AC5")
def test_unplugged_disk_changes_nothing(old, admin) -> None:
    add_model(old)
    ModelDownload.objects.create(repo_id="a/tiny-model", local_path=str(old / "tiny-model"), status="COMPLETED")
    ModelDownload.objects.create(repo_id="a/half", local_path=str(old / "half"), status="DOWNLOADING")
    config = {"lifecycle": {"mode": "always_on"}, "ops": {"auto_restart": True}}
    InferenceInstance.objects.create(
        model_name="tiny-model", port=11400, status="FAILED", desired_state="running", server_config=config
    )
    def rows() -> tuple[list, list]:
        servers = InferenceInstance.objects.values("model_name", "status", "desired_state", "server_config")
        return list(ModelDownload.objects.values()), list(servers)

    before = rows()
    shutil.rmtree(old)

    for page in ("servers", "models", "settings"):
        response = admin.get(reverse(page))
        assert response.status_code == 200
        assert "The models folder is not available" in response.content.decode()
    reconcile_stale_downloads()
    with (
        patch.object(startup_reconcile, "refresh_all_instance_health"),
        patch.object(instance_watchdog, "refresh_all_instance_health"),
    ):
        startup_reconcile.reconcile_instances_on_startup()
        instance_watchdog.run_watchdog_cycle()
    for action in (
        lambda: delete_installed_model("tiny-model"),
        lambda: downloader.start_model_download("a/other"),
        lambda: prepare_instance_launch("tiny-model", 11400),
    ):
        with pytest.raises(ValueError, match="not available"):
            action()

    assert not old.exists()
    assert rows() == before


@pytest.mark.ac("MLX-153:AC5")
def test_always_on_servers_start_when_the_disk_is_back(old) -> None:
    old.rmdir()
    with (
        patch.object(instance_watchdog, "refresh_all_instance_health"),
        patch.object(startup_reconcile, "reconcile_instances_on_startup") as resume,
    ):
        instance_watchdog.run_watchdog_cycle()
        resume.assert_not_called()
        old.mkdir()
        instance_watchdog.run_watchdog_cycle()
        instance_watchdog.run_watchdog_cycle()
    resume.assert_called_once()


@pytest.mark.ac("MLX-153:AC3")
def test_models_wait_for_the_restart_after_a_change(old, new) -> None:
    add_model(old)
    change(new)
    assert app_settings.restart_needed()
    with pytest.raises(ValueError, match="Restart Nadir"):
        prepare_instance_launch("tiny-model", 11400)


@pytest.mark.ac("MLX-153:AC3")
def test_models_cannot_be_used_during_a_move(old) -> None:
    models_folder._write_state(state="running")
    with patch.object(models_folder, "_is_working", return_value=True), pytest.raises(ValueError, match="being changed"):
        delete_installed_model("tiny-model")


@pytest.mark.ac("MLX-153:AC3")
def test_paths_stay_in_the_chosen_folder(old, new) -> None:
    (old / "escape").symlink_to(new)
    with pytest.raises(ValueError):
        resolve_model_dir("escape")


# --- Page


@pytest.mark.ac("MLX-153:AC1")
def test_page_shows_the_folder_and_changes_it(old, new, admin) -> None:
    add_model(old)
    page = admin.get(reverse("settings")).content.decode()
    assert str(old) in page and "1 model," in page and "free on this disk" in page
    with patch.object(models_folder, "start_change") as start:
        assert admin.post(reverse("settings_models_folder"), {"folder": str(new), "existing": "leave"}).status_code == 302
    start.assert_called_once_with(str(new), move=False)


@pytest.mark.ac("MLX-153:AC2")
def test_page_explains_a_refusal(old, admin) -> None:
    response = admin.post(reverse("settings_models_folder"), {"folder": "/nonexistent/folder"})
    assert response.status_code == 400
    page = response.content.decode()
    assert "This folder does not exist" in page and 'value="/nonexistent/folder"' in page


@pytest.mark.ac("MLX-153:AC1")
def test_folder_from_the_environment_is_locked(old, new, admin, monkeypatch) -> None:
    monkeypatch.delenv(user_settings.APPLIED_ENV)
    assert "Set by an environment variable" in admin.get(reverse("settings")).content.decode()
    with pytest.raises(models_folder.FolderError, match="where it is set"):
        models_folder.start_change(str(new), move=True)


@pytest.mark.ac("MLX-153:AC1")
def test_change_is_for_administrators(client, django_user_model) -> None:
    client.force_login(django_user_model.objects.create_user("someone"))
    assert client.post(reverse("settings_models_folder")).status_code == 403
    assert client.get(reverse("settings_models_status")).status_code == 403
