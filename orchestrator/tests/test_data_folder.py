"""Nadir writes in NADIR_HOME, never in the folder of its code (MLX-156)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from django.conf import settings
from django.test import override_settings

from mlx_orchestrator import paths
from orchestrator import batch_file_store

pytestmark = pytest.mark.ticket("MLX-156")

_PRINT_PATHS = """
import json
import django
django.setup()
from django.conf import settings
from mlx_orchestrator.user_settings import settings_file
from orchestrator.batch_file_store import batch_files_dir
from orchestrator.image_assets import image_output_dir
print(json.dumps({
    "database": str(settings.DATABASES["default"]["NAME"]),
    "static": str(settings.STATIC_ROOT),
    "models": str(settings.MODELS_DIR),
    "logs": str(settings.LOGS_DIR),
    "runtime": str(settings.NADIR_RUNTIME_STATE_DIR),
    "settings": str(settings_file()),
    "batch": str(batch_files_dir()),
    "images": str(image_output_dir()),
    "from_env_file": settings.MLX_DEFAULT_SERVER_HOST,
    "code": str(settings.BASE_DIR),
}))
"""


def _paths_with_home(home: Path) -> dict[str, str]:
    clean = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("NADIR_", "DJANGO_", "PYTEST", "MLX_", "IMAGE_"))
    }
    result = subprocess.run(
        [sys.executable, "-c", _PRINT_PATHS],
        cwd=settings.BASE_DIR,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={**clean, "DJANGO_SETTINGS_MODULE": "mlx_orchestrator.settings", "NADIR_HOME": str(home)},
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.ac("MLX-156:AC3")
def test_everything_written_is_under_the_data_folder(tmp_path) -> None:
    (tmp_path / ".env").write_text("MLX_DEFAULT_SERVER_HOST=127.0.0.9\n")

    found = _paths_with_home(tmp_path)

    assert found.pop("from_env_file") == "127.0.0.9"
    assert found.pop("code") == str(paths.CODE_DIR)
    assert [name for name, path in found.items() if not Path(path).is_relative_to(tmp_path)] == []
    assert (tmp_path / "data" / "django_secret_key").is_file()


@pytest.mark.ac("MLX-156:AC5")
def test_a_checkout_keeps_its_data_in_place() -> None:
    assert paths.nadir_home({}) == paths.CODE_DIR
    assert paths.nadir_home({"NADIR_HOME": "  "}) == paths.CODE_DIR
    assert settings.NADIR_BATCH_FILES_DIR == paths.CODE_DIR / "data" / "batch_files"


@pytest.mark.ac("MLX-156:AC3")
def test_a_relative_data_folder_is_refused() -> None:
    with pytest.raises(ValueError, match="absolute path"):
        paths.nadir_home({"NADIR_HOME": "data"})


@pytest.mark.ac("MLX-156:AC1")
def test_model_servers_use_the_current_python_without_a_venv(tmp_path) -> None:
    assert paths.python_executable(tmp_path) == sys.executable
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    assert paths.python_executable(tmp_path) == str(python)


@pytest.mark.ac("MLX-156:AC3")
def test_batch_files_go_to_the_data_folder_and_former_ones_are_found(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("NADIR_BATCH_FILES_DIR", raising=False)
    former, new = "a" * 32, "b" * 32
    (tmp_path / former).write_bytes(b"former")
    with override_settings(BASE_DIR=tmp_path, NADIR_BATCH_FILES_DIR=tmp_path / "data" / "batch"):
        batch_file_store.write_upload_bytes(new, b"new")
        assert batch_file_store.read_file_bytes(former) == b"former"
        assert batch_file_store.read_file_bytes(new) == b"new"
        batch_file_store.delete_storage_blob(former)
    assert (tmp_path / "data" / "batch" / new).is_file()
    assert not (tmp_path / former).exists()
